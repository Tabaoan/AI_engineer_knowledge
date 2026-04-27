import os
import re
import json
import time
from pathlib import Path
from typing import List, Dict, Any, Optional

import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv


# =========================
# Load ENV
# =========================

load_dotenv()

AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

BEDROCK_EMBEDDING_MODEL_ID = os.getenv(
    "BEDROCK_EMBEDDING_MODEL_ID",
    "amazon.titan-embed-text-v2:0"
)

BEDROCK_EMBEDDING_DIMENSIONS = int(
    os.getenv("BEDROCK_EMBEDDING_DIMENSIONS", "1024")
)

INPUT_MARKDOWN_PATH = os.getenv("INPUT_MARKDOWN_PATH")
OUTPUT_EMBEDDING_PATH = os.getenv("OUTPUT_EMBEDDING_PATH", "embeddings.jsonl")


# =========================
# Config
# =========================

MAX_TEXT_CHARS = 1800
TEXT_OVERLAP_CHARS = 200
TABLE_CONTEXT_CHARS = 700
SLEEP_BETWEEN_REQUESTS = 0.05
MAX_RETRIES = 3


# =========================
# Basic Utils
# =========================

def clean_text(text: Any) -> str:
    if text is None:
        return ""

    text = str(text)
    text = text.replace("\r", " ")
    text = " ".join(text.split())
    return text.strip()


def validate_env():
    missing = []

    if not AWS_ACCESS_KEY_ID:
        missing.append("AWS_ACCESS_KEY_ID")

    if not AWS_SECRET_ACCESS_KEY:
        missing.append("AWS_SECRET_ACCESS_KEY")

    if not INPUT_MARKDOWN_PATH:
        missing.append("INPUT_MARKDOWN_PATH")

    if missing:
        raise ValueError(
            "Thiếu biến môi trường trong file .env: " + ", ".join(missing)
        )

    input_path = Path(INPUT_MARKDOWN_PATH)

    if not input_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file Markdown: {input_path}")


# =========================
# Markdown Block Parser
# =========================

def is_markdown_table_line(line: str) -> bool:
    line = line.strip()
    return line.startswith("|") and line.endswith("|") and line.count("|") >= 2


def is_separator_line(line: str) -> bool:
    line = line.strip()

    if not is_markdown_table_line(line):
        return False

    cells = [cell.strip() for cell in line.strip("|").split("|")]

    if not cells:
        return False

    for cell in cells:
        cleaned = cell.replace(":", "").replace("-", "").strip()
        if cleaned != "":
            return False

    return True


def split_markdown_blocks(markdown_text: str) -> List[Dict[str, Any]]:
    lines = markdown_text.splitlines()

    blocks = []
    current_text = []
    current_table = []
    in_table = False

    def flush_text():
        nonlocal current_text

        text = "\n".join(current_text).strip()

        if text:
            blocks.append({
                "type": "text",
                "content": text
            })

        current_text = []

    def flush_table():
        nonlocal current_table

        table = "\n".join(current_table).strip()

        if table:
            blocks.append({
                "type": "table",
                "content": table
            })

        current_table = []

    for line in lines:
        if is_markdown_table_line(line):
            if not in_table:
                flush_text()
                in_table = True

            current_table.append(line)
        else:
            if in_table:
                flush_table()
                in_table = False

            current_text.append(line)

    if in_table:
        flush_table()
    else:
        flush_text()

    return blocks


# =========================
# Markdown Table Parser
# =========================

def parse_markdown_table(table_md: str) -> List[Dict[str, str]]:
    lines = [
        line.strip()
        for line in table_md.splitlines()
        if is_markdown_table_line(line)
    ]

    if len(lines) < 2:
        return []

    header_line = lines[0]
    separator_index = None

    for i, line in enumerate(lines[1:], start=1):
        if is_separator_line(line):
            separator_index = i
            break

    if separator_index is None:
        return []

    headers = [
        clean_text(cell)
        for cell in header_line.strip("|").split("|")
    ]

    headers = make_headers_unique(headers)

    data_lines = lines[separator_index + 1:]
    rows = []

    for line in data_lines:
        cells = [
            clean_text(cell)
            for cell in line.strip("|").split("|")
        ]

        if len(cells) < len(headers):
            cells += [""] * (len(headers) - len(cells))
        elif len(cells) > len(headers):
            cells = cells[:len(headers)]

        row = {}

        for header, cell in zip(headers, cells):
            if header:
                row[header] = cell

        if any(value.strip() for value in row.values()):
            rows.append(row)

    rows = fill_empty_cells_by_previous(rows)

    return rows


def make_headers_unique(headers: List[str]) -> List[str]:
    result = []
    seen = {}

    for index, header in enumerate(headers):
        header = clean_text(header)

        if header == "":
            header = f"Column_{index + 1}"

        if header in seen:
            seen[header] += 1
            header = f"{header}_{seen[header]}"
        else:
            seen[header] = 1

        result.append(header)

    return result


def fill_empty_cells_by_previous(rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    previous_values = {}
    filled_rows = []

    for row in rows:
        new_row = {}

        for key, value in row.items():
            value = clean_text(value)

            if value == "" and key in previous_values:
                new_row[key] = previous_values[key]
            else:
                new_row[key] = value

                if value != "":
                    previous_values[key] = value

        filled_rows.append(new_row)

    return filled_rows


# =========================
# Chunk Builder
# =========================

def chunk_text_block(
    text: str,
    max_chars: int = MAX_TEXT_CHARS,
    overlap: int = TEXT_OVERLAP_CHARS
) -> List[str]:
    text = text.strip()

    if not text:
        return []

    if len(text) <= max_chars:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + max_chars, len(text))
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(0, end - overlap)

    return chunks


def get_previous_text_context(
    blocks: List[Dict[str, Any]],
    current_index: int,
    max_chars: int = TABLE_CONTEXT_CHARS
) -> str:
    context_parts = []

    for i in range(current_index - 1, -1, -1):
        if blocks[i]["type"] == "text":
            context_parts.insert(0, blocks[i]["content"])
            joined = "\n".join(context_parts)

            if len(joined) >= max_chars:
                return clean_text(joined[-max_chars:])

    return clean_text("\n".join(context_parts)[-max_chars:])


def row_to_semantic_text(row: Dict[str, str], context: str = "") -> str:
    parts = []

    for key, value in row.items():
        key = clean_text(key)
        value = clean_text(value)

        if key and value:
            parts.append(f"{key}: {value}")

    row_text = "; ".join(parts)

    if context:
        return f"Ngữ cảnh tài liệu: {context}. Dữ liệu trong bảng: {row_text}."

    return f"Dữ liệu trong bảng: {row_text}."


def build_embedding_chunks_from_markdown(markdown_text: str) -> List[Dict[str, Any]]:
    blocks = split_markdown_blocks(markdown_text)
    embedding_chunks = []

    for block_index, block in enumerate(blocks):
        if block["type"] == "text":
            text_chunks = chunk_text_block(block["content"])

            for chunk_index, chunk in enumerate(text_chunks):
                embedding_chunks.append({
                    "id": f"text_{block_index}_{chunk_index}",
                    "content_type": "text",
                    "embedding_text": chunk,
                    "metadata": {
                        "block_index": block_index,
                        "chunk_index": chunk_index,
                        "source_type": "markdown_text"
                    }
                })

        elif block["type"] == "table":
            table_md = block["content"]
            rows = parse_markdown_table(table_md)
            context = get_previous_text_context(blocks, block_index)

            for row_index, row in enumerate(rows):
                semantic_text = row_to_semantic_text(row, context=context)

                embedding_chunks.append({
                    "id": f"table_{block_index}_{row_index}",
                    "content_type": "table_row",
                    "embedding_text": semantic_text,
                    "metadata": {
                        "block_index": block_index,
                        "row_index": row_index,
                        "source_type": "markdown_table",
                        "row_data": row,
                        "table_markdown": table_md,
                        "context": context
                    }
                })

    return embedding_chunks


# =========================
# Bedrock Embedding Client
# =========================

def create_bedrock_client():
    return boto3.client(
        service_name="bedrock-runtime",
        region_name=AWS_REGION,
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY
    )


def embed_text_with_bedrock(
    client,
    text: str,
    model_id: str = BEDROCK_EMBEDDING_MODEL_ID,
    dimensions: int = BEDROCK_EMBEDDING_DIMENSIONS
) -> List[float]:
    text = clean_text(text)

    if not text:
        raise ValueError("Text rỗng, không thể embedding.")

    request_body = {
        "inputText": text,
        "dimensions": dimensions,
        "normalize": True
    }

    last_error: Optional[Exception] = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.invoke_model(
                modelId=model_id,
                body=json.dumps(request_body),
                accept="application/json",
                contentType="application/json"
            )

            response_body = json.loads(response["body"].read())

            embedding = response_body.get("embedding")

            if embedding is None:
                raise ValueError(f"Bedrock response không có field embedding: {response_body}")

            return embedding

        except ClientError as error:
            last_error = error
            print(f"Lỗi Bedrock attempt {attempt}/{MAX_RETRIES}: {error}")

            if attempt < MAX_RETRIES:
                time.sleep(2 ** attempt)

        except Exception as error:
            last_error = error
            print(f"Lỗi embedding attempt {attempt}/{MAX_RETRIES}: {error}")

            if attempt < MAX_RETRIES:
                time.sleep(2 ** attempt)

    raise RuntimeError(f"Embedding thất bại sau {MAX_RETRIES} lần thử: {last_error}")


# =========================
# Save Output
# =========================

def save_embeddings_jsonl(
    chunks: List[Dict[str, Any]],
    output_path: str
):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")


# =========================
# Main Pipeline
# =========================

def run_embedding_pipeline():
    validate_env()

    input_path = Path(INPUT_MARKDOWN_PATH)
    markdown_text = input_path.read_text(encoding="utf-8")

    chunks = build_embedding_chunks_from_markdown(markdown_text)

    print(f"Tổng số chunks cần embedding: {len(chunks)}")

    client = create_bedrock_client()

    embedded_chunks = []

    for index, chunk in enumerate(chunks, start=1):
        print(f"Embedding {index}/{len(chunks)}", end="\r")

        embedding = embed_text_with_bedrock(
            client=client,
            text=chunk["embedding_text"]
        )

        chunk["embedding"] = embedding
        chunk["metadata"]["source_file"] = str(input_path)
        chunk["metadata"]["embedding_model"] = BEDROCK_EMBEDDING_MODEL_ID
        chunk["metadata"]["embedding_dimensions"] = BEDROCK_EMBEDDING_DIMENSIONS

        embedded_chunks.append(chunk)

        time.sleep(SLEEP_BETWEEN_REQUESTS)

    save_embeddings_jsonl(
        chunks=embedded_chunks,
        output_path=OUTPUT_EMBEDDING_PATH
    )

    print()
    print(f"Hoàn tất embedding.")
    print(f"Đã lưu tại: {OUTPUT_EMBEDDING_PATH}")


if __name__ == "__main__":
    run_embedding_pipeline()