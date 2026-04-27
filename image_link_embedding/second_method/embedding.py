import os
import json
import time
import base64
import hashlib
from typing import List, Dict, Any

import boto3
import faiss
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from botocore.exceptions import ClientError


load_dotenv(override=True)

AWS_REGION = os.getenv("AWS_REGION")
EMBED_MODEL_ID = os.getenv("BEDROCK_EMBED_MODEL_ID")

INPUT_EXCEL_PATH = os.getenv("INPUT_EXCEL_PATH")
FAISS_DIR = os.getenv("FAISS_DIR_1", "./faiss_store")

STT_COLUMN = "STT"
CONTENT_COLUMN = "Nội dung"
BASE64_COLUMN = "Base64"

EMBEDDING_DIMENSIONS = 1024
NORMALIZE = True

CONTENT_CHUNK_SIZE = 800
CONTENT_CHUNK_OVERLAP = 150

BASE64_CHUNK_SIZE = 6000
BASE64_CHUNK_OVERLAP = 0

CONTENT_INDEX_FILE = os.path.join(FAISS_DIR, "content_law.index")
CONTENT_METADATA_FILE = os.path.join(FAISS_DIR, "content_law_metadata.json")

BASE64_INDEX_FILE = os.path.join(FAISS_DIR, "base64_law.index")
BASE64_METADATA_FILE = os.path.join(FAISS_DIR, "base64_law_metadata.json")


bedrock = boto3.client(
    service_name="bedrock-runtime",
    region_name=AWS_REGION
)


def ensure_dir():
    os.makedirs(FAISS_DIR, exist_ok=True)


def clean_text(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def clean_base64(value) -> str:
    if pd.isna(value):
        return ""

    text = str(value).strip()

    if "," in text and text.startswith("data:image"):
        text = text.split(",", 1)[1]

    return (
        text.replace("\n", "")
            .replace("\r", "")
            .replace(" ", "")
            .replace("\t", "")
            .strip()
    )


def detect_image_type(base64_text: str) -> str:
    try:
        raw = base64.b64decode(base64_text[:200], validate=False)

        if raw.startswith(b"\xff\xd8\xff"):
            return "jpeg"
        if raw.startswith(b"\x89PNG"):
            return "png"
        if raw.startswith(b"RIFF"):
            return "webp"
        if raw.startswith(b"GIF"):
            return "gif"

        return "unknown"
    except Exception:
        return "unknown"


def split_text_with_overlap(text: str, chunk_size: int, overlap: int) -> List[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap phải nhỏ hơn chunk_size")

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])

        if end >= len(text):
            break

        start = end - overlap

    return chunks


def split_base64_no_overlap(base64_text: str, chunk_size: int) -> List[str]:
    return [
        base64_text[i:i + chunk_size]
        for i in range(0, len(base64_text), chunk_size)
    ]


def embed_text(text: str, max_retries: int = 5) -> List[float]:
    body = {
        "inputText": text,
        "dimensions": EMBEDDING_DIMENSIONS,
        "normalize": NORMALIZE
    }

    for attempt in range(1, max_retries + 1):
        try:
            response = bedrock.invoke_model(
                modelId=EMBED_MODEL_ID,
                body=json.dumps(body),
                contentType="application/json",
                accept="application/json"
            )

            result = json.loads(response["body"].read())
            return result["embedding"]

        except ClientError as e:
            error_message = e.response.get("Error", {}).get("Message", "")

            if "Too many input tokens" in error_message:
                raise ValueError("Input quá dài. Hãy giảm chunk_size.")

            if attempt == max_retries:
                raise e

            sleep_time = min(2 ** attempt, 30)
            print(f"\nLỗi Bedrock, retry {attempt}/{max_retries} sau {sleep_time}s...")
            time.sleep(sleep_time)


def save_faiss(vectors: List[List[float]], metadata: List[Dict[str, Any]], index_file: str, metadata_file: str):
    vectors_np = np.array(vectors, dtype="float32")
    faiss.normalize_L2(vectors_np)

    index = faiss.IndexFlatIP(EMBEDDING_DIMENSIONS)
    index.add(vectors_np)

    faiss.write_index(index, index_file)

    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


def process_excel_to_dual_faiss():
    if not INPUT_EXCEL_PATH:
        raise ValueError("Thiếu INPUT_EXCEL_PATH trong file .env")

    if not os.path.exists(INPUT_EXCEL_PATH):
        raise FileNotFoundError(f"Không tìm thấy file Excel: {INPUT_EXCEL_PATH}")

    ensure_dir()

    df = pd.read_excel(INPUT_EXCEL_PATH)

    for col in [STT_COLUMN, CONTENT_COLUMN, BASE64_COLUMN]:
        if col not in df.columns:
            raise ValueError(f"Không tìm thấy cột '{col}' trong Excel")

    content_vectors = []
    content_metadata = []

    base64_vectors = []
    base64_metadata = []

    total_rows = len(df)
    total_content_chunks = 0
    total_base64_chunks = 0

    for row_idx, row in df.iterrows():
        stt = int(row[STT_COLUMN])
        content = clean_text(row[CONTENT_COLUMN])
        base64_text = clean_base64(row[BASE64_COLUMN])

        if not content or not base64_text:
            print(f"\rBỏ qua dòng {row_idx + 1}/{total_rows} vì thiếu Nội dung hoặc Base64", end="")
            continue

        image_type = detect_image_type(base64_text)
        base64_hash = hashlib.sha256(base64_text.encode("utf-8")).hexdigest()

        # ===== EMBEDDING NỘI DUNG: CÓ OVERLAP =====
        content_chunks = split_text_with_overlap(
            text=content,
            chunk_size=CONTENT_CHUNK_SIZE,
            overlap=CONTENT_CHUNK_OVERLAP
        )

        for chunk_idx, content_chunk in enumerate(content_chunks, start=1):
            embedding_text = f"""
Tài liệu pháp luật.
STT ảnh: {stt}
Chunk nội dung: {chunk_idx}/{len(content_chunks)}
Nội dung:
{content_chunk}
""".strip()

            vector = embed_text(embedding_text)
            content_vectors.append(vector)

            content_metadata.append({
                "id": f"content_{stt}_chunk_{chunk_idx}",
                "stt": stt,
                "chunk_index": chunk_idx,
                "total_chunks": len(content_chunks),
                "content_chunk": content_chunk,
                "full_content": content,
                "image_type": image_type,
                "base64_hash": base64_hash,
                "base64_length": len(base64_text)
            })

            total_content_chunks += 1

        # ===== EMBEDDING BASE64: KHÔNG OVERLAP =====
        base64_chunks = split_base64_no_overlap(
            base64_text=base64_text,
            chunk_size=BASE64_CHUNK_SIZE
        )

        for chunk_idx, base64_chunk in enumerate(base64_chunks, start=1):
            embedding_text = f"""
STT ảnh: {stt}
Chunk Base64: {chunk_idx}/{len(base64_chunks)}
Nội dung Base64:
{base64_chunk}
""".strip()

            vector = embed_text(embedding_text)
            base64_vectors.append(vector)

            base64_metadata.append({
                "id": f"base64_{stt}_chunk_{chunk_idx}",
                "stt": stt,
                "chunk_index": chunk_idx,
                "total_chunks": len(base64_chunks),
                "base64_chunk": base64_chunk,
                "image_type": image_type,
                "base64_hash": base64_hash,
                "base64_length": len(base64_text),
                "full_content": content
            })

            total_base64_chunks += 1

        print(
            f"\rĐã xử lý dòng: {row_idx + 1}/{total_rows} | "
            f"content chunks: {total_content_chunks} | "
            f"base64 chunks: {total_base64_chunks}",
            end=""
        )

    if not content_vectors:
        raise ValueError("Không có vector nội dung nào được tạo.")

    if not base64_vectors:
        raise ValueError("Không có vector base64 nào được tạo.")

    save_faiss(
        vectors=content_vectors,
        metadata=content_metadata,
        index_file=CONTENT_INDEX_FILE,
        metadata_file=CONTENT_METADATA_FILE
    )

    save_faiss(
        vectors=base64_vectors,
        metadata=base64_metadata,
        index_file=BASE64_INDEX_FILE,
        metadata_file=BASE64_METADATA_FILE
    )

    print()
    print("Hoàn thành tạo dual FAISS.")
    print(f"Content index: {CONTENT_INDEX_FILE}")
    print(f"Content metadata: {CONTENT_METADATA_FILE}")
    print(f"Base64 index: {BASE64_INDEX_FILE}")
    print(f"Base64 metadata: {BASE64_METADATA_FILE}")


if __name__ == "__main__":
    process_excel_to_dual_faiss()