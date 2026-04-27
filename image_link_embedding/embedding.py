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


# ================== LOAD ENV ==================
load_dotenv(override=True)

AWS_REGION = os.getenv("AWS_REGION")
MODEL_ID = os.getenv("BEDROCK_EMBED_MODEL_ID")

INPUT_EXCEL_PATH = os.getenv("INPUT_EXCEL_PATH")
FAISS_DIR = os.getenv("FAISS_DIR", "./faiss_store")

STT_COLUMN = "STT"
CONTENT_COLUMN = "Nội dung"
BASE64_COLUMN = "Base64"

EMBEDDING_DIMENSIONS = 1024
NORMALIZE = True

INDEX_FILE = os.path.join(FAISS_DIR, "law_image.index")
METADATA_FILE = os.path.join(FAISS_DIR, "law_image_metadata.json")


# ================== AWS BEDROCK CLIENT ==================
bedrock = boto3.client(
    service_name="bedrock-runtime",
    region_name=AWS_REGION
)


# ================== UTILS ==================
def ensure_faiss_dir():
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


def build_embedding_text(stt: int, content: str) -> str:
    """
    Đây là phần đem đi embedding.
    Chỉ embedding nội dung có ngữ nghĩa, không embedding base64.
    """
    return f"""
Tài liệu pháp luật.
STT ảnh: {stt}
Nội dung điều luật:
{content}
""".strip()


def embed_text(text: str, max_retries: int = 5) -> List[float]:
    body = {
        "inputText": text,
        "dimensions": EMBEDDING_DIMENSIONS,
        "normalize": NORMALIZE
    }

    for attempt in range(1, max_retries + 1):
        try:
            response = bedrock.invoke_model(
                modelId=MODEL_ID,
                body=json.dumps(body),
                contentType="application/json",
                accept="application/json"
            )

            result = json.loads(response["body"].read())
            return result["embedding"]

        except ClientError as e:
            error_message = e.response.get("Error", {}).get("Message", "")

            if "Too many input tokens" in error_message:
                raise ValueError(
                    "Nội dung đưa vào embedding quá dài. "
                    "Hãy chunk cột Nội dung, không chunk Base64."
                )

            if attempt == max_retries:
                raise e

            sleep_time = min(2 ** attempt, 30)
            print(f"\nLỗi Bedrock, retry {attempt}/{max_retries} sau {sleep_time}s...")
            time.sleep(sleep_time)


def save_faiss_index(vectors: List[List[float]], metadata: List[Dict[str, Any]]):
    ensure_faiss_dir()

    vectors_np = np.array(vectors, dtype="float32")

    # Normalize để dùng cosine similarity bằng Inner Product
    faiss.normalize_L2(vectors_np)

    index = faiss.IndexFlatIP(EMBEDDING_DIMENSIONS)
    index.add(vectors_np)

    faiss.write_index(index, INDEX_FILE)

    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"Đã tạo FAISS index: {INDEX_FILE}")
    print(f"Đã tạo metadata: {METADATA_FILE}")


# ================== MAIN PROCESS ==================
def process_excel_to_faiss():
    if not INPUT_EXCEL_PATH:
        raise ValueError("Thiếu INPUT_EXCEL_PATH trong file .env")

    if not os.path.exists(INPUT_EXCEL_PATH):
        raise FileNotFoundError(f"Không tìm thấy file Excel: {INPUT_EXCEL_PATH}")

    ensure_faiss_dir()

    df = pd.read_excel(INPUT_EXCEL_PATH)

    required_columns = [STT_COLUMN, CONTENT_COLUMN, BASE64_COLUMN]

    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Không tìm thấy cột '{col}' trong Excel")

    all_vectors = []
    all_metadata = []

    total_rows = len(df)
    success_count = 0

    for row_idx, row in df.iterrows():
        stt = int(row[STT_COLUMN])
        content = clean_text(row[CONTENT_COLUMN])
        base64_text = clean_base64(row[BASE64_COLUMN])

        if not content:
            print(f"\rBỏ qua dòng {row_idx + 1}/{total_rows}: thiếu Nội dung", end="")
            continue

        if not base64_text:
            print(f"\rBỏ qua dòng {row_idx + 1}/{total_rows}: thiếu Base64", end="")
            continue

        image_type = detect_image_type(base64_text)
        base64_hash = hashlib.sha256(base64_text.encode("utf-8")).hexdigest()

        embedding_text = build_embedding_text(
            stt=stt,
            content=content
        )

        vector = embed_text(embedding_text)

        all_vectors.append(vector)

        all_metadata.append({
            "id": f"law_image_{stt}",
            "stt": stt,
            "content": content,
            "base64": base64_text,
            "image_type": image_type,
            "base64_hash": base64_hash,
            "base64_length": len(base64_text)
        })

        success_count += 1

        print(f"\rĐã embedding: {success_count}/{total_rows} dòng", end="")

    if not all_vectors:
        raise ValueError("Không có vector nào được tạo. Kiểm tra lại file Excel.")

    save_faiss_index(all_vectors, all_metadata)

    print()
    print("Hoàn thành embedding nội dung luật và lưu FAISS.")
    print(f"Tổng dòng Excel: {total_rows}")
    print(f"Số dòng embedding thành công: {success_count}")
    print(f"Folder FAISS: {FAISS_DIR}")


if __name__ == "__main__":
    process_excel_to_faiss()