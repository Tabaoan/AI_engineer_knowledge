import os
import json
from typing import List, Dict, Any

import boto3
import faiss
import numpy as np
from dotenv import load_dotenv


# ================== LOAD ENV ==================
load_dotenv(override=True)

AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
EMBED_MODEL_ID = os.getenv("BEDROCK_EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0")

FAISS_DIR = os.getenv("FAISS_DIR", "./faiss_store")

INDEX_FILE = os.path.join(FAISS_DIR, "law_image.index")
METADATA_FILE = os.path.join(FAISS_DIR, "law_image_metadata.json")

EMBEDDING_DIMENSIONS = 1024
NORMALIZE = True
TOP_K = 3


# ================== AWS BEDROCK CLIENT ==================
bedrock = boto3.client(
    service_name="bedrock-runtime",
    region_name=AWS_REGION
)


# ================== LOAD FAISS ==================
def load_faiss_store():
    if not os.path.exists(INDEX_FILE):
        raise FileNotFoundError(f"Không tìm thấy FAISS index: {INDEX_FILE}")

    if not os.path.exists(METADATA_FILE):
        raise FileNotFoundError(f"Không tìm thấy metadata: {METADATA_FILE}")

    index = faiss.read_index(INDEX_FILE)

    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    if index.ntotal != len(metadata):
        raise ValueError(
            f"Số vector trong FAISS ({index.ntotal}) không khớp số metadata ({len(metadata)})."
        )

    return index, metadata


# ================== EMBED QUERY ==================
def embed_query(query: str) -> List[float]:
    body = {
        "inputText": query,
        "dimensions": EMBEDDING_DIMENSIONS,
        "normalize": NORMALIZE
    }

    response = bedrock.invoke_model(
        modelId=EMBED_MODEL_ID,
        body=json.dumps(body),
        contentType="application/json",
        accept="application/json"
    )

    result = json.loads(response["body"].read())
    return result["embedding"]


# ================== SEARCH ==================
def search_law_image(question: str, top_k: int = TOP_K) -> List[Dict[str, Any]]:
    index, metadata = load_faiss_store()

    query_vector = embed_query(question)
    query_np = np.array([query_vector], dtype="float32")

    faiss.normalize_L2(query_np)

    scores, indices = index.search(query_np, top_k)

    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        item = metadata[idx]

        results.append({
            "score": float(score),
            "stt": item.get("stt"),
            "content": item.get("content"),
            "base64": item.get("base64"),
            "image_type": item.get("image_type"),
            "base64_hash": item.get("base64_hash"),
            "base64_length": item.get("base64_length")
        })

    return results


# ================== ANSWER ==================
def answer_question(question: str) -> str:
    results = search_law_image(question, top_k=TOP_K)

    if not results:
        return "Không tìm thấy điều luật phù hợp trong FAISS."

    best = results[0]

    if not best.get("base64"):
        return (
            f"Tìm thấy điều luật STT {best.get('stt')}, "
            "nhưng metadata không có base64."
        )

    return f"""
KẾT QUẢ PHÙ HỢP NHẤT

STT ảnh: {best.get("stt")}
Điểm tương đồng: {best.get("score")}
Loại ảnh: {best.get("image_type")}
Độ dài base64: {best.get("base64_length")}
Hash base64: {best.get("base64_hash")}

Nội dung điều luật:
{best.get("content")}

Base64:
{best.get("base64")}
""".strip()


# ================== MAIN ==================
def main():
    print("RAG FAISS - Truy xuất điều luật + Base64")
    print("Ví dụ: điều luật về bảo hiểm xã hội")
    print("Gõ exit để thoát")
    print("-" * 60)

    print("FAISS_DIR:", FAISS_DIR)
    print("INDEX_FILE:", INDEX_FILE)
    print("METADATA_FILE:", METADATA_FILE)
    print("-" * 60)

    while True:
        question = input("\nNhập câu hỏi: ").strip()

        if question.lower() in ["exit", "quit", "q"]:
            break

        result = answer_question(question)

        print("\nKết quả:")
        print(result)


if __name__ == "__main__":
    main()