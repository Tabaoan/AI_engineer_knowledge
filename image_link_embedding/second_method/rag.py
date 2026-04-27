import os
import json
from typing import TypedDict, List, Dict, Any, Optional

import boto3
import faiss
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END


load_dotenv(override=True)

AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
EMBED_MODEL_ID = os.getenv("BEDROCK_EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0")
CHAT_MODEL_ID = os.getenv("BEDROCK_CHAT_MODEL_ID", "anthropic.claude-3-haiku-20240307-v1:0")

INPUT_EXCEL_PATH = os.getenv("INPUT_EXCEL_PATH")
FAISS_DIR = os.getenv("FAISS_DIR_1", "./faiss_store")

CONTENT_INDEX_FILE = os.path.join(FAISS_DIR, "content_law.index")
CONTENT_METADATA_FILE = os.path.join(FAISS_DIR, "content_law_metadata.json")

BASE64_INDEX_FILE = os.path.join(FAISS_DIR, "base64_law.index")
BASE64_METADATA_FILE = os.path.join(FAISS_DIR, "base64_law_metadata.json")

STT_COLUMN = "STT"
BASE64_COLUMN = "Base64"

EMBEDDING_DIMENSIONS = 1024
NORMALIZE = True
TOP_K = 3


bedrock = boto3.client(
    service_name="bedrock-runtime",
    region_name=AWS_REGION
)


class RAGState(TypedDict, total=False):
    question: str
    content_candidates: List[Dict[str, Any]]
    selected_stt_content: Optional[int]
    selected_stt_base64: Optional[int]
    content_answer: str
    base64_answer: str
    base64_verified: bool
    base64_verify_message: str
    final_answer: str


def clean_base64_text(value: str) -> str:
    if value is None:
        return ""

    return (
        str(value)
        .replace("\n", "")
        .replace("\r", "")
        .replace(" ", "")
        .replace("\t", "")
        .strip()
    )


def load_original_base64_from_excel(stt: int) -> Optional[str]:
    if not INPUT_EXCEL_PATH:
        raise ValueError("Thiếu INPUT_EXCEL_PATH trong file .env")

    if not os.path.exists(INPUT_EXCEL_PATH):
        raise FileNotFoundError(f"Không tìm thấy file Excel gốc: {INPUT_EXCEL_PATH}")

    df = pd.read_excel(INPUT_EXCEL_PATH)

    if STT_COLUMN not in df.columns:
        raise ValueError(f"Không tìm thấy cột '{STT_COLUMN}' trong Excel")

    if BASE64_COLUMN not in df.columns:
        raise ValueError(f"Không tìm thấy cột '{BASE64_COLUMN}' trong Excel")

    matched = df[df[STT_COLUMN].astype(int) == int(stt)]

    if matched.empty:
        return None

    return clean_base64_text(matched.iloc[0][BASE64_COLUMN])


def verify_base64_with_excel_full_string(
    stt: int,
    reconstructed_base64: str
) -> Dict[str, Any]:
    original_base64 = load_original_base64_from_excel(stt)

    if original_base64 is None:
        return {
            "matched": False,
            "reason": f"Không tìm thấy STT {stt} trong Excel gốc."
        }

    reconstructed_base64 = clean_base64_text(reconstructed_base64)

    is_matched = original_base64 == reconstructed_base64

    result = {
        "matched": is_matched,
        "stt": stt,
        "original_length": len(original_base64),
        "reconstructed_length": len(reconstructed_base64),
    }

    if not is_matched:
        min_len = min(len(original_base64), len(reconstructed_base64))
        first_diff_index = None

        for i in range(min_len):
            if original_base64[i] != reconstructed_base64[i]:
                first_diff_index = i
                break

        if first_diff_index is None and len(original_base64) != len(reconstructed_base64):
            first_diff_index = min_len

        result.update({
            "first_diff_index": first_diff_index,
            "original_char_at_diff": (
                original_base64[first_diff_index]
                if first_diff_index is not None and first_diff_index < len(original_base64)
                else None
            ),
            "reconstructed_char_at_diff": (
                reconstructed_base64[first_diff_index]
                if first_diff_index is not None and first_diff_index < len(reconstructed_base64)
                else None
            ),
            "reason": "Base64 reconstruct không khớp 100% với Excel gốc."
        })

    return result


def load_index_and_metadata(index_file: str, metadata_file: str):
    if not os.path.exists(index_file):
        raise FileNotFoundError(f"Không tìm thấy index: {index_file}")

    if not os.path.exists(metadata_file):
        raise FileNotFoundError(f"Không tìm thấy metadata: {metadata_file}")

    index = faiss.read_index(index_file)

    with open(metadata_file, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    if index.ntotal != len(metadata):
        raise ValueError(
            f"Số vector FAISS ({index.ntotal}) không khớp metadata ({len(metadata)})"
        )

    return index, metadata


CONTENT_INDEX, CONTENT_METADATA = load_index_and_metadata(
    CONTENT_INDEX_FILE,
    CONTENT_METADATA_FILE
)

BASE64_INDEX, BASE64_METADATA = load_index_and_metadata(
    BASE64_INDEX_FILE,
    BASE64_METADATA_FILE
)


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


def call_claude(prompt: str, max_tokens: int = 1000) -> str:
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": max_tokens,
        "temperature": 0,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ]
    }

    response = bedrock.invoke_model(
        modelId=CHAT_MODEL_ID,
        body=json.dumps(body),
        contentType="application/json",
        accept="application/json"
    )

    result = json.loads(response["body"].read())
    return result["content"][0]["text"]


def search_content(question: str, top_k: int = TOP_K) -> List[Dict[str, Any]]:
    query_vector = embed_query(question)
    query_np = np.array([query_vector], dtype="float32")
    faiss.normalize_L2(query_np)

    scores, indices = CONTENT_INDEX.search(query_np, top_k)

    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        item = CONTENT_METADATA[idx]

        results.append({
            "score": float(score),
            "stt": item.get("stt"),
            "content_chunk": item.get("content_chunk"),
            "full_content": item.get("full_content"),
            "image_type": item.get("image_type"),
            "base64_hash": item.get("base64_hash"),
            "base64_length": item.get("base64_length")
        })

    return results


def reconstruct_base64_by_stt(stt: int) -> Optional[str]:
    chunks = [
        item for item in BASE64_METADATA
        if int(item.get("stt")) == int(stt)
    ]

    if not chunks:
        return None

    chunks = sorted(chunks, key=lambda x: int(x.get("chunk_index", 0)))

    base64_text = "".join(
        clean_base64_text(chunk.get("base64_chunk", ""))
        for chunk in chunks
    )

    return base64_text if base64_text else None


def retrieve_node(state: RAGState) -> RAGState:
    question = state["question"]
    candidates = search_content(question, top_k=TOP_K)

    return {
        "content_candidates": candidates
    }


def content_llm_node(state: RAGState) -> RAGState:
    question = state["question"]
    candidates = state.get("content_candidates", [])

    if not candidates:
        return {
            "selected_stt_content": None,
            "content_answer": "Không tìm thấy nội dung điều luật phù hợp."
        }

    context = "\n\n".join(
        [
            f"[Kết quả {i + 1}]\n"
            f"STT: {item['stt']}\n"
            f"Điểm tương đồng: {item['score']}\n"
            f"Nội dung:\n{item['full_content']}"
            for i, item in enumerate(candidates)
        ]
    )

    prompt = f"""
Bạn là LLM trả lời nội dung điều luật.

Yêu cầu:
- Chỉ dùng thông tin trong CONTEXT.
- Không bịa thêm điều luật.
- Chọn đúng STT phù hợp nhất.
- Trả lời bằng JSON hợp lệ theo format:
{{
  "selected_stt": số_stt,
  "answer": "câu trả lời nội dung điều luật"
}}

QUESTION:
{question}

CONTEXT:
{context}
""".strip()

    raw = call_claude(prompt, max_tokens=1500)

    try:
        parsed = json.loads(raw)
        selected_stt = int(parsed.get("selected_stt"))
        answer = parsed.get("answer", "")
    except Exception:
        selected_stt = int(candidates[0]["stt"])
        answer = raw

    return {
        "selected_stt_content": selected_stt,
        "content_answer": answer
    }


def base64_llm_node(state: RAGState) -> RAGState:
    question = state["question"]
    candidates = state.get("content_candidates", [])

    if not candidates:
        return {
            "selected_stt_base64": None,
            "base64_answer": "",
            "base64_verified": False,
            "base64_verify_message": "Không tìm thấy candidate phù hợp để lấy base64."
        }

    candidate_text = "\n".join(
        [
            f"Kết quả {i + 1}: STT={item['stt']}, score={item['score']}, nội dung={item['full_content']}"
            for i, item in enumerate(candidates)
        ]
    )

    prompt = f"""
Bạn là LLM chọn ảnh tương ứng để trả base64.

Yêu cầu bắt buộc:
- Chỉ chọn 1 STT từ danh sách candidate.
- Không tạo mới base64.
- Không bịa.
- Chỉ trả JSON hợp lệ:
{{
  "selected_stt": số_stt
}}

QUESTION:
{question}

CANDIDATES:
{candidate_text}
""".strip()

    raw = call_claude(prompt, max_tokens=300)

    try:
        parsed = json.loads(raw)
        selected_stt = int(parsed.get("selected_stt"))
    except Exception:
        selected_stt = int(candidates[0]["stt"])

    base64_text = reconstruct_base64_by_stt(selected_stt)

    if not base64_text:
        return {
            "selected_stt_base64": selected_stt,
            "base64_answer": "",
            "base64_verified": False,
            "base64_verify_message": f"Không tìm thấy base64 cho STT {selected_stt}."
        }

    verify_result = verify_base64_with_excel_full_string(
        stt=selected_stt,
        reconstructed_base64=base64_text
    )

    if not verify_result["matched"]:
        return {
            "selected_stt_base64": selected_stt,
            "base64_answer": "",
            "base64_verified": False,
            "base64_verify_message": f"""
Base64 KHÔNG KHỚP 100% với file Excel gốc.

STT: {selected_stt}
Độ dài base64 gốc: {verify_result.get("original_length")}
Độ dài base64 reconstruct: {verify_result.get("reconstructed_length")}
Vị trí khác đầu tiên: {verify_result.get("first_diff_index")}
Ký tự gốc tại vị trí khác: {verify_result.get("original_char_at_diff")}
Ký tự reconstruct tại vị trí khác: {verify_result.get("reconstructed_char_at_diff")}

Không trả base64 để tránh sai dữ liệu.
""".strip()
        }

    return {
        "selected_stt_base64": selected_stt,
        "base64_answer": base64_text,
        "base64_verified": True,
        "base64_verify_message": f"""
Base64 đã được đối chứng từng ký tự với Excel gốc.

STT: {selected_stt}
Độ dài base64 gốc: {verify_result.get("original_length")}
Độ dài base64 reconstruct: {verify_result.get("reconstructed_length")}
Kết quả: KHỚP 100%.
""".strip()
    }


def aggregator_node(state: RAGState) -> RAGState:
    content_stt = state.get("selected_stt_content")
    base64_stt = state.get("selected_stt_base64")

    content_answer = state.get("content_answer", "")
    base64_answer = state.get("base64_answer", "")
    base64_verified = state.get("base64_verified", False)
    base64_verify_message = state.get("base64_verify_message", "")

    if content_stt != base64_stt:
        final_answer = f"""
CẢNH BÁO: Hai nhánh LLM chọn STT khác nhau.

STT nhánh nội dung: {content_stt}
STT nhánh base64: {base64_stt}

Không trả base64 để tránh sai dữ liệu.

Nội dung nhánh content:
{content_answer}

Thông tin đối chứng base64:
{base64_verify_message}
""".strip()

    elif not base64_verified:
        final_answer = f"""
CẢNH BÁO: Base64 không vượt qua bước đối chứng toàn bộ ký tự với Excel gốc.

STT ảnh: {content_stt}

Nội dung điều luật:
{content_answer}

Thông tin đối chứng:
{base64_verify_message}

Không trả base64 để tránh sai dữ liệu.
""".strip()

    else:
        final_answer = f"""
KẾT QUẢ TỔNG HỢP

STT ảnh: {content_stt}

Nội dung điều luật:
{content_answer}

Thông tin đối chứng:
{base64_verify_message}

Base64:
{base64_answer}
""".strip()

    return {
        "final_answer": final_answer
    }


def build_graph():
    graph = StateGraph(RAGState)

    graph.add_node("retrieve", retrieve_node)
    graph.add_node("content_llm", content_llm_node)
    graph.add_node("base64_llm", base64_llm_node)
    graph.add_node("aggregator", aggregator_node)

    graph.set_entry_point("retrieve")

    graph.add_edge("retrieve", "content_llm")
    graph.add_edge("retrieve", "base64_llm")

    graph.add_edge("content_llm", "aggregator")
    graph.add_edge("base64_llm", "aggregator")

    graph.add_edge("aggregator", END)

    return graph.compile()


app = build_graph()


def answer(question: str) -> str:
    result = app.invoke({
        "question": question
    })

    return result["final_answer"]


def main():
    print("LangGraph RAG - Content LLM + Base64 LLM + Aggregator")
    print("Ví dụ: điều luật về bảo hiểm xã hội")
    print("Gõ exit để thoát")
    print("-" * 70)
    print("INPUT_EXCEL_PATH:", INPUT_EXCEL_PATH)
    print("FAISS_DIR:", FAISS_DIR)
    print("CONTENT_INDEX_FILE:", CONTENT_INDEX_FILE)
    print("BASE64_INDEX_FILE:", BASE64_INDEX_FILE)
    print("-" * 70)

    while True:
        question = input("\nNhập câu hỏi: ").strip()

        if question.lower() in ["exit", "quit", "q"]:
            break

        result = answer(question)

        print("\nKết quả:")
        print(result)


if __name__ == "__main__":
    main()