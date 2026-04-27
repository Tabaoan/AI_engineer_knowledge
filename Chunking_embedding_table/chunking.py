import os
from pathlib import Path

import pdfplumber
import pandas as pd


INPUT_PDF = r"D:\learning_ai\Chunking_embedding_table\data\PDF_for_overall_chunk_2.pdf"
OUTPUT_MD = r"D:\learning_ai\Chunking_embedding_table\output\pdf_output.md"

# horizontal: giữ bảng ngang như PDF
# vertical: mỗi dòng bảng thành 1 bảng dọc, tốt hơn cho embedding
TABLE_OUTPUT_MODE = "horizontal"


def clean_cell(value):
    if value is None:
        return ""

    value = str(value)
    value = value.replace("\n", " ")
    value = value.replace("\r", " ")
    value = " ".join(value.split())
    return value.strip()


def clean_markdown_cell(value):
    value = clean_cell(value)
    value = value.replace("|", "\\|")
    return value


def clean_dataframe(df):
    df = df.copy()
    df = df.map(clean_cell)

    # Xóa dòng rỗng
    df = df[df.apply(lambda row: any(str(cell).strip() != "" for cell in row), axis=1)]

    # Xóa cột rỗng
    df = df.loc[:, df.apply(lambda col: any(str(cell).strip() != "" for cell in col), axis=0)]

    return df.reset_index(drop=True)


def fill_merged_cells(df):
    """
    Xử lý ô merge:
    Ví dụ:
    | Tổng quan | Đầu mục |
    | Luật      | Văn bản |
    |           | Nghị định |

    Sau fill:
    | Tổng quan | Đầu mục |
    | Luật      | Văn bản |
    | Luật      | Nghị định |
    """
    df = df.copy()

    df = df.replace("", pd.NA)

    # Fill xuống cho các cột phân nhóm
    df = df.ffill(axis=0)

    # Fill ngang nếu bảng có merge theo chiều ngang
    df = df.ffill(axis=1)

    df = df.fillna("")
    return df


def make_header_unique(headers):
    result = []
    seen = {}

    for i, header in enumerate(headers):
        header = clean_markdown_cell(header)

        if header == "":
            header = f"Column_{i + 1}"

        if header in seen:
            seen[header] += 1
            header = f"{header}_{seen[header]}"
        else:
            seen[header] = 1

        result.append(header)

    return result


def detect_header_rows(df, max_header_rows=2):
    """
    Tự đoán header.
    Mặc định:
    - Nếu dòng đầu có nhiều ô rỗng hoặc giống nhóm cột, thử gộp 2 dòng đầu làm header.
    - Nếu không, lấy dòng đầu làm header.
    """
    if df.empty or len(df) < 2:
        return 1

    first_row = df.iloc[0].tolist()
    second_row = df.iloc[1].tolist()

    first_empty_count = sum(1 for x in first_row if clean_cell(x) == "")
    second_empty_count = sum(1 for x in second_row if clean_cell(x) == "")

    # Nếu dòng 1 có nhiều ô rỗng hơn dòng 2, có thể là header dạng merge
    if len(df) >= 3 and first_empty_count > 0 and second_empty_count < first_empty_count:
        return min(max_header_rows, 2)

    return 1


def build_headers(df, header_rows_count):
    if header_rows_count == 1:
        headers = df.iloc[0].tolist()
        return make_header_unique(headers)

    header_part = df.iloc[:header_rows_count].copy()
    header_part = header_part.replace("", pd.NA).ffill(axis=1).fillna("")

    headers = []

    for col_idx in range(header_part.shape[1]):
        parts = []

        for row_idx in range(header_rows_count):
            value = clean_cell(header_part.iloc[row_idx, col_idx])
            if value and value not in parts:
                parts.append(value)

        header = " - ".join(parts)
        headers.append(header)

    return make_header_unique(headers)


def table_to_dataframe(raw_table):
    if not raw_table or len(raw_table) < 2:
        return pd.DataFrame()

    df = pd.DataFrame(raw_table)
    df = clean_dataframe(df)

    if df.empty or len(df) < 2:
        return pd.DataFrame()

    header_rows_count = detect_header_rows(df)
    headers = build_headers(df, header_rows_count)

    data = df.iloc[header_rows_count:].copy()
    data.columns = headers

    data = clean_dataframe(data)

    # Fill ô merge sau khi đã có header
    data = fill_merged_cells(data)

    return data


def dataframe_to_horizontal_markdown(df):
    headers = [clean_markdown_cell(col) for col in df.columns]

    md = "| " + " | ".join(headers) + " |\n"
    md += "| " + " | ".join(["---"] * len(headers)) + " |\n"

    for _, row in df.iterrows():
        values = [clean_markdown_cell(value) for value in row.tolist()]
        md += "| " + " | ".join(values) + " |\n"

    return md.strip()


def dataframe_to_vertical_markdown_records(df):
    blocks = []

    for row_index, row in df.iterrows():
        md = "| Trường | Giá trị |\n"
        md += "|---|---|\n"

        for col in df.columns:
            value = clean_markdown_cell(row[col])
            col_name = clean_markdown_cell(col)

            if value != "":
                md += f"| {col_name} | {value} |\n"

        blocks.append(md.strip())

    return "\n\n".join(blocks)


def dataframe_to_markdown(df, mode="horizontal"):
    if mode == "vertical":
        return dataframe_to_vertical_markdown_records(df)

    return dataframe_to_horizontal_markdown(df)


def extract_tables_with_position(page):
    table_blocks = []

    tables = page.find_tables()

    for table_index, table in enumerate(tables, start=1):
        raw_table = table.extract()
        df = table_to_dataframe(raw_table)

        if df.empty:
            continue

        markdown = dataframe_to_markdown(df, mode=TABLE_OUTPUT_MODE)

        table_blocks.append({
            "type": "table",
            "top": table.bbox[1],
            "bottom": table.bbox[3],
            "bbox": table.bbox,
            "markdown": markdown
        })

    return table_blocks


def is_word_inside_any_table(word, table_bboxes, margin=1):
    x0 = word["x0"]
    top = word["top"]
    x1 = word["x1"]
    bottom = word["bottom"]

    for bbox in table_bboxes:
        bx0, btop, bx1, bbottom = bbox

        if (
            x0 >= bx0 - margin
            and x1 <= bx1 + margin
            and top >= btop - margin
            and bottom <= bbottom + margin
        ):
            return True

    return False


def extract_words_outside_tables(page, table_bboxes):
    words = page.extract_words(
        use_text_flow=True,
        keep_blank_chars=False
    )

    outside_words = []

    for word in words:
        if not is_word_inside_any_table(word, table_bboxes):
            outside_words.append(word)

    return outside_words


def group_words_to_lines(words, y_tolerance=4):
    if not words:
        return []

    words = sorted(words, key=lambda w: (round(w["top"], 1), w["x0"]))
    lines = []

    for word in words:
        placed = False

        for line in lines:
            if abs(line["top"] - word["top"]) <= y_tolerance:
                line["words"].append(word)
                line["top"] = min(line["top"], word["top"])
                line["bottom"] = max(line["bottom"], word["bottom"])
                placed = True
                break

        if not placed:
            lines.append({
                "type": "text",
                "top": word["top"],
                "bottom": word["bottom"],
                "words": [word]
            })

    result = []

    for line in lines:
        line["words"] = sorted(line["words"], key=lambda w: w["x0"])
        text = " ".join(w["text"] for w in line["words"]).strip()

        if text:
            result.append({
                "type": "text",
                "top": line["top"],
                "bottom": line["bottom"],
                "text": text
            })

    return result


def merge_text_lines_to_paragraphs(blocks, line_gap_threshold=12):
    """
    Ghép các dòng text gần nhau thành paragraph.
    Bảng vẫn giữ nguyên block riêng.
    """
    merged = []
    current_text_lines = []
    last_bottom = None

    def flush_text():
        nonlocal current_text_lines
        if current_text_lines:
            merged.append(" ".join(current_text_lines).strip())
            current_text_lines = []

    for block in blocks:
        if block["type"] == "table":
            flush_text()
            merged.append(block["markdown"])
            last_bottom = block["bottom"]
            continue

        text = block["text"]

        if last_bottom is None:
            current_text_lines.append(text)
        else:
            gap = block["top"] - last_bottom

            if gap <= line_gap_threshold:
                current_text_lines.append(text)
            else:
                flush_text()
                current_text_lines.append(text)

        last_bottom = block["bottom"]

    flush_text()
    return merged


def convert_pdf_to_markdown(pdf_path, output_md):
    pdf_path = Path(pdf_path)
    output_md = Path(output_md)

    os.makedirs(output_md.parent, exist_ok=True)

    final_blocks = []

    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)

        for page_number, page in enumerate(pdf.pages, start=1):
            print(f"Đang xử lý trang {page_number}/{total_pages}", end="\r")

            table_blocks = extract_tables_with_position(page)
            table_bboxes = [block["bbox"] for block in table_blocks]

            words = extract_words_outside_tables(page, table_bboxes)
            text_blocks = group_words_to_lines(words)

            page_blocks = text_blocks + table_blocks
            page_blocks = sorted(page_blocks, key=lambda x: x["top"])

            merged_page_blocks = merge_text_lines_to_paragraphs(page_blocks)

            for block_text in merged_page_blocks:
                if block_text.strip():
                    final_blocks.append(block_text.strip())

            final_blocks.append("")

    final_markdown = "\n\n".join(final_blocks).strip()

    with open(output_md, "w", encoding="utf-8") as f:
        f.write(final_markdown)

    print()
    print(f"Đã lưu file Markdown tại: {output_md}")


if __name__ == "__main__":
    convert_pdf_to_markdown(INPUT_PDF, OUTPUT_MD)