import re

def clean_text(text: str) -> str:
    """Collapses whitespace, removes non-ASCII, and fixes hyphenated line breaks."""
    text = re.sub(r'\s+', ' ', text)           # collapse whitespace
    text = re.sub(r'[^\x00-\x7F]+', ' ', text) # remove non-ASCII garbage
    text = re.sub(r'(\w)-\n(\w)', r'\1\2', text) # fix hyphenated line breaks
    text = re.sub(r'\n{3,}', '\n\n', text)     # collapse excessive newlines
    return text.strip()

def needs_ocr(page: dict) -> bool:
    """Detects if a page likely needs OCR (minimal text found)."""
    return len(page.get("text", "").strip()) < 50

def table_to_text(table: dict) -> str:
    """Converts a table dict to Markdown string."""
    data = table.get("data", [])
    if not data:
        return ""
    headers = list(data[0].keys())
    header_str = "| " + " | ".join(headers) + " |"
    separator_str = "| " + " | ".join(["---"] * len(headers)) + " |"
    rows = ["| " + " | ".join(str(row.get(h, "")) for h in headers) + " |" for row in data]
    return "\n".join([header_str, separator_str] + rows)

def chunk_document(doc: dict, max_tokens: int = 512, overlap: int = 50) -> list:
    """Segments a document into atomic table chunks and overlapping text chunks."""
    chunks = []
    
    # 1. Extract tables as their own atomic chunks
    for page in doc["pages"]:
        for table in page["tables"]:
            table_text = table_to_text(table)
            chunks.append({
                "chunk_id": f"{doc['doc_id']}-table-{len(chunks)}",
                "text": table_text,
                "page_range": [page["page_num"], page["page_num"]],
                "chunk_type": "table",
                "token_count": len(table_text.split()),
                "has_table": True
            })

    # 2. Chunk the text normally
    buffer = ""
    buffer_pages = []

    for page in doc["pages"]:
        text = clean_text(page["text"])
        if not text:
            continue
            
        token_estimate = len(text.split())

        if token_estimate + len(buffer.split()) > max_tokens:
            if buffer.strip():
                chunks.append({
                    "chunk_id": f"{doc['doc_id']}-chunk-{len(chunks)}",
                    "text": buffer.strip(),
                    "page_range": [buffer_pages[0], buffer_pages[-1]],
                    "chunk_type": "text",
                    "token_count": len(buffer.split()),
                    "has_table": False
                })
            # start new buffer with overlap
            buffer = " ".join(buffer.split()[-overlap:]) + " " + text
            buffer_pages = [page["page_num"]]
        else:
            buffer += " " + text
            buffer_pages.append(page["page_num"])

    # flush remaining buffer
    if buffer.strip():
        chunks.append({
            "chunk_id": f"{doc['doc_id']}-chunk-{len(chunks)}",
            "text": buffer.strip(),
            "page_range": [buffer_pages[0], buffer_pages[-1]],
            "chunk_type": "text",
            "token_count": len(buffer.split()),
            "has_table": False
        })

    return chunks
