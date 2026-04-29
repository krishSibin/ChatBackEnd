from pathlib import Path
from datetime import datetime, timezone

from pdf_ingest import ingest_pdf
from image_ingest import process_images
from table_ingest import ingest_tables


def get_file_type(file_path):
    ext = Path(file_path).suffix.lower()

    if ext == ".pdf":
        return "pdf"
    elif ext in [".png", ".jpg", ".jpeg"]:
        return "image"
    else:
        return "unknown"


import hashlib
import asyncio
from ingest_utils import clean_text, needs_ocr, chunk_document
from extraction import enrich_document
from ner_local import enrich_with_local_ner

async def ingest(file_path):
    file_type = get_file_type(file_path)
    path = Path(file_path)
    
    # 0. Generate doc_id using SHA256 hash of raw bytes
    raw_bytes = path.read_bytes()
    doc_id = f"sha256:{hashlib.sha256(raw_bytes).hexdigest()}"

    if file_type == "pdf":
        # 1. Fast metadata extraction
        pdf_meta = await asyncio.to_thread(ingest_pdf, file_path)
        
        # 2. Parallel processing of heavy assets
        image_results_list, tables_list = await asyncio.gather(
            asyncio.to_thread(process_images, pdf_meta.get("extracted_image_paths", [])),
            asyncio.to_thread(ingest_tables, file_path, pages=pdf_meta.get("suggested_table_pages", ""))
        )

        # 3. Restructure for page-level alignment
        image_map = {res["source"]: res for res in image_results_list}
        table_map = {}
        for t in tables_list:
            p = t["page"]
            if p not in table_map: table_map[p] = []
            table_map[p].append(t)

        pages = []
        for p in pdf_meta["pages"]:
            page_num = p["page"]
            page_images = [image_map.get(img_path) for img_path in p["images"] if img_path in image_map]
            
            pages.append({
                "page_num": page_num,
                "text": p["text"],
                "tables": table_map.get(page_num, []),
                "images": page_images,
                "needs_ocr": needs_ocr(p)
            })

        extraction_meta = {
            "method": "PyMuPDF",
            "ocr_applied": len(pdf_meta.get("extracted_image_paths", [])) > 0,
            "total_pages": len(pdf_meta["pages"])
        }

    elif file_type == "image":
        image_results = await asyncio.to_thread(process_images, [file_path])
        pages = [{
            "page_num": 1,
            "text": "",
            "tables": [],
            "images": image_results,
            "needs_ocr": True
        }]
        extraction_meta = {
            "method": "OCR",
            "ocr_applied": True,
            "total_pages": 1
        }

    else:
        raise ValueError(f"Unsupported file type: {file_type}")

    doc = {
        "doc_id": doc_id,
        "source": {
            "filename": path.name,
            "filepath": str(path.resolve()),
            "file_type": file_type,
            "size_bytes": path.stat().st_size,
        },
        "ingested_at": datetime.now(timezone.utc).isoformat(),
        "pages": pages,
        "extraction_meta": extraction_meta
    }
    
    # 4. Perform chunking
    doc["chunks"] = chunk_document(doc)
    
    # 5. Extract entities (Step 3: LLM Stage)
    doc = await enrich_document(doc)
    
    # 6. Local NER Pass (Step 4: spaCy / GLiNER)
    doc = enrich_with_local_ner(doc)
    
    return doc


if __name__ == "__main__":
    import time
    import json
    import glob

    async def main():
        start = time.time()
        
        # Find all PDF files in the current directory
        pdf_files = glob.glob("*.pdf")
        
        if not pdf_files:
            print("No PDF files found to process.")
            return

        # For demo purposes, we only process the key samples to avoid rate limits
        demo_files = ["contract_sample.pdf", "demo_compliance.pdf"]
        files_to_process = [f for f in pdf_files if f in demo_files]
        
        if not files_to_process:
            files_to_process = pdf_files[:1] # Fallback to first one
            
        print(f"🔍 Demo Mode: Processing {len(files_to_process)} samples: {', '.join(files_to_process)}")
        
        all_results = []
        for pdf_file in files_to_process:
            print(f"\n🚀 Processing: {pdf_file}")
            try:
                result = await ingest(pdf_file)
                all_results.append(result)
                print(f"✅ Finished: {pdf_file}")
            except Exception as e:
                print(f"❌ Error processing {pdf_file}: {str(e)}")

        # Save results to a file for easier viewing of multiple results
        output_file = "ingest_results.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        
        print(f"\n📂 All results saved to {output_file}")
        print(f"⏱ Total time taken: {time.time() - start:.2f} seconds")

    asyncio.run(main())