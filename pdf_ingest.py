import fitz  # PyMuPDF
import os



def ingest_pdf(file_path):
    doc = fitz.open(file_path)

    all_pages = []
    extracted_images = []

    image_dir = "temp_images"
    os.makedirs(image_dir, exist_ok=True)

    table_pages = []
    
    for page_num, page in enumerate(doc):
        text = page.get_text("text")
        
        # 📊 Detect if page likely has a table (many lines/rects)
        drawings = page.get_drawings()
        if len(drawings) > 10:  # Simple heuristic for tables
            table_pages.append(page_num + 1)

        images = page.get_images(full=True)
        page_images = []
        
        if text.strip():
            print(f"📄 Page {page_num+1}: Extracted {len(text)} characters of text.")
        else:
            print(f"📷 Page {page_num+1}: No searchable text found (likely scanned or image-only).")

        for img_index, img in enumerate(images):
            xref = img[0]
            base_image = doc.extract_image(xref)

            # 🔥 Filter tiny useless images (icons, spacers) to save Gemini quota
            if base_image["width"] < 200 or base_image["height"] < 200:
                continue

            image_bytes = base_image["image"]
            image_ext = base_image["ext"]

            image_filename = f"{image_dir}/page{page_num}_img{img_index}.{image_ext}"

            with open(image_filename, "wb") as f:
                f.write(image_bytes)

            page_images.append(image_filename)
            extracted_images.append(image_filename)

        all_pages.append({
            "page": page_num + 1,
            "text": text,
            "images": page_images,
            "has_table_hint": len(drawings) > 10
        })

    return {
        "pages": all_pages,
        "extracted_image_paths": extracted_images,
        "suggested_table_pages": ",".join(map(str, table_pages)) if table_pages else ""
    }