import fitz


def ingest_tables(file_path, pages=""):
    if not pages:
        return []
        
    doc = fitz.open(file_path)
    results = []

    # pages is a comma-separated string of page numbers, e.g., "1,2,5"
    page_indices = [int(p) - 1 for p in pages.split(",") if p.strip()]

    for page_idx in page_indices:
        if page_idx >= len(doc):
            continue
            
        page = doc[page_idx]
        tabs = page.find_tables()
        
        for i, table in enumerate(tabs):
            df = table.to_pandas()
            
            # 🔥 Fix duplicate column warning and ensure unique columns
            df.columns = [f"col_{j}_{name}" if name else f"col_{j}" for j, name in enumerate(df.columns)]

            # 🛠 Handle NaN values for JSON compatibility
            table_data = df.to_dict(orient="records")
            # Replace NaN with None in the list of dicts
            table_data = [{k: (v if v == v and v is not None else None) for k, v in row.items()} for row in table_data]

            results.append({
                "table_index": i,
                "page": page_idx + 1,
                "bbox": table.bbox,
                "data": table_data
            })

    doc.close()
    return results