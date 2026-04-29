from gliner import GLiNER
from typing import List, Dict
import json

# =========================
# 🔧 CONFIG
# =========================
DEFAULT_LABELS = [
    "organization",
    "person",
    "date",
    "monetary value",
    "regulation",
    "legal clause",
    "contract term"
]

BATCH_SIZE = 32
CONF_THRESHOLD = 0.6

# =========================
# 📦 MODEL LOADING
# =========================
_model = None

def get_model():
    global _model
    if _model is None:
        print("📥 Loading GLiNER model...")
        _model = GLiNER.from_pretrained("urchade/gliner_small-v2.1")
    return _model


# =========================
# ⚡ BATCH NER EXTRACTION
# =========================
def local_ner_extract_batch(
    texts: List[str],
    labels: List[str] = DEFAULT_LABELS
) -> List[List[Dict]]:
    """
    Runs GLiNER in batch mode for multiple texts.
    Returns list of entity lists (one per text).
    """
    model = get_model()
    batch_results = model.predict_entities(texts, labels)

    all_results = []

    for entities in batch_results:
        formatted = []
        for ent in entities:
            if ent["score"] >= CONF_THRESHOLD:  # ✅ filter low confidence
                formatted.append({
                    "type": ent["label"].upper(),
                    "value": ent["text"],
                    "score": round(ent["score"], 4),
                    "start": ent["start"],
                    "end": ent["end"]
                })
        all_results.append(formatted)

    return all_results


# =========================
# 🔁 MAIN RE-ENRICH FUNCTION
# =========================
def reenrich_from_file(
    json_path: str = "ingest_results.json",
    output_path: str = None,
    batch_size: int = BATCH_SIZE
):
    """
    Re-runs GLiNER NER on all chunks in an existing JSON file.
    Uses batching for performance.
    """

    with open(json_path, "r", encoding="utf-8") as f:
        docs = json.load(f)

    for doc in docs:
        doc_id = doc.get("doc_id", "unknown")
        chunks = doc.get("chunks", [])

        print(f"\n🔍 Processing {len(chunks)} chunks for doc: {doc_id[:30]}...")

        # Collect texts
        texts = [chunk["text"] for chunk in chunks if chunk.get("text")]

        all_entities = []
        
        # 🔁 Process in batches
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_results = local_ner_extract_batch(batch)

            all_entities.extend(batch_results)

        # 🔗 Map back to chunks
        idx = 0
        for i, chunk in enumerate(chunks):
            if chunk.get("text"):
                chunk["local_entities"] = all_entities[idx]
                print(f"  ✅ Chunk {i}: {len(all_entities[idx])} entities")
                idx += 1
            else:
                chunk["local_entities"] = []

    save_path = output_path or json_path

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(docs, f, indent=2, ensure_ascii=False)

    print(f"\n💾 Results saved to: {save_path}")
    return docs


# =========================
# 🧠 OPTIONAL: VALIDATION LOGIC
# =========================
def verify_entities(llm_entities: List[Dict], local_entities: List[Dict]) -> List[Dict]:
    """
    Cross-check LLM entities with GLiNER output.
    Adds 'verified' flag.
    """
    verified = []

    for l in llm_entities:
        match = any(
            l["value"].lower() in e["value"].lower()
            for e in local_entities
        )
        l["verified"] = match
        verified.append(l)

    return verified


# =========================
# 🧪 ENTRY POINT
# =========================
if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--reenrich":
        # Usage:
        # python ner_local.py --reenrich input.json output.json

        inp = sys.argv[2] if len(sys.argv) > 2 else "ingest_results.json"
        out = sys.argv[3] if len(sys.argv) > 3 else None

        reenrich_from_file(inp, out)

    else:
        print("⚡ Running quick test...\n")

        sample_texts = [
            "Acme Corp signed a deal on Mar 15 2024 for ₹4,50,000.",
            "The agreement follows GDPR Article 5."
        ]

        results = local_ner_extract_batch(sample_texts)

        print(json.dumps(results, indent=2))
