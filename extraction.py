import os
import json
import asyncio
from typing import List, Dict
from google import genai
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

async def extract_from_chunk(text: str, client: genai.Client, semaphore: asyncio.Semaphore) -> List[Dict]:
    """Sends a single chunk to Gemini with retry logic for rate limits."""
    async with semaphore:
        prompt = """
        Analyze the following document chunk and extract key entities.
        Return as a JSON list: [{"type": "...", "value": "..."}]
        Only return JSON.
        """
        
        for attempt in range(3):
            try:
                response = await client.aio.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=[prompt, f"Chunk Text: {text}"]
                )
                raw_text = response.text.strip()
                if raw_text.startswith("```"):
                    raw_text = raw_text.split("```")[1].strip()
                    if raw_text.startswith("json"): raw_text = raw_text[4:].strip()
                return json.loads(raw_text)
            except Exception as e:
                if "429" in str(e) and attempt < 2:
                    wait_time = 30 # Default wait
                    # Try to parse retryDelay if possible, but 30-60 is safer
                    print(f"⚠️ Rate limit hit. Waiting {wait_time}s before retry...")
                    await asyncio.sleep(wait_time)
                else:
                    print(f"Error in extraction: {str(e)}")
                    return [{"type": "ERROR", "value": str(e)}]
    return []

async def enrich_document(doc: dict, max_concurrency: int = 1):
    """Processes all chunks in a document and adds 'entities' to them with rate limiting."""
    client = genai.Client(api_key=GEMINI_API_KEY)
    semaphore = asyncio.Semaphore(max_concurrency)
    
    tasks = []
    chunk_indices = []
    
    chunks_to_process = [c for c in doc.get("chunks", []) if c.get("text")]
    print(f"🧠 Extracting entities from {len(chunks_to_process)} chunks using LLM...")
    
    for i, chunk in enumerate(doc.get("chunks", [])):
        if chunk.get("text"):
            # Process sequentially to avoid 429
            entities = await extract_from_chunk(chunk["text"], client, semaphore)
            doc["chunks"][i]["entities"] = entities
            await asyncio.sleep(1) # Small gap between requests
            
    return doc

if __name__ == "__main__":
    # Test script
    import asyncio
    
    test_doc = {
        "doc_id": "test",
        "chunks": [{"text": "Acme Corp signed a deal on Mar 15 2024 for ₹4,50,000 in accordance with GDPR Article 5."}]
    }
    
    async def main():
        res = await enrich_document(test_doc)
        print(json.dumps(res, indent=2))
        
    asyncio.run(main())
