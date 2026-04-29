from datetime import datetime, UTC
import os
import sys
import time
import json
import random
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dotenv import load_dotenv
from threading import local

load_dotenv()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

BLUR_VARIANCE_THRESHOLD = 100
MIN_RESOLUTION_PX = 100

OCR_CONFIDENCE_THRESHOLD = 60
OCR_MIN_TEXT_LENGTH = 20

LLM_MAX_RETRIES = 5

MAX_OCR_WORKERS = 8
MAX_LLM_WORKERS = 5

_thread_local = local()


# ---------------- TESSERACT ---------------- #

def configure_tesseract():
    import pytesseract

    path = os.environ.get("TESSERACT_PATH")

    if not path and sys.platform == "win32":
        for p in [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"
        ]:
            if os.path.exists(p):
                path = p
                break

    if path:
        pytesseract.pytesseract.tesseract_cmd = path
    else:
        raise RuntimeError("Tesseract not found")


def init_worker():
    configure_tesseract()


# ---------------- GEMINI ---------------- #

def get_client():
    from google import genai
    if not hasattr(_thread_local, "client"):
        _thread_local.client = genai.Client(api_key=GEMINI_API_KEY)
    return _thread_local.client


async def get_async_client():
    from google import genai
    if not hasattr(_thread_local, "async_client"):
        _thread_local.async_client = genai.Client(api_key=GEMINI_API_KEY)
    return _thread_local.async_client


# ---------------- IMAGE ---------------- #

def read_image(path):
    import cv2
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    return img


def is_low_quality(img):
    import cv2
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    if w < MIN_RESOLUTION_PX or h < MIN_RESOLUTION_PX:
        return True

    return cv2.Laplacian(gray, cv2.CV_64F).var() < BLUR_VARIANCE_THRESHOLD


# ---------------- OCR ---------------- #

def preprocess(img):
    import cv2
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Only upscale if very small, otherwise it just wastes CPU
    h, w = gray.shape
    if w < 1000 or h < 1000:
        gray = cv2.resize(gray, None, fx=2, fy=2)
        
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th


def run_ocr(img):
    import pytesseract
    import numpy as np

    text = pytesseract.image_to_string(img, config="--oem 3 --psm 6")
    data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)

    conf = [float(c) for c in data["conf"] if c != "-1"]
    return text, float(np.mean(conf)) if conf else 0.0


def ocr_pipeline(path):
    img = read_image(path)

    if is_low_quality(img):
        return path, "", 0.0, True

    processed = preprocess(img)
    text, conf = run_ocr(processed)

    needs_llm = (
        conf < OCR_CONFIDENCE_THRESHOLD or
        len(text.strip()) < OCR_MIN_TEXT_LENGTH
    )

    return path, text, conf, needs_llm


# ---------------- LLM ---------------- #

def compress(img):
    import cv2
    h, w = img.shape[:2]
    scale = min(1024 / w, 1024 / h, 1.0)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    _, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return buf.tobytes()


async def call_llm_async(path, semaphore):
    from google.genai import types
    async with semaphore:
        client = await get_async_client()
        img = read_image(path)
        img_bytes = compress(img)

        prompt = """Extract all text EXACTLY as seen.
No explanations. Preserve structure. Tables → Markdown."""

        for attempt in range(LLM_MAX_RETRIES):
            try:
                res = await client.aio.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=[
                        types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                        prompt
                    ]
                )
                return path, res.text.strip()

            except Exception as e:
                if attempt == LLM_MAX_RETRIES - 1:
                    print(f"LLM Error after retries for {path}: {str(e)}")
                import asyncio
                await asyncio.sleep((2 ** attempt) + random.uniform(0, 1))

        return path, None


# ---------------- RESULT ---------------- #

def build_result(path, text, conf, source, error=None):
    r = {
        "source": path,
        "type": "image",
        "content": {
            "text": text.strip(),
            "confidence": round(conf, 2),
            "source": source
        },
        "tables": [],
        "ingested_at": datetime.now(UTC).isoformat()
    }
    if error:
        r["content"]["error"] = error
    return r


# ---------------- MAIN ---------------- #

def process_images(paths):
    results = {}
    llm_queue = []

    # Stage 1: OCR (CPU)
    with ProcessPoolExecutor(max_workers=MAX_OCR_WORKERS, initializer=init_worker) as ex:
        futures = {ex.submit(ocr_pipeline, p): p for p in paths}

        for f in as_completed(futures):
            p = futures[f]
            try:
                path, text, conf, needs_llm = f.result()

                if needs_llm:
                    llm_queue.append(path)
                    results[path] = build_result(path, text, conf, "ocr_partial")
                else:
                    results[path] = build_result(path, text, conf, "ocr")

            except Exception as e:
                results[p] = build_result(p, "", 0, "error", str(e))

    # Stage 2: LLM (Async I/O)
    if llm_queue:
        import asyncio
        
        async def run_llm_batch():
            semaphore = asyncio.Semaphore(MAX_LLM_WORKERS)
            tasks = [call_llm_async(p, semaphore) for p in llm_queue]
            return await asyncio.gather(*tasks)

        # Handle running async in a sync function
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
        llm_results = loop.run_until_complete(run_llm_batch())

        for path, text in llm_results:
            if text:
                results[path] = build_result(path, text, 95, "vision_llm")
            else:
                results[path]["content"]["error"] = "LLM failed"

    return [results[p] for p in paths]


# ---------------- RUN ---------------- #

if __name__ == "__main__":
    import glob

    paths = sorted(
        glob.glob("*.jpg") +
        glob.glob("*.jpeg") +
        glob.glob("*.png")
    )

    if not paths:
        print("No images found")
        sys.exit()

    start = time.time()
    res = process_images(paths)

    print(json.dumps(res, indent=2, ensure_ascii=False))
    print("\n⏱ Time:", time.time() - start)