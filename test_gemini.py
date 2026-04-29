import os
import asyncio
from google import genai
from dotenv import load_dotenv

load_dotenv()

async def test_model(model_name):
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
    try:
        response = await client.aio.models.generate_content(
            model=model_name,
            contents="Say hello"
        )
        print(f"✅ {model_name} worked: {response.text}")
        return True
    except Exception as e:
        print(f"❌ {model_name} failed: {str(e)}")
        return False

async def main():
    models = ["gemini-1.5-flash", "gemini-1.5-flash-latest", "gemini-2.0-flash", "gemini-2.0-flash-exp"]
    for m in models:
        await test_model(m)

if __name__ == "__main__":
    asyncio.run(main())
