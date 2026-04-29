import os
import asyncio
from google import genai
from dotenv import load_dotenv

load_dotenv()

async def test_model(model_name, client):
    try:
        response = await client.aio.models.generate_content(
            model=model_name,
            contents="hi"
        )
        return True, response.text
    except Exception as e:
        return False, str(e)

async def main():
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
    models = [m.name for m in client.models.list() if "flash" in m.name.lower()]
    for m in models:
        success, res = await test_model(m, client)
        if success:
            print(f"✅ {m}")
        else:
            print(f"❌ {m}: {res}")

if __name__ == "__main__":
    asyncio.run(main())
