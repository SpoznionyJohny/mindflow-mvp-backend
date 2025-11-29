import os
from groq import Groq
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def generate_tags(text: str) -> list[str]:
    prompt = f"Generate 3-5 tags for this text (comma separated, no explanation):\n\n{text[:1000]}"
    try:
        response = groq_client.chat.completions.create(
            model="llama-3-8b-8192",
            messages=[{"role": "user", "content": prompt}]
        )
        content = response.choices[0].message.content
        tags = [tag.strip() for tag in content.split(",") if tag.strip()]
        return tags
    except Exception as e:
        print(f"Error generating tags: {e}")
        return ["error"]

def generate_summary(text: str) -> str:
    prompt = f"Summarize this text in 2-3 sentences:\n\n{text[:2000]}"
    try:
        response = groq_client.chat.completions.create(
            model="llama-3-8b-8192",
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content
    except Exception as e:
        return "Summary generation failed."

def create_embedding(text: str) -> list[float]:
    try:
        # Używamy text-embedding-3-small, jest tani i szybki
        response = openai_client.embeddings.create(
            model="text-embedding-3-small",
            input=text[:8000]
        )
        return response.data[0].embedding
    except Exception as e:
        print(f"Error embedding: {e}")
        return []