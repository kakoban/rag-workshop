import os
import re
import requests
from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

load_dotenv()


def _require_google_key():
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("❌ کلید GOOGLE_API_KEY در فایل .env تنظیم نشده است.")


def get_chroma_dir(mode: str, embed_model: str, base_dir: str = ".") -> str:
    """پوشه جداگانه برای هر مدل امبدینگ تا تداخل ابعاد وکتور رخ ندهد"""
    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", embed_model)
    prefix = "cloud" if mode == "cloud" else "local"
    return os.path.join(base_dir, f"chroma_db_{prefix}_{safe_name}")


def get_embedding_function(mode: str, embed_model: str, ollama_url: str = "http://localhost:11434"):
    if mode in ("local", "hybrid"):
        return OllamaEmbeddings(model=embed_model, base_url=ollama_url)
    _require_google_key()
    return GoogleGenerativeAIEmbeddings(model=embed_model)


def get_chat_llm(mode: str, chat_model: str, ollama_url: str = "http://localhost:11434", temperature: float = 0.2):
    if mode == "local":
        return ChatOllama(model=chat_model, base_url=ollama_url, temperature=temperature)
    _require_google_key()
    return ChatGoogleGenerativeAI(model=chat_model, temperature=temperature)


def inspect_raw_embedding(text: str, mode: str, embed_model: str, ollama_url: str = "http://localhost:11434") -> list[float]:
    """نمایش خروجی واقعی وکتور از API لوکال یا ابری"""
    if mode in ("local", "hybrid"):
        res = requests.post(
            f"{ollama_url}/api/embed",
            json={"model": embed_model, "input": text},
            timeout=30,
        )
        res.raise_for_status()
        vector = res.json()["embeddings"][0]
        print(f"✅ پاسخ مستقیم از API لوکال Ollama | Status: {res.status_code}")
    else:
        emb = get_embedding_function(mode, embed_model, ollama_url)
        vector = emb.embed_query(text)
        print("✅ پاسخ مستقیم از API ابری Gemini")

    print(f"• مدل امبدینگ : {embed_model}")
    print(f"• ابعاد وکتور : {len(vector)}")
    print(f"• ۵ عدد اول   : {[round(x, 5) for x in vector[:5]]}")
    return vector
