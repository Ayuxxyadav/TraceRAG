"""
MODULE 1: CONFIG, CLIENTS & LLM CALL
.env se keys load karna, heavy models ko ek baar load karna, aur safe Groq call karna.
"""

import os
import time
from pathlib import Path

# Tokenizer ke extra warning messages band rakhne ke liye
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from dotenv import load_dotenv
from groq import Groq
from pinecone import Pinecone
from sentence_transformers import CrossEncoder, SentenceTransformer

# .env file se secret keys load karte hain (code me hardcode nahi karna)
env_path = Path(".env")
if env_path.is_file():
    load_dotenv(dotenv_path=env_path)
else:
    load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
MODEL_NAME = os.getenv("Model_name", "").strip()
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "").strip()
PINECONE_HOST = os.getenv("PINECONE_HOST", "").strip().rstrip("/")

# Fixed file paths aur model names
NAMESPACE = "advanced"
DEFAULT_RAW = Path("Ayuxx_Industry_Master_Handbook_2026.md")
CHUNKS_FILE = Path("advanced_chunks.jsonl")
EVAL_FILE = Path("eval_qa.json")

EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Lazy loading: saare heavy clients is dict me sirf ek baar load karke save rakhte hain
_clients = {}


def get_clients():
    """Groq, Pinecone, Bi-Encoder aur Cross-Encoder ko session me sirf ek baar load karta hai."""
    if not _clients:
        required_keys = {
            "GROQ_API_KEY": GROQ_API_KEY,
            "Model_name": MODEL_NAME,
            "PINECONE_API_KEY": PINECONE_API_KEY,
            "PINECONE_HOST": PINECONE_HOST,
        }

        missing = []
        for key_name, key_value in required_keys.items():
            if not key_value:
                missing.append(key_name)

        if missing:
            raise SystemExit(f"Missing in .env: {', '.join(missing)}")

        _clients["groq"] = Groq(api_key=GROQ_API_KEY)
        pc = Pinecone(api_key=PINECONE_API_KEY)
        _clients["index"] = pc.Index(host=PINECONE_HOST)

        print(f"Loading Bi-Encoder ({EMBED_MODEL_NAME})...")
        _clients["embedder"] = SentenceTransformer(EMBED_MODEL_NAME)

        print(f"Loading Cross-Encoder ({RERANK_MODEL_NAME})...")
        _clients["reranker"] = CrossEncoder(RERANK_MODEL_NAME)

    return (
        _clients["groq"],
        _clients["index"],
        _clients["embedder"],
        _clients["reranker"],
    )


def call_llm(prompt, system=None, temperature=0.0, json_mode=False):
    """Groq LLM call karta hai (rate limit par retry + JSON mode fallback ke saath)."""
    groq_client, _, _, _ = get_clients()

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    kwargs = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": temperature,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    for attempt in range(4):
        try:
            response = groq_client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content
            if content is None:
                return ""
            return content.strip()
        except Exception as exc:
            err_msg = str(exc)
            # Agar model JSON mode support na kare to bina response_format dubara try karo
            if json_mode and ("json" in err_msg.lower() or "400" in err_msg):
                kwargs.pop("response_format", None)
                json_mode = False
                continue

            # Rate limit (429) aane par thoda wait karke retry karo
            if "429" in err_msg or "rate" in err_msg.lower():
                wait_sec = 2 ** (attempt + 1)
                print(f"[Rate limit] Waiting {wait_sec}s before retry...")
                time.sleep(wait_sec)
            else:
                return f"[Groq Error: {exc}]"

    return "[Groq Error: Max retries reached]"
