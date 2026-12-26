"""
config.py — Loads environment variables and exposes them as typed constants.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# LLM used by the judges and coaching: Llama 4 Scout on Cloudflare Workers AI
CLOUDFLARE_ACCOUNT_ID: str = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
CLOUDFLARE_API_TOKEN: str = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
LLM_BASE_URL: str = f"https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/v1"
LLM_MODEL: str = "@cf/meta/llama-4-scout-17b-16e-instruct"

# FAISS / Retrieval
SIMILARITY_THRESHOLD: float = 0.35
TOP_K: int = 5

# Embedding model (local, no API needed)
EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

# Paths (calls_64 / original manuals)
MANUALS_DIR: str = "data/v1/manuals/"
INDEXES_DIR: str = "data/v1/indexes/"
MAPS_DIR: str = "data/v1/maps/"
GLOBAL_INDEX_PATH: str = "data/v1/indexes/global/global.faiss"
GLOBAL_MAP_PATH: str = "data/v1/indexes/global/global.json"

# Pipeline input and output (main.py)
CALLS_FILE: str = "data/v1/speech_to_text_calls_128/transcribed_calls_128_with_predicted_intents.json"
RESULTS_DIR: str = "data/v1/results/"
