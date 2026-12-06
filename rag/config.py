import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CHROMA_DIR = DATA_DIR / "chroma"
CATALOG_PATH = DATA_DIR / "catalog.json"
# Inside ./static so Streamlit can serve the PDFs for page links
BOOKS_DIR = ROOT / "static" / "books"

for _d in (DATA_DIR, CHROMA_DIR, BOOKS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

TOP_K = int(os.getenv("TOP_K", "6"))
MAX_DISTANCE = float(os.getenv("MAX_DISTANCE", "0.45"))

CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "350"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "60"))
MIN_CHUNK_WORDS = int(os.getenv("MIN_CHUNK_WORDS", "80"))

# Hybrid retrieval (dense + BM25, fused with Reciprocal Rank Fusion)
HYBRID = os.getenv("HYBRID", "true").lower() in ("1", "true", "yes")
DENSE_CANDIDATES = int(os.getenv("DENSE_CANDIDATES", "20"))
BM25_CANDIDATES = int(os.getenv("BM25_CANDIDATES", "20"))
RRF_K = int(os.getenv("RRF_K", "60"))
# Extra distance allowed for chunks that also matched by keyword
BM25_DISTANCE_MARGIN = float(os.getenv("BM25_DISTANCE_MARGIN", "0.10"))

MIN_PAGE_CHARS = int(os.getenv("MIN_PAGE_CHARS", "40"))

COLLECTION_NAME = "textbooks"
