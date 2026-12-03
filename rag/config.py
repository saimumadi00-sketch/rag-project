"""Central configuration: paths, model names and chunking parameters.

Every experiment later overrides these through CLI flags, so the defaults here
are the *baseline* configuration that all comparisons are measured against.
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
INDEX_DIR = PROJECT_ROOT / "indexes" / "baseline"

# Keep Hugging Face model downloads inside the project (D:), not the nearly-full
# C: user profile. Must be set before sentence_transformers is imported.
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Measured in whitespace-separated words. MiniLM truncates input beyond 256
# word-piece tokens, and 150 English words is roughly 190-220 tokens.
CHUNK_SIZE_WORDS = 150
CHUNK_OVERLAP_WORDS = 30

EMBED_BATCH_SIZE = 64
TOP_K = 5
