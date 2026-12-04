from getpass import getpass
from pathlib import Path
import os
import subprocess
import sys

os.chdir(Path(__file__).resolve().parent)
os.environ.update(
    LECTURE_MODE="live",
    LECTURE_RECORDING="openrouter-demo",
    LECTURE_API_URL="https://openrouter.ai/api/v1",
    LECTURE_API_PROTOCOL="chat_completions",
    LECTURE_MODEL_ID="openai/gpt-4.1-mini",
    LECTURE_API_KEY=getpass("OpenRouter API key: ").strip(),
    LECTURE_JSON_MODE="1",
    LECTURE_MAX_TOKENS="12000",
    LECTURE_API_TIMEOUT="180",
    LECTURE_REASONING_EFFORT="",
    LECTURE_RESUME_RECORDING="0",
    LECTURE_LIVE_EMBEDDINGS="1",
    LECTURE_EMBEDDING_MODEL_ID="qwen/qwen3-embedding-8b",
)
subprocess.run(
    [sys.executable, "-m", "jupyterlab", "--ServerApp.ip=127.0.0.1",
     "block4_modeling_ml.ipynb"],
    check=True,
)
