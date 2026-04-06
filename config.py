import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

FAST_MODEL = "gpt-4o-mini"
DEEP_MODEL = "gpt-4o"
DEFAULT_MODEL = FAST_MODEL

# Resolve relative to this package so uploads load regardless of Streamlit cwd.
_APP_DIR = Path(__file__).resolve().parent
DATA_PATH = str(_APP_DIR / "data" / "f1") + "/"
UPLOADS_DIR = str(_APP_DIR / "uploads")

# Built-in multi-table sample (loaded from DATA_PATH); same tools as any upload.
BUILTIN_DATASET_ID = "sample_f1"

SUGGESTED_QUESTIONS_TEMPLATE = [
    "Who won the most races in {year}?",
    "Show constructor standings for {year}",
    "Fastest pit stops in {year}",
    "Compare Hamilton and Verstappen all-time wins",
    "Which driver had the most podiums ever?",
    "Show the championship battle arc for {year}",
    "Career trajectory for Lewis Hamilton",
]
