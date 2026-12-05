"""Central application configuration."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "market_prices.csv"

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
MAX_NEW_TOKENS = 256
MAX_INPUT_TOKENS = 2048
MODEL_DTYPE = "bfloat16"

DEFAULT_CURRENCY = "INR"
DEFAULT_UNIT = "kg"
