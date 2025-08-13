from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATA = BASE_DIR / "data" / "raw" / "creditcard.csv"
PROCESSED = BASE_DIR / "data" / "processed" / "processed_transactions.csv"

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RF_MODEL = MODEL_DIR / "rf_model.joblib"
SCALER = MODEL_DIR / "scaler.joblib"
