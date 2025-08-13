import joblib
import pandas as pd
from src.config import RF_MODEL, SCALER

def load_models():
    clf = joblib.load(RF_MODEL)
    scaler = joblib.load(SCALER)
    return clf, scaler

def predict_single(payload: dict):
    clf, scaler = load_models()
    row = {f'feat_{i}': float(payload.get(f'feat_{i}', 0.0)) for i in range(10)}
    X = pd.DataFrame([row])
    Xs = scaler.transform(X)
    prob = clf.predict_proba(Xs)[0,1] if hasattr(clf, "predict_proba") else float(clf.predict(Xs)[0])
    pred = int(prob >= 0.5)
    return {"probability": float(prob), "prediction": pred}
