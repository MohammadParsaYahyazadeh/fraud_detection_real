from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict, Any
from src.predict import predict_single

app = FastAPI(title="Fraud Detection (Real-data)")

class Tx(BaseModel):
    transaction_id: str = None
    user_id: int = None
    amount: float
    hour: int
    additional: Dict[str, Any] = {}

@app.post("/predict")
def predict(tx: Tx):
    payload = {}
    for i in range(10):
        key = f"feat_{i}"
        if key in tx.additional:
            payload[key] = tx.additional[key]
    if "feat_0" not in payload:
        payload["feat_0"] = float(tx.amount)
    if "feat_1" not in payload:
        payload["feat_1"] = float(tx.hour)
    res = predict_single(payload)
    return {"transaction_id": tx.transaction_id, "user_id": tx.user_id, "result": res}
