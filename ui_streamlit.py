import streamlit as st
import requests

st.set_page_config(page_title="Fraud Detection (Real-data)", layout="centered")
st.title("🔐 Fraud Detection (Demo) — Real dataset features")

tid = st.text_input("transaction_id", value="tx_demo")
uid = st.number_input("user_id", min_value=0, value=1)
amount = st.number_input("amount", value=50.0)
hour = st.slider("hour", 0, 23, 12)

feat = {}
feat["feat_0"] = st.number_input("feat_0 (amount-based)", value=float(amount))
feat["feat_1"] = st.number_input("feat_1 (hour)", value=float(hour))
for i in range(2,10):
    feat[f"feat_{i}"] = st.number_input(f"feat_{i}", value=0.0, key=f"f{i}")

if st.button("Predict"):
    payload = {"transaction_id": tid, "user_id": int(uid), "amount": float(amount), "hour": int(hour), "additional": feat}
    try:
        r = requests.post("http://127.0.0.1:8000/predict", json=payload, timeout=10)
        r.raise_for_status()
        st.json(r.json())
    except Exception as e:
        st.error(f"API error: {e}")
