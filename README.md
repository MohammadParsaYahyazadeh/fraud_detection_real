🔐 Fraud Detection — Real Credit Card Transactions
This project is a Fraud Detection System trained on the publicly available Credit Card Fraud Detection dataset.
It includes:

Data Preprocessing: Cleaning and feature engineering

Model Training: Random Forest classifier with class balancing

API: FastAPI endpoint for transaction prediction

UI: Streamlit web interface for interactive testing

📂 Project Structure
bash
Copy
Edit
fraud_detection_real/
│
├── data/
│   ├── raw/                # Original dataset (creditcard.csv)
│   ├── processed/          # Processed dataset
│
├── models/                 # Trained model and scaler
│
├── src/
│   ├── config.py           # Paths and global settings
│   ├── preprocess.py       # Data preprocessing script
│   ├── train.py            # Model training script
│   ├── predict.py          # Model loading & prediction function
│   ├── api.py              # FastAPI application
│
├── ui_streamlit.py         # Streamlit UI for testing
├── requirements.txt
└── README.md
📥 Dataset Download
Download the dataset from Kaggle and place it inside data/raw/:

🔗 https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Expected file location:

bash
Copy
Edit
data/raw/creditcard.csv
⚙️ Installation
1️⃣ Create Virtual Environment
bash
Copy
Edit
conda create -n fraud_env python=3.10 -y
conda activate fraud_env
pip install -r requirements.txt
2️⃣ Preprocess Data
bash
Copy
Edit
python -m src.preprocess
Output: data/processed/processed_transactions.csv

3️⃣ Train Model
bash
Copy
Edit
python -m src.train
Outputs:

Model → models/rf_model.joblib

Scaler → models/scaler.joblib

4️⃣ Run API
bash
Copy
Edit
uvicorn src.api:app --reload
API will be available at:

cpp
Copy
Edit
http://127.0.0.1:8000
Interactive Swagger docs:

arduino
Copy
Edit
http://127.0.0.1:8000/docs
5️⃣ Run UI
bash
Copy
Edit
streamlit run ui_streamlit.py
📡 API Request Format
Endpoint:
POST /predict

Example Request:

json
Copy
Edit
{
  "transaction_id": "tx_100",
  "user_id": 1,
  "amount": 50.00,
  "hour": 12,
  "additional": {
    "feat_0": 50.00,
    "feat_1": 12,
    "feat_2": 0.0,
    "feat_3": 0.0,
    "feat_4": 0.0,
    "feat_5": 0.0,
    "feat_6": 0.0,
    "feat_7": 0.0,
    "feat_8": 0.0,
    "feat_9": 0.0
  }
}
Feature Explanation:

Feature	Description
feat_0	log-transformed transaction amount
feat_1	Transaction hour (0–23)
feat_2–9	PCA-based anonymized features from original dataset (V1–V8)

Example Response:

json
Copy
Edit
{
  "transaction_id": "tx_100",
  "user_id": 1,
  "result": {
    "probability": 0.87,
    "prediction": 1
  }
}
probability: Likelihood of fraud (0–1)

prediction: 0 = Legit, 1 = Fraudulent

📊 Model Details
Algorithm: RandomForestClassifier

Hyperparameters:

n_estimators=200

max_depth=None

class_weight=balanced

Metric Priority: Recall (to minimize missed fraud cases)

🚀 Future Improvements
Switch to LightGBM or XGBoost for faster inference

Export model to ONNX format for deployment efficiency

Integrate with real-time transaction streams
