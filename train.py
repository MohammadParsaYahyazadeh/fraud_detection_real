import joblib
import pandas as pd
from src.config import PROCESSED, RF_MODEL, SCALER
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

def train():
    if not PROCESSED.exists():
        raise FileNotFoundError(f"Processed data not found: {PROCESSED}")
    df = pd.read_csv(PROCESSED)
    X = df[[f'feat_{i}' for i in range(10)]].fillna(0.0)
    y = df['label'].values
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(Xs, y, test_size=0.2, stratify=y, random_state=42)
    clf = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    print(classification_report(y_test, y_pred, digits=4))
    joblib.dump(clf, RF_MODEL)
    joblib.dump(scaler, SCALER)
    print("Models saved:", RF_MODEL, SCALER)

if __name__ == "__main__":
    train()
