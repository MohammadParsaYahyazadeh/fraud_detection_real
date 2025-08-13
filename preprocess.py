import pandas as pd
import numpy as np
from src.config import RAW_DATA, PROCESSED

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    out['feat_0'] = np.log1p(df['Amount'].astype(float))
    out['feat_1'] = (df['Time'] % 86400) // 3600
    for i in range(1, 9):
        col = f'V{i}'
        if col in df.columns:
            out[f'feat_{i+1}'] = df[col].astype(float)
        else:
            out[f'feat_{i+1}'] = 0.0
    out['label'] = df['Class'].astype(int)
    out.reset_index(drop=True, inplace=True)
    return out

def preprocess():
    if not RAW_DATA.exists():
        raise FileNotFoundError(f"Raw data not found: {RAW_DATA}")
    df = pd.read_csv(RAW_DATA)
    print("Raw rows:", len(df))
    features = build_features(df)
    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(PROCESSED, index=False)
    print("Saved processed to", PROCESSED)

if __name__ == "__main__":
    preprocess()
