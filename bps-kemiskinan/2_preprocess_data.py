import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer


RAW = Path("data/raw.csv")
ART = Path("artifacts")
ART.mkdir(exist_ok=True)

NUM_COLS = [
    'provinsi_id',
    'kabupaten_id',
    'kepadatan_penduduk', 
    'tingkat_pendidikan', 
    'tingkat_pengangguran',  
    'akses_air_bersih',  
    'akses_listrik', 
    'fasilitas_kesehatan',  
    'jalan_aspal',  
    'luas_sawah',  
    'pendapatan_perkapita'
]
CAT_COLS = ['jenis_wilayah']

if __name__ == "__main__":
    df = pd.read_csv(RAW)
    X = df[NUM_COLS + CAT_COLS]
    y = df["kemiskinan"].astype(int)

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])

    X_train, X_val, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    preprocessor.fit(X_train)

    X_train_t = preprocessor.transform(X_train)
    X_val_t = preprocessor.transform(X_val)

    np.savez(
        "data/processed.npz",
        X_train=X_train_t,
        y_train=y_train.values,
        X_val=X_val_t,
        y_val=y_test.values

    )
    joblib.dump(preprocessor, ART / "preprocessor.joblib")
    joblib.dump({"num_cols": NUM_COLS, "cat_cols": CAT_COLS}, ART / "meta.joblib")
    print("Data preprocessed and saved to data/processed.npz")
