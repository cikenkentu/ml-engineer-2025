from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from typing import List
from pathlib import Path

ART = Path("artifacts")
preprocessor = joblib.load(ART / "preprocessor.joblib")
meta = joblib.load(ART / "meta.joblib")
model = tf.keras.models.load_model(ART / "model.keras")

app = FastAPI(title="BPS Kemiskinan API")

class Instance(BaseModel):
    provinsi_id: int
    kabupaten_id: int
    kepadatan_penduduk: float
    tingkat_pendidikan: float
    tingkat_pengangguran: float
    akses_air_bersih: float
    akses_listrik: float
    fasilitas_kesehatan: int
    jalan_aspal: float
    luas_sawah: float
    pendapatan_perkapita: float
    jenis_wilayah: str
    
class PredictRequest(BaseModel):
    instances: List[Instance]

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/predict")
def predict(req : PredictRequest): 
    df = pd.DataFrame([i.dict() for i in req.instances])
    df = df[meta["num_cols"] + meta["cat_cols"]]
    X = preprocessor.transform(df)
    prob = model.predict(X).ravel()
    pred = (prob > 0.5).astype(int).tolist()
    return{"predictions": pred, "probabilities": [float(p) for p in prob]}




