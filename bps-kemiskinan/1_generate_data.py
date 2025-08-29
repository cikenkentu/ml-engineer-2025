import numpy as np
import pandas as pd
from pathlib import Path


rng = np.random.default_rng(42)

def make_data(n_samples: int = 5000) -> pd.DataFrame:
    data = {
        'provinsi_id': rng.integers(1, 35, n_samples),  # 34 provinsi
        'kabupaten_id': rng.integers(1, 515, n_samples),  # ~514 kab/kota
        'kepadatan_penduduk': rng.lognormal(5, 1.5, n_samples),
        'tingkat_pendidikan': rng.normal(8.5, 2.5, n_samples),  # rata2 tahun sekolah
        'tingkat_pengangguran': rng.gamma(2, 3, n_samples),  
        'akses_air_bersih': rng.beta(7, 2, n_samples) * 100,  
        'akses_listrik': rng.beta(8, 1.5, n_samples) * 100, 
        'fasilitas_kesehatan': rng.poisson(15, n_samples),  
        'jalan_aspal': rng.beta(5, 3, n_samples) * 100,  
        'luas_sawah': rng.exponential(5000, n_samples),  
        'pendapatan_perkapita': rng.lognormal(14.5, 0.8, n_samples),  
        'jenis_wilayah': rng.choice(['urban', 'rural'], n_samples, p=[0.6, 0.4])
    }

    df = pd.DataFrame(data)

    cond_income = df["pendapatan_perkapita"] < 1_800_000
    conds = (
        (df["akses_air_bersih"] < 80).astype(int) +
        (df["akses_listrik"] < 85).astype(int) +
        (df["tingkat_pendidikan"] < 8).astype(int) 
    ) >= 2
    df["kemiskinan"] = (cond_income & conds).astype(int)
    return df

if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    df = make_data(5000)
    df.to_csv("data/raw.csv", index=False)
    print("Data generated and saved to data/raw.csv")