from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

# =============================
# 1. Load Model & Encoders
# =============================
model = joblib.load("skincare_compatibility_model.pkl")
encoders = joblib.load("skincare_encoders.pkl")

# =============================
# 2. Initialize FastAPI
# =============================
app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory="."), name="static")

# =============================
# 3. Pydantic Model untuk Input
# =============================
class SkincareInput(BaseModel):
    brand: str
    jenis_produk: str
    untuk_kulit: str
    masalah_kulit: str
    tipe_bahan_aktif: str
    tahun_rilis: int

# =============================
# 4. Endpoint untuk Prediksi
# =============================
@app.get("/")
def read_root():
    return {"message": "Skincare Compatibility API is running"}

@app.post("/predict")
def predict(data: SkincareInput):
    try:
        input_data = np.array([[
            encoders["Brand"].transform([data.brand])[0],
            encoders["Jenis Produk"].transform([data.jenis_produk])[0],
            encoders["Untuk Kulit"].transform([data.untuk_kulit])[0],
            encoders["Masalah Kulit"].transform([data.masalah_kulit])[0],
            encoders["Tipe Bahan Aktif"].transform([data.tipe_bahan_aktif])[0],
            data.tahun_rilis
        ]])

        prediction = model.predict(input_data)[0]

        return {"compatibility_score": round(prediction, 2)}

    except Exception as e:
        return {"error": str(e)}
