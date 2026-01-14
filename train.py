import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
import joblib

# =============================
# 1. Load Dataset
# =============================
df = pd.read_csv("dataset_skic.csv")

# =============================
# 2. Buat Compatibility Score (TARGET)
# =============================
def compatibility_score(row):
    score = 50

    if row["Untuk Kulit"] == "Berminyak" and row["Masalah Kulit"] in ["Jerawat", "Pori besar"]:
        score += 25
    if row["Untuk Kulit"] == "Kering" and row["Masalah Kulit"] in ["Dehidrasi", "Penuaan"]:
        score += 25
    if row["Untuk Kulit"] == "Sensitif" and row["Masalah Kulit"] == "Iritasi":
        score += 25

    if row["Tipe Bahan Aktif"] in ["Niacinamide", "Hyaluronic Acid", "Ceramide"]:
        score += 15

    return min(score, 100)

df["compatibility_score"] = df.apply(compatibility_score, axis=1)

# =============================
# 3. Encode Kolom Kategorikal
# =============================
categorical_cols = [
    "Brand",
    "Jenis Produk",
    "Untuk Kulit",
    "Masalah Kulit",
    "Tipe Bahan Aktif"
]

encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# Simpan encoder
joblib.dump(encoders, "skincare_encoders.pkl")

# =============================
# 4. Fitur (X) & Target (y)
# =============================
X = df[
    [
        "Brand",
        "Jenis Produk",
        "Untuk Kulit",
        "Masalah Kulit",
        "Tipe Bahan Aktif",
        "Tahun Rilis"
    ]
]

y = df["compatibility_score"]

# =============================
# 5. Split Data
# =============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =============================
# 6. Train Model
# =============================
model = LinearRegression()
model.fit(X_train, y_train)

# =============================
# 7. Simpan Model
# =============================
joblib.dump(model, "skincare_compatibility_model.pkl")

print("Model berhasil dilatih & disimpan")
