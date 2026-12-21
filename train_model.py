"""
Langkah 2: latih K-Means dan simpan model.
Input : data/dataset.csv   (hasil prepare_data.py)
Output: model/*.pkl, model/elbow_silhouette.html, model/profil_cluster.csv,
        data/dataset_berlabel.csv
"""
import joblib
import pandas as pd
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from config import DAFTAR_FITUR, normalisasi_df, skor_distraksi

K_FINAL = 3

df = pd.read_csv("data/dataset.csv").dropna()
X = df[DAFTAR_FITUR]
print("Jumlah data:", len(df), "| fitur:", len(DAFTAR_FITUR))

# 1. Normalisasi (StandardScaler)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 2. Pilih k: Elbow (inertia) + Silhouette
hasil = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_scaled)
    sil = silhouette_score(X_scaled, km.labels_)
    hasil.append((k, km.inertia_, sil))
    print(f"k={k}  inertia={km.inertia_:8.1f}  silhouette={sil:.3f}")

ks = [h[0] for h in hasil]
fig = go.Figure()
fig.add_trace(go.Scatter(x=ks, y=[h[1] for h in hasil], mode="lines+markers",
                         name="Inertia (Elbow)"))
fig.add_trace(go.Scatter(x=ks, y=[h[2] for h in hasil], mode="lines+markers",
                         name="Silhouette", yaxis="y2"))
fig.update_layout(title="Pemilihan jumlah cluster (k)", xaxis_title="Jumlah cluster (k)",
                  yaxis=dict(title="Inertia"),
                  yaxis2=dict(title="Silhouette score", overlaying="y", side="right"))
fig.write_html("model/elbow_silhouette.html")

# 3. Model final
model = KMeans(n_clusters=K_FINAL, random_state=42, n_init=10).fit(X_scaled)
df["cluster"] = model.labels_

# 4. Beri label berdasarkan skor distraksi rata-rata tiap cluster
df_norm = normalisasi_df(df)
df["skor_distraksi"] = skor_distraksi(df_norm)
skor_cluster = df.groupby("cluster")["skor_distraksi"].mean().sort_values()
urut = skor_cluster.index.tolist()
nama_label = ["Rendah", "Sedang", "Tinggi"]
label_map = {int(c): nama_label[i] for i, c in enumerate(urut)}
df["kategori"] = df["cluster"].map(label_map)

print("\nSkor distraksi rata-rata per cluster:")
print(skor_cluster.round(1).to_string())
print("Mapping cluster -> label:", label_map)
print("\nJumlah per kategori:")
print(df["kategori"].value_counts().reindex(nama_label).to_string())

# 5. Profil cluster (rata-rata nilai asli per fitur) untuk laporan
profil = df.groupby("kategori")[DAFTAR_FITUR + ["skor_distraksi"]].mean().reindex(nama_label)
profil.round(2).to_csv("model/profil_cluster.csv")
print("\nProfil cluster:")
print(profil.round(2).T.to_string())

# 6. Validasi: apakah cluster sejalan dengan penilaian wellbeing responden (Q14)?
if "wellbeing_asli" in df.columns:
    urutan = ["Excellent", "Good", "Average", "Poor", "Very Poor"]
    tabel = pd.crosstab(df["kategori"], df["wellbeing_asli"], normalize="index") * 100
    tabel = tabel.reindex(index=nama_label, columns=[u for u in urutan if u in tabel.columns])
    print("\nValidasi: persentase penilaian wellbeing per kategori (%)")
    print(tabel.round(1).to_string())

# 7. Simpan
joblib.dump(scaler, "model/scaler.pkl")
joblib.dump(model, "model/kmeans.pkl")
joblib.dump(label_map, "model/label_map.pkl")
df.to_csv("data/dataset_berlabel.csv", index=False)
print("\nModel tersimpan di folder model/, data berlabel di data/dataset_berlabel.csv")
