import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA

from config import (DAFTAR_FITUR, FITUR, NAMA_SINGKAT, normalisasi_df,
                    skor_distraksi)

st.set_page_config(page_title="FocusWise", page_icon="🎯", layout="wide")

# ---------- Tampilan responsif (HP, tablet, laptop) ----------
st.markdown("""
<style>
/* Lebar konten dibatasi di layar besar agar tetap enak dibaca */
.block-container { max-width: 1200px; padding-top: 2.5rem; padding-bottom: 3rem; }

/* Tablet */
@media (max-width: 992px) {
  .block-container { padding-left: 1.5rem; padding-right: 1.5rem; }
  h1 { font-size: 2.2rem !important; }
}
/* HP */
@media (max-width: 640px) {
  .block-container { padding: 1.2rem 0.9rem 2.5rem 0.9rem; }
  h1 { font-size: 1.8rem !important; }
  h2, h3 { font-size: 1.25rem !important; }
  .hasil-kartu .judul { font-size: 13px !important; }
  .hasil-kartu .nilai { font-size: 28px !important; }
}
/* Tombol analisis selebar kolom di HP agar mudah disentuh */
@media (max-width: 640px) {
  div[data-testid="stFormSubmitButton"] button { width: 100%; min-height: 3rem; }
}
</style>
""", unsafe_allow_html=True)

CHART_CONFIG = {"displayModeBar": False}   # sembunyikan toolbar plotly (mengganggu di layar sentuh)
CHART_MARGIN = dict(l=30, r=30, t=60, b=30)

URUTAN = ["Rendah", "Sedang", "Tinggi"]
WARNA = {"Rendah": "#2ecc71", "Sedang": "#f39c12", "Tinggi": "#e74c3c"}

DESKRIPSI = {
    "Rendah": "Kebiasaan digitalmu tergolong sehat. Konsentrasi belajar relatif terjaga.",
    "Sedang": "Ada beberapa kebiasaan digital yang mulai mengganggu fokus belajarmu.",
    "Tinggi": "Pola pemakaian HP-mu berpotensi besar mengganggu konsentrasi belajar.",
}

REKOMENDASI_UMUM = {
    "Rendah": [
        "Pertahankan kebiasaan digitalmu yang sudah baik.",
        "Pasang app limit sebagai pencegahan supaya tidak naik level.",
        "Bagikan tips fokusmu ke teman yang sering terdistraksi.",
    ],
    "Sedang": [
        "Matikan notifikasi aplikasi yang tidak penting.",
        "Jauhkan HP dari meja saat belajar.",
        "Tentukan jam bebas HP, misalnya saat sesi belajar dan sebelum tidur.",
    ],
    "Tinggi": [
        "Aktifkan Do Not Disturb / Focus Mode setiap sesi belajar.",
        "Simpan HP di ruangan lain saat belajar.",
        "Mulai pelan-pelan: kurangi pemakaian 30 menit per hari setiap minggu.",
    ],
}


@st.cache_resource
def load_model():
    return (joblib.load("model/scaler.pkl"),
            joblib.load("model/kmeans.pkl"),
            joblib.load("model/label_map.pkl"))


@st.cache_data
def load_data():
    return pd.read_csv("data/dataset_berlabel.csv")


scaler, model, label_map = load_model()
data = load_data()

st.title("🎯 FocusWise")
st.caption("AI-Based Digital Distraction Detector untuk mahasiswa")
st.write("Jawab kuesioner singkat di bawah. Hasilnya dianalisis dengan **K-Means Clustering** "
         "untuk mengelompokkan kebiasaan digitalmu ke tingkat distraksi Rendah, Sedang, atau Tinggi.")

# ---------- Form kuesioner ----------
jawaban = {}
with st.form("kuesioner"):
    st.subheader("Kuesioner Kebiasaan Digital")
    kolom = st.columns(2)
    for i, fitur in enumerate(DAFTAR_FITUR):
        cfg = FITUR[fitur]
        label_pilihan = [p[0] for p in cfg["pilihan"]]
        with kolom[0 if i < len(DAFTAR_FITUR) // 2 else 1]:   # urutan tetap benar saat kolom menumpuk di HP
            pilih = st.selectbox(cfg["pertanyaan"], label_pilihan, index=None,
                                 placeholder="Pilih jawaban...", key=f"q_{fitur}")
        jawaban[fitur] = next((p[2] for p in cfg["pilihan"] if p[0] == pilih), None)
    kirim = st.form_submit_button("Analisis kebiasaanku", type="primary")

if kirim:
    belum = [FITUR[f]["nama"] for f in DAFTAR_FITUR if jawaban[f] is None]
    if belum:
        st.warning("Lengkapi dulu semua pertanyaan. Belum diisi: " + ", ".join(belum) + ".")
        st.stop()

    user = pd.DataFrame([jawaban])[DAFTAR_FITUR]
    cluster = int(model.predict(scaler.transform(user))[0])
    kategori = label_map[cluster]
    warna = WARNA[kategori]

    user_norm = normalisasi_df(user)
    skor = float(skor_distraksi(user_norm).iloc[0])

    st.divider()
    st.subheader("Hasil Analisis")

    k1, k2, k3 = st.columns(3)
    k1.markdown(
        f"<div class='hasil-kartu' style='padding:20px;border-radius:12px;background:{warna}22;"
        f"border:2px solid {warna};text-align:center'>"
        f"<div class='judul' style='font-size:14px'>Tingkat Distraksi</div>"
        f"<div class='nilai' style='font-size:34px;font-weight:700;color:{warna}'>{kategori}</div></div>",
        unsafe_allow_html=True)
    k2.metric("Skor distraksi (0-100)", f"{skor:.0f}")
    pct = (data["skor_distraksi"] < skor).mean() * 100
    k3.metric("Lebih tinggi dari", f"{pct:.0f}% responden")
    st.info(DESKRIPSI[kategori])
    st.caption(f"Rata-rata skor dari semua responden: berada pada skor {data['skor_distraksi'].mean():.0f}")

    g1, g2 = st.columns(2)

    # Radar: profil pengguna vs rata-rata cluster
    data_norm = normalisasi_df(data)
    rata_cluster = data_norm[data["kategori"] == kategori].mean()
    nama_radar = [NAMA_SINGKAT[f] for f in DAFTAR_FITUR]
    sumbu = nama_radar + [nama_radar[0]]
    radar = go.Figure()
    radar.add_trace(go.Scatterpolar(
        r=rata_cluster.tolist() + [rata_cluster.iloc[0]], theta=sumbu,
        name=f"Rata-rata kelompok {kategori}", line_color="#95a5a6"))
    radar.add_trace(go.Scatterpolar(
        r=user_norm.iloc[0].tolist() + [user_norm.iloc[0, 0]], theta=sumbu,
        name="Kamu", fill="toself", line_color=warna))
    radar.update_layout(title="Profil kebiasaanmu", height=420,
                        margin=dict(l=75, r=75, t=60, b=60), font=dict(size=12),
                        polar=dict(radialaxis=dict(range=[0, 1], tickvals=[0, 0.5, 1]),
                                   angularaxis=dict(tickfont=dict(size=11))),
                        legend=dict(orientation="h", y=-0.1, x=0.5, xanchor="center"))
    g1.plotly_chart(radar, config=CHART_CONFIG)
    g1.caption("Skala 0 = distraksi rendah, 1 = distraksi tinggi.")

    # Bar: distribusi mahasiswa per kategori
    dist = data["kategori"].value_counts().reindex(URUTAN).fillna(0)
    bar = go.Figure(go.Bar(x=dist.index, y=dist.values,
                           marker_color=[WARNA[k] for k in dist.index]))
    bar.update_layout(title="Distribusi responden per kategori", yaxis_title="Jumlah responden",
                      height=420, margin=CHART_MARGIN)
    bar.add_annotation(x=kategori, y=dist[kategori], text="Kamu di sini", showarrow=True,
                       arrowhead=2, yshift=5)
    g2.plotly_chart(bar, config=CHART_CONFIG)

    # Scatter PCA: posisi pengguna di antara responden lain
    X_all = scaler.transform(data[DAFTAR_FITUR])
    pca = PCA(n_components=2, random_state=42).fit(X_all)
    pts = pca.transform(X_all)
    me = pca.transform(scaler.transform(user))
    sc = go.Figure()
    for kat in URUTAN:
        m = (data["kategori"] == kat).values
        sc.add_trace(go.Scatter(x=pts[m, 0], y=pts[m, 1], mode="markers", name=kat,
                                marker=dict(color=WARNA[kat], opacity=0.5)))
    sc.add_trace(go.Scatter(x=me[:, 0], y=me[:, 1], mode="markers", name="Kamu",
                            marker=dict(size=18, color="black", symbol="star")))
    sc.update_layout(title="Posisimu di antara responden lain (PCA 2D)",
                     xaxis_title="Komponen 1", yaxis_title="Komponen 2",
                     height=450, margin=CHART_MARGIN,
                     legend=dict(orientation="h", y=-0.2, x=0.5, xanchor="center"))
    st.plotly_chart(sc, config=CHART_CONFIG)

    # Rekomendasi
    st.subheader("💡 Rekomendasi untuk Kamu")
    st.markdown("**Saran umum**")
    for tip in REKOMENDASI_UMUM[kategori]:
        st.markdown(f"- {tip}")

    tinggi = [f for f in DAFTAR_FITUR if user_norm[f].iloc[0] >= 0.7]
    if tinggi:
        st.markdown("**Fokus pada kebiasaan yang paling mengganggu**")
        for f in tinggi:
            st.markdown(f"- **{FITUR[f]['nama']}**: {FITUR[f]['tips']}")
    else:
        st.markdown("Tidak ada kebiasaan yang menonjol berlebihan. Pertahankan ya!")

    with st.expander("Bagaimana hasil ini dihitung?"):
        st.write(
            f"Jawabanmu diubah menjadi angka, dinormalisasi dengan StandardScaler, lalu "
            f"dibandingkan dengan titik pusat (centroid) tiap cluster hasil K-Means "
            f"(k = 3, dilatih dari {len(data)} responden survei). Kamu masuk ke cluster "
            f"dengan centroid terdekat. Label Rendah/Sedang/Tinggi ditentukan dari "
            f"rata-rata skor distraksi tiap cluster. Hasil ini adalah gambaran kebiasaan, "
            f"bukan diagnosis kecanduan.")
