import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Validasi Model - FocusWise", page_icon="📊", layout="wide")

st.markdown("""
<style>
.block-container { max-width: 1200px; padding-top: 2.5rem; padding-bottom: 3rem; }
@media (max-width: 992px) { .block-container { padding-left: 1.5rem; padding-right: 1.5rem; } }
@media (max-width: 640px) { .block-container { padding: 1.2rem 0.9rem 2.5rem 0.9rem; }
  h1 { font-size: 1.8rem !important; } }
</style>
""", unsafe_allow_html=True)

CHART_CONFIG = {"displayModeBar": False}
URUTAN = ["Rendah", "Sedang", "Tinggi"]
WARNA = {"Rendah": "#2ecc71", "Sedang": "#f39c12", "Tinggi": "#e74c3c"}
FITUR = ["Daily_Screen_Time", "Daily_Check_Frequency", "Distraction_Level", "Notification_Management"]
NAMA = {"Daily_Screen_Time": "Durasi layar", "Daily_Check_Frequency": "Frekuensi cek HP",
        "Distraction_Level": "Distraksi dirasakan", "Notification_Management": "Notifikasi menyala"}

FILE_PEMBANDING = "perbandingan/dataset_10k_berlabel_lengkap.csv"
FILE_UTAMA = "data/dataset_berlabel.csv"


@st.cache_data
def muat():
    try:
        return pd.read_csv(FILE_PEMBANDING), pd.read_csv(FILE_UTAMA)
    except FileNotFoundError:
        return None, None


@st.cache_data
def ukur_stabilitas(df):
    X = StandardScaler().fit_transform(df[FITUR])
    ref = KMeans(n_clusters=3, random_state=42, n_init=10).fit(X).labels_
    sil = silhouette_score(X, ref, sample_size=5000, random_state=42)
    ari = [adjusted_rand_score(ref, KMeans(n_clusters=3, random_state=s, n_init=10).fit(X).labels_)
           for s in range(1, 11)]
    return sil, float(np.mean(ari)), float(np.min(ari))


st.title("📊 Validasi Model")
st.caption("Pengujian model FocusWise dengan dataset independen")

pembanding, utama = muat()
if pembanding is None:
    st.warning("Data validasi belum tersedia. Jalankan `bandingkan_10k_lengkap.py` terlebih dahulu "
               f"agar file `{FILE_PEMBANDING}` terbentuk, dan pastikan file itu ikut di-upload.")
    st.stop()

st.write("Model utama FocusWise dilatih dari **%s responden** (Digital Wellbeing and Screen-Time Habits Survey). "
         "Untuk menguji apakah pola kebiasaan yang ditemukan konsisten, pendekatan yang sama diterapkan pada "
         "dataset independen berisi **%s respons** (Mobile Usage and Productivity Impact Dataset). "
         "Kolom produktivitas pada dataset ini **tidak dipakai untuk clustering**, hanya untuk memeriksa hasilnya."
         % (f"{len(utama):,}".replace(",", "."), f"{len(pembanding):,}".replace(",", ".")))

sil, ari_rata, ari_min = ukur_stabilitas(pembanding)
rho = pembanding["skor_distraksi"].corr(pembanding["produktivitas"], method="spearman")
prod = pembanding.groupby("kategori")["produktivitas"].mean().reindex(URUTAN)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Jumlah data validasi", f"{len(pembanding):,}".replace(",", "."))
m2.metric("Silhouette (k=3)", f"{sil:.3f}")
m3.metric("Stabilitas cluster (ARI)", f"{ari_rata:.3f}", help="1,0 = hasil identik di semua percobaan acak")
m4.metric("Korelasi distraksi vs produktivitas", f"{rho:+.3f}", help="Negatif = makin terdistraksi, makin kurang produktif")

g1, g2 = st.columns(2)

bar = go.Figure(go.Bar(x=prod.index, y=prod.values, marker_color=[WARNA[k] for k in prod.index],
                       text=[f"{v:.2f}" for v in prod.values], textposition="outside"))
bar.update_layout(title="Rata-rata produktivitas per kategori (skala 1-5)", yaxis=dict(range=[1, 5]),
                  yaxis_title="Produktivitas", height=400, margin=dict(l=30, r=30, t=60, b=30))
g1.plotly_chart(bar, config=CHART_CONFIG)
g1.caption(f"Selisih Rendah vs Tinggi: {prod['Rendah'] - prod['Tinggi']:+.2f} poin dari skala 1-5.")

norm = (pembanding[FITUR] - pembanding[FITUR].min()) / (pembanding[FITUR].max() - pembanding[FITUR].min())
profil = norm.groupby(pembanding["kategori"]).mean().reindex(URUTAN)
fig = go.Figure()
for kat in URUTAN:
    fig.add_trace(go.Bar(x=[NAMA[f] for f in FITUR], y=profil.loc[kat].values, name=kat,
                         marker_color=WARNA[kat]))
fig.update_layout(title="Profil fitur per kategori (0 = rendah, 1 = tinggi)", barmode="group",
                  yaxis=dict(range=[0, 1]), height=400, margin=dict(l=30, r=30, t=60, b=30),
                  legend=dict(orientation="h", y=-0.2, x=0.5, xanchor="center"))
g2.plotly_chart(fig, config=CHART_CONFIG)

pu = utama["kategori"].value_counts(normalize=True).reindex(URUTAN) * 100
pp = pembanding["kategori"].value_counts(normalize=True).reindex(URUTAN) * 100
kom = go.Figure()
kom.add_trace(go.Bar(x=URUTAN, y=pu.values, name="Data utama", marker_color="#3498db"))
kom.add_trace(go.Bar(x=URUTAN, y=pp.values, name="Data validasi", marker_color="#95a5a6"))
kom.update_layout(title="Proporsi responden per kategori (%)", barmode="group", height=380,
                  margin=dict(l=30, r=30, t=60, b=30),
                  legend=dict(orientation="h", y=-0.2, x=0.5, xanchor="center"))
st.plotly_chart(kom, config=CHART_CONFIG)

st.subheader("Kesimpulan dan keterbatasan")
st.markdown(
    f"- **Searah:** rata-rata produktivitas menurun dari kategori Rendah ke Tinggi, dan cluster cukup stabil "
    f"(ARI rata-rata {ari_rata:.2f}, terendah {ari_min:.2f}).\n"
    f"- **Efeknya kecil:** selisih produktivitas Rendah vs Tinggi hanya {prod['Rendah'] - prod['Tinggi']:.2f} poin, "
    f"dan nilai silhouette ({sil:.2f}) menunjukkan batas antar kelompok tidak tegas.\n"
    "- **Karakter kelompok berbeda antar dataset:** pada data validasi, kelompok Sedang terutama dibentuk oleh "
    "kebiasaan membiarkan notifikasi menyala, bukan oleh durasi pemakaian.\n"
    "- **Data survei bersifat laporan sendiri:** jawaban distraksi dan produktivitas sama-sama subjektif sehingga "
    "hubungannya dapat terdongkrak.\n"
    "- Hasil ini adalah **dukungan terbatas**, bukan bukti akurasi model, dan bukan diagnosis kecanduan.")

with st.expander("Sumber data validasi"):
    st.write("Shaikh, A. (2026). Mobile usage and productivity impact dataset. Mendeley Data, V1. "
             "DOI: 10.17632/thjkkj45fg.1. Lisensi CC BY 4.0.")
