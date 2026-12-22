import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from config import CATEGORY_COLORS, CATEGORY_ORDER, FEATURES, FEATURE_KEYS

st.set_page_config(page_title="Validasi Model - FocusWise", page_icon="📊", layout="wide")

st.title("📊 Validasi Model FocusWise")
st.caption("Evaluasi model clustering dan keterbatasan dataset. Kuesioner aplikasi memiliki 12 pertanyaan: 4 pertanyaan inti sebagai input model dan 8 pertanyaan tambahan untuk insight/rekomendasi, bukan input training.")

metrics_path = Path("model/evaluasi.json")
prep_path = Path("model/persiapan_data.json")
labels_path = Path("data/dataset_berlabel.csv")
if not metrics_path.exists() or not labels_path.exists():
    st.error("File evaluasi belum tersedia. Jalankan prepare_data.py dan train_model.py terlebih dahulu.")
    st.stop()

metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
prep = json.loads(prep_path.read_text(encoding="utf-8")) if prep_path.exists() else {}
data = pd.read_csv(labels_path)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Jumlah respons", f"{metrics['n_responses']:,}".replace(",", "."))
m2.metric("Silhouette (k=3)", f"{metrics['silhouette_k3']:.3f}", help="Kualitas pemisahan cluster pada indeks komposit 0–100.")
m3.metric("ARI bootstrap rata-rata", f"{metrics['ari_bootstrap_mean']:.3f}", help="Konsistensi hasil cluster saat model dilatih ulang pada sampel bootstrap.")
m4.metric("Korelasi dengan produktivitas", f"{metrics['spearman_score_productivity']:+.3f}", help="Korelasi Spearman antara indeks distraksi dan rating produktivitas; nilai negatif berarti skor distraksi lebih tinggi cenderung berasosiasi dengan produktivitas lebih rendah.")

st.subheader("Distribusi kategori")
distribution = (
    data["kategori"].value_counts()
    .reindex(CATEGORY_ORDER)
    .fillna(0)
    .astype(int)
    .rename_axis("Kategori")
    .reset_index(name="Jumlah respons")
)
left, right = st.columns(2)
with left:
    fig = px.bar(
        distribution,
        x="Kategori",
        y="Jumlah respons",
        color="Kategori",
        color_discrete_map=CATEGORY_COLORS,
        text="Jumlah respons",
        title="Jumlah respons per kategori",
        category_orders={"Kategori": CATEGORY_ORDER},
    )
    fig.update_layout(showlegend=False, margin=dict(l=15, r=15, t=60, b=25))
    st.plotly_chart(fig, use_container_width=True)
with right:
    productivity = (
        data.groupby("kategori")["produktivitas"]
        .mean()
        .reindex(CATEGORY_ORDER)
        .rename_axis("Kategori")
        .reset_index(name="Rata-rata produktivitas")
    )
    fig = px.bar(
        productivity,
        x="Kategori",
        y="Rata-rata produktivitas",
        color="Kategori",
        color_discrete_map=CATEGORY_COLORS,
        text=productivity["Rata-rata produktivitas"].map(lambda value: f"{value:.2f}"),
        title="Rata-rata produktivitas per kategori (skala 1–5)",
        category_orders={"Kategori": CATEGORY_ORDER},
    )
    fig.update_yaxes(range=[1, 5])
    fig.update_layout(showlegend=False, margin=dict(l=15, r=15, t=60, b=25))
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Profil indikator pada setiap kategori")
profile = data.groupby("kategori")[FEATURE_KEYS].mean().reindex(CATEGORY_ORDER)
profile = profile.rename(columns={key: FEATURES[key]["short_name"] for key in FEATURE_KEYS})
profile_long = profile.reset_index().melt(id_vars="kategori", var_name="Indikator", value_name="Rata-rata skala 0–4")
fig = px.bar(
    profile_long,
    x="Indikator",
    y="Rata-rata skala 0–4",
    color="kategori",
    barmode="group",
    color_discrete_map=CATEGORY_COLORS,
    category_orders={"kategori": CATEGORY_ORDER},
    title="Rata-rata fitur berdasarkan kategori",
)
fig.update_yaxes(range=[0, 4])
fig.update_layout(margin=dict(l=15, r=15, t=60, b=70), legend_title="Kategori")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Uji kandidat jumlah cluster")
candidates = pd.DataFrame(metrics["candidate_k"])
candidates["dipakai"] = candidates["k"].eq(metrics["k_final"])
st.dataframe(candidates, hide_index=True, use_container_width=True)
bounds = metrics.get("decision_boundaries", [])
if len(bounds) == 2:
    st.caption(f"Batas keputusan hasil training: Rendah/Sedang ≈ {bounds[0]:.1f}; Sedang/Tinggi ≈ {bounds[1]:.1f} pada indeks 0–100.")

st.warning(
    "k=3 dipilih agar antarmuka memiliki tiga kategori yang mudah dipahami. "
    "Nilai silhouette tertinggi pada daftar kandidat dapat berada pada k yang lebih besar; "
    "jadi k=3 adalah keputusan desain/interpretasi, bukan klaim jumlah cluster paling optimal secara statistik."
)

st.subheader("Pemeriksaan kualitas data")
q1, q2, q3 = st.columns(3)
q1.metric("Pola baris lengkap unik", f"{prep.get('n_unique_full_row_patterns', 0):,}".replace(",", "."))
q2.metric("Kemunculan ulang pola", f"{prep.get('repeated_full_row_excess', 0):,}".replace(",", "."))
q3.metric("Kombinasi diuji untuk monotonisitas", f"{metrics['monotonicity_combinations_tested']:,}".replace(",", "."))
st.caption(
    f"Pelanggaran monotonisitas: {metrics['monotonicity_violations']}. "
    "Baris dengan pola jawaban sama tidak dihapus karena file sumber tidak menyediakan ID responden; "
    "kemiripan jawaban belum membuktikan pengiriman ganda."
)

st.subheader("Interpretasi dan batasan")
st.markdown(
    f"""
    - **Pemisahan cluster:** silhouette untuk k=3 adalah **{metrics['silhouette_k3']:.3f}** pada indeks komposit satu dimensi. Nilai ini mengukur pemisahan kelompok pada skor yang dibentuk dari empat indikator, bukan pada data sensor atau perilaku HP secara langsung.
    - **Stabilitas:** ARI bootstrap rata-rata **{metrics['ari_bootstrap_mean']:.3f}**; nilai terendah pada 100 pengulangan **{metrics['ari_bootstrap_min']:.3f}**. ARI adalah ukuran kesesuaian pengelompokan, bukan akurasi prediksi terhadap label ahli.
    - **Hubungan dengan produktivitas:** korelasi Spearman **{metrics['spearman_score_productivity']:+.3f}**. Hubungan ini bersifat asosiasi, bukan bukti sebab-akibat.
    - **Konsistensi internal:** Cronbach's Alpha tidak dihitung karena empat fitur (durasi, frekuensi cek, persepsi distraksi, dan pengaturan notifikasi) merupakan indikator perilaku yang berbeda, bukan butir dari satu skala psikometrik.
    - **Generalisasi:** dataset pelatihan adalah survei multi-kelompok usia dan bukan sampel khusus mahasiswa Indonesia. Perlu pengumpulan serta validasi lokal sebelum hasil dipakai untuk kesimpulan populasi mahasiswa.
    - **Instrumen:** pertanyaan aplikasi merupakan terjemahan/adaptasi ringkas dari kategori survei. Belum ada validasi psikometrik versi Bahasa Indonesia.
    - **Jenis data:** seluruh data berupa laporan diri; aplikasi tidak memantau screen time atau notifikasi dari perangkat pengguna.
    """
)

st.caption(
    "Dataset utama: Shaikh (2026), Mobile Usage and Productivity Impact Dataset, "
    "DOI 10.17632/thjkkj45fg.1 (CC BY 4.0)."
)
