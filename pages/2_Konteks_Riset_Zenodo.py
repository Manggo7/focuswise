from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Riset PMPU - FocusWise", page_icon="📚", layout="wide")

st.title("📚 Riset Pendukung: Problematic Mobile Phone Use")
st.caption("Dataset Zenodo dan artikel Data in Brief (Gao dkk., 2024)")

st.markdown(
    "Dataset Zenodo digunakan sebagai **referensi penelitian pendukung**, bukan sebagai dataset training model utama FocusWise. "
    "Penelitian ini mengukur *problematic mobile phone use* (PMPU) dengan tujuh instrumen berbahasa Mandarin. "
    "PMPU berhubungan dengan distraksi digital, tetapi bukan konstruk yang sama."
)

raw_path = Path("data/raw_zenodo_pmpu.csv")
if raw_path.exists():
    raw = pd.read_csv(raw_path)
    saps_columns = [f"SAPS_{index}" for index in range(1, 11)]
    if all(column in raw.columns for column in saps_columns):
        saps_total = raw[saps_columns].sum(axis=1)
        a, b, c, d = st.columns(4)
        a.metric("Total responden", f"{len(raw):,}".replace(",", "."))
        b.metric("Rata-rata SAPS", f"{saps_total.mean():.2f}")
        c.metric("Standar deviasi SAPS", f"{saps_total.std(ddof=1):.2f}")
        d.metric("Rentang skor SAPS", f"{int(saps_total.min())}–{int(saps_total.max())}")
        st.caption("Skor SAPS dihitung sebagai jumlah 10 item SAPS pada CSV. Hasilnya dapat dibandingkan dengan statistik deskriptif artikel.")
        fig = px.histogram(
            pd.DataFrame({"Skor SAPS": saps_total}),
            x="Skor SAPS",
            nbins=20,
            title="Distribusi total skor SAPS pada file Zenodo",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Kolom SAPS lengkap tidak ditemukan pada file Zenodo yang tersedia.")
else:
    st.warning("File Zenodo tidak ditemukan di folder data.")

st.subheader("Komposisi sampel menurut artikel")
sample = pd.DataFrame({
    "Kelompok": ["Middle school", "Undergraduate", "Graduate students"],
    "Jumlah responden": [738, 654, 227],
})
left, right = st.columns(2)
with left:
    st.dataframe(sample, hide_index=True, use_container_width=True)
with right:
    fig = px.pie(sample, names="Kelompok", values="Jumlah responden", title="Komposisi 1.619 responden dalam artikel")
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Mengapa Zenodo tidak menjadi training utama FocusWise?")
st.markdown(
    """
    - Zenodo berisi pengukuran PMPU seperti SAPS, SPAI, MPAS, MPATS, SAS-C, SAS-CA, dan NMP-C.
    - Model FocusWise saat ini bertujuan membentuk indeks distraksi digital sehari-hari dari screen time, frekuensi mengecek HP, persepsi distraksi, dan pengelolaan notifikasi.
    - Karena konstruk dan pertanyaan berbeda, skor SAPS tidak digabung langsung ke fitur model distraksi.
    - Data Zenodo tetap berguna untuk landasan teori dan pengembangan riset lanjutan tentang hubungan PMPU dengan distraksi digital.
    """
)

st.info(
    "Artikel menjelaskan bahwa responden berasal dari Tianjin, China; data dikumpulkan melalui survei online dan offline dengan convenience sampling; seluruh instrumen yang digunakan merupakan versi Bahasa Mandarin. Karena itu, instrumen tersebut tidak otomatis tervalidasi untuk mahasiswa Indonesia."
)

st.markdown(
    "**Sumber:** Gao, Y., Liu, X., Zhou, Z., Chao, M., & Liu, T. (2024). "
    "*Data for developing computerized adaptive testing of problematic mobile phone use*. Data in Brief, 55, 110746. "
    "[Artikel PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11342194/) · "
    "[Dataset Zenodo](https://zenodo.org/records/10625336) · "
    "[DOI](https://doi.org/10.1016/j.dib.2024.110746)."
)
