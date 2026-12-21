"""
Langkah 1: ubah data survei mentah (jawaban teks) menjadi angka untuk K-Means.
Input : data/raw.csv      (digital_wellbeing_cleaned.csv dari Mendeley Data)
Output: data/dataset.csv
"""
import pandas as pd

from config import DAFTAR_FITUR, FITUR, KOLOM_VALIDASI

# True  = hanya responden Student usia 18+ (258 data). False = semua responden (1.222 data)

FILTER_MAHASISWA = False

df = pd.read_csv("data/raw.csv")
print("Data mentah:", df.shape)


def cari_kolom(prefix):
    """Cari kolom yang diawali 'Q3.', 'Q4.', dst."""
    cocok = [c for c in df.columns if c.startswith(prefix + ".")]
    if len(cocok) != 1:
        raise ValueError(f"Kolom {prefix} tidak ditemukan / ganda: {cocok}")
    return cocok[0]


if FILTER_MAHASISWA:
    kol_usia, kol_kerja = cari_kolom("Q1"), cari_kolom("Q2")
    df = df[(df[kol_kerja] == "Student") & (df[kol_usia] != "Below 18")]
    print("Setelah filter mahasiswa (Student, usia 18+):", df.shape)

hasil = pd.DataFrame(index=df.index)
for fitur in DAFTAR_FITUR:
    kolom = cari_kolom(FITUR[fitur]["prefix"])
    peta = {asli: nilai for _, asli, nilai in FITUR[fitur]["pilihan"]}
    hasil[fitur] = df[kolom].map(peta)
    tak_terpetakan = df.loc[hasil[fitur].isna(), kolom].unique()
    if len(tak_terpetakan) > 0:
        raise ValueError(f"Jawaban belum dipetakan di {fitur}: {tak_terpetakan}")

# Q14 disimpan hanya untuk validasi hasil cluster, bukan untuk training
hasil["wellbeing_asli"] = df[cari_kolom(KOLOM_VALIDASI)]

hasil = hasil.dropna().reset_index(drop=True)
hasil.to_csv("data/dataset.csv", index=False)

print("\nDataset siap:", hasil.shape)
print(hasil[DAFTAR_FITUR].describe().round(2).to_string())
print("\nTersimpan di data/dataset.csv")
