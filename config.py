"""
Konfigurasi fitur FocusWise.
Dipakai bersama oleh prepare_data.py, train_model.py, dan app.py
supaya kolom dataset, pertanyaan di form, dan model selalu sinkron.

Setiap fitur punya daftar pilihan: (label di form, jawaban asli di dataset, nilai angka).
Semua fitur dibuat searah: nilai LEBIH TINGGI = LEBIH BANYAK distraksi.
Khusus "jarang_istirahat" skalanya dibalik, karena sering istirahat dari layar itu baik.
"""

SKALA_FREKUENSI_5 = ["Never", "Rarely", "Sometimes", "Often"]

FITUR = {
    "durasi_layar": {
        "prefix": "Q3",
        "nama": "Durasi layar",
        "pertanyaan": "Rata-rata berapa lama kamu menatap layar (HP, laptop, tablet) per hari?",
        "pilihan": [
            ("Kurang dari 2 jam", "Less than 2 hours", 1),
            ("2-4 jam", "2–4 hours", 3),
            ("4-6 jam", "4–6 hours", 5),
            ("6-8 jam", "6–8 hours", 7),
            ("Lebih dari 8 jam", "More than 8 hours", 9),
        ],
        "default": 2,
        "tips": "Atur batas waktu layar harian lewat Screen Time (iPhone) atau Digital Wellbeing (Android).",
    },
    "durasi_sosmed": {
        "prefix": "Q4",
        "nama": "Media sosial",
        "pertanyaan": "Berapa lama kamu memakai media sosial per hari?",
        "pilihan": [
            ("Kurang dari 1 jam", "Less than 1 hour", 0.5),
            ("1-2 jam", "1–2 hours", 1.5),
            ("2-3 jam", "2–3 hours", 2.5),
            ("3-5 jam", "3–5 hours", 4),
            ("Lebih dari 5 jam", "More than 5 hours", 6),
        ],
        "default": 1,
        "tips": "Batasi media sosial dengan app limit, misalnya 1 jam per hari, dan logout saat jam belajar.",
    },
    "cek_tanpa_alasan": {
        "prefix": "Q6",
        "nama": "Cek HP tanpa alasan",
        "pertanyaan": "Seberapa sering kamu mengecek HP tanpa ada notifikasi atau alasan tertentu?",
        "pilihan": [
            ("Tidak pernah", "Never", 0),
            ("Jarang", "Rarely", 1),
            ("Kadang-kadang", "Sometimes", 2),
            ("Sering", "Often", 3),
            ("Sangat sering", "Very often", 4),
        ],
        "default": 2,
        "tips": "Jauhkan HP dari meja belajar (tas atau ruangan lain) supaya tidak refleks mengeceknya.",
    },
    "hp_sebelum_tidur": {
        "prefix": "Q7",
        "nama": "HP sebelum tidur",
        "pertanyaan": "Seberapa sering kamu memakai HP dalam 30 menit sebelum tidur?",
        "pilihan": [
            ("Tidak pernah", "Never", 0),
            ("Jarang", "Rarely", 1),
            ("Sesekali", "Occasionally", 2),
            ("Kadang-kadang", "Sometimes", 3),
            ("Sering", "Often", 4),
            ("Setiap hari", "Every day", 5),
        ],
        "default": 3,
        "tips": "Hindari HP 30-60 menit sebelum tidur supaya tidur lebih nyenyak dan fokus esok hari lebih baik.",
    },
    "cek_saat_bangun": {
        "prefix": "Q8",
        "nama": "Cek HP saat bangun",
        "pertanyaan": "Seberapa sering kamu mengecek HP dalam 15 menit setelah bangun tidur?",
        "pilihan": [
            ("Tidak pernah", "Never", 0),
            ("Jarang", "Rarely", 1),
            ("Kadang-kadang", "Sometimes", 2),
            ("Sering", "Often", 3),
            ("Setiap hari", "Every day", 4),
        ],
        "default": 2,
        "tips": "Letakkan HP jauh dari tempat tidur dan mulai pagi dengan aktivitas lain dulu (air putih, peregangan).",
    },
    "jarang_istirahat": {
        "prefix": "Q9",
        "nama": "Jarang istirahat layar",
        "pertanyaan": "Seberapa sering kamu sengaja istirahat dari layar di tengah hari?",
        "pilihan": [  # skala dibalik: makin jarang istirahat, makin tinggi nilainya
            ("Tidak pernah", "Never", 4),
            ("Jarang", "Rarely", 3),
            ("Kadang-kadang", "Sometimes", 2),
            ("Sering", "Often", 1),
            ("Sangat sering", "Very often", 0),
        ],
        "default": 2,
        "tips": "Pakai teknik Pomodoro: 25 menit fokus, 5 menit istirahat tanpa layar.",
    },
    "sering_terganggu": {
        "prefix": "Q11",
        "nama": "Terganggu saat mengerjakan tugas",
        "pertanyaan": "Seberapa sering HP/layar mengganggumu saat mengerjakan hal penting?",
        "pilihan": [
            ("Tidak pernah", "Never", 0),
            ("Jarang", "Rarely", 1),
            ("Kadang-kadang", "Sometimes", 2),
            ("Sering", "Often", 3),
            ("Selalu", "Always", 4),
        ],
        "default": 2,
        "tips": "Aktifkan Do Not Disturb / Focus Mode saat belajar dan matikan notifikasi yang tidak penting.",
    },
    "lewat_waktu": {
        "prefix": "Q12",
        "nama": "Pakai HP lebih lama dari niat",
        "pertanyaan": "Seberapa sering kamu memakai HP lebih lama dari yang kamu rencanakan?",
        "pilihan": [
            ("Tidak pernah", "Never", 0),
            ("Sesekali", "Occasionally", 1),
            ("Kadang-kadang", "Sometimes", 2),
            ("Sering", "Often", 3),
            ("Selalu", "Always", 4),
        ],
        "default": 2,
        "tips": "Pasang timer atau app limit sebelum membuka aplikasi yang membuat lupa waktu.",
    },
}

DAFTAR_FITUR = list(FITUR.keys())
NAMA_FITUR = [FITUR[f]["nama"] for f in DAFTAR_FITUR]

# Kolom Q14 (penilaian wellbeing digital) TIDAK dipakai sebagai fitur.
# Hanya dipakai untuk memeriksa apakah cluster masuk akal.
KOLOM_VALIDASI = "Q14"


def nilai_min_max(fitur):
    nilai = [p[2] for p in FITUR[fitur]["pilihan"]]
    return min(nilai), max(nilai)


def normalisasi(fitur, nilai):
    """Ubah nilai fitur ke skala 0-1 (0 = paling rendah distraksi, 1 = paling tinggi)."""
    lo, hi = nilai_min_max(fitur)
    return (nilai - lo) / (hi - lo)


def normalisasi_df(df):
    """Normalisasi 0-1 untuk semua kolom fitur di DataFrame."""
    hasil = df[DAFTAR_FITUR].copy()
    for f in DAFTAR_FITUR:
        hasil[f] = normalisasi(f, hasil[f])
    return hasil


def skor_distraksi(df_norm):
    """Skor distraksi 0-100 = rata-rata semua fitur ternormalisasi."""
    return df_norm[DAFTAR_FITUR].mean(axis=1) * 100


# Nama singkat untuk label grafik radar (supaya tidak terpotong di layar HP)
NAMA_SINGKAT = {
    "durasi_layar": "Layar",
    "durasi_sosmed": "Sosmed",
    "cek_tanpa_alasan": "Cek tanpa alasan",
    "hp_sebelum_tidur": "HP pra-tidur",
    "cek_saat_bangun": "Cek bangun",
    "jarang_istirahat": "Jarang jeda",
    "sering_terganggu": "Terganggu",
    "lewat_waktu": "Lewat waktu",
}
