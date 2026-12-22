"""Konfigurasi FocusWise.

Model utama sekarang mengukur indeks distraksi digital dari empat indikator
survei pada dataset 10.000 respons: screen time, frekuensi mengecek HP,
persepsi distraksi, dan pengelolaan notifikasi.

Setiap indikator dipetakan ke skala ordinal 0-4. Skor komposit 0-100 adalah
rata-rata berbobot sama. Ini indeks operasional untuk refleksi, bukan skala
psikometrik klinis yang telah tervalidasi.
"""

FEATURES = {
    "durasi_layar": {
        "source_column": "Daily_Screen_Time",
        "name": "Durasi penggunaan HP",
        "short_name": "Durasi layar",
        "question": "Dalam sehari, berapa lama rata-rata kamu menggunakan HP?",
        "help": "Pilih perkiraan total screen time harian.",
        "mapping": {
            "Less than 2 hours": 0,
            "2-4 hours": 1,
            "4-6 hours": 2,
            "6-8 hours": 3,
            "More than 8 hours": 4,
        },
        "options": [
            ("Kurang dari 2 jam", 0),
            ("2–4 jam", 1),
            ("4–6 jam", 2),
            ("6–8 jam", 3),
            ("Lebih dari 8 jam", 4),
        ],
        "tip": "Coba tetapkan batas screen time untuk aplikasi non-akademik dan buat jeda layar di antara sesi belajar.",
    },
    "frekuensi_cek": {
        "source_column": "Daily_Check_Frequency",
        "name": "Frekuensi mengecek HP",
        "short_name": "Cek HP",
        "question": "Kira-kira berapa kali kamu mengecek HP dalam sehari?",
        "help": "Hitung kebiasaan membuka atau memeriksa HP, termasuk tanpa tujuan tertentu.",
        "mapping": {
            "Less than 5 times": 0,
            "5-15 times": 1,
            "16-30 times": 2,
            "31-50 times": 3,
            "More than 50 times": 4,
        },
        "options": [
            ("Kurang dari 5 kali", 0),
            ("5–15 kali", 1),
            ("16–30 kali", 2),
            ("31–50 kali", 3),
            ("Lebih dari 50 kali", 4),
        ],
        "tip": "Tentukan waktu khusus untuk memeriksa pesan, misalnya setiap selesai satu sesi belajar, bukan setiap beberapa menit.",
    },
    "persepsi_distraksi": {
        "source_column": "Distraction_Level",
        "name": "Distraksi yang dirasakan",
        "short_name": "Distraksi dirasakan",
        "question": "Seberapa besar penggunaan HP terasa mengganggu aktivitas atau fokusmu?",
        "help": "Jawab berdasarkan pengalaman sehari-hari, termasuk saat belajar atau mengerjakan tugas.",
        "mapping": {
            "Not at all": 0,
            "Slightly": 1,
            "Moderately": 2,
            "Very": 3,
            "Extremely": 4,
        },
        "options": [
            ("Tidak mengganggu", 0),
            ("Sedikit", 1),
            ("Cukup", 2),
            ("Sangat", 3),
            ("Sangat mengganggu", 4),
        ],
        "tip": "Saat mulai belajar, letakkan HP di luar jangkauan dan gunakan satu target kecil untuk setiap sesi fokus.",
    },
    "pengelolaan_notifikasi": {
        "source_column": "Notification_Management",
        "name": "Pengelolaan notifikasi",
        "short_name": "Notifikasi",
        "question": "Bagaimana kebiasaanmu mengatur notifikasi HP?",
        "help": "Nilai lebih tinggi berarti notifikasi lebih sering dibiarkan aktif.",
        "mapping": {
            "I always keep them OFF": 0,
            "I usually keep them OFF": 1,
            "I sometimes turn them OFF": 2,
            "Notifications usually remain ON": 3,
            "Notifications always remain ON": 4,
        },
        "options": [
            ("Selalu dimatikan", 0),
            ("Biasanya dimatikan", 1),
            ("Kadang-kadang dimatikan", 2),
            ("Biasanya tetap aktif", 3),
            ("Selalu tetap aktif", 4),
        ],
        "tip": "Matikan notifikasi yang tidak penting dan aktifkan Focus Mode atau Do Not Disturb selama belajar.",
    },
}



# Delapan pertanyaan tambahan memperkaya refleksi dan rekomendasi personal.
# Pertanyaan ini TIDAK masuk ke prediksi K-Means, karena dataset training hanya
# menyediakan satu variabel untuk masing-masing dari empat indikator inti.
FREQUENCY_OPTIONS = [
    ("Tidak pernah", 0),
    ("Jarang", 1),
    ("Kadang-kadang", 2),
    ("Sering", 3),
    ("Sangat sering", 4),
]

CONTEXT_QUESTIONS = {
    "scroll_lebih_lama": {
        "name": "Menggunakan aplikasi lebih lama dari rencana",
        "question": "Saat membuka aplikasi di HP, seberapa sering kamu menggunakannya lebih lama dari yang awalnya direncanakan?",
        "help": "Pikirkan kebiasaan scrolling, menonton video, bermain gim, atau membuka media sosial.",
        "tip": "Gunakan batas waktu aplikasi atau timer, lalu tentukan kegiatan yang akan dilakukan setelah timer selesai.",
    },
    "nonakademik_saat_belajar": {
        "name": "Membuka aplikasi non-akademik saat belajar",
        "question": "Saat belajar atau mengerjakan tugas, seberapa sering kamu membuka aplikasi non-akademik seperti media sosial, video, atau gim?",
        "help": "Pilih berdasarkan kebiasaan ketika sedang memiliki target belajar atau tugas.",
        "tip": "Pisahkan waktu belajar dan hiburan. Simpan aplikasi hiburan di folder lain dan jadwalkan waktu khusus untuk membukanya.",
    },
    "cek_tanpa_tujuan": {
        "name": "Mengecek HP tanpa tujuan yang jelas",
        "question": "Seberapa sering kamu membuka atau mengecek HP tanpa tujuan yang jelas, meskipun tidak ada pesan atau notifikasi masuk?",
        "help": "Contohnya membuka layar secara spontan karena terbiasa, bukan karena ada kebutuhan tertentu.",
        "tip": "Sebelum membuka HP, tentukan tujuan singkat. Setelah selesai, langsung kunci layar dan kembali ke aktivitas.",
    },
    "cek_di_tengah_belajar": {
        "name": "Menghentikan belajar untuk mengecek HP",
        "question": "Saat sedang belajar, seberapa sering kamu menghentikan aktivitas untuk mengecek HP?",
        "help": "Termasuk berhenti membaca, menulis, mengikuti kelas, atau mengerjakan soal untuk melihat HP.",
        "tip": "Coba tentukan waktu khusus untuk mengecek pesan, misalnya setelah satu sesi belajar selesai.",
    },
    "notif_menginterupsi": {
        "name": "Notifikasi mengganggu alur belajar",
        "question": "Seberapa sering notifikasi HP membuatmu berhenti atau kehilangan alur ketika sedang belajar?",
        "help": "Pertimbangkan notifikasi pesan, media sosial, gim, belanja, atau aplikasi lainnya.",
        "tip": "Aktifkan Do Not Disturb atau Focus Mode dan izinkan hanya notifikasi penting selama belajar.",
    },
    "sulit_kembali_fokus": {
        "name": "Sulit kembali fokus setelah mengecek HP",
        "question": "Setelah mengecek HP, seberapa sering kamu kesulitan kembali fokus pada materi atau tugas yang sedang dikerjakan?",
        "help": "Pikirkan apakah kamu perlu waktu lama untuk kembali memahami atau melanjutkan pekerjaan.",
        "tip": "Sebelum mengambil HP, catat langkah berikutnya pada tugas. Setelah selesai, gunakan catatan itu untuk kembali bekerja.",
    },
    "hp_dalam_jangkauan": {
        "name": "HP berada dekat saat belajar",
        "question": "Saat belajar, seberapa sering HP berada di atas meja atau dalam jangkauan tangan sehingga mudah diambil?",
        "help": "Jawab berdasarkan kebiasaan ketika belajar mandiri maupun mengikuti kelas.",
        "tip": "Letakkan HP di tas atau tempat yang tidak langsung terlihat dan tidak mudah dijangkau selama sesi fokus.",
    },
    "mode_fokus_tidak_aktif": {
        "name": "Tidak mengaktifkan mode fokus",
        "question": "Saat belajar, seberapa sering notifikasi yang tidak penting tetap aktif karena kamu tidak mengaktifkan mode fokus atau mode senyap?",
        "help": "Nilai tinggi berarti kamu lebih sering membiarkan gangguan notifikasi tetap terbuka saat belajar.",
        "tip": "Buat jadwal Focus Mode otomatis sesuai jam kuliah atau waktu belajar agar tidak perlu mengaturnya berulang kali.",
    },
}

CONTEXT_QUESTIONS_BY_FEATURE = {
    "durasi_layar": ["scroll_lebih_lama", "nonakademik_saat_belajar"],
    "frekuensi_cek": ["cek_tanpa_tujuan", "cek_di_tengah_belajar"],
    "persepsi_distraksi": ["notif_menginterupsi", "sulit_kembali_fokus"],
    "pengelolaan_notifikasi": ["hp_dalam_jangkauan", "mode_fokus_tidak_aktif"],
}

TOTAL_SURVEY_QUESTIONS = len(FEATURES) + len(CONTEXT_QUESTIONS)

FEATURE_KEYS = list(FEATURES.keys())
FEATURE_NAMES = [FEATURES[key]["name"] for key in FEATURE_KEYS]
RAW_FILE = "data/raw_distraction_10k.csv"
PROCESSED_FILE = "data/dataset.csv"
LABELED_FILE = "data/dataset_berlabel.csv"
MODEL_FILE = "model/kmeans.pkl"
LABEL_MAP_FILE = "model/label_map.pkl"
EVALUATION_FILE = "model/evaluasi.json"
FINAL_K = 3
CATEGORY_ORDER = ["Rendah", "Sedang", "Tinggi"]
CATEGORY_COLORS = {
    "Rendah": "#2E8B57",
    "Sedang": "#D18B16",
    "Tinggi": "#C74747",
}


def score_distraction(frame):
    """Hitung indeks 0-100 dari fitur ordinal 0-4 dengan bobot sama."""
    return frame[FEATURE_KEYS].mean(axis=1) * 25
