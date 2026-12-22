# FocusWise — AI-Based Digital Distraction Detector

FocusWise membantu pengguna merefleksikan kebiasaan penggunaan HP yang berpotensi mengganggu fokus belajar. Aplikasi menyediakan **12 pertanyaan**: empat pertanyaan inti yang sesuai dengan fitur dataset dan delapan pertanyaan tambahan untuk memperkaya gambaran kebiasaan saat belajar. Empat jawaban inti dipakai untuk menghitung indeks distraksi digital 0–100 dan kategori K-Means **Rendah**, **Sedang**, atau **Tinggi**. Delapan jawaban tambahan dipakai untuk ringkasan kebiasaan dan rekomendasi yang lebih kontekstual.

> **Catatan penting:** hasil aplikasi adalah gambaran relatif berdasarkan dataset survei, bukan diagnosis klinis dan bukan pengukuran langsung dari perangkat.

## 1. Perubahan utama pada revisi ini

1. Model utama tidak lagi dilatih dengan 10 item SAPS dari Zenodo. SAPS mengukur *problematic mobile phone use* (PMPU), yang berkaitan tetapi tidak identik dengan digital distraction.
2. Model utama sekarang memakai dataset *Mobile Usage and Productivity Impact Dataset* (10.000 respons) yang berisi screen time, frekuensi mengecek HP, persepsi distraksi, pengelolaan notifikasi, dan produktivitas.
3. Empat indikator utama dipetakan ke skala ordinal 0–4. Produktivitas hanya dipakai untuk pemeriksaan hubungan eksternal, bukan fitur model.
4. K-Means dilatih pada indeks komposit 0–100 dari empat indikator inti. k=3 dipilih agar antarmuka menyediakan tiga kategori yang mudah dipahami; bukan karena k=3 terbukti sebagai jumlah cluster paling optimal secara statistik.
5. Kuesioner aplikasi berisi 12 pertanyaan. Empat pertanyaan inti menjadi input model; delapan pertanyaan tambahan memberi konteks perilaku saat belajar dan menyesuaikan saran. Delapan pertanyaan tambahan tidak ikut training/prediksi AI karena dataset sumber tidak menyediakan variabel yang setara.
6. Pola jawaban identik tidak dihapus. Dataset tidak menyediakan ID responden sehingga baris dengan jawaban sama tidak dapat dipastikan sebagai pengiriman ganda.
7. Zenodo tetap disertakan sebagai referensi pendukung PMPU pada halaman **Konteks Riset Zenodo**.

## 2. Cara menjalankan

Disarankan menggunakan Python 3.10–3.13.

```bash
# 1. Buat virtual environment (opsional tetapi disarankan)
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate

# 2. Pasang dependensi
pip install -r requirements.txt

# 3. Siapkan data dan latih model
python prepare_data.py
python train_model.py

# 4. Jalankan aplikasi
streamlit run app.py
```

Halaman aplikasi:
- **FocusWise** — kuesioner dan hasil analisis.
- **Validasi Model** — metrik, profil cluster, dan batasan model.
- **Konteks Riset Zenodo** — statistik SAPS dari dataset pendukung PMPU.

File model dan data berlabel disertakan agar aplikasi dapat dibuka langsung. Langkah training di atas dapat dijalankan kembali untuk mereproduksi model.

## 3. Struktur folder

```text
FocusWise_Revisi/
├── app.py
├── config.py
├── prepare_data.py
├── train_model.py
├── requirements.txt
├── README.md
├── KUESIONER.md
├── CHANGELOG.md
├── data/
│   ├── raw_distraction_10k.csv
│   ├── raw_zenodo_pmpu.csv
│   ├── dataset.csv
│   └── dataset_berlabel.csv
├── model/
│   ├── kmeans.pkl
│   ├── label_map.pkl
│   ├── evaluasi.json
│   ├── persiapan_data.json
│   ├── profil_cluster.csv
│   └── elbow_silhouette.html
├── tests/
│   └── test_questionnaire_config.py
└── pages/
    ├── 1_Validasi_Model.py
    └── 2_Konteks_Riset_Zenodo.py
```

## 4. Struktur kuesioner (12 pertanyaan)

Kuesioner memakai periode acuan **7 hari terakhir**. Susunan pertanyaan terdiri dari:

| Bagian | Pertanyaan inti (input AI) | Dua pertanyaan tambahan |
|---|---|---|
| Durasi/paparan HP | Rata-rata screen time harian | Penggunaan lebih lama dari rencana; membuka aplikasi non-akademik saat belajar |
| Frekuensi cek HP | Frekuensi mengecek HP per hari | Mengecek tanpa tujuan; menghentikan belajar untuk mengecek HP |
| Distraksi yang dirasakan | Seberapa besar penggunaan HP mengganggu fokus | Notifikasi menginterupsi; kesulitan kembali fokus |
| Pengelolaan lingkungan/notifikasi | Kebiasaan mengatur notifikasi | HP berada dalam jangkauan; tidak mengaktifkan mode fokus |

Delapan pertanyaan tambahan menggunakan pilihan frekuensi: Tidak pernah, Jarang, Kadang-kadang, Sering, dan Sangat sering. Jawaban tambahan dipakai untuk menampilkan pola yang sering muncul serta rekomendasi spesifik. **Jawaban tambahan tidak mengubah indeks atau kategori AI** agar aplikasi tidak mengklaim model telah dilatih pada variabel yang tidak tersedia dalam dataset.

## 5. Definisi indeks

Setiap jawaban dikodekan dari 0 sampai 4. Semakin besar nilai, semakin tinggi intensitas indikator distraksi.

| Indikator | 0 | 4 |
|---|---|---|
| Durasi layar | Kurang dari 2 jam | Lebih dari 8 jam |
| Frekuensi cek HP | Kurang dari 5 kali | Lebih dari 50 kali |
| Persepsi distraksi | Tidak mengganggu | Sangat mengganggu |
| Pengelolaan notifikasi | Selalu dimatikan | Selalu tetap aktif |

Indeks dihitung dengan bobot sama:

`Indeks = rata-rata(empat indikator) × 25`

K-Means satu dimensi mengelompokkan indeks pelatihan menjadi tiga cluster. Label Rendah/Sedang/Tinggi diberikan dengan mengurutkan pusat cluster dari skor terendah ke tertinggi.

## 6. Batasan yang harus disebutkan dalam laporan/presentasi

- Dataset 10.000 respons merupakan survei multi-kelompok usia, bukan sampel khusus mahasiswa Indonesia. Aplikasi ditujukan sebagai prototipe refleksi untuk mahasiswa, tetapi generalisasi ke populasi mahasiswa lokal masih memerlukan pengumpulan data dan validasi sendiri.
- Dataset bersifat self-report. Tidak ada data screen time atau notifikasi yang diambil otomatis dari HP.
- Beberapa jawaban di aplikasi adalah terjemahan/adaptasi kategori survei. Versi Bahasa Indonesia belum divalidasi secara psikometrik.
- Terdapat pola baris jawaban lengkap yang berulang pada file 10.000 respons. Baris tidak dihapus karena tidak tersedia ID untuk mengidentifikasi pengiriman ganda.
- Rating produktivitas menunjukkan hubungan/asosiasi dengan indeks; hubungan tersebut tidak membuktikan bahwa penggunaan HP menyebabkan produktivitas turun.
- Kategori adalah pembagian relatif terhadap dataset yang dipakai, bukan batas universal atau diagnosis.
- Empat fitur adalah indikator perilaku yang berbeda, bukan butir satu skala psikometrik; karena itu Cronbach's Alpha tidak digunakan sebagai ukuran validasi model ini.
- Delapan pertanyaan tambahan merupakan pertanyaan kontekstual yang disusun untuk prototipe, belum menjadi instrumen psikometrik tervalidasi dan belum mempunyai pasangan variabel pada dataset training.

## 7. Sumber data

**Dataset training utama**

Shaikh, A. (2026). *Mobile Usage and Productivity Impact Dataset*. Mendeley Data, Version 1. DOI: [10.17632/thjkkj45fg.1](https://doi.org/10.17632/thjkkj45fg.1). Lisensi CC BY 4.0. Atribusikan kontributor saat menggunakan atau membagikan ulang dataset.

**Referensi pendukung PMPU**

Gao, Y., Liu, X., Zhou, Z., Chao, M., & Liu, T. (2024). *Data for developing computerized adaptive testing of problematic mobile phone use*. Data in Brief, 55, 110746. DOI: [10.1016/j.dib.2024.110746](https://doi.org/10.1016/j.dib.2024.110746). Dataset: [Zenodo 10625336](https://zenodo.org/records/10625336). Artikel melaporkan 1.619 responden dari kelompok middle school, undergraduate, dan graduate di China, dengan tujuh instrumen PMPU versi Mandarin.

## 8. Reproduksibilitas

`prepare_data.py` memvalidasi kategori input secara eksplisit. Jika dataset berisi kategori baru, skrip akan berhenti dan menyebut kategori yang belum dipetakan, bukan menebak kode. `train_model.py` akan membuat ulang model, metrik, profil cluster, dan grafik evaluasi.

Pemeriksaan struktur kuesioner dapat dijalankan dengan `python -m unittest tests/test_questionnaire_config.py`. Dokumen lengkap pertanyaan tersedia di `KUESIONER.md`.
