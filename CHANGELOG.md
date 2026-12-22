# Changelog

## Revisi 22 Desember 2026

- Mengganti training utama dari butir SAPS/PMPU ke empat variabel yang lebih dekat dengan tujuan digital distraction.
- Menjadikan dataset 10.000 respons sebagai data training utama.
- Mempertahankan dataset Zenodo sebagai sumber konteks PMPU, bukan mencampurnya dengan fitur distraksi.
- Menyelaraskan pertanyaan aplikasi dengan variabel training.
- Menghapus perhitungan Cronbach's Alpha dari evaluasi model karena fitur bukan satu skala psikometrik.
- Menambahkan pengujian kandidat k, silhouette, stabilitas bootstrap ARI, korelasi dengan produktivitas, pemeriksaan monotonisitas, dan dokumentasi kualitas data.
- Tidak menghapus pola jawaban identik tanpa ID responden.
- Memperbarui README, struktur proyek, dependensi, halaman validasi, dan halaman sumber Zenodo.


## Pembaruan kuesioner 22 Desember 2026

- Memperluas kuesioner dari 4 menjadi 12 pertanyaan.
- Mempertahankan empat pertanyaan inti yang selaras dengan empat variabel dataset model.
- Menambahkan delapan pertanyaan kontekstual tentang scrolling lebih lama dari rencana, aplikasi non-akademik ketika belajar, pengecekan tanpa tujuan, pengecekan di tengah belajar, interupsi notifikasi, pemulihan fokus, posisi HP, dan penggunaan mode fokus.
- Menggunakan delapan jawaban tambahan untuk ringkasan pola dan saran personal, bukan sebagai input model, karena dataset training tidak menyediakan variabel yang setara.
- Menambahkan validasi agar seluruh 12 pertanyaan harus dijawab sebelum analisis.
- Memperbarui README dan halaman validasi untuk menjelaskan perbedaan input model dan pertanyaan tambahan.
