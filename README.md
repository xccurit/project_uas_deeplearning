# Proyek Kelompok Pengantar Algoritma Deep Learning (UAS)

**Topik:** Prediksi Harga Komoditas Pangan Nasional Menggunakan LSTM vs Small Transformer (PIHPS)  
**Kelompok 5 — Jurusan Teknik Informatika, Universitas Palangka Raya:**  
Bryan Desmonda Ferdinan, Rizqullah Falah Mahendra, Tety Citra Natha, Lia Nelda, Olga Noviola Agustin

## Struktur Repositori

* `data/` : Berisi file dataset Excel resmi PIHPS Nasional (Beras Kualitas Medium I & Cabai Merah Besar).
* `notebooks/` : Berisi file Google Colab `.ipynb` untuk eksperimen UTS (MLP) dan UAS (LSTM vs Small Transformer, Grid Search Tuning, Studi Ablasi, dan Interpretabilitas Attention).
* `src/` : Berisi salinan kode sumber aplikasi web interaktif (`app.py`).
* `models/` : Berisi file bobot model terlatih `.pth` (MLP, LSTM, dan Small Transformer) beserta parameter *scaler*.
* `reports/` : Berisi artikel ilmiah laporan akhir UAS (12–15 halaman), poster ilmiah A2, slide presentasi, formulir peer review, dan grafik evaluasi.
* `app.py` & `requirements.txt` : Berkas utama untuk menjalankan aplikasi demo web berbasis Streamlit.

## Cara Menjalankan Program

### A. Replikasi Eksperimen Pelatihan (Google Colab)
1. Buka file notebook eksperimen UAS di dalam folder `notebooks/` menggunakan Google Colab.
2. Hubungkan Google Drive yang berisi file dataset Excel PIHPS pada folder `data/`.
3. Jalankan seluruh sel (*cell*) secara berurutan dari atas ke bawah untuk mereplikasi pelatihan model, tabel evaluasi, grafik *attention weights*, dan penyimpanan bobot `.pth`.

### B. Menjalankan Aplikasi Demo Interaktif (Streamlit)
1. Kloning repositori ini ke komputer lokal:
   ```bash
   git clone [https://github.com/xccurit/](https://github.com/xccurit/)[nama-repo-kelompok-5].git
   cd [nama-repo-kelompok-5]
