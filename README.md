# Prediksi Harga Komoditas Pangan Nasional (PIHPS): Komparasi LSTM vs Small Transformer

**Proyek Kelompok Mata Kuliah Pengantar Algoritma Deep Learning (UTS & UAS)**  
**Kelompok 5 — Jurusan Teknik Informatika, Universitas Palangka Raya (2026)**

## Anggota Kelompok
- **Bryan Desmonda Ferdinan** (`2330105030004`) — Ketua / Model Engineer I
- **Rizqullah Falah Mahendra** (`2330105030016`) — Model Engineer II
- **Tety Citra Natha** (`2330105030022`) — Data Engineer / Evaluator
- **Olga Noviola Agustin** (`2330105030028`) — Penulis Laporan / Presenter

## Deskripsi Proyek
Sistem *deep learning* deret waktu (*time-series forecasting*) untuk memprediksi harga harian nasional komoditas **Beras Kualitas Medium I** dan **Cabai Merah Besar** berdasarkan data resmi Pusat Informasi Harga Pangan Strategis (PIHPS) Nasional dari 38 provinsi di Indonesia. Proyek ini membandingkan kinerja *baseline* **MLP Regresi (UTS)** dengan **Long Short-Term Memory (LSTM)** dan **Small Transformer** beserta *grid search hyperparameter tuning*, studi ablasi, visualisasi bobot *self-attention*, dan aplikasi web interaktif berbasis Streamlit.

## Struktur Repositori
- `data/` : Dataset Excel PIHPS Nasional (`Beras Kualitas Medium I` & `Cabai Merah Besar`).
- `models/` : Bobot model terlatih PyTorch (`.pth`) dan parameter *scaler* untuk inferensi.
- `notebooks/` : Notebook Google Colab eksperimen UTS (`baseline_mlp_uts.ipynb`) dan UAS (`eksperimen_uas_lstm_vs_transformer.ipynb`).
- `src/` : Kode sumber aplikasi antarmuka (`app.py`).
- `reports/` : Artikel ilmiah laporan akhir (12–15 halaman), poster ilmiah A2, slide presentasi, formulir peer review, dan grafik evaluasi.

## Cara Instalasi & Menjalankan Aplikasi Demo Secara Lokal
1. Kloning repositori ini:
   ```bash
   git clone [https://github.com/mindtr0nic/](https://github.com/mindtr0nic/)[nama-repo-kelompok-5].git
   cd [nama-repo-kelompok-5]
