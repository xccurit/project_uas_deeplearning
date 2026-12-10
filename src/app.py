import math
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import altair as alt

st.set_page_config(page_title="Prediksi Harga Pangan PIHPS", page_icon="🌾", layout="wide")

# ==========================================
# DEFINISI ARSITEKTUR (HARUS SAMA DENGAN TRAINING)
# ==========================================
class LSTMRegressor(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(self.dropout(out[:, -1, :]))

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class CustomTransformerBlock(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        attn_out, attn_weights = self.self_attn(x, x, x, need_weights=True, average_attn_weights=True)
        x = self.norm1(x + self.dropout(attn_out))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x, attn_weights

class SmallTransformerRegressor(nn.Module):
    def __init__(self, input_size=1, d_model=32, nhead=4, num_layers=2, dropout=0.2):
        super().__init__()
        self.input_proj = nn.Linear(input_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        self.layers = nn.ModuleList([CustomTransformerBlock(d_model, nhead, d_model * 2, dropout) for _ in range(num_layers)])
        self.fc = nn.Linear(d_model, 1)

    def forward(self, x, return_attn=False):
        x = self.pos_encoder(self.input_proj(x))
        last_attn = None
        for layer in self.layers:
            x, last_attn = layer(x)
        out = self.fc(x[:, -1, :])
        return (out, last_attn) if return_attn else out

# ==========================================
# ANTARMUKA STREAMLIT
# ==========================================
st.title("🌾 Sistem Prediksi Harga Komoditas Pangan Nasional (PIHPS)")
st.markdown("**Proyek Akhir Deep Learning (Kelompok 5 - Universitas Palangka Raya)** | Komparasi **LSTM vs Transformer Kecil**")

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("⚙️ Pengaturan Prediksi")
    komoditas = st.selectbox("Pilih Komoditas Pangan:", ["Beras Kualitas Medium I", "Cabai Merah Besar"])
    arsitektur = st.radio("Pilih Arsitektur Model:", ["LSTM", "Transformer Kecil"])
    hari_prediksi = st.slider("Horizon Prediksi ke Depan (Hari):", min_value=1, max_value=7, value=3)

    kode = komoditas.replace(" ", "_")
    model_prefix = "model_lstm" if arsitektur == "LSTM" else "model_transformer"
    checkpoint_path = f"models/{model_prefix}_{kode}.pth"

    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        s_min, s_max = ckpt['scaler_min'], ckpt['scaler_max']
        default_14 = ckpt['last_14_days']
        st.success(f"Bobot terlatih dimuat (`{checkpoint_path}`)")
    except Exception as e:
        st.warning("File bobot `.pth` belum ditemukan di folder `models/`. Menggunakan data simulasi default.")
        s_min, s_max = (15000.0, 17500.0) if "Beras" in komoditas else (40000.0, 80000.0)
        default_14 = [s_min + (s_max - s_min) * 0.5] * 14
        ckpt = None

    st.markdown("**Input Harga Historis 14 Hari Terakhir (Rp):**")
    input_str = st.text_area(
        "Pisahkan dengan koma (otomatis terisi dari data akhir PIHPS):",
        value=", ".join([f"{val:.0f}" for val in default_14]),
        height=100
    )

with col2:
    st.subheader("📈 Hasil Proyeksi & Interpretabilitas Model")
    try:
        vals = [float(x.strip()) for x in input_str.split(",") if x.strip() != ""]
        if len(vals) != 14:
            st.error(f"Jumlah input harus tepat 14 hari historis (saat ini terdeteksi {len(vals)} angka).")
        else:
            model = LSTMRegressor() if arsitektur == "LSTM" else SmallTransformerRegressor()
            if ckpt is not None:
                model.load_state_dict(ckpt['model_state'])
            model.eval()

            # Prediksi berantai (recursive multi-step forecast)
            window_curr = [(v - s_min) / (s_max - s_min + 1e-8) for v in vals]
            hasil_prediksi = []
            attn_scores = None

            with torch.no_grad():
                for step in range(hari_prediksi):
                    x_in = torch.tensor(window_curr[-14:], dtype=torch.float32).unsqueeze(0).unsqueeze(-1)
                    if arsitektur == "Transformer Kecil":
                        pred_norm, attn = model(x_in, return_attn=True)
                        if step == 0:
                            attn_scores = attn[0, -1, :].numpy()
                    else:
                        pred_norm = model(x_in)
                    p_val = pred_norm.item()
                    window_curr.append(p_val)
                    hasil_prediksi.append(p_val * (s_max - s_min) + s_min)

            # Tampilkan Metrik Utama Hari Esok (H+1)
            selisih = hasil_prediksi[0] - vals[-1]
            st.metric(
                label=f"Prediksi Harga Esok Hari (H+1) - {komoditas}",
                value=f"Rp {hasil_prediksi[0]:,.0f}",
                delta=f"Rp {selisih:+,.0f} dari hari terakhir"
            )

            # Grafik Gabungan Historis + Prediksi (Interaktif + Urutan Kronologis + Auto-Zoom)
            label_hist = [f"H-{14-i}" for i in range(14)]
            label_pred = [f"H+{i+1}" for i in range(hari_prediksi)]
            semua_label = label_hist + label_pred

            df_hist = pd.DataFrame({
                "Hari": label_hist,
                "Harga": vals,
                "Kategori": "Historis"
            })
            df_pred = pd.DataFrame({
                "Hari": ["H-1"] + label_pred,
                "Harga": [vals[-1]] + hasil_prediksi,
                "Kategori": "Prediksi"
            })
            df_gabungan = pd.concat([df_hist, df_pred], ignore_index=True)

            chart_harga = (
                alt.Chart(df_gabungan)
                .mark_line(point=alt.OverlayMarkDef(size=75))
                .encode(
                    x=alt.X("Hari:N", sort=semua_label, title="Langkah Waktu"),
                    y=alt.Y("Harga:Q", scale=alt.Scale(zero=False), title="Harga (Rp)"),
                    color=alt.Color(
                        "Kategori:N",
                        scale=alt.Scale(domain=["Historis", "Prediksi"], range=["#38bdf8", "#ff4b4b"]),
                        legend=alt.Legend(title="Keterangan")
                    ),
                    tooltip=[
                        alt.Tooltip("Hari:N", title="Hari"),
                        alt.Tooltip("Kategori:N", title="Tipe"),
                        alt.Tooltip("Harga:Q", title="Harga (Rp)", format=",.0f")
                    ]
                )
                .properties(height=360, title=f"Proyeksi Harga {komoditas} ({arsitektur})")
                .interactive()
            )
            st.altair_chart(chart_harga, use_container_width=True)

            # Visualisasi Attention jika memakai Transformer Kecil
            if arsitektur == "Transformer Kecil" and attn_scores is not None:
                st.markdown("**🔍 Interpretabilitas Attention Weights (Bobot Perhatian Transformer):**")
                df_attn = pd.DataFrame({
                    "Hari Historis": label_hist,
                    "Bobot Attention": attn_scores
                })
                chart_attn = (
                    alt.Chart(df_attn)
                    .mark_bar(color="#14b8a6")
                    .encode(
                        x=alt.X("Hari Historis:N", sort=label_hist, title="Langkah Waktu Historis (H-14 s/d H-1)"),
                        y=alt.Y("Bobot Attention:Q", title="Bobot Attention"),
                        tooltip=[
                            alt.Tooltip("Hari Historis:N", title="Hari"),
                            alt.Tooltip("Bobot Attention:Q", title="Bobot", format=".4f")
                        ]
                    )
                    .properties(height=280)
                )
                st.altair_chart(chart_attn, use_container_width=True)
    except ValueError:
        st.error("Pastikan seluruh input berupa angka valid yang dipisahkan tanda koma.")
