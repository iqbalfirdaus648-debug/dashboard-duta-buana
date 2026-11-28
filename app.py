"""
Dashboard Analisis Penjualan PT Duta Buana Perkasa
====================================================
Versi Layout Rapi & Futuristik. Logika pipeline tidak diubah.
"""

import os
import re
import time
import base64

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import QuantileTransformer
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import (silhouette_score, silhouette_samples, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score)
from mlxtend.frequent_patterns import apriori, association_rules

_VER_ST = tuple(int(p) for p in re.findall(r"\d+", st.__version__)[:2])
LEBAR = {'width': 'stretch'} if _VER_ST >= (1, 50) else {'use_container_width': True}

# ════════════════════════════════════════════════════════════════
# BAGIAN 1 — STYLING & KONFIGURASI TEMA
# ════════════════════════════════════════════════════════════════

URUTAN_SEGMEN = ['Champion', 'High Performer', 'Growing', 'At Risk', 'Dormant']
WARNA_SEGMEN = {'Champion': '#111114', 'High Performer': '#E8A65C', 'Growing': '#5BB98B',
                'At Risk': '#7C7CE0', 'Dormant': '#B4B4BC'}
WARNA_KLASTER = {'Kelompok A': '#111114', 'Kelompok B': '#E8A65C', 'Kelompok C': '#5BB98B',
                 'Kelompok D': '#7C7CE0', 'Kelompok E': '#D97757', 'Kelompok F': '#6BB8D9',
                 'Kelompok G': '#C77DBB', 'Kelompok H': '#8FB65B', 'Kelompok I': '#E88D5C'}

NAMA_BULAN = ['Januari', 'Februari', 'Maret', 'April', 'Mei', 'Juni', 'Juli',
              'Agustus', 'September', 'Oktober', 'November', 'Desember']

KOLOM_RUPIAH_KLASTER = ['Monetary', 'Monetary_Median', 'Monetary_Min', 'Monetary_Max']


def apply_custom_theme():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        /* ── Global ── */
        html, body, [class*="css"], .stApp, .stMarkdown, p, span, div, label, input, button {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
            -webkit-font-smoothing: antialiased;
        }
        .stApp { background: #ECECEE; }
        #MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
        [data-testid="stSidebarCollapseButton"],
        [data-testid="collapsedControl"],
        button[kind="header"],
        [data-testid="stSidebarNav"] { display: none !important; }

        .block-container {
            padding-top: 1.5rem !important;
            padding-bottom: 2.5rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
            max-width: 1280px;
        }

        /* ── Tipografi ── */
        h1, h2, h3, h4, h5, h6,
        .stMarkdown h1, .stMarkdown h2, .stMarkdown h3,
        .stMarkdown h4, .stMarkdown h5, .stMarkdown h6,
        [data-testid="stHeading"], [data-testid="stSubheader"] {
            color: #111114 !important;
            font-weight: 700 !important;
            letter-spacing: -0.3px;
        }
        h1 { font-size: 26px !important; }
        h2 { font-size: 20px !important; }
        h3 { font-size: 16px !important; }
        .stMarkdown p, .stMarkdown li, .stMarkdown span { color: #2E2E38; }

        /* ── Metric card ── */
        [data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #E3E3E6;
            border-radius: 20px;
            padding: 18px 20px;
            box-shadow: 0 1px 2px rgba(17,17,20,0.04), 0 6px 20px rgba(17,17,20,0.05);
        }
        [data-testid="stMetricLabel"] {
            color: #6B6B73 !important;
            font-weight: 500 !important;
            font-size: 11px !important;
            text-transform: uppercase;
            letter-spacing: 0.8px;
        }
        [data-testid="stMetricValue"] {
            color: #111114 !important;
            font-weight: 700 !important;
            font-size: 24px !important;
            letter-spacing: -0.4px;
        }

        /* ── Sidebar ── */
        section[data-testid="stSidebar"] {
            background: #FFFFFF !important;
            border-right: 1px solid #E3E3E6;
            min-width: 260px !important;
            max-width: 260px !important;
        }
        section[data-testid="stSidebar"] > div:first-child {
            padding: 1.2rem 1rem !important;
        }
        section[data-testid="stSidebar"] * { color: #111114 !important; }
        section[data-testid="stSidebar"] .stButton { margin: 0 0 2px 0 !important; }
        section[data-testid="stSidebar"] .stButton > button {
            background: transparent !important;
            color: #111114 !important;
            border: none !important;
            border-radius: 10px !important;
            text-align: left !important;
            justify-content: flex-start !important;
            font-weight: 500 !important;
            font-size: 13px !important;
            padding: 9px 12px !important;
            width: 100%;
            transition: background .15s ease;
        }
        section[data-testid="stSidebar"] .stButton > button:hover {
            background: #F1F1F3 !important;
        }
        section[data-testid="stSidebar"] .stButton > button[kind="primary"],
        section[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"] {
            background: #111114 !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
        }
        section[data-testid="stSidebar"] .stButton > button[kind="primary"] *,
        section[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"] * {
            color: #FFFFFF !important;
        }

        /* ── Tombol umum ── */
        .stButton > button {
            background: #111114;
            color: #FFFFFF;
            border-radius: 10px;
            border: 1px solid #111114;
            font-weight: 600;
            font-size: 13px;
            padding: 9px 16px;
            transition: background .15s ease;
        }
        .stButton > button:hover {
            background: #222227;
            color: #FFFFFF;
        }

        /* ── Tabs pill ── */
        div[data-baseweb="tab-list"] {
            gap: 6px;
            border-bottom: 1px solid #E3E3E6;
            padding-bottom: 6px;
        }
        div[data-baseweb="tab-list"] button {
            background: transparent !important;
            border-radius: 10px !important;
            border: 1px solid transparent !important;
            padding: 8px 14px !important;
            font-weight: 500 !important;
            font-size: 13px !important;
            color: #6B6B73 !important;
        }
        div[data-baseweb="tab-list"] button:hover { background: #F1F1F3 !important; color: #111114 !important; }
        div[data-baseweb="tab-list"] button[aria-selected="true"] {
            background: #111114 !important; color: #FFFFFF !important; font-weight: 600 !important;
        }

        /* ── DataFrame & Dropdown ── */
        [data-testid="stDataFrame"] {
            border: 1px solid #E3E3E6; border-radius: 14px; overflow: hidden; background: #FFFFFF;
        }
        [data-baseweb="select"] > div {
            background: #FFFFFF !important; border: 1px solid #E3E3E6 !important; border-radius: 10px !important;
        }
        [data-baseweb="select"] span { color: #111114 !important; }
        [data-baseweb="select"] svg { fill: #111114 !important; }
        div[data-baseweb="popover"] {
            background: #FFFFFF !important; border-radius: 10px !important;
            border: 1px solid #E3E3E6 !important; box-shadow: 0 8px 28px rgba(17,17,20,0.12) !important;
        }
        li[role="option"] { background: #FFFFFF !important; color: #111114 !important; }
        li[role="option"]:hover { background: #F1F1F3 !important; }
        [data-baseweb="tag"] { background: #111114 !important; border-radius: 6px !important; }
        [data-baseweb="tag"] span, [data-baseweb="tag"] svg { color: #FFFFFF !important; fill: #FFFFFF !important; }

        /* ── Slider ── */
        [data-testid="stSlider"] [role="slider"] { background: #111114 !important; }
        .stSlider [data-baseweb="slider"] > div > div { background: #111114 !important; }

        /* ── Kartu kustom ── */
        .brand-header {
            display: flex; align-items: center; gap: 12px; padding: 0 0 16px 0;
        }
        .brand-header .logo-box {
            width: 42px; height: 42px; border-radius: 12px; background: #111114;
            display: flex; align-items: center; justify-content: center;
            color: #FFFFFF; font-weight: 800; font-size: 18px;
        }
        .brand-header .brand-text h2 {
            margin: 0; color: #111114; font-size: 20px; font-weight: 700;
        }
        .brand-header .brand-text p {
            margin: 0; color: #6B6B73; font-size: 12px; font-weight: 500;
        }
        
        hr { border: none; border-top: 1px solid #E3E3E6; margin: 24px 0; }
        
        .info-box {
            background: #FFFFFF; border: 1px solid #E3E3E6;
            border-left: 4px solid #7C7CE0; border-radius: 12px;
            padding: 14px 16px; margin: 12px 0;
            font-size: 13px; color: #2E2E38; line-height: 1.6;
            box-shadow: 0 1px 2px rgba(17,17,20,0.04);
        }
        
        .kartu-insight {
            background: #FFFFFF; border: 1px solid #E3E3E6; border-radius: 14px;
            padding: 14px 16px; margin-bottom: 10px;
            box-shadow: 0 1px 2px rgba(17,17,20,0.04);
            display: flex; align-items: flex-start; gap: 10px;
            font-size: 13px; color: #111114; line-height: 1.5;
        }
        .kartu-insight .ikon { font-size: 18px; }

        .hero-banner {
            position: relative; border-radius: 20px; overflow: hidden;
            margin-bottom: 24px; height: 280px;
            box-shadow: 0 8px 30px rgba(17,17,20,0.10);
        }
        .hero-banner img { width: 100%; height: 100%; object-fit: cover; object-position: center; display: block; }
        .hero-overlay {
            position: absolute; bottom: 0; left: 0; right: 0;
            background: linear-gradient(0deg, rgba(0,0,0,0.85) 0%, rgba(0,0,0,0.2) 70%, transparent 100%);
            padding: 24px;
        }
        .hero-overlay h1 { color: white !important; font-size: 24px; margin: 0 0 4px 0; }
        .hero-overlay p { color: #E4E4E4; font-size: 13px; margin: 0; }
        .hero-badge {
            display: inline-block; background: #E8A65C; color: #111114;
            font-size: 10px; font-weight: 700; padding: 4px 10px; border-radius: 20px;
            margin-bottom: 8px; text-transform: uppercase; letter-spacing: 0.8px;
        }
        </style>
        """,
        unsafe_allow_html=True
    )


def render_brand_header():
    st.markdown(
        """
        <div class="brand-header">
            <div class="logo-box">D</div>
            <div class="brand-text">
                <h2>PT Duta Buana Perkasa</h2>
                <p>Dashboard Analisis Penjualan 2025</p>
            </div>
        </div>
        """, unsafe_allow_html=True
    )


def render_hero_banner():
    banner_path = os.path.join(os.path.dirname(__file__), "banner.jpg")
    if not os.path.exists(banner_path):
        return
    with open(banner_path, "rb") as f:
        img_base64 = base64.b64encode(f.read()).decode()
    st.markdown(
        f"""
        <div class="hero-banner">
            <img src="data:image/jpg;base64,{img_base64}">
            <div class="hero-overlay">
                <span class="hero-badge">Distributor Resmi</span>
                <h1>PT DUTA BUANA PERKASA</h1>
                <p>Distributor Pelumas & Sparepart — Dashboard Analisis Penjualan 2025</p>
            </div>
        </div>
        """, unsafe_allow_html=True
    )


def _id(angka, desimal=0):
    teks = f"{angka:,.{desimal}f}"
    return teks.replace(",", "X").replace(".", ",").replace("X", ".")


def format_rupiah(nilai):
    if nilai is None or pd.isna(nilai): return "Rp 0"
    nilai = float(nilai); a = abs(nilai); tanda = "-" if nilai < 0 else ""
    if a >= 1e9: return f"{tanda}Rp {_id(a/1e9, 2)} Miliar"
    elif a >= 1e6: return f"{tanda}Rp {_id(a/1e6, 2)} Juta"
    elif a >= 1e3: return f"{tanda}Rp {_id(a/1e3, 0)} Ribu"
    return f"{tanda}Rp {_id(a, 0)}"


def format_rupiah_penuh(nilai):
    if nilai is None or pd.isna(nilai): return "Rp 0"
    return f"Rp {_id(float(nilai), 0)}"


def format_rupiah_singkat(nilai):
    if nilai is None or pd.isna(nilai): return "Rp 0"
    nilai = float(nilai); a = abs(nilai); tanda = "-" if nilai < 0 else ""
    if a >= 1e9: return f"{tanda}Rp {_id(a/1e9, 2)} M"
    elif a >= 1e6: return f"{tanda}Rp {_id(a/1e6, 2)} Jt"
    elif a >= 1e3: return f"{tanda}Rp {_id(a/1e3, 0)} Rb"
    return f"{tanda}Rp {_id(a, 0)}"


def format_tabel_rupiah(df_input, kolom_list):
    df_tampil = df_input.copy()
    for kolom in kolom_list:
        if kolom in df_tampil.columns:
            df_tampil[kolom] = df_tampil[kolom].apply(format_rupiah_singkat)
    return df_tampil


def nama_bulan_id(periode):
    try:
        th, bl = str(periode).split('-')[:2]
        return f"{NAMA_BULAN[int(bl) - 1]} {th}"
    except Exception:
        return str(periode)


def tema_plotly(fig, judul=None):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#111114", size=12),
        title=dict(text=judul, font=dict(size=14, color="#111114", family="Inter")) if judul else None,
        margin=dict(t=50 if judul else 20, b=30, l=20, r=20),
        colorway=["#111114", "#E8A65C", "#7C7CE0", "#5BB98B", "#D97757", "#6BB8D9"],
        xaxis=dict(gridcolor="#EFEFF1", linecolor="#E3E3E6", zeroline=False),
        yaxis=dict(gridcolor="#EFEFF1", linecolor="#E3E3E6", zeroline=False),
        separators=",.",
    )
    return fig


def donat(df_in, nama, nilai, peta, urutan=None):
    fig = px.pie(df_in, names=nama, values=nilai, hole=0.55, color=nama,
                 color_discrete_map=peta, category_orders={nama: urutan} if urutan else None)
    fig.update_traces(textinfo="label+value+percent", textposition="outside", sort=False,
                      textfont=dict(family="Inter", size=11, color="#111114"),
                      marker=dict(line=dict(color="#FFFFFF", width=2)))
    fig.update_layout(showlegend=False)
    return tema_plotly(fig)


def bar_warna(df_idx, kolom, judul, peta):
    d = df_idx.reset_index()
    nama = d.columns[0]
    if kolom == 'Monetary':
        d[kolom] = d[kolom] / 1e6
        judul = judul + " (Rp juta)"
    fig = px.bar(d, x=nama, y=kolom, color=nama, color_discrete_map=peta, title=judul)
    fig.update_layout(showlegend=False, xaxis_title=None,
                      title=dict(font=dict(size=13, family="Inter", color="#111114")))
    return tema_plotly(fig)


def kartu_insight(teks_html: str, ikon: str = "info"):
    peta_ikon = {"up": "📈", "down": "📉", "person": "👤", "flag": "🚩", "info": "💡"}
    simbol = peta_ikon.get(ikon, "💡")
    st.markdown(f'<div class="kartu-insight"><span class="ikon">{simbol}</span><span>{teks_html}</span></div>',
                unsafe_allow_html=True)


def info_box(teks_html: str):
    st.markdown(f'<div class="info-box">ℹ️ {teks_html}</div>', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════
# BAGIAN 2 — PIPELINE DATA (100% TETAP)
# ════════════════════════════════════════════════════════════════

DATA_PATH = os.path.join(os.path.dirname(__file__), "Dashboard_streamlit.xlsx")
FEATS_KMEANS = ['Recency', 'Frequency', 'Monetary']
MIN_SUPPORT, MIN_CONFIDENCE, MIN_LIFT = 0.02, 0.30, 1.2
KOLOM_MENTAH_ASLI = ['NO_INVOICE','TANGGAL','NO_CUSTOMER','NAMA_CUSTOMER',
                     'ALAMAT','SALESMAN','ITEM','QTY','UNIT',
                     'HARGA_LIST','DISKON_PCT','DISKON_ITEM','HARGA_JUAL']
KOLOM_WAJIB = ['NO_INVOICE', 'TANGGAL', 'NO_CUSTOMER', 'NAMA_CUSTOMER',
               'ITEM', 'QTY', 'HARGA_JUAL', 'DISKON_PCT']

SKOR_METODE = "rank"


def rfm_segment(s):
    if s >= 13: return 'Champion'
    if s >= 10: return 'High Performer'
    if s >= 7:  return 'Growing'
    if s >= 4:  return 'At Risk'
    return 'Dormant'


def _skor_rank(seri, tinggi_lebih_baik):
    urut = seri.rank(method='first', ascending=True)
    idx = pd.qcut(urut, q=5, labels=False).astype(int)
    return (idx + 1) if tinggi_lebih_baik else (5 - idx)


def _skor_nilai(seri, tinggi_lebih_baik):
    s = seri.round(0)
    q = np.floor(s.quantile([0.2, 0.4, 0.6, 0.8])).tolist()
    n = np.searchsorted(q, s.values, side='left')
    return (n + 1) if tinggi_lebih_baik else (5 - n)


def beri_skor(seri, tinggi_lebih_baik):
    fungsi = _skor_nilai if SKOR_METODE == "nilai" else _skor_rank
    return fungsi(seri, tinggi_lebih_baik)


def hitung_skor_rfm(rfm_df):
    hasil = rfm_df.copy()
    hasil['R_Score'] = beri_skor(hasil['Recency'], False)
    hasil['F_Score'] = beri_skor(hasil['Frequency'], True)
    hasil['M_Score'] = beri_skor(hasil['Monetary'], True)
    hasil['RFM_Score'] = hasil['R_Score'] + hasil['F_Score'] + hasil['M_Score']
    return hasil


def tabel_interval(df_in, kolom, tinggi_lebih_baik, satuan=''):
    fmt = lambda x: f"{x:,.0f}".replace(",", ".")
    skor = np.asarray(beri_skor(df_in[kolom], tinggi_lebih_baik))
    nilai = df_in[kolom].round(0).to_numpy()
    baris = []
    for sk in range(5, 0, -1):
        ada = skor == sk
        if ada.any():
            lo, hi = float(nilai[ada].min()), float(nilai[ada].max())
            interval = f"{fmt(lo)} – {fmt(hi)} {satuan}".strip()
        else:
            lo = hi = np.nan
            interval = "—"
        baris.append({'Komponen': kolom, 'Skor': sk, 'Interval': interval,
                      'Jumlah': int(ada.sum()), 'lo': lo, 'hi': hi, 'Catatan': ''})
    d = pd.DataFrame(baris)
    urut = d.dropna(subset=['lo']).sort_values(['lo', 'hi']).index.tolist()
    for a, b in zip(urut[:-1], urut[1:]):
        if d.loc[a, 'hi'] >= d.loc[b, 'lo']:
            d.loc[[a, b], 'Catatan'] = 'Nilai kembar di batas dengan skor lain'
    return d[['Komponen', 'Skor', 'Interval', 'Jumlah', 'Catatan']]


def tampilkan_interval(iv, label_jumlah):
    ci = st.columns(3)
    for kol, komp in zip(ci, ['Recency', 'Frequency', 'Monetary']):
        with kol:
            st.markdown(f"**{komp}**")
            st.dataframe(iv[iv['Komponen'] == komp][['Skor', 'Interval', 'Jumlah', 'Catatan']].fillna("")
                         .rename(columns={'Jumlah': label_jumlah}), hide_index=True, **LEBAR)


def teks_caption_interval():
    if SKOR_METODE == "nilai":
        return ("Setiap nilai hanya masuk ke satu skor. Batas ditentukan dari persentil 20/40/60/80 data.")
    return ("Skor 1–5 dibagi dalam kuintil berdasarkan peringkat nilai. Recency dibalik: hari lebih sedikit = skor lebih tinggi.")


def kesesuaian_champion(rfm, crosstab):
    if crosstab is None or crosstab.empty or 'Champion' not in crosstab.index:
        return None
    klaster_terbaik = rfm.loc[rfm['Peringkat_Cluster'] == 1, 'Segment_Cluster'].iloc[0]
    if klaster_terbaik not in crosstab.columns:
        return None
    total = int(crosstab.loc['Champion'].sum())
    selaras = int(crosstab.loc['Champion', klaster_terbaik])
    return klaster_terbaik, total, selaras, (selaras / total * 100 if total else 0)


def _baca_opsional(xls, nama, **kw):
    try:
        return pd.read_excel(xls, nama, **kw)
    except Exception:
        return pd.DataFrame()


def _versi_data():
    try:
        return os.path.getmtime(DATA_PATH)
    except OSError:
        return 0


@st.cache_data
def load_data(versi_file=None):
    xls = pd.ExcelFile(DATA_PATH)
    kpi_raw = pd.read_excel(xls, "KPI_Dashboard")
    kpi = dict(zip(kpi_raw["Metric"], kpi_raw["Value"]))
    return {
        "transaksi": pd.read_excel(xls, "Transaksi_Bersih"),
        "rfm": pd.read_excel(xls, "RFM_Produk"),
        "segment_summary": pd.read_excel(xls, "Segment_Summary"),
        "cluster_profile": pd.read_excel(xls, "Cluster_Profile"),
        "rules": pd.read_excel(xls, "Association_Rules"),
        "tren": pd.read_excel(xls, "Tren_Bulanan"),
        "rfm_customer": _baca_opsional(xls, "RFM_Customer"),
        "crosstab_rfm_km": _baca_opsional(xls, "Crosstab_RFM_KMeans", index_col=0),
        "interval_rfm": _baca_opsional(xls, "Interval_RFM"),
        "interval_rfm_cust": _baca_opsional(xls, "Interval_RFM_Customer"),
        "aturan_klaster": _baca_opsional(xls, "Aturan_Klaster"),
        "pengaruh_fitur": _baca_opsional(xls, "Pengaruh_Fitur"),
        "kpi": {
            "produk": int(kpi.get("Jumlah Produk", 0)),
            "invoice": int(kpi.get("Jumlah Invoice", 0)),
            "customer": int(kpi.get("Jumlah Customer", 0)),
            "revenue": float(kpi.get("Revenue Total", 0)),
            "k_optimal": int(kpi.get("K Optimal", 0)),
            "silhouette": float(kpi.get("Silhouette Score", 0)),
            "total_rules": int(kpi.get("Total Rules", 0)),
            "max_lift": float(kpi.get("Max Lift", 0)),
        }
    }


def cek_konsistensi(data):
    pesan = []
    rfm = data["rfm"]
    if {"RFM_Score", "Segment_RFM"}.issubset(rfm.columns):
        salah = int((rfm["Segment_RFM"] != rfm["RFM_Score"].apply(rfm_segment)).sum())
        if salah:
            pesan.append(f"{salah} produk punya segmen yang tidak sesuai skor RFM-nya.")
    kolom = ['Recency', 'Frequency', 'Monetary', 'R_Score', 'F_Score', 'M_Score']
    if all(c in rfm.columns for c in kolom):
        baru = hitung_skor_rfm(rfm[['Recency', 'Frequency', 'Monetary']].copy())
        beda = int((baru['RFM_Score'].values != (rfm['R_Score'] + rfm['F_Score'] + rfm['M_Score']).values).sum())
        if beda:
            pesan.append(f"{beda} produk punya skor RFM di Excel yang berbeda dari hitungan app.")
    ss = dict(zip(data["segment_summary"]["Segment_RFM"], data["segment_summary"]["Jumlah_Produk"]))
    rr = rfm["Segment_RFM"].value_counts().to_dict()
    beda_sheet = sorted(s for s in set(ss) | set(rr) if int(ss.get(s, 0)) != int(rr.get(s, 0)))
    if beda_sheet:
        pesan.append("Sheet Segment_Summary dan RFM_Produk berbeda pada: " + ", ".join(beda_sheet) + ".")
    return pesan


def tampilkan_peringatan_data(data):
    pesan = cek_konsistensi(data)
    if pesan:
        st.warning("**Data tidak konsisten.** " + " ".join(pesan))


def rekomendasi_produk(produk_terpilih, data, top_n=5):
    rfm = data["rfm"]; rules = data["rules"]
    info_produk = rfm[rfm["ITEM"] == produk_terpilih]
    if info_produk.empty:
        return None
    info_produk = info_produk.iloc[0]
    rules_terkait = rules[
        rules["antecedents"].str.contains(produk_terpilih, regex=False) |
        rules["consequents"].str.contains(produk_terpilih, regex=False)
    ].sort_values("lift", ascending=False).head(top_n)
    return {
        "segment_rfm": info_produk.get("Segment_RFM", "-"),
        "segment_cluster": info_produk.get("Segment_Cluster", "-"),
        "alasan": info_produk.get("Alasan_Klaster", ""),
        "recency": info_produk.get("Recency"), "frequency": info_produk.get("Frequency"),
        "monetary": info_produk.get("Monetary"), "rules_terkait": rules_terkait
    }


def hitung_co_occurrence(produk_a, produk_b, transaksi_df):
    inv_a = set(transaksi_df.loc[transaksi_df["ITEM"] == produk_a, "NO_INVOICE"])
    inv_b = set(transaksi_df.loc[transaksi_df["ITEM"] == produk_b, "NO_INVOICE"])
    total_invoice = transaksi_df["NO_INVOICE"].nunique()
    both = len(inv_a & inv_b)
    supp_a = len(inv_a) / total_invoice if total_invoice else 0
    supp_b = len(inv_b) / total_invoice if total_invoice else 0
    support = both / total_invoice if total_invoice else 0
    conf_a_to_b = both / len(inv_a) if inv_a else 0
    conf_b_to_a = both / len(inv_b) if inv_b else 0
    lift = support / (supp_a * supp_b) if (supp_a > 0 and supp_b > 0) else 0
    return {"both": both, "support": support, "conf_a_to_b": conf_a_to_b, "conf_b_to_a": conf_b_to_a,
            "lift": lift, "count_a": len(inv_a), "count_b": len(inv_b), "total_invoice": total_invoice}


def simulasi_bundling(produk_a, produk_b, data):
    rules = data["rules"]
    match = rules[
        (rules["antecedents"].str.contains(produk_a, regex=False) & rules["consequents"].str.contains(produk_b, regex=False))
        | (rules["antecedents"].str.contains(produk_b, regex=False) & rules["consequents"].str.contains(produk_a, regex=False))
    ]
    if not match.empty:
        best = match.sort_values("lift", ascending=False).iloc[0]
        return {"status": "ditemukan_resmi", "support": best["support"], "confidence": best["confidence"], "lift": best["lift"]}
    co = hitung_co_occurrence(produk_a, produk_b, data["transaksi"])
    if co["both"] == 0:
        return {"status": "tidak_pernah_bareng", **co}
    return {"status": "dihitung_langsung", **co}


def hitung_matriks_korelasi(transaksi_df, top_n=15):
    top_items = transaksi_df.groupby("ITEM")["QTY"].sum().nlargest(top_n).index.tolist()
    subset = transaksi_df[transaksi_df["ITEM"].isin(top_items)]
    basket = (subset.groupby(["NO_INVOICE", "ITEM"])["QTY"].sum().unstack(fill_value=0).astype(bool).astype(int))
    basket = basket.reindex(columns=top_items, fill_value=0)
    return basket.corr(), top_items


def baca_berkas_upload(berkas):
    try:
        df_coba1 = pd.read_excel(berkas)
        if not [k for k in KOLOM_WAJIB if k not in df_coba1.columns]:
            return df_coba1, "rapi"
    except Exception:
        pass
    try:
        berkas.seek(0)
        df_coba2 = pd.read_excel(berkas, header=4)
        if df_coba2.shape[1] == len(KOLOM_MENTAH_ASLI):
            df_coba2.columns = KOLOM_MENTAH_ASLI
            if not [k for k in KOLOM_WAJIB if k not in df_coba2.columns]:
                return df_coba2, "mentah_asli"
    except Exception:
        pass
    return None, "tidak_dikenali"


def _bersihkan_data_mentah(df_upload):
    df = df_upload.copy()
    n_awal = len(df)
    kolom_hilang = [k for k in KOLOM_WAJIB if k not in df.columns]
    if kolom_hilang:
        return None, {"error": f"Kolom wajib tidak ditemukan: {', '.join(kolom_hilang)}"}

    n_missing_dropped = df[['NO_INVOICE','ITEM','HARGA_JUAL']].isna().any(axis=1).sum()
    df = df.dropna(subset=['NO_INVOICE', 'ITEM', 'HARGA_JUAL'])
    n_setelah_missing = len(df)
    n_sebelum_dup = len(df)
    df = df.drop_duplicates(subset=['NO_INVOICE', 'ITEM', 'QTY', 'HARGA_JUAL'], keep='first')
    n_dup_dropped = n_sebelum_dup - len(df)
    df['TANGGAL'] = pd.to_datetime(df['TANGGAL'], errors='coerce')
    for c in ['QTY', 'HARGA_JUAL', 'DISKON_PCT']:
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0)
    n_sebelum_filter = len(df)
    df = df[(df['HARGA_JUAL'] > 0) & (df['QTY'] > 0)]
    n_filter_dropped = n_sebelum_filter - len(df)
    df['ITEM'] = df['ITEM'].astype(str).str.strip().str.upper()
    if 'NAMA_CUSTOMER' in df.columns:
        df['NAMA_CUSTOMER'] = df['NAMA_CUSTOMER'].astype(str).str.strip().str.upper()
    df['BULAN'] = df['TANGGAL'].dt.to_period('M').astype(str)
    df['HARI'] = df['TANGGAL'].dt.day

    if len(df) == 0:
        return None, {"error": "Setelah pembersihan, tidak ada baris data yang tersisa."}

    funnel = pd.DataFrame({
        'Tahap': ['Data mentah', 'Setelah hapus missing values', 'Setelah hapus duplikat', 'Setelah filter QTY & harga tidak valid'],
        'Jumlah Baris': [n_awal, n_setelah_missing, n_setelah_missing - n_dup_dropped, len(df)],
        'Baris Terhapus': [0, n_missing_dropped, n_dup_dropped, n_filter_dropped]
    })
    return df, {"error": None, "funnel": funnel}


def jalankan_pipeline_baru(df_upload):
    df, info = _bersihkan_data_mentah(df_upload)
    if df is None: return info
    funnel = info["funnel"]

    snapshot = df['TANGGAL'].max() + pd.Timedelta(days=1)
    rfm = df.groupby('ITEM').agg(
        Recency=('TANGGAL', lambda x: (snapshot - x.max()).days),
        Frequency=('NO_INVOICE', 'nunique'), Monetary=('HARGA_JUAL', 'sum'),
        Total_QTY=('QTY', 'sum'), Avg_Disc=('DISKON_PCT', 'mean')
    ).reset_index()
    rfm['Avg_Disc'] = rfm['Avg_Disc'].fillna(0)
    if len(rfm) < 4: return {"error": "Jumlah produk unik terlalu sedikit."}

    def skala(fitur):
        qt = QuantileTransformer(output_distribution='normal', random_state=42, n_quantiles=min(100, len(rfm)))
        return qt.fit_transform(rfm[fitur])

    X_km = skala(FEATS_KMEANS)
    rfm = hitung_skor_rfm(rfm)
    rfm['Segment_RFM'] = rfm['RFM_Score'].apply(rfm_segment)
    interval_rfm = pd.concat([tabel_interval(rfm, 'Recency', False, 'hari'),
                              tabel_interval(rfm, 'Frequency', True, 'invoice'),
                              tabel_interval(rfm, 'Monetary', True, 'Rp')], ignore_index=True)

    k_maks = min(9, len(rfm) - 1)
    baris_k = []
    for k in range(2, k_maks + 1):
        km = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=50, max_iter=1000)
        lb = km.fit_predict(X_km)
        baris_k.append({'K': k, 'Silhouette': silhouette_score(X_km, lb),
                        'DBI': davies_bouldin_score(X_km, lb),
                        'CH': calinski_harabasz_score(X_km, lb), 'Inertia': km.inertia_})
    eval_k = pd.DataFrame(baris_k)
    kandidat = eval_k[eval_k['K'] >= 3]
    if kandidat.empty: return {"error": "Jumlah produk terlalu sedikit."}
    k_opt = int(kandidat.loc[kandidat['Silhouette'].idxmax(), 'K'])

    kmeans = KMeans(n_clusters=k_opt, init='k-means++', random_state=42, n_init=100, max_iter=1000)
    rfm['Cluster'] = kmeans.fit_predict(X_km)
    sil = silhouette_score(X_km, rfm['Cluster'])

    prof = rfm.groupby('Cluster')[FEATS_KMEANS].mean()
    prof['score'] = sum(prof[f].rank(ascending=(f != 'Recency')) for f in FEATS_KMEANS)
    prof['Peringkat'] = prof['score'].rank(ascending=False, method='first').astype(int)
    nama_klaster = {c: f"Kelompok {chr(64 + r)}" for c, r in prof['Peringkat'].items()}

    def deskripsi(c):
        bagian = []
        for f in FEATS_KMEANS:
            r = prof[f].rank(ascending=(f == 'Recency'), method='min')[c]
            if f == 'Recency': t = 'paling baru' if r == 1 else ('paling lama' if r == len(prof) else 'menengah')
            else: t = 'paling tinggi' if r == 1 else ('paling rendah' if r == len(prof) else 'menengah')
            bagian.append(f"{f} rata-rata {t}")
        return ", ".join(bagian)

    rfm['Segment_Cluster'] = rfm['Cluster'].map(nama_klaster)
    rfm['Peringkat_Cluster'] = rfm['Cluster'].map(prof['Peringkat'])
    rfm['Karakteristik_Cluster'] = rfm['Cluster'].map({c: deskripsi(c) for c in prof.index})

    jarak = kmeans.transform(X_km)
    rfm['Silhouette_Produk'] = silhouette_samples(X_km, rfm['Cluster']).round(3)
    fmt = lambda x: f"{x:,.0f}".replace(",", ".")

    def alasan(i):
        c = rfm.loc[i, 'Cluster']
        d_own = jarak[i, c]
        lain = [k for k in range(k_opt) if k != c]
        d_lain = jarak[i, lain]
        c_lain = lain[int(np.argmin(d_lain))]
        rasio = d_lain.min() / d_own if d_own > 0 else np.inf
        yakin = 'tinggi' if rasio >= 2 else ('sedang' if rasio >= 1.3 else 'batas (dekat klaster lain)')
        nilai = "; ".join(f"{f} {fmt(rfm.loc[i, f])} (rata-rata klaster {fmt(prof.loc[c, f])})" for f in FEATS_KMEANS)
        return (f"{nilai}. Jarak ke pusat {nama_klaster[c]} = {d_own:.2f}; klaster terdekat lain "
                f"({nama_klaster[c_lain]}) = {d_lain.min():.2f}. Keyakinan: {yakin}.")
    rfm['Alasan_Klaster'] = [alasan(i) for i in rfm.index]

    profil_klaster = rfm.groupby(['Cluster', 'Segment_Cluster', 'Peringkat_Cluster', 'Karakteristik_Cluster']).agg(
        Jumlah_Produk=('ITEM', 'count'), Recency=('Recency', 'mean'), Recency_Median=('Recency', 'median'),
        Frequency=('Frequency', 'mean'), Frequency_Median=('Frequency', 'median'),
        Monetary=('Monetary', 'mean'), Monetary_Median=('Monetary', 'median'),
        Monetary_Min=('Monetary', 'min'), Monetary_Max=('Monetary', 'max'),
        Total_QTY=('Total_QTY', 'mean'), Avg_Disc=('Avg_Disc', 'mean')
    ).round(2).reset_index().sort_values('Peringkat_Cluster')

    rfm['Zscore_Monetary'] = rfm.groupby('Cluster')['Monetary'].transform(lambda x: (x - x.mean()) / x.std(ddof=0) if x.std(ddof=0) > 0 else 0)
    rfm['Is_Outlier'] = rfm['Zscore_Monetary'].abs() > 2

    evaluasi_kmeans = pd.DataFrame({
        'Metrik': ['Silhouette Score', 'Davies-Bouldin Index', 'Calinski-Harabasz', 'Inertia'],
        'Nilai': [sil, davies_bouldin_score(X_km, rfm['Cluster']), calinski_harabasz_score(X_km, rfm['Cluster']), kmeans.inertia_],
        'Kriteria': ['> 0,5 = baik', '< 1,0 = baik', 'lebih tinggi lebih baik', 'lebih rendah lebih baik']})

    baris_ari = []
    for buang in FEATS_KMEANS:
        sisa = [f for f in FEATS_KMEANS if f != buang]
        lb = KMeans(n_clusters=k_opt, init='k-means++', random_state=42, n_init=50, max_iter=1000).fit_predict(skala(sisa))
        baris_ari.append({'Fitur dibuang': buang, 'ARI terhadap klaster asli': round(adjusted_rand_score(rfm['Cluster'], lb), 3)})
    pengaruh_fitur = pd.DataFrame(baris_ari)

    pohon = DecisionTreeClassifier(max_depth=3, min_samples_leaf=3, random_state=42)
    pohon.fit(rfm[FEATS_KMEANS], rfm['Segment_Cluster'])
    akurasi_aturan = pohon.score(rfm[FEATS_KMEANS], rfm['Segment_Cluster'])
    aturan_teks = export_text(pohon, feature_names=FEATS_KMEANS)

    basket = (df.groupby(['NO_INVOICE', 'ITEM'])['QTY'].sum().unstack(fill_value=0).astype(bool))
    frequent_itemsets = apriori(basket, min_support=MIN_SUPPORT, use_colnames=True, max_len=3)
    rules = pd.DataFrame()
    if not frequent_itemsets.empty:
        try:
            rules_all = association_rules(frequent_itemsets, metric='lift', min_threshold=MIN_LIFT)
            rules = rules_all[rules_all['confidence'] >= MIN_CONFIDENCE].sort_values('lift', ascending=False)
        except Exception: rules = pd.DataFrame()
    rapi = lambda s: ', '.join(sorted(s))
    rules_rapi = rules.copy()
    if not rules_rapi.empty:
        rules_rapi['antecedents'] = rules_rapi['antecedents'].apply(rapi)
        rules_rapi['consequents'] = rules_rapi['consequents'].apply(rapi)
    evaluasi_apriori = pd.DataFrame({
        'Metrik': ['Frequent itemsets', 'Total rules', 'Rata-rata lift', 'Lift maksimum', 'Rata-rata confidence'],
        'Nilai': [len(frequent_itemsets), len(rules), rules['lift'].mean() if not rules.empty else 0, rules['lift'].max() if not rules.empty else 0, rules['confidence'].mean() if not rules.empty else 0]})

    tren_bulanan = df.groupby('BULAN')['HARGA_JUAL'].sum().reset_index().rename(columns={'BULAN': 'Bulan', 'HARGA_JUAL': 'Revenue'})
    bulanan = df.groupby('BULAN')['HARGA_JUAL'].sum()
    insight = {
        "bulan_terbaik": bulanan.idxmax() if not bulanan.empty else "-",
        "bulan_terendah": bulanan.idxmin() if not bulanan.empty else "-",
        "champion_count": int((rfm['Segment_RFM'] == 'Champion').sum()),
        "outlier_count": int(rfm['Is_Outlier'].sum()),
        "top_produk": rfm.sort_values('Monetary', ascending=False).iloc[0]['ITEM'] if len(rfm) else "-",
    }
    top5_produk = df.groupby('ITEM')['HARGA_JUAL'].sum().nlargest(5).reset_index()

    return {
        "error": None, "funnel": funnel, "jumlah_baris": len(df), "jumlah_produk": rfm['ITEM'].nunique(),
        "jumlah_invoice": df['NO_INVOICE'].nunique(), "jumlah_customer": df['NAMA_CUSTOMER'].nunique(),
        "revenue": float(df['HARGA_JUAL'].sum()), "rfm": rfm, "interval_rfm": interval_rfm,
        "k_optimal": k_opt, "silhouette": sil, "eval_k": eval_k, "evaluasi_kmeans": evaluasi_kmeans,
        "profil_klaster": profil_klaster, "pengaruh_fitur": pengaruh_fitur, "aturan_teks": aturan_teks,
        "akurasi_aturan": akurasi_aturan, "jumlah_rules": len(rules), "rules": rules, "rules_rapi": rules_rapi,
        "evaluasi_apriori": evaluasi_apriori, "tren_bulanan": tren_bulanan, "insight": insight,
        "top5_produk": top5_produk, "crosstab": pd.crosstab(rfm['Segment_RFM'], rfm['Segment_Cluster']), "df_bersih": df,
    }


def jalankan_pipeline_customer_baru(df_upload, df_bersih=None):
    if df_bersih is None:
        df, info = _bersihkan_data_mentah(df_upload)
        if df is None: return info
    else: df = df_bersih
    snapshot = df['TANGGAL'].max() + pd.Timedelta(days=1)
    rfm_cust = df.groupby('NAMA_CUSTOMER').agg(
        Recency=('TANGGAL', lambda x: (snapshot - x.max()).days),
        Frequency=('NO_INVOICE', 'nunique'), Monetary=('HARGA_JUAL', 'sum'),
    ).reset_index()
    if len(rfm_cust) < 4: return {"error": "Jumlah customer unik terlalu sedikit."}
    rfm_cust = hitung_skor_rfm(rfm_cust)
    rfm_cust['Segment_Customer'] = rfm_cust['RFM_Score'].apply(rfm_segment)
    interval = pd.concat([tabel_interval(rfm_cust, 'Recency', False, 'hari'),
                          tabel_interval(rfm_cust, 'Frequency', True, 'invoice'),
                          tabel_interval(rfm_cust, 'Monetary', True, 'Rp')], ignore_index=True)
    kar = rfm_cust.groupby('Segment_Customer').agg(
        Jumlah_Customer=('NAMA_CUSTOMER', 'count'), Recency=('Recency', 'mean'),
        Frequency=('Frequency', 'mean'), Monetary=('Monetary', 'mean')).round(2)
    kar = kar.reindex([s for s in URUTAN_SEGMEN if s in kar.index])
    return {"error": None, "jumlah_customer": rfm_cust['NAMA_CUSTOMER'].nunique(),
            "rfm_customer": rfm_cust, "interval": interval, "karakteristik": kar}


# ════════════════════════════════════════════════════════════════
# BAGIAN 3 — KONFIGURASI HALAMAN & NAVIGASI SIDEBAR
# ════════════════════════════════════════════════════════════════

st.set_page_config(page_title="Dashboard PT Duta Buana Perkasa", page_icon="🟠",
                   layout="wide", initial_sidebar_state="expanded")
apply_custom_theme()

MENU = [
    "Ringkasan",
    "Segmentasi Produk",
    "Segmentasi Customer",
    "Pola Beli",
    "Product Recommender",
    "Simulasi Bundling",
    "Peta Korelasi",
    "Kalkulator Keranjang",
    "Upload Data",
]

if "halaman_aktif" not in st.session_state:
    st.session_state.halaman_aktif = MENU[0]

with st.sidebar:
    st.markdown(
        """
        <div style="padding: 4px 4px 24px 4px;">
            <div style="display:flex; align-items:center; gap:12px;">
                <div style="width:36px; height:36px; border-radius:10px; background:#111114;
                            display:flex; align-items:center; justify-content:center;
                            color:#fff; font-weight:800; font-size:16px;">D</div>
                <div>
                    <div style="font-size:13px; font-weight:700; letter-spacing:-0.2px; color:#111114;">Duta Buana Perkasa</div>
                    <div style="font-size:11px; color:#6B6B73;">Analisis Penjualan</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True
    )
    for item in MENU:
        aktif = (item == st.session_state.halaman_aktif)
        if st.button(item, key=f"nav_{item}", type="primary" if aktif else "secondary", **LEBAR):
            st.session_state.halaman_aktif = item
            st.rerun()

halaman = st.session_state.halaman_aktif

with st.sidebar:
    _t = _versi_data()
    if _t:
        st.caption("Data: " + time.strftime("%d-%m-%Y %H:%M", time.localtime(_t)))
    if st.checkbox("Diagnostik data", key="diag_data"):
        try:
            _seg = pd.read_excel(DATA_PATH, sheet_name="Segment_Summary")
            st.caption("Segmen: " + ", ".join(f"{a} {int(b)}" for a, b in zip(_seg["Segment_RFM"], _seg["Jumlah_Produk"])))
        except Exception as _e:
            st.caption(f"Gagal: {_e}")


# ════════════════════════════════════════════════════════════════
# BAGIAN 4 — HALAMAN: RINGKASAN
# ════════════════════════════════════════════════════════════════

TAB_PRODUK = ["🏷️ RFM Analysis", "🔷 K-Means Clustering", "🔄 Validasi Silang", "⚠️ Deteksi Outlier"]

def halaman_ringkasan():
    render_brand_header()
    render_hero_banner()
    data = load_data(_versi_data())
    rfm = data["rfm"]; transaksi = data["transaksi"]
    tampilkan_peringatan_data(data)

    # 1. KPI (Garis 4 Kolom)
    st.markdown("### Key Performance Indicator (KPI) Utama")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Revenue", format_rupiah(data['kpi']['revenue']))
    col2.metric("Total Invoice", _id(data['kpi']['invoice']))
    col3.metric("Total Produk", data['kpi']['produk'])
    col4.metric("Total Customer", data['kpi']['customer'])

    st.markdown('<hr>', unsafe_allow_html=True)

    # 2. Insight (Garis 2 Kolom)
    st.markdown("### Insight Otomatis")
    bulanan = transaksi.groupby("BULAN")["HARGA_JUAL"].sum()
    champion_count = int((rfm["Segment_RFM"] == "Champion").sum())
    
    col_ins1, col_ins2 = st.columns(2)
    with col_ins1:
        kartu_insight(f"Bulan penjualan tertinggi: <b>{nama_bulan_id(bulanan.idxmax())}</b> ({format_rupiah(bulanan.max())})", ikon="up")
        kartu_insight(f"<b>{champion_count} produk</b> masuk segmen <b>Champion</b> (RFM Score >= 13)", ikon="flag")
    with col_ins2:
        kartu_insight(f"Bulan penjualan terendah: <b>{nama_bulan_id(bulanan.idxmin())}</b> ({format_rupiah(bulanan.min())})", ikon="down")
        if "Peringkat_Cluster" in rfm.columns:
            terbaik = rfm[rfm["Peringkat_Cluster"] == 1]
            if not terbaik.empty:
                kartu_insight(f"<b>{len(terbaik)} produk</b> masuk <b>{terbaik['Segment_Cluster'].iloc[0]}</b> (K-Means)", ikon="flag")

    st.markdown("<br>", unsafe_allow_html=True)
    b1, b2, _ = st.columns([1, 1, 2])
    if b1.button("Lihat RFM →", key="ke_rfm"):
        st.session_state.tab_produk_tujuan = TAB_PRODUK[0]
        st.session_state.halaman_aktif = "Segmentasi Produk"; st.rerun()
    if b2.button("Lihat K-Means →", key="ke_kmeans"):
        st.session_state.tab_produk_tujuan = TAB_PRODUK[1]
        st.session_state.halaman_aktif = "Segmentasi Produk"; st.rerun()

    st.markdown('<hr>', unsafe_allow_html=True)

    # 3. Grafik Utama (Garis 2 Kolom 50/50)
    st.markdown("### Ringkasan Penjualan")
    col_g1, col_g2 = st.columns(2)
    with col_g1:
        st.markdown("**Tren Revenue Bulanan**")
        tren_plot = data["tren"].copy()
        tren_plot["Revenue (Rp Juta)"] = tren_plot["Revenue"] / 1e6
        fig_tren = px.line(tren_plot, x="Bulan", y="Revenue (Rp Juta)", markers=True, color_discrete_sequence=["#111114"])
        st.plotly_chart(tema_plotly(fig_tren), **LEBAR)
    with col_g2:
        st.markdown("**Distribusi Segmen RFM Produk**")
        st.plotly_chart(donat(data["segment_summary"], "Segment_RFM", "Jumlah_Produk", WARNA_SEGMEN, URUTAN_SEGMEN), **LEBAR)

    st.markdown('<hr>', unsafe_allow_html=True)

    # 4. Perkiraan & Top 5 (Garis 2 Kolom 50/50)
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        st.markdown("**Perkiraan Revenue Bulan Depan**")
        tren_data = data["tren"].copy()
        if len(tren_data) >= 3:
            tiga = tren_data.tail(3)['Revenue'].values
            pertumbuhan = [(tiga[i] - tiga[i-1]) / tiga[i-1] for i in range(1, len(tiga)) if tiga[i-1] > 0]
            rata = sum(pertumbuhan) / len(pertumbuhan) if pertumbuhan else 0
            revenue_terakhir = tren_data.iloc[-1]['Revenue']
            perkiraan = revenue_terakhir * (1 + rata)
            
            st.metric("Perkiraan Bulan Depan", format_rupiah(perkiraan), f"{rata*100:+.1f}%")
            st.caption("Dihitung dari rata-rata pertumbuhan 3 bulan terakhir. Indikatif.")
        else:
            st.info("Data historis belum cukup untuk prediksi.")
            
    with col_f2:
        st.markdown("**Top 5 Produk (Revenue)**")
        top5 = transaksi.groupby("ITEM")["HARGA_JUAL"].sum().nlargest(5).reset_index()
        top5["Revenue (Rp Juta)"] = top5["HARGA_JUAL"] / 1e6
        fig_bar = px.bar(top5, x="Revenue (Rp Juta)", y="ITEM", orientation="h", color_discrete_sequence=["#111114"])
        fig_bar.update_layout(yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(tema_plotly(fig_bar), **LEBAR)

    st.markdown('<hr>', unsafe_allow_html=True)

    # 5. Tren Tanggal & Gajian
    st.markdown("### Analisis Waktu Penjualan")
    tp = transaksi.copy()
    tp['TANGGAL'] = pd.to_datetime(tp['TANGGAL'])
    tp['HARI'] = tp['TANGGAL'].dt.day
    
    tren_tanggal = tp.groupby('HARI')['HARGA_JUAL'].sum().reset_index(name='Total_Revenue')
    tren_tanggal['Nilai_Juta'] = tren_tanggal['Total_Revenue'] / 1e6
    
    fig_tgl = px.line(tren_tanggal, x='HARI', y='Nilai_Juta', markers=True, color_discrete_sequence=["#111114"])
    fig_tgl.update_layout(xaxis=dict(tickmode='linear', dtick=1), title="Tren Revenue Berdasarkan Tanggal (1-31)")
    st.plotly_chart(tema_plotly(fig_tgl), **LEBAR)

    if st.button("Deteksi Pola Gajian", type="primary"):
        awal = tp['TANGGAL'].min().to_period('M').start_time
        akhir = tp['TANGGAL'].max().to_period('M').end_time.normalize()
        kal = pd.date_range(awal, akhir, freq='D')
        
        harian = tp.groupby(tp['TANGGAL'].dt.normalize())['HARGA_JUAL'].sum().reindex(kal, fill_value=0)
        dfh = harian.rename('Revenue').to_frame()
        
        P_G, P_N = "Gajian (25-5)", "Normal (6-24)"
        dfh['PERIODE'] = np.where((dfh.index.day >= 25) | (dfh.index.day <= 5), P_G, P_N)
        
        g = dfh.loc[dfh['PERIODE'] == P_G, 'Revenue']; n = dfh.loc[dfh['PERIODE'] == P_N, 'Revenue']
        nilai_g, nilai_n = g.mean(), n.mean()
        selisih = ((nilai_g - nilai_n) / nilai_n * 100) if nilai_n else 0
        
        c1, c2, c3 = st.columns(3)
        c1.metric(f"Rata-rata Gajian", format_rupiah(nilai_g))
        c2.metric(f"Rata-rata Normal", format_rupiah(nilai_n))
        c3.metric("Selisih", f"{selisih:+.1f}%")
        
        if selisih > 5:
            st.success(f"Penjualan pada periode gajian **{selisih:.1f}% lebih tinggi**. Disarankan menambah stok produk terlaris.")
        elif selisih < -5:
            st.info(f"Penjualan pada periode gajian justru **{abs(selisih):.1f}% lebih rendah**. Pembelian lebih fluktuatif di luar periode gajian.")
        else:
            st.info("Tidak ada perbedaan signifikan antara periode gajian dan normal.")
