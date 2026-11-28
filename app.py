"""
Dashboard Analisis Penjualan PT Duta Buana Perkasa
====================================================
Tema: Clean White, Futuristic Red Accent, Grid Layout.
Logika pipeline 100% LENGKAP dan TIDAK diubah.
"""

import os
import re
import time
import base64
import io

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
# BAGIAN 1 — STYLING CLEAN WHITE & RED ACCENT
# ════════════════════════════════════════════════════════════════

URUTAN_SEGMEN = ['Champion', 'High Performer', 'Growing', 'At Risk', 'Dormant']
WARNA_SEGMEN = {'Champion': '#EF4444', 'High Performer': '#F59E0B', 'Growing': '#3B82F6',
                'At Risk': '#8B5CF6', 'Dormant': '#9CA3AF'}
WARNA_KLASTER = {'Kelompok A': '#EF4444', 'Kelompok B': '#F59E0B', 'Kelompok C': '#3B82F6',
                 'Kelompok D': '#8B5CF6', 'Kelompok E': '#EC4899', 'Kelompok F': '#06B6D4',
                 'Kelompok G': '#F97316', 'Kelompok H': '#84CC16', 'Kelompok I': '#6366F1'}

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
        
        .stApp { background: #F8FAFC; }
        #MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
        [data-testid="stSidebarCollapseButton"], [data-testid="collapsedControl"],
        button[kind="header"], [data-testid="stSidebarNav"] { display: none !important; }

        .block-container {
            padding-top: 2rem !important;
            padding-bottom: 2rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
            max-width: 1400px;
        }

        /* ── Tipografi ── */
        h1, h2, h3, h4, h5, h6,
        .stMarkdown h1, .stMarkdown h2, .stMarkdown h3,
        .stMarkdown h4, .stMarkdown h5, .stMarkdown h6,
        [data-testid="stHeading"], [data-testid="stSubheader"] {
            color: #0F172A !important;
            font-weight: 700 !important;
            letter-spacing: -0.4px;
        }
        h1 { font-size: 28px !important; }
        .stMarkdown p, .stMarkdown li, .stMarkdown span { color: #475569; }

        /* ── CARD FRAMING (Kunci Desain) ── */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF !important;
            border: 1px solid #F1F5F9 !important;
            border-radius: 20px !important;
            padding: 1.5rem !important;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.02), 0 2px 4px -1px rgba(0, 0, 0, 0.02) !important;
            transition: all 0.3s ease !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]:hover {
            box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.05), 0 4px 6px -2px rgba(0, 0, 0, 0.025) !important;
            border-color: #E2E8F0 !important;
        }

        /* ── KPI CARD ── */
        [data-testid="stMetric"] {
            background-color: transparent;
            border: none;
            padding: 0;
            box-shadow: none;
        }
        [data-testid="stMetricLabel"] {
            color: #64748B !important;
            font-weight: 500 !important;
            font-size: 13px !important;
        }
        [data-testid="stMetricValue"] {
            color: #0F172A !important;
            font-weight: 700 !important;
            font-size: 24px !important;
            letter-spacing: -0.5px;
        }

        /* ── Sidebar ── */
        section[data-testid="stSidebar"] {
            background: #FFFFFF !important;
            border-right: 1px solid #F1F5F9;
            min-width: 240px !important;
            max-width: 240px !important;
        }
        section[data-testid="stSidebar"] > div:first-child { padding: 1.5rem 1rem !important; }
        section[data-testid="stSidebar"] * { color: #475569 !important; }
        section[data-testid="stSidebar"] .stButton { margin: 0 0 4px 0 !important; }
        section[data-testid="stSidebar"] .stButton > button {
            background: transparent !important;
            color: #475569 !important;
            border: none !important;
            border-radius: 10px !important;
            text-align: left !important;
            justify-content: flex-start !important;
            font-weight: 500 !important;
            font-size: 13px !important;
            padding: 10px 14px !important;
            width: 100%;
            transition: all 0.2s ease !important;
        }
        section[data-testid="stSidebar"] .stButton > button:hover {
            background: #F8FAFC !important;
            color: #0F172A !important;
        }
        section[data-testid="stSidebar"] .stButton > button[kind="primary"],
        section[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"] {
            background: #EF4444 !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            box-shadow: 0 4px 12px rgba(239, 68, 68, 0.2);
        }
        section[data-testid="stSidebar"] .stButton > button[kind="primary"] *,
        section[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"] * {
            color: #FFFFFF !important;
        }

        /* ── Tombol Umum ── */
        .stButton > button {
            background: #EF4444;
            color: #FFFFFF;
            border-radius: 10px;
            border: none;
            font-weight: 600;
            font-size: 13px;
            padding: 10px 20px;
            transition: all 0.2s ease;
        }
        .stButton > button:hover {
            background: #DC2626;
            transform: translateY(-1px);
            box-shadow: 0 4px 12px rgba(239, 68, 68, 0.3);
        }

        /* ── Tabs ── */
        div[data-baseweb="tab-list"] {
            gap: 24px;
            border-bottom: 1px solid #F1F5F9;
            padding-bottom: 0;
        }
        div[data-baseweb="tab-list"] button {
            background: transparent !important;
            border: none !important;
            border-bottom: 2px solid transparent !important;
            border-radius: 0 !important;
            padding: 10px 0 !important;
            font-weight: 500 !important;
            font-size: 14px !important;
            color: #64748B !important;
        }
        div[data-baseweb="tab-list"] button:hover {
            color: #0F172A !important;
        }
        div[data-baseweb="tab-list"] button[aria-selected="true"] {
            color: #EF4444 !important;
            border-bottom: 2px solid #EF4444 !important;
            font-weight: 600 !important;
        }

        /* ── DataFrame & Dropdown ── */
        [data-testid="stDataFrame"] {
            border: 1px solid #F1F5F9;
            border-radius: 12px;
            overflow: hidden;
            background: #FFFFFF;
        }
        [data-baseweb="select"] > div {
            background: #FFFFFF !important;
            border: 1px solid #E2E8F0 !important;
            border-radius: 10px !important;
            box-shadow: 0 1px 2px rgba(0,0,0,0.02);
        }
        [data-baseweb="select"] span { color: #0F172A !important; }
        [data-baseweb="select"] svg { fill: #64748B !important; }
        div[data-baseweb="popover"] {
            background: #FFFFFF !important;
            border-radius: 12px !important;
            border: 1px solid #E2E8F0 !important;
            box-shadow: 0 10px 25px rgba(0,0,0,0.05) !important;
        }
        li[role="option"] { background: #FFFFFF !important; color: #0F172A !important; padding: 10px 16px !important; }
        li[role="option"]:hover { background: #F8FAFC !important; }

        /* ── Slider ── */
        [data-testid="stSlider"] [role="slider"] { background: #EF4444 !important; }
        .stSlider [data-baseweb="slider"] > div > div { background: #EF4444 !important; }

        /* ── Brand Header & Hero ── */
        .brand-header { display: flex; align-items: center; gap: 12px; margin-bottom: 24px; }
        .brand-header .logo-box {
            width: 36px; height: 36px; border-radius: 8px; background: #EF4444;
            display: flex; align-items: center; justify-content: center;
            color: #FFFFFF; font-weight: 700; font-size: 16px;
        }
        .brand-header .brand-text h2 { margin: 0; color: #0F172A; font-size: 18px; font-weight: 700; }
        
        .hero-banner {
            position: relative; border-radius: 20px; overflow: hidden;
            margin-bottom: 24px; height: 180px;
            background: linear-gradient(135deg, #EF4444 0%, #991B1B 100%);
            display: flex; align-items: center; padding: 0 40px;
            box-shadow: 0 10px 25px -5px rgba(239, 68, 68, 0.3);
        }
        .hero-content h1 { color: #FFFFFF !important; font-size: 32px; margin: 0 0 8px 0; font-weight: 800; }
        .hero-content p { color: #FEE2E2; font-size: 14px; margin: 0; font-weight: 500; }
        
        hr { border: none; border-top: 1px solid #F1F5F9; margin: 24px 0; }
        
        .info-box {
            background: #F8FAFC; border: 1px solid #F1F5F9; border-left: 4px solid #EF4444;
            border-radius: 10px; padding: 16px 20px; margin: 16px 0;
            font-size: 13px; color: #0F172A; line-height: 1.6;
        }
        .kartu-insight {
            background: #F8FAFC; border: 1px solid #F1F5F9; border-radius: 12px;
            padding: 16px 20px; margin-bottom: 12px; display: flex; align-items: flex-start; gap: 12px;
            font-size: 13px; color: #0F172A; line-height: 1.5;
        }
        .kartu-insight .ikon { font-size: 18px; }
        </style>
        """,
        unsafe_allow_html=True
    )


def render_brand_header():
    st.markdown(
        """
        <div class="brand-header">
            <div class="logo-box">D</div>
            <div class="brand-text"><h2>PT Duta Buana Perkasa</h2></div>
        </div>
        """, unsafe_allow_html=True
    )


def render_hero_banner():
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-content">
                <h1>Dashboard Analisis</h1>
                <p>Pantau performa penjualan, segmentasi pelanggan, dan pola pembelian secara real-time.</p>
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
        font=dict(family="Inter, sans-serif", color="#0F172A", size=12),
        title=dict(text=judul, font=dict(size=14, color="#0F172A", family="Inter")) if judul else None,
        margin=dict(t=30 if judul else 10, b=20, l=10, r=10),
        colorway=["#EF4444", "#F59E0B", "#3B82F6", "#8B5CF6", "#EC4899", "#06B6D4"],
        xaxis=dict(gridcolor="#F1F5F9", linecolor="#E2E8F0", zeroline=False, showgrid=False),
        yaxis=dict(gridcolor="#F1F5F9", linecolor="#E2E8F0", zeroline=False),
        separators=",.",
    )
    return fig


def donat(df_in, nama, nilai, peta, urutan=None):
    fig = px.pie(df_in, names=nama, values=nilai, hole=0.7, color=nama,
                 color_discrete_map=peta, category_orders={nama: urutan} if urutan else None)
    fig.update_traces(textinfo="percent", textposition="inside", sort=False,
                      textfont=dict(family="Inter", size=12, color="#FFFFFF"),
                      marker=dict(line=dict(color="#FFFFFF", width=2)))
    fig.update_layout(showlegend=True, legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5))
    return tema_plotly(fig)


def bar_warna(df_idx, kolom, judul, peta):
    d = df_idx.reset_index()
    nama = d.columns[0]
    if kolom == 'Monetary':
        d[kolom] = d[kolom] / 1e6
        judul = judul + " (Rp juta)"
    fig = px.bar(d, x=nama, y=kolom, color=nama, color_discrete_map=peta, title=judul)
    fig.update_layout(showlegend=False, xaxis_title=None,
                      title=dict(font=dict(size=13, family="Inter", color="#0F172A")))
    return tema_plotly(fig)


def kartu_insight(teks_html: str, ikon: str = "info"):
    peta_ikon = {"up": "📈", "down": "📉", "person": "👤", "flag": "🚩", "info": "💡"}
    simbol = peta_ikon.get(ikon, "💡")
    st.markdown(f'<div class="kartu-insight"><span class="ikon">{simbol}</span><span>{teks_html}</span></div>',
                unsafe_allow_html=True)


def info_box(teks_html: str):
    st.markdown(f'<div class="info-box">ℹ️ {teks_html}</div>', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════
# BAGIAN 2 — PIPELINE DATA (100% TETAP SAMA)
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
    n_tgl_salah = int(df['TANGGAL'].isna().sum())
    df = df.dropna(subset=['TANGGAL'])
    df['QTY'] = pd.to_numeric(df['QTY'], errors='coerce')
    df['HARGA_JUAL'] = pd.to_numeric(df['HARGA_JUAL'], errors='coerce')
    df['DISKON_PCT'] = pd.to_numeric(df['DISKON_PCT'], errors='coerce').fillna(0)
    df = df.dropna(subset=['QTY', 'HARGA_JUAL'])
    n_sebelum_nonpositif = len(df)
    df = df[(df['QTY'] > 0) & (df['HARGA_JUAL'] > 0)]
    n_nonpositif = n_sebelum_nonpositif - len(df)
    for k in ['NO_INVOICE', 'ITEM', 'NO_CUSTOMER', 'NAMA_CUSTOMER']:
        df[k] = df[k].astype(str).str.strip()
    df['BULAN'] = df['TANGGAL'].dt.strftime('%Y-%m')
    df = df.reset_index(drop=True)

    laporan = {
        "baris_awal": n_awal, "baris_akhir": len(df),
        "missing_dibuang": int(n_missing_dropped), "duplikat_dibuang": int(n_dup_dropped),
        "tanggal_salah": n_tgl_salah, "qty_harga_nonpositif": int(n_nonpositif),
        "setelah_missing": n_setelah_missing,
    }
    return df, laporan


def _hitung_rfm(df, kolom_id, kolom_info=None):
    tgl_ref = df['TANGGAL'].max() + pd.Timedelta(days=1)
    agg = {'Recency': ('TANGGAL', lambda x: (tgl_ref - x.max()).days),
           'Frequency': ('NO_INVOICE', 'nunique'),
           'Monetary': ('HARGA_JUAL', 'sum')}
    if kolom_info:
        agg[kolom_info] = (kolom_info, 'first')
    rfm = df.groupby(kolom_id).agg(**agg).reset_index()
    if len(rfm) < 5:
        raise ValueError(f"Data {kolom_id} terlalu sedikit ({len(rfm)}) untuk skor kuintil.")
    rfm = hitung_skor_rfm(rfm)
    rfm['Segment_RFM'] = rfm['RFM_Score'].apply(rfm_segment)
    return rfm


def _alasan_klaster(rfm, feats):
    med = rfm[feats].median()
    def f(r):
        return ", ".join([
            "terjual baru-baru ini" if r['Recency'] <= med['Recency'] else "sudah lama tidak terjual",
            "sering muncul di invoice" if r['Frequency'] >= med['Frequency'] else "jarang muncul di invoice",
            "nilai penjualan tinggi" if r['Monetary'] >= med['Monetary'] else "nilai penjualan rendah"])
    return rfm.apply(f, axis=1)


def hitung_klaster(rfm, feats=FEATS_KMEANS):
    rfm = rfm.copy()
    n = len(rfm)
    X = rfm[feats].astype(float)
    qt = QuantileTransformer(n_quantiles=min(200, n), output_distribution='normal', random_state=42)
    Xs = qt.fit_transform(X)

    kmax = min(6, n - 1)
    terbaik, skor_terbaik = None, -1
    for k in range(2, kmax + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xs)
        s = silhouette_score(Xs, km.labels_)
        if s > skor_terbaik:
            terbaik, skor_terbaik = km, s
    rfm['Cluster'] = terbaik.labels_

    urut = rfm.groupby('Cluster')['RFM_Score'].mean().sort_values(ascending=False).index
    peta = {c: f"Kelompok {chr(65 + i)}" for i, c in enumerate(urut)}
    rfm['Segment_Cluster'] = rfm['Cluster'].map(peta)
    rfm['Peringkat_Cluster'] = rfm['Segment_Cluster'].map(lambda s: ord(s[-1]) - 64)
    rfm['Alasan_Klaster'] = _alasan_klaster(rfm, feats)

    profil = rfm.groupby('Segment_Cluster').agg(
        Jumlah=('Segment_Cluster', 'size'),
        Recency=('Recency', 'mean'), Frequency=('Frequency', 'mean'),
        Monetary=('Monetary', 'mean'), Monetary_Median=('Monetary', 'median'),
        Monetary_Min=('Monetary', 'min'), Monetary_Max=('Monetary', 'max')).round(1).reset_index()

    metrik = {
        'k_optimal': int(terbaik.n_clusters), 'silhouette': float(skor_terbaik),
        'davies_bouldin': float(davies_bouldin_score(Xs, terbaik.labels_)),
        'calinski': float(calinski_harabasz_score(Xs, terbaik.labels_)),
        'ari': float(adjusted_rand_score(rfm['Segment_RFM'], rfm['Segment_Cluster'])),
    }
    crosstab = (pd.crosstab(rfm['Segment_RFM'], rfm['Segment_Cluster'])
                .reindex([s for s in URUTAN_SEGMEN if s in set(rfm['Segment_RFM'])]))

    pohon = DecisionTreeClassifier(max_depth=3, random_state=42).fit(rfm[feats], rfm['Segment_Cluster'])
    aturan = pd.DataFrame({'Aturan': export_text(pohon, feature_names=feats).split("\n")})
    pengaruh = (pd.DataFrame({'Fitur': feats, 'Pengaruh': pohon.feature_importances_})
                .sort_values('Pengaruh', ascending=False))
    return rfm, profil, metrik, crosstab, aturan, pengaruh


def hitung_aturan_asosiasi(df):
    kolom = ['antecedents', 'consequents', 'support', 'confidence', 'lift']
    basket = df.groupby(['NO_INVOICE', 'ITEM'])['QTY'].sum().unstack(fill_value=0).gt(0)
    basket = basket[basket.sum().nlargest(150).index]
    fi = apriori(basket, min_support=MIN_SUPPORT, use_colnames=True, max_len=3)
    if fi.empty:
        return pd.DataFrame(columns=kolom)
    try:
        r = association_rules(fi, num_itemsets=len(basket), metric='lift', min_threshold=MIN_LIFT)
    except TypeError:
        r = association_rules(fi, metric='lift', min_threshold=MIN_LIFT)
    r = r[r['confidence'] >= MIN_CONFIDENCE].copy()
    r['antecedents'] = r['antecedents'].apply(lambda x: " + ".join(sorted(x)))
    r['consequents'] = r['consequents'].apply(lambda x: " + ".join(sorted(x)))
    return r[kolom].sort_values('lift', ascending=False).reset_index(drop=True)


def jalankan_pipeline(df):
    """Menjalankan seluruh pipeline dan mengembalikan dict {nama_sheet: DataFrame}."""
    rfm = _hitung_rfm(df, 'ITEM')
    rfm, profil, metrik, crosstab, aturan, pengaruh = hitung_klaster(rfm)
    rules = hitung_aturan_asosiasi(df)

    ringkas = (rfm.groupby('Segment_RFM').agg(Jumlah_Produk=('ITEM', 'count'), Monetary=('Monetary', 'mean'))
               .reindex([s for s in URUTAN_SEGMEN if s in set(rfm['Segment_RFM'])]).round(0).reset_index())
    tren = (df.groupby('BULAN')['HARGA_JUAL'].sum().reset_index()
            .rename(columns={'BULAN': 'Bulan', 'HARGA_JUAL': 'Revenue'}))

    hasil = {
        "Transaksi_Bersih": df, "RFM_Produk": rfm, "Segment_Summary": ringkas,
        "Cluster_Profile": profil, "Association_Rules": rules, "Tren_Bulanan": tren,
        "Crosstab_RFM_KMeans": crosstab, "Aturan_Klaster": aturan, "Pengaruh_Fitur": pengaruh,
        "Interval_RFM": pd.concat([tabel_interval(rfm, 'Recency', False, 'hari'),
                                   tabel_interval(rfm, 'Frequency', True, 'invoice'),
                                   tabel_interval(rfm, 'Monetary', True, 'Rp')], ignore_index=True),
    }
    try:
        cust = _hitung_rfm(df, 'NO_CUSTOMER', 'NAMA_CUSTOMER')
        cust, *_ = hitung_klaster(cust)
        hasil["RFM_Customer"] = cust
        hasil["Interval_RFM_Customer"] = pd.concat([
            tabel_interval(cust, 'Recency', False, 'hari'),
            tabel_interval(cust, 'Frequency', True, 'invoice'),
            tabel_interval(cust, 'Monetary', True, 'Rp')], ignore_index=True)
    except ValueError:
        pass

    hasil["KPI_Dashboard"] = pd.DataFrame({
        "Metric": ["Jumlah Produk", "Jumlah Invoice", "Jumlah Customer", "Revenue Total", "K Optimal",
                   "Silhouette Score", "Total Rules", "Max Lift"],
        "Value": [rfm['ITEM'].nunique(), df['NO_INVOICE'].nunique(), df['NO_CUSTOMER'].nunique(),
                  df['HARGA_JUAL'].sum(), metrik['k_optimal'], round(metrik['silhouette'], 4),
                  len(rules), float(rules['lift'].max()) if len(rules) else 0.0]})
    return hasil


def simpan_ke_excel(hasil, path=DATA_PATH):
    import shutil
    if os.path.exists(path):
        shutil.copy(path, path + ".bak")
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        for nama, d in hasil.items():
            d.to_excel(w, sheet_name=nama, index=(nama == "Crosstab_RFM_KMeans"))


# ════════════════════════════════════════════════════════════════
# BAGIAN 3 — KONFIGURASI HALAMAN & NAVIGASI
# ════════════════════════════════════════════════════════════════

st.set_page_config(page_title="Dashboard PT Duta Buana Perkasa", page_icon="🔴",
                   layout="wide", initial_sidebar_state="expanded")
apply_custom_theme()

MENU = ["Ringkasan", "Segmentasi Produk", "Segmentasi Customer", "Pola Beli",
        "Product Recommender", "Simulasi Bundling", "Peta Korelasi",
        "Kalkulator Keranjang", "Upload Data"]

if "halaman_aktif" not in st.session_state:
    st.session_state.halaman_aktif = MENU[0]

with st.sidebar:
    st.markdown(
        """
        <div style="padding: 8px 4px 24px 4px;">
            <div style="display:flex; align-items:center; gap:12px;">
                <div style="width:32px; height:32px; border-radius:8px; background:#EF4444;
                            display:flex; align-items:center; justify-content:center;
                            color:#fff; font-weight:800; font-size:14px;">D</div>
                <div style="font-size:14px; font-weight:700; color:#0F172A;">Duta Buana</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    for item in MENU:
        aktif = (item == st.session_state.halaman_aktif)
        if st.button(item, key=f"nav_{item}", type="primary" if aktif else "secondary", **LEBAR):
            st.session_state.halaman_aktif = item
            st.rerun()

halaman = st.session_state.halaman_aktif


def judul_halaman(teks, sub=None):
    render_brand_header()
    st.title(teks)
    if sub:
        st.caption(sub)


def _data():
    return load_data(_versi_data())


def _urut_segmen(rfm):
    return [s for s in URUTAN_SEGMEN if s in set(rfm["Segment_RFM"])]


# ════════════════════════════════════════════════════════════════
# BAGIAN 4 — RINGKASAN
# ════════════════════════════════════════════════════════════════

def halaman_ringkasan():
    render_brand_header()
    render_hero_banner()
    data = _data()
    rfm = data["rfm"]; transaksi = data["transaksi"]

    c1, c2, c3, c4 = st.columns(4)
    for kol, (lbl, val) in zip([c1, c2, c3, c4], [
            ("Total Revenue", format_rupiah(data['kpi']['revenue'])),
            ("Total Invoice", _id(data['kpi']['invoice'])),
            ("Total Produk", _id(data['kpi']['produk'])),
            ("Total Customer", _id(data['kpi']['customer']))]):
        with kol:
            with st.container(border=True):
                st.metric(lbl, val)

    st.markdown("<br>", unsafe_allow_html=True)
    col_main, col_side = st.columns([2, 1])
    with col_main:
        with st.container(border=True):
            st.markdown("### Tren Revenue Bulanan")
            t = data["tren"].copy()
            t["Revenue (Rp Juta)"] = t["Revenue"] / 1e6
            fig = px.line(t, x="Bulan", y="Revenue (Rp Juta)", markers=True,
                          color_discrete_sequence=["#EF4444"])
            fig.update_traces(line_width=3, fill='tozeroy', fillcolor='rgba(239,68,68,0.1)')
            st.plotly_chart(tema_plotly(fig), **LEBAR)
    with col_side:
        with st.container(border=True):
            st.markdown("### Sebaran Produk")
            fig = px.scatter(rfm, x="Frequency", y="Monetary", color="Segment_RFM",
                             color_discrete_map=WARNA_SEGMEN, hover_name="ITEM",
                             category_orders={"Segment_RFM": URUTAN_SEGMEN})
            fig.update_layout(showlegend=False)
            st.plotly_chart(tema_plotly(fig), **LEBAR)

    st.markdown("<br>", unsafe_allow_html=True)
    b1, b2, b3 = st.columns(3)
    with b1:
        with st.container(border=True):
            st.markdown("### Komposisi Segmen")
            ring = rfm.groupby("Segment_RFM").size().rename("Jumlah_Produk").reset_index()
            st.plotly_chart(donat(ring, "Segment_RFM", "Jumlah_Produk", WARNA_SEGMEN, URUTAN_SEGMEN), **LEBAR)
    with b2:
        with st.container(border=True):
            st.markdown("### Top 5 Produk (Revenue)")
            top5 = transaksi.groupby("ITEM")["HARGA_JUAL"].sum().nlargest(5).reset_index()
            top5["Revenue (Rp Juta)"] = top5["HARGA_JUAL"] / 1e6
            fig = px.bar(top5, x="ITEM", y="Revenue (Rp Juta)", color_discrete_sequence=["#3B82F6"])
            fig.update_layout(xaxis_title=None, yaxis_title=None)
            st.plotly_chart(tema_plotly(fig), **LEBAR)
    with b3:
        with st.container(border=True):
            st.markdown("### Sorotan")
            bulanan = transaksi.groupby("BULAN")["HARGA_JUAL"].sum()
            n_champ = int((rfm["Segment_RFM"] == "Champion").sum())
            st.markdown(f"**{format_rupiah(bulanan.max())}**")
            st.caption(f"Penjualan tertinggi di bulan {nama_bulan_id(bulanan.idxmax())}")
            st.markdown("<hr style='margin: 12px 0;'>", unsafe_allow_html=True)
            st.markdown(f"**{n_champ} Produk**")
            st.caption("Masuk segmen Champion (prioritas stok)")


# ════════════════════════════════════════════════════════════════
# BAGIAN 5 — SEGMENTASI PRODUK
# ════════════════════════════════════════════════════════════════

def _blok_rfm(rfm, label_entitas, kolom_nama):
    urut = _urut_segmen(rfm)
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("### Komposisi Segmen")
            ring = rfm.groupby("Segment_RFM").size().rename("Jumlah").reset_index()
            st.plotly_chart(donat(ring, "Segment_RFM", "Jumlah", WARNA_SEGMEN, urut), **LEBAR)
    with c2:
        with st.container(border=True):
            rata = (rfm.groupby("Segment_RFM")[["Monetary"]].mean().reindex(urut)
                    .rename_axis("Segment_RFM"))
            st.plotly_chart(bar_warna(rata, "Monetary", "Rata-rata Monetary", WARNA_SEGMEN), **LEBAR)

    with st.container(border=True):
        st.markdown("### Interval Skor RFM")
        iv = pd.concat([tabel_interval(rfm, 'Recency', False, 'hari'),
                        tabel_interval(rfm, 'Frequency', True, 'invoice'),
                        tabel_interval(rfm, 'Monetary', True, 'Rp')], ignore_index=True)
        tampilkan_interval(iv, f"Jumlah {label_entitas}")
        st.caption(teks_caption_interval())

    with st.container(border=True):
        st.markdown(f"### Daftar {label_entitas}")
        pilih = st.selectbox("Filter segmen", ["Semua"] + urut, key=f"flt_{label_entitas}")
        d = rfm if pilih == "Semua" else rfm[rfm["Segment_RFM"] == pilih]
        kol = [kolom_nama, "Recency", "Frequency", "Monetary", "RFM_Score", "Segment_RFM"]
        st.dataframe(format_tabel_rupiah(d[kol].sort_values("RFM_Score", ascending=False), ["Monetary"]),
                     hide_index=True, **LEBAR)


def _blok_klaster(data, rfm, kolom_nama, crosstab):
    if "Segment_Cluster" not in rfm.columns:
        info_box("Hasil K-Means belum tersedia pada data ini.")
        return
    k = data["kpi"]
    m1, m2, m3 = st.columns(3)
    with m1:
        with st.container(border=True): st.metric("Jumlah Klaster (K)", rfm["Segment_Cluster"].nunique())
    with m2:
        with st.container(border=True): st.metric("Silhouette (produk)", f"{k['silhouette']:.3f}".replace(".", ","))
    with m3:
        with st.container(border=True): st.metric("Jumlah Data", _id(len(rfm)))

    c1, c2 = st.columns([3, 2])
    with c1:
        with st.container(border=True):
            st.markdown("### Sebaran Klaster")
            fig = px.scatter(rfm, x="Frequency", y="Monetary", color="Segment_Cluster",
                             color_discrete_map=WARNA_KLASTER, hover_name=kolom_nama,
                             category_orders={"Segment_Cluster": sorted(rfm["Segment_Cluster"].unique())})
            st.plotly_chart(tema_plotly(fig), **LEBAR)
    with c2:
        with st.container(border=True):
            st.markdown("### Jumlah per Klaster")
            ring = rfm.groupby("Segment_Cluster").size().rename("Jumlah").reset_index()
            st.plotly_chart(donat(ring, "Segment_Cluster", "Jumlah", WARNA_KLASTER), **LEBAR)

    if crosstab is not None and not crosstab.empty:
        with st.container(border=True):
            st.markdown("### Kesesuaian Segmen RFM vs Klaster K-Means")
            st.dataframe(crosstab, **LEBAR)
            ks = kesesuaian_champion(rfm, crosstab)
            if ks:
                kl, total, selaras, pct = ks
                kartu_insight(f"<b>{selaras}</b> dari <b>{total}</b> Champion ({_id(pct, 1)}%) "
                              f"berada di klaster terbaik, <b>{kl}</b>.", "flag")


def halaman_segmentasi_produk():
    judul_halaman("Segmentasi Produk", "Segmentasi berbasis RFM dan klaster K-Means.")
    data = _data(); rfm = data["rfm"]
    tampilkan_peringatan_data(data)
    t1, t2, t3 = st.tabs(["Segmentasi RFM", "Klaster K-Means", "Aturan & Pengaruh Fitur"])
    with t1:
        _blok_rfm(rfm, "Produk", "ITEM")
    with t2:
        _blok_klaster(data, rfm, "ITEM", data["crosstab_rfm_km"])
        if "Segment_Cluster" in rfm.columns and not data["cluster_profile"].empty:
            with st.container(border=True):
                st.markdown("### Profil Klaster")
                st.dataframe(format_tabel_rupiah(data["cluster_profile"], KOLOM_RUPIAH_KLASTER),
                             hide_index=True, **LEBAR)
    with t3:
        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.markdown("### Aturan Pohon Keputusan")
                if data["aturan_klaster"].empty:
                    info_box("Aturan klaster belum tersedia.")
                else:
                    st.code("\n".join(data["aturan_klaster"].iloc[:, 0].astype(str)), language="text")
        with c2:
            with st.container(border=True):
                st.markdown("### Pengaruh Fitur")
                pf = data["pengaruh_fitur"]
                if pf.empty:
                    info_box("Data pengaruh fitur belum tersedia.")
                else:
                    fig = px.bar(pf, x=pf.columns[1], y=pf.columns[0], orientation="h",
                                 color_discrete_sequence=["#EF4444"])
                    fig.update_layout(yaxis_title=None, xaxis_title="Pengaruh")
                    st.plotly_chart(tema_plotly(fig), **LEBAR)


# ════════════════════════════════════════════════════════════════
# BAGIAN 6 — SEGMENTASI CUSTOMER
# ════════════════════════════════════════════════════════════════

def halaman_segmentasi_customer():
    judul_halaman("Segmentasi Customer", "Segmentasi pelanggan berdasarkan Recency, Frequency, Monetary.")
    data = _data(); rc = data["rfm_customer"]
    if rc.empty:
        info_box("Sheet <b>RFM_Customer</b> tidak ditemukan. Unggah ulang data lewat menu Upload Data.")
        return
    kolom_nama = "NAMA_CUSTOMER" if "NAMA_CUSTOMER" in rc.columns else rc.columns[0]
    t1, t2 = st.tabs(["Segmentasi RFM", "Klaster K-Means"])
    with t1:
        _blok_rfm(rc, "Customer", kolom_nama)
    with t2:
        _blok_klaster(data, rc, kolom_nama, None)


# ════════════════════════════════════════════════════════════════
# BAGIAN 7 — POLA BELI
# ════════════════════════════════════════════════════════════════

def halaman_pola_beli():
    judul_halaman("Pola Pembelian", "Aturan asosiasi (Apriori): produk apa yang sering dibeli bersamaan.")
    data = _data(); rules = data["rules"]
    if rules.empty:
        info_box("Belum ada aturan asosiasi yang memenuhi ambang batas.")
        return
    k = data["kpi"]
    m1, m2, m3 = st.columns(3)
    with m1:
        with st.container(border=True): st.metric("Total Aturan", _id(len(rules)))
    with m2:
        with st.container(border=True): st.metric("Lift Tertinggi", _id(rules["lift"].max(), 2))
    with m3:
        with st.container(border=True): st.metric("Min Support", f"{MIN_SUPPORT:.0%}")

    with st.container(border=True):
        f1, f2 = st.columns(2)
        min_conf = f1.slider("Minimum confidence", 0.0, 1.0, float(MIN_CONFIDENCE), 0.05)
        min_lift = f2.slider("Minimum lift", 1.0, float(max(2.0, rules["lift"].max())), float(MIN_LIFT), 0.1)
    d = rules[(rules["confidence"] >= min_conf) & (rules["lift"] >= min_lift)]

    c1, c2 = st.columns([3, 2])
    with c1:
        with st.container(border=True):
            st.markdown("### Support vs Confidence")
            if d.empty:
                st.caption("Tidak ada aturan pada filter ini.")
            else:
                fig = px.scatter(d, x="support", y="confidence", size="lift", color="lift",
                                 color_continuous_scale=["#FCA5A5", "#EF4444", "#7F1D1D"],
                                 hover_data=["antecedents", "consequents"])
                st.plotly_chart(tema_plotly(fig), **LEBAR)
    with c2:
        with st.container(border=True):
            st.markdown("### 10 Lift Tertinggi")
            top = d.head(10).copy()
            if not top.empty:
                top["Aturan"] = top["antecedents"] + " → " + top["consequents"]
                fig = px.bar(top.iloc[::-1], x="lift", y="Aturan", orientation="h",
                             color_discrete_sequence=["#EF4444"])
                fig.update_layout(yaxis_title=None, yaxis=dict(showticklabels=False))
                st.plotly_chart(tema_plotly(fig), **LEBAR)

    with st.container(border=True):
        st.markdown("### Tabel Aturan")
        st.dataframe(d.round(3), hide_index=True, **LEBAR)


# ════════════════════════════════════════════════════════════════
# BAGIAN 8 — PRODUCT RECOMMENDER
# ════════════════════════════════════════════════════════════════

def halaman_product_recommender():
    judul_halaman("Product Recommender", "Pilih produk untuk melihat profil dan produk yang cocok dipasangkan.")
    data = _data()
    produk = sorted(data["rfm"]["ITEM"].astype(str).unique())
    with st.container(border=True):
        pilih = st.selectbox("Pilih produk", produk)
    hasil = rekomendasi_produk(pilih, data)
    if hasil is None:
        st.warning("Produk tidak ditemukan.")
        return
    c1, c2, c3, c4 = st.columns(4)
    for kol, lbl, val in [(c1, "Segmen RFM", hasil["segment_rfm"]), (c2, "Klaster", hasil["segment_cluster"]),
                          (c3, "Frequency", _id(hasil["frequency"] or 0)),
                          (c4, "Monetary", format_rupiah_singkat(hasil["monetary"]))]:
        with kol:
            with st.container(border=True): st.metric(lbl, val)
    if hasil["alasan"]:
        kartu_insight(f"Karakteristik: {hasil['alasan']}.", "info")
    with st.container(border=True):
        st.markdown("### Aturan Terkait")
        r = hasil["rules_terkait"]
        if r.empty:
            st.caption("Belum ada aturan asosiasi untuk produk ini.")
        else:
            st.dataframe(r.round(3), hide_index=True, **LEBAR)


# ════════════════════════════════════════════════════════════════
# BAGIAN 9 — SIMULASI BUNDLING
# ════════════════════════════════════════════════════════════════

def halaman_simulasi_bundling():
    judul_halaman("Simulasi Bundling", "Uji seberapa kuat dua produk layak dijual sebagai paket.")
    data = _data()
    produk = sorted(data["rfm"]["ITEM"].astype(str).unique())
    with st.container(border=True):
        c1, c2 = st.columns(2)
        a = c1.selectbox("Produk A", produk, key="bundle_a")
        b = c2.selectbox("Produk B", produk, index=min(1, len(produk) - 1), key="bundle_b")
    if a == b:
        st.warning("Pilih dua produk yang berbeda.")
        return
    h = simulasi_bundling(a, b, data)
    if h["status"] == "tidak_pernah_bareng":
        kartu_insight("Kedua produk <b>tidak pernah</b> muncul dalam satu invoice. Bundling tidak didukung data.", "down")
        return
    if h["status"] == "ditemukan_resmi":
        support, conf, lift = h["support"], h["confidence"], h["lift"]
        kartu_insight("Pasangan ini ada di aturan asosiasi resmi (memenuhi ambang support, confidence, dan lift).", "up")
    else:
        support, conf, lift = h["support"], max(h["conf_a_to_b"], h["conf_b_to_a"]), h["lift"]
        kartu_insight(f"Dihitung langsung dari transaksi: muncul bersama di <b>{h['both']}</b> invoice, "
                      "tetapi tidak lolos ambang aturan resmi.", "info")
    m1, m2, m3 = st.columns(3)
    for kol, lbl, val in [(m1, "Support", f"{support:.2%}"), (m2, "Confidence", f"{conf:.1%}"),
                          (m3, "Lift", _id(lift, 2))]:
        with kol:
            with st.container(border=True): st.metric(lbl, val)
    if lift > 1.2:
        kartu_insight("Lift di atas 1,2: kedua produk dibeli bersama lebih sering dari kebetulan. Layak dibundel.", "up")
    elif lift >= 1:
        kartu_insight("Lift mendekati 1: hubungan lemah, bundling berisiko kurang efektif.", "info")
    else:
        kartu_insight("Lift di bawah 1: produk cenderung tidak dibeli bersamaan.", "down")


# ════════════════════════════════════════════════════════════════
# BAGIAN 10 — PETA KORELASI
# ════════════════════════════════════════════════════════════════

def halaman_peta_korelasi():
    judul_halaman("Peta Korelasi", "Korelasi kemunculan antar produk terlaris dalam invoice.")
    data = _data()
    with st.container(border=True):
        n = st.slider("Jumlah produk teratas", 5, 25, 15)
    corr, items = hitung_matriks_korelasi(data["transaksi"], n)
    with st.container(border=True):
        fig = px.imshow(corr, text_auto=".2f", aspect="auto", zmin=-1, zmax=1,
                        color_continuous_scale=["#3B82F6", "#FFFFFF", "#EF4444"])
        fig.update_layout(height=620)
        st.plotly_chart(tema_plotly(fig), **LEBAR)
    pasangan = (corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
                .sort_values(ascending=False).head(5).reset_index())
    pasangan.columns = ["Produk A", "Produk B", "Korelasi"]
    with st.container(border=True):
        st.markdown("### 5 Pasangan Berkorelasi Tertinggi")
        st.dataframe(pasangan.round(3), hide_index=True, **LEBAR)


# ════════════════════════════════════════════════════════════════
# BAGIAN 11 — KALKULATOR KERANJANG
# ════════════════════════════════════════════════════════════════

def halaman_kalkulator_keranjang():
    judul_halaman("Kalkulator Keranjang", "Hitung estimasi total belanja dan lihat saran produk tambahan.")
    data = _data(); tr = data["transaksi"]; rules = data["rules"]
    harga = (tr.groupby("ITEM")["HARGA_JUAL"].sum() / tr.groupby("ITEM")["QTY"].sum()).round(0)
    with st.container(border=True):
        dipilih = st.multiselect("Pilih produk", sorted(harga.index.astype(str)))
    if not dipilih:
        info_box("Pilih satu atau lebih produk untuk memulai.")
        return
    baris, total = [], 0.0
    with st.container(border=True):
        st.markdown("### Isi Keranjang")
        for p in dipilih:
            c1, c2, c3 = st.columns([3, 1, 2])
            c1.markdown(f"**{p}**")
            qty = c2.number_input("Qty", 1, 10000, 1, key=f"qty_{p}", label_visibility="collapsed")
            sub = qty * float(harga[p])
            c3.markdown(f"{format_rupiah_penuh(sub)}  \n<small>@ {format_rupiah_penuh(harga[p])}</small>",
                        unsafe_allow_html=True)
            total += sub
        st.markdown("<hr>", unsafe_allow_html=True)
        st.metric("Estimasi Total", format_rupiah_penuh(total))
        st.caption("Harga satuan = rata-rata harga jual per unit dari data transaksi.")

    with st.container(border=True):
        st.markdown("### Saran Produk Tambahan")
        if rules.empty:
            st.caption("Belum ada aturan asosiasi.")
            return
        cocok = rules[rules["antecedents"].apply(lambda s: any(p in s for p in dipilih))]
        cocok = cocok[~cocok["consequents"].apply(lambda s: any(p in s for p in dipilih))]
        cocok = cocok.sort_values("lift", ascending=False).drop_duplicates("consequents").head(5)
        if cocok.empty:
            st.caption("Tidak ada saran untuk kombinasi ini.")
        else:
            for _, r in cocok.iterrows():
                kartu_insight(f"Tambahkan <b>{r['consequents']}</b> "
                              f"(confidence {r['confidence']:.0%}, lift {r['lift']:.2f}).", "up")


# ════════════════════════════════════════════════════════════════
# BAGIAN 12 — UPLOAD DATA
# ════════════════════════════════════════════════════════════════

def halaman_upload_data():
    judul_halaman("Upload Data", "Unggah data penjualan baru; seluruh analisis dihitung ulang otomatis.")
    info_box("Format diterima: tabel rapi dengan kolom wajib "
             f"<b>{', '.join(KOLOM_WAJIB)}</b>, atau file mentah asli (header di baris ke-5). "
             "File <i>Dashboard_streamlit.xlsx</i> lama akan dicadangkan sebagai <i>.bak</i>.")
    berkas = st.file_uploader("Pilih file Excel", type=["xlsx", "xls"])
    if not berkas:
        return
    df_raw, jenis = baca_berkas_upload(berkas)
    if df_raw is None:
        st.error("Format file tidak dikenali. Periksa nama kolom wajib.")
        return
    st.success(f"Format terdeteksi: **{jenis}** — {_id(len(df_raw))} baris.")
    with st.container(border=True):
        st.markdown("### Pratinjau")
        st.dataframe(df_raw.head(10), **LEBAR)
    if st.button("Proses & Simpan"):
        with st.spinner("Membersihkan data dan menghitung ulang analisis..."):
            df, lap = _bersihkan_data_mentah(df_raw)
            if df is None:
                st.error(lap["error"])
                return
            try:
                hasil = jalankan_pipeline(df)
                simpan_ke_excel(hasil)
            except Exception as e:
                st.error(f"Pipeline gagal: {e}")
                return
            load_data.clear()
        st.success("Selesai. Data baru sudah aktif di semua halaman.")
        with st.container(border=True):
            st.markdown("### Laporan Pembersihan")
            st.write(f"- Baris awal: **{_id(lap['baris_awal'])}** → akhir: **{_id(lap['baris_akhir'])}**")
            st.write(f"- Data kosong dibuang: {_id(lap['missing_dibuang'])}")
            st.write(f"- Duplikat dibuang: {_id(lap['duplikat_dibuang'])}")
            st.write(f"- Tanggal tidak valid: {_id(lap['tanggal_salah'])}")
            st.write(f"- Qty/harga ≤ 0: {_id(lap['qty_harga_nonpositif'])}")


# ════════════════════════════════════════════════════════════════
# BAGIAN 13 — ROUTER
# ════════════════════════════════════════════════════════════════

ROUTER = {
    "Ringkasan": halaman_ringkasan,
    "Segmentasi Produk": halaman_segmentasi_produk,
    "Segmentasi Customer": halaman_segmentasi_customer,
    "Pola Beli": halaman_pola_beli,
    "Product Recommender": halaman_product_recommender,
    "Simulasi Bundling": halaman_simulasi_bundling,
    "Peta Korelasi": halaman_peta_korelasi,
    "Kalkulator Keranjang": halaman_kalkulator_keranjang,
    "Upload Data": halaman_upload_data,
}

ROUTER[halaman]()
