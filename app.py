"""
Dashboard Analisis Penjualan PT Duta Buana Perkasa
====================================================
Perubahan versi ini:
  1. Navigasi pil di atas DIHAPUS.
  2. Sidebar rapi bergaya kartu putih (logo, cari menu, menu berikon + label, profil).
  3. Perbaikan halaman Segmentasi Customer (KeyError 'Segment_RFM').

Jalankan:  streamlit run app.py
Data    :  Dashboard_streamlit.xlsx (satu folder dengan app.py)
"""

import os
import re
import time
import base64
import io
from datetime import datetime

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.interpolate import PchipInterpolator
from sklearn.preprocessing import QuantileTransformer
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import (silhouette_score, silhouette_samples, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score)
from mlxtend.frequent_patterns import apriori, association_rules

_VER_ST = tuple(int(p) for p in re.findall(r"\d+", st.__version__)[:2])
LEBAR = {'width': 'stretch'} if _VER_ST >= (1, 50) else {'use_container_width': True}
CFG = {"displayModeBar": False}


# ════════════════════════════════════════════════════════════════
# BAGIAN 1 — TEMA & HELPER TAMPILAN
# ════════════════════════════════════════════════════════════════

BIRU = "#2563EB"
BIRU_TUA = "#1E40AF"

URUTAN_SEGMEN = ['Champion', 'High Performer', 'Growing', 'At Risk', 'Dormant']
WARNA_SEGMEN = {'Champion': '#1E40AF', 'High Performer': '#3B82F6', 'Growing': '#93C5FD',
                'At Risk': '#F59E0B', 'Dormant': '#CBD5E1'}
WARNA_KLASTER = {'Kelompok A': '#1E40AF', 'Kelompok B': '#3B82F6', 'Kelompok C': '#06B6D4',
                 'Kelompok D': '#8B5CF6', 'Kelompok E': '#F59E0B', 'Kelompok F': '#10B981',
                 'Kelompok G': '#EC4899', 'Kelompok H': '#64748B', 'Kelompok I': '#84CC16'}

NAMA_BULAN = ['Januari', 'Februari', 'Maret', 'April', 'Mei', 'Juni', 'Juli',
              'Agustus', 'September', 'Oktober', 'November', 'Desember']
HARI = ['Sen', 'Sel', 'Rab', 'Kam', 'Jum', 'Sab', 'Min']
HARI_PANJANG = ['Senin', 'Selasa', 'Rabu', 'Kamis', 'Jumat', 'Sabtu', 'Minggu']

KOLOM_RUPIAH_KLASTER = ['Monetary', 'Monetary_Median', 'Monetary_Min', 'Monetary_Max']


def apply_custom_theme():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Urbanist:wght@400;500;600;700;800&display=swap');

        html, body, .stApp, .stMarkdown, p, label, button, input, textarea,
        h1, h2, h3, h4, h5, h6, [data-testid="stMetricValue"], [data-testid="stMetricLabel"],
        [data-baseweb="select"] div, [data-baseweb="tab"] {
            font-family: 'Urbanist', 'Segoe UI', system-ui, sans-serif !important;
            -webkit-font-smoothing: antialiased;
        }

        /* ── Latar: biru muda berkabut ── */
        .stApp {
            background:
                radial-gradient(1100px 520px at 8% -8%, #DDE9FB 0%, rgba(221,233,251,0) 62%),
                radial-gradient(900px 480px at 100% 4%, #D6E5FB 0%, rgba(214,229,251,0) 58%),
                #F4F8FD;
        }
        #MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
        [data-testid="stSidebarNav"], [data-testid="stSidebarCollapseButton"],
        [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] { display: none !important; }
        .block-container {
            padding: 1.3rem 2.4rem 2.5rem 2.4rem !important;
            max-width: 1360px;
        }

        /* ══ SIDEBAR KARTU PUTIH ══ */
        section[data-testid="stSidebar"] {
            width: 270px !important; min-width: 270px !important;
            background: transparent !important; border-right: none !important;
        }
        section[data-testid="stSidebar"] > div:first-child {
            background: #FFFFFF;
            margin: 14px 0 14px 14px;
            width: calc(100% - 14px) !important;
            height: calc(100vh - 28px) !important;
            border-radius: 24px;
            box-shadow: 0 1px 2px rgba(30,64,175,0.05), 0 18px 40px -16px rgba(37,99,235,0.22);
            padding-top: 0 !important;
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarContent"] { overflow-x: hidden; }
        section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding: 1.2rem 1rem 1rem 1rem !important; }
        section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 6px; }

        /* Merek */
        .brand { display: flex; align-items: center; gap: 12px; padding: 2px 4px 16px 4px; }
        .brand-logo {
            width: 42px; height: 42px; border-radius: 13px; flex-shrink: 0;
            background: linear-gradient(135deg, #3B82F6, #1E40AF);
            display: flex; align-items: center; justify-content: center;
            box-shadow: 0 8px 16px -6px rgba(37,99,235,.6);
        }
        .brand-name { font-weight: 800; font-size: 16px; color: #0F172A; letter-spacing: -0.3px; line-height: 1.2; }
        .brand-sub { font-size: 11px; color: #94A3B8; font-weight: 600; }

        /* Kolom cari */
        section[data-testid="stSidebar"] [data-baseweb="input"],
        section[data-testid="stSidebar"] [data-baseweb="base-input"] {
            background: #F3F7FF !important; border: none !important; border-radius: 12px !important;
        }
        section[data-testid="stSidebar"] input {
            font-size: 13px !important; font-weight: 600 !important; color: #334155 !important;
            padding: 10px 12px !important;
        }
        section[data-testid="stSidebar"] [data-testid="stTextInput"] { margin-bottom: 10px; }

        .menu-label { font-size: 11px; font-weight: 700; color: #94A3B8; letter-spacing: .6px;
                      text-transform: uppercase; margin: 6px 6px 4px 6px; }

        /* Tombol menu */
        section[data-testid="stSidebar"] .stButton { width: 100%; }
        section[data-testid="stSidebar"] .stButton > button {
            width: 100% !important; min-height: 44px; height: auto;
            justify-content: flex-start !important; text-align: left;
            gap: 12px; padding: 10px 14px !important;
            border: none !important; border-radius: 12px !important;
            background: transparent !important; color: #475569 !important;
            box-shadow: none !important; font-size: 14px; font-weight: 600;
        }
        section[data-testid="stSidebar"] .stButton > button > div {
            justify-content: flex-start !important; gap: 12px; width: 100%;
        }
        section[data-testid="stSidebar"] .stButton > button p {
            font-size: 14px !important; font-weight: 600 !important; color: inherit !important;
            margin: 0; text-align: left;
        }
        section[data-testid="stSidebar"] .stButton > button [data-testid="stIconMaterial"] {
            font-size: 21px !important; color: inherit !important;
        }
        section[data-testid="stSidebar"] .stButton > button:hover {
            background: #F3F7FF !important; color: #1E40AF !important;
        }
        section[data-testid="stSidebar"] .stButton > button[kind="primary"],
        section[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"] {
            background: #2563EB !important; color: #FFFFFF !important;
            box-shadow: 0 10px 20px -8px rgba(37,99,235,.65) !important;
        }

        /* Profil bawah */
        .profil {
            display: flex; align-items: center; gap: 10px; margin-top: 18px;
            padding: 12px; border-radius: 14px; background: #F3F7FF;
        }
        .profil .av { width: 36px; height: 36px; border-radius: 50%; flex-shrink: 0;
                      background: linear-gradient(135deg, #60A5FA, #1E40AF); color: #fff;
                      font-weight: 800; font-size: 14px; display: flex; align-items: center; justify-content: center; }
        .profil .nm { font-size: 13px; font-weight: 700; color: #0F172A; line-height: 1.2; }
        .profil .rl { font-size: 11px; color: #94A3B8; font-weight: 600; }

        /* ── Tipografi ── */
        h1, h2, h3, h4 { color: #0F172A !important; letter-spacing: -0.3px; }
        .stMarkdown p, .stMarkdown li { color: #475569; }
        .page-title {
            font-size: 42px !important; font-weight: 500 !important; letter-spacing: -1.4px !important;
            color: #0F172A !important; margin: 6px 0 4px 0 !important; padding: 0 !important; line-height: 1.1;
        }
        .page-sub { color: #64748B; font-size: 14px; margin: 0 0 14px 2px; }
        .card-title { font-size: 15px; font-weight: 700; color: #0F172A; margin: 2px 0 0 0; }
        .card-sub { font-size: 12px; color: #94A3B8; font-weight: 500; }

        /* ── Kartu ── */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: rgba(255,255,255,0.93) !important;
            border: 1px solid rgba(255,255,255,0.95) !important;
            border-radius: 22px !important;
            padding: 1.15rem 1.35rem !important;
            box-shadow: 0 1px 2px rgba(30,64,175,0.04), 0 14px 34px -14px rgba(37,99,235,0.16) !important;
        }

        /* ── Bilah atas (hanya jam + avatar) ── */
        .topright { display: flex; align-items: center; justify-content: flex-end; gap: 12px; height: 44px; }
        .jam { font-size: 12px; color: #64748B; font-weight: 600; display: flex; align-items: center; gap: 6px; }
        .avatar { width: 34px; height: 34px; border-radius: 50%;
                  background: linear-gradient(135deg, #60A5FA, #1E40AF);
                  color: #fff; font-weight: 800; font-size: 13px;
                  display: flex; align-items: center; justify-content: center;
                  border: 2px solid #fff; box-shadow: 0 2px 8px rgba(37,99,235,0.3); }

        /* ── Jalur KPI ── */
        .kpi-strip {
            display: grid; grid-template-columns: repeat(4, 1fr);
            background: rgba(255,255,255,0.93); border: 1px solid rgba(255,255,255,0.95);
            border-radius: 22px; padding: 18px 8px;
            box-shadow: 0 1px 2px rgba(30,64,175,0.04), 0 14px 34px -14px rgba(37,99,235,0.16);
        }
        .kpi-item { padding: 2px 26px; border-left: 1px solid #EEF2F9; }
        .kpi-item:first-child { border-left: none; }
        .kpi-label { font-size: 12px; color: #94A3B8; font-weight: 600; margin-bottom: 6px; }
        .kpi-row { display: flex; align-items: baseline; flex-wrap: wrap; gap: 8px; }
        .kpi-val { font-size: 25px; font-weight: 700; color: #0F172A; letter-spacing: -0.8px; }
        .kpi-tag { font-size: 10px; font-weight: 700; color: #64748B; background: #EEF2F9;
                   border-radius: 6px; padding: 2px 6px; }
        .delta { font-size: 11px; font-weight: 700; }
        .delta.up { color: #2563EB; } .delta.down { color: #EF4444; }
        @media (max-width: 900px) { .kpi-strip { grid-template-columns: repeat(2, 1fr); row-gap: 14px; } }

        /* ── Angka ringkas di kartu ── */
        .stat-row { display: flex; gap: 34px; margin: 6px 0 2px 0; }
        .stat-lbl { font-size: 12px; color: #94A3B8; font-weight: 600; }
        .stat-val { font-size: 22px; font-weight: 700; color: #0F172A; letter-spacing: -0.6px; }
        .circle-btn { width: 30px; height: 30px; border-radius: 50%; background: #F1F5FB; color: #475569;
                      display: inline-flex; align-items: center; justify-content: center; font-size: 13px; float: right; }

        /* ── Hex legend ── */
        .legend { display: flex; flex-direction: column; gap: 7px; margin-top: 6px; }
        .legend .row { display: flex; align-items: center; justify-content: space-between; font-size: 12px; color: #475569; font-weight: 600; }
        .legend .dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; margin-right: 8px; }
        .legend .val { color: #94A3B8; font-weight: 600; }

        /* ── Status segmen ── */
        .pill-blue { display: flex; align-items: center; justify-content: space-between; background: #2563EB;
                     color: #fff; border-radius: 999px; padding: 7px 8px 7px 18px; font-weight: 700; font-size: 13px;
                     margin: 12px 0 14px 0; box-shadow: 0 8px 18px -8px rgba(37,99,235,0.7); }
        .pill-arrow { width: 28px; height: 28px; border-radius: 50%; background: #fff; color: #2563EB;
                      display: inline-flex; align-items: center; justify-content: center; font-size: 13px; }
        .blocks { display: flex; gap: 8px; height: 150px; }
        .blocks div { border-radius: 18px; min-width: 38px; }
        .legend3 { display: flex; justify-content: space-between; margin-top: 14px; gap: 8px; }
        .legend3 .lg-l { font-size: 11px; color: #94A3B8; font-weight: 600; display: flex; align-items: center; gap: 6px; }
        .legend3 .lg-l i { width: 6px; height: 6px; border-radius: 50%; display: inline-block; }
        .legend3 .lg-v { font-size: 13px; font-weight: 700; color: #0F172A; margin-top: 2px; }

        /* ── Batang hari ── */
        .bars { display: flex; gap: 10px; margin-top: 34px; }
        .bar-col { flex: 1; }
        .bar-wrap { height: 150px; display: flex; align-items: flex-end; }
        .bar { width: 100%; border-radius: 10px; background: #D8E6FC; position: relative; }
        .bar.peak { background: #1D4ED8; }
        .bar-badge { position: absolute; top: -26px; left: 50%; transform: translateX(-50%);
                     background: #1E40AF; color: #fff; font-size: 10px; font-weight: 700;
                     padding: 3px 9px; border-radius: 999px; white-space: nowrap; }
        .bar-lbl { margin-top: 8px; font-size: 11px; color: #94A3B8; text-align: center; font-weight: 600; }

        /* ── Kontrol Streamlit (area utama) ── */
        section.main .stButton > button, .stDownloadButton > button,
        [data-testid="stMain"] .stButton > button {
            background: #2563EB; color: #fff; border: none; border-radius: 999px;
            font-weight: 700; font-size: 13px; padding: 9px 22px;
            box-shadow: 0 8px 18px -8px rgba(37,99,235,0.7);
        }
        [data-testid="stMain"] .stButton > button:hover { background: #1D4ED8; color: #fff; }
        [data-baseweb="select"] > div {
            background: #FFFFFF !important; border: 1px solid #E6EDF7 !important;
            border-radius: 999px !important; min-height: 38px; font-size: 13px; font-weight: 600;
        }
        [data-baseweb="select"] span, [data-baseweb="select"] div { color: #334155 !important; }
        [data-baseweb="select"] svg { fill: #64748B !important; }
        div[data-baseweb="popover"] ul { border-radius: 14px; }
        li[role="option"] { font-size: 13px; }

        [data-testid="stMetricLabel"] p { color: #94A3B8 !important; font-weight: 600 !important; font-size: 12px !important; }
        [data-testid="stMetricValue"] { color: #0F172A !important; font-weight: 700 !important;
                                        font-size: 25px !important; letter-spacing: -0.8px; }

        div[data-baseweb="tab-list"] { gap: 22px; border-bottom: 1px solid #E6EDF7; }
        div[data-baseweb="tab-list"] button { background: transparent !important; padding: 10px 0 !important; }
        div[data-baseweb="tab-list"] button p { font-weight: 600 !important; font-size: 14px !important; color: #64748B; }
        div[data-baseweb="tab-list"] button[aria-selected="true"] p { color: #2563EB !important; }
        div[data-baseweb="tab-highlight"] { background-color: #2563EB !important; }

        [data-testid="stDataFrame"] { border: 1px solid #EEF2F9; border-radius: 14px; overflow: hidden; }
        [data-testid="stFileUploader"] section { border-radius: 16px; background: #F8FAFF; border: 1px dashed #BFD3F5; }

        hr { border: none; border-top: 1px solid #EEF2F9; margin: 16px 0; }

        .info-box {
            background: #F3F7FF; border: 1px solid #E1EBFC; border-left: 4px solid #2563EB;
            border-radius: 12px; padding: 14px 18px; margin: 12px 0; font-size: 13px; color: #1E293B; line-height: 1.6;
        }
        .kartu-insight {
            background: #F8FAFF; border: 1px solid #E6EDF7; border-radius: 14px;
            padding: 14px 18px; margin-bottom: 10px; display: flex; align-items: flex-start; gap: 12px;
            font-size: 13px; color: #1E293B; line-height: 1.5;
        }
        .kartu-insight .ikon { font-size: 17px; }
        </style>
        """,
        unsafe_allow_html=True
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
        font=dict(family="Urbanist, sans-serif", color="#0F172A", size=12),
        title=dict(text=judul, font=dict(size=14, color="#0F172A")) if judul else None,
        margin=dict(t=30 if judul else 10, b=20, l=10, r=10),
        colorway=["#2563EB", "#60A5FA", "#1E40AF", "#93C5FD", "#06B6D4", "#8B5CF6"],
        xaxis=dict(gridcolor="#EEF2F9", linecolor="#E6EDF7", zeroline=False, showgrid=False),
        yaxis=dict(gridcolor="#EEF2F9", linecolor="#E6EDF7", zeroline=False),
        hoverlabel=dict(bgcolor="#FFFFFF", font_size=12, bordercolor="#E6EDF7"),
        separators=",.",
    )
    return fig


def donat(df_in, nama, nilai, peta, urutan=None):
    fig = px.pie(df_in, names=nama, values=nilai, hole=0.7, color=nama,
                 color_discrete_map=peta, category_orders={nama: urutan} if urutan else None)
    fig.update_traces(textinfo="percent", textposition="inside", sort=False,
                      textfont=dict(family="Urbanist", size=12, color="#FFFFFF"),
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
                      title=dict(font=dict(size=13, family="Urbanist", color="#0F172A")))
    return tema_plotly(fig)


def kartu_insight(teks_html: str, ikon: str = "info"):
    peta_ikon = {"up": "📈", "down": "📉", "person": "👤", "flag": "🚩", "info": "💡"}
    simbol = peta_ikon.get(ikon, "💡")
    st.markdown(f'<div class="kartu-insight"><span class="ikon">{simbol}</span><span>{teks_html}</span></div>',
                unsafe_allow_html=True)


def info_box(teks_html: str):
    st.markdown(f'<div class="info-box">ℹ️ {teks_html}</div>', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════
# BAGIAN 2 — PIPELINE DATA
# ════════════════════════════════════════════════════════════════

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Dashboard_streamlit.xlsx")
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


def siapkan_rfm_customer(rc):
    """
    PERBAIKAN halaman Customer (KeyError 'Segment_RFM').
    Menyamakan sheet RFM_Customer dengan kolom yang dibutuhkan halaman Customer:
    Recency, Frequency, Monetary, RFM_Score, R/F/M_Score, Segment_RFM.
    - Nama kolom yang beda penulisan (mis. 'Segmen_RFM', 'segment') diganti ke nama baku.
    - Skor RFM dan segmen dihitung ulang bila kolomnya tidak ada / labelnya tidak dikenal.
    Mengembalikan DataFrame kosong bila Recency/Frequency/Monetary tidak tersedia.
    """
    if rc is None or rc.empty:
        return pd.DataFrame()
    d = rc.copy()
    d.columns = [str(c).strip() for c in d.columns]
    peta = {c.lower().replace(" ", "_"): c for c in d.columns}
    alias = {
        "Recency": ["recency"], "Frequency": ["frequency"], "Monetary": ["monetary"],
        "R_Score": ["r_score", "skor_r"], "F_Score": ["f_score", "skor_f"], "M_Score": ["m_score", "skor_m"],
        "RFM_Score": ["rfm_score", "skor_rfm", "total_skor", "total_score"],
        "Segment_RFM": ["segment_rfm", "segmen_rfm", "rfm_segment", "segment", "segmen"],
        "Segment_Cluster": ["segment_cluster", "segmen_cluster", "segment_klaster",
                            "segmen_klaster", "klaster", "cluster_segment"],
        "Peringkat_Cluster": ["peringkat_cluster", "peringkat_klaster"],
        "NAMA_CUSTOMER": ["nama_customer", "customer_name", "nama_pelanggan", "nama"],
        "NO_CUSTOMER": ["no_customer", "kode_customer", "id_customer", "customer_id"],
    }
    for baku, varian in alias.items():
        if baku in d.columns:
            continue
        for v in varian:
            if v in peta and peta[v] in d.columns:
                d = d.rename(columns={peta[v]: baku})
                break

    if not set(FEATS_KMEANS).issubset(d.columns):
        return pd.DataFrame()
    for k in FEATS_KMEANS:
        d[k] = pd.to_numeric(d[k], errors="coerce")
    d = d.dropna(subset=FEATS_KMEANS).reset_index(drop=True)
    if len(d) < 5:
        return pd.DataFrame()

    try:
        if "RFM_Score" not in d.columns:
            d = hitung_skor_rfm(d)
        else:
            d["RFM_Score"] = pd.to_numeric(d["RFM_Score"], errors="coerce")
            d = d.dropna(subset=["RFM_Score"]).reset_index(drop=True)
            for kol, k, tinggi in [("R_Score", "Recency", False),
                                   ("F_Score", "Frequency", True),
                                   ("M_Score", "Monetary", True)]:
                if kol not in d.columns:
                    d[kol] = beri_skor(d[k], tinggi)
        if "Segment_RFM" not in d.columns or not d["Segment_RFM"].isin(URUTAN_SEGMEN).all():
            d["Segment_RFM"] = d["RFM_Score"].apply(rfm_segment)
    except Exception:
        return pd.DataFrame()
    return d


@st.cache_data
def load_data(versi_file=None):
    xls = pd.ExcelFile(DATA_PATH)
    kpi_raw = pd.read_excel(xls, "KPI_Dashboard")
    kpi = dict(zip(kpi_raw["Metric"], kpi_raw["Value"]))

    # RFM_Customer dinormalkan agar halaman Customer tidak KeyError
    rfm_customer = siapkan_rfm_customer(_baca_opsional(xls, "RFM_Customer"))
    if not rfm_customer.empty and not {"Segment_Cluster", "Peringkat_Cluster"}.issubset(rfm_customer.columns):
        try:
            rfm_customer = hitung_klaster(rfm_customer)[0]
        except Exception:
            pass

    return {
        "transaksi": pd.read_excel(xls, "Transaksi_Bersih"),
        "rfm": pd.read_excel(xls, "RFM_Produk"),
        "segment_summary": pd.read_excel(xls, "Segment_Summary"),
        "cluster_profile": pd.read_excel(xls, "Cluster_Profile"),
        "rules": pd.read_excel(xls, "Association_Rules"),
        "tren": pd.read_excel(xls, "Tren_Bulanan"),
        "rfm_customer": rfm_customer,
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
# BAGIAN 3 — KONFIGURASI HALAMAN, SIDEBAR & BILAH ATAS
# ════════════════════════════════════════════════════════════════

st.set_page_config(page_title="Dashboard PT Duta Buana Perkasa", page_icon="🔷",
                   layout="wide", initial_sidebar_state="expanded")
apply_custom_theme()

MENU = ["Ringkasan", "Segmentasi Produk", "Segmentasi Customer", "Pola Beli",
        "Product Recommender", "Simulasi Bundling", "Peta Korelasi",
        "Kalkulator Keranjang", "Upload Data"]

LABEL_NAV = {"Ringkasan": "Dashboard", "Segmentasi Produk": "Produk", "Segmentasi Customer": "Customer",
             "Pola Beli": "Pola Beli", "Product Recommender": "Rekomendasi", "Simulasi Bundling": "Bundling",
             "Peta Korelasi": "Korelasi", "Kalkulator Keranjang": "Keranjang", "Upload Data": "Upload Data"}

# Ikon sidebar (Material Symbols; emoji sebagai cadangan untuk Streamlit lama)
IKON_RAIL = {"Ringkasan": ":material/home:", "Segmentasi Produk": ":material/inventory_2:",
             "Segmentasi Customer": ":material/group:", "Pola Beli": ":material/insights:",
             "Product Recommender": ":material/star:", "Simulasi Bundling": ":material/layers:",
             "Peta Korelasi": ":material/scatter_plot:", "Kalkulator Keranjang": ":material/shopping_cart:",
             "Upload Data": ":material/upload_file:"}
IKON_EMOJI = {"Ringkasan": "🏠", "Segmentasi Produk": "📦", "Segmentasi Customer": "👥", "Pola Beli": "📈",
              "Product Recommender": "⭐", "Simulasi Bundling": "🧩", "Peta Korelasi": "🔗",
              "Kalkulator Keranjang": "🛒", "Upload Data": "📤"}

_LOGO_SVG = ('<svg width="22" height="18" viewBox="0 0 24 18" fill="none" stroke="#FFFFFF" stroke-width="3.2" '
             'stroke-linecap="round" stroke-linejoin="round"><path d="M3 2l7 7-7 7"/><path d="M13 2l7 7-7 7"/></svg>')
_JAM_SVG = ('<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#94A3B8" stroke-width="2.2" '
            'stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>')

st.session_state.setdefault("halaman_aktif", "Ringkasan")


def _pindah_halaman(nama):
    """Dipanggil tombol sidebar untuk berpindah halaman."""
    st.session_state["halaman_aktif"] = nama


def render_sidebar():
    """Sidebar kartu putih: merek, cari menu, daftar menu berikon + label, profil."""
    pakai_material = _VER_ST >= (1, 37)
    aktif = st.session_state["halaman_aktif"]
    with st.sidebar:
        st.markdown(
            f'<div class="brand"><div class="brand-logo">{_LOGO_SVG}</div>'
            '<div><div class="brand-name">Duta Buana</div>'
            '<div class="brand-sub">Dashboard Penjualan</div></div></div>',
            unsafe_allow_html=True)
        kata = st.text_input("Cari", key="cari_menu", placeholder="Cari menu...",
                             label_visibility="collapsed")
        st.markdown('<div class="menu-label">Menu</div>', unsafe_allow_html=True)

        tampil = [m for m in MENU if kata.strip().lower() in LABEL_NAV[m].lower() or m == aktif and not kata.strip()]
        if kata.strip():
            tampil = [m for m in MENU if kata.strip().lower() in LABEL_NAV[m].lower()]
        else:
            tampil = MENU
        for nama in tampil:
            ikon = IKON_RAIL[nama] if pakai_material else IKON_EMOJI[nama]
            st.button(LABEL_NAV[nama], icon=ikon, key=f"nav_{nama}",
                      type="primary" if nama == aktif else "secondary",
                      on_click=_pindah_halaman, args=(nama,))
        if not tampil:
            st.caption("Menu tidak ditemukan.")

        st.markdown(
            '<div class="profil"><div class="av">D</div>'
            '<div><div class="nm">PT Duta Buana</div><div class="rl">Perkasa · Admin</div></div></div>',
            unsafe_allow_html=True)
    return st.session_state["halaman_aktif"]


def render_topbar():
    """Bilah atas sederhana: hanya tanggal/jam dan avatar (navigasi ada di sidebar)."""
    s = datetime.now()
    teks = f"{HARI_PANJANG[s.weekday()]}, {s.day} {NAMA_BULAN[s.month - 1][:3]} {s.year} · {s:%H.%M}"
    st.markdown(f'<div class="topright"><span class="jam">{_JAM_SVG}{teks}</span>'
                '<div class="avatar">D</div></div>', unsafe_allow_html=True)


halaman = render_sidebar()
render_topbar()


def judul_halaman(teks, sub=None):
    st.markdown(f'<h1 class="page-title">{teks}</h1>' + (f'<div class="page-sub">{sub}</div>' if sub else ''),
                unsafe_allow_html=True)


def _data():
    return load_data(_versi_data())


def _urut_segmen(rfm):
    return [s for s in URUTAN_SEGMEN if s in set(rfm["Segment_RFM"])]


def _silhouette_label(rfm):
    """Silhouette untuk klaster yang sudah ada pada data (dipakai halaman Customer)."""
    try:
        X = rfm[FEATS_KMEANS].astype(float)
        Xs = QuantileTransformer(n_quantiles=min(200, len(rfm)), output_distribution='normal',
                                 random_state=42).fit_transform(X)
        return float(silhouette_score(Xs, rfm["Segment_Cluster"]))
    except Exception:
        return None


# ════════════════════════════════════════════════════════════════
# BAGIAN 4 — RINGKASAN
# ════════════════════════════════════════════════════════════════

def _nilai_kpi(d):
    return [d["HARGA_JUAL"].sum(), d["NO_INVOICE"].nunique(), d["ITEM"].nunique(), d["NO_CUSTOMER"].nunique()]


def _delta(cur, prev):
    if prev is None or prev == 0:
        return None
    return (cur - prev) / prev * 100


def kpi_strip(item):
    html = '<div class="kpi-strip">'
    for label, nilai, tag, d in item:
        if d is None:
            dh = ''
        else:
            kls = 'up' if d >= 0 else 'down'
            panah = '▲' if d >= 0 else '▼'
            dh = f'<span class="delta {kls}">{panah} {_id(abs(d), 1)}%</span>'
        html += (f'<div class="kpi-item"><div class="kpi-label">{label}</div><div class="kpi-row">'
                 f'<span class="kpi-val">{nilai}</span><span class="kpi-tag">{tag}</span>{dh}</div></div>')
    st.markdown(html + '</div>', unsafe_allow_html=True)


def _norm01(v):
    v = np.asarray(v, dtype=float)
    r = v.max() - v.min()
    return (v - v.min()) / (r if r else 1.0)


def _halus(idx, y, xs):
    if len(idx) >= 3:
        return PchipInterpolator(idx, y)(xs)
    return np.interp(xs, idx, y)


def grafik_laporan(tr, mode):
    """Dua kurva bergelombang dengan area titik-titik di antaranya."""
    kunci = tr["TANGGAL"].dt.to_period("W" if mode == "Mingguan" else "M").dt.start_time
    g = tr.groupby(kunci).agg(Revenue=("HARGA_JUAL", "sum"), Invoice=("NO_INVOICE", "nunique")).reset_index()
    g.columns = ["Mulai", "Revenue", "Invoice"]
    if mode == "Mingguan":
        g = g.tail(26)
    n = len(g)
    if n < 2:
        return None
    if mode == "Mingguan":
        label = [f"{t.day} {NAMA_BULAN[t.month - 1][:3]}" for t in g["Mulai"]]
    else:
        label = [f"{NAMA_BULAN[t.month - 1][:3]} {str(t.year)[2:]}" for t in g["Mulai"]]

    y1 = 0.38 + 0.52 * _norm01(g["Revenue"])
    y2 = 0.06 + 0.46 * _norm01(g["Invoice"])
    idx = np.arange(n)
    xs = np.linspace(0, n - 1, 150)
    y1d, y2d = _halus(idx, y1, xs), _halus(idx, y2, xs)

    k = 8
    t = np.linspace(0, 1, k)[None, :]
    Y = y2d[:, None] + (y1d - y2d)[:, None] * t
    X = np.repeat(xs[:, None], k, axis=1)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=X.ravel(), y=Y.ravel(), mode="markers", hoverinfo="skip",
                             marker=dict(size=2.4, color="#C5D4EE")))
    fig.add_trace(go.Scatter(x=xs, y=y2d, mode="markers", hoverinfo="skip",
                             marker=dict(size=3.2, color="#9DB8E8")))
    fig.add_trace(go.Scatter(x=xs, y=y1d, mode="markers", hoverinfo="skip",
                             marker=dict(size=3.4, color=BIRU)))

    im = int(np.argmax(g["Revenue"].values))
    fig.add_trace(go.Scatter(x=[im], y=[y1[im]], mode="markers", hoverinfo="skip",
                             marker=dict(size=11, color="#FFFFFF", line=dict(color=BIRU, width=3))))
    fig.add_trace(go.Scatter(x=[im], y=[y2[im]], mode="markers", hoverinfo="skip",
                             marker=dict(size=9, color="#FFFFFF", line=dict(color="#9DB8E8", width=3))))
    anchor = "left" if im < n * 0.15 else ("right" if im > n * 0.85 else "center")
    fig.add_annotation(
        x=im, y=y1[im], yshift=52, showarrow=False, xanchor=anchor, align="left",
        text=(f"<span style='color:#94A3B8'>{label[im]}</span><br>"
              f"<b>Revenue&nbsp;&nbsp;{format_rupiah_singkat(g['Revenue'].iloc[im])}</b><br>"
              f"<b>Invoice&nbsp;&nbsp;&nbsp;{_id(g['Invoice'].iloc[im])}</b>"),
        bgcolor="#FFFFFF", bordercolor="#E6EDF7", borderwidth=1, borderpad=9,
        font=dict(size=11, color="#0F172A", family="Urbanist"))

    pos = np.unique(np.linspace(0, n - 1, min(n, 7)).round().astype(int))
    fig.update_layout(
        height=290, showlegend=False, dragmode=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=6, b=6, l=4, r=4),
        font=dict(family="Urbanist, sans-serif", color="#94A3B8", size=11),
        xaxis=dict(tickmode="array", tickvals=pos, ticktext=[label[i] for i in pos],
                   showgrid=False, zeroline=False, showline=False, fixedrange=True),
        yaxis=dict(visible=False, range=[0, 1.7], fixedrange=True))
    return fig, float(g["Revenue"].sum()), int(tr["NO_INVOICE"].nunique())


def grafik_hex(df):
    """Hex-bin: gumpalan biru di tengah, memudar ke tepi."""
    if df is None or len(df) < 3:
        return None
    x = np.log1p(df["Frequency"].astype(float).clip(lower=0))
    y = np.log1p(df["Monetary"].astype(float).clip(lower=0))
    zx = ((x - x.mean()) / (x.std() or 1.0)).to_numpy()
    zy = ((y - y.mean()) / (y.std() or 1.0)).to_numpy()

    s = 0.34
    q = (np.sqrt(3) / 3 * zx - zy / 3) / s
    r = (2 / 3 * zy) / s
    cx_, cz_ = q, r
    cy_ = -cx_ - cz_
    rx, ry, rz = np.round(cx_), np.round(cy_), np.round(cz_)
    dx, dy, dz = abs(rx - cx_), abs(ry - cy_), abs(rz - cz_)
    c1 = (dx > dy) & (dx > dz)
    c2 = (~c1) & (dy > dz)
    rx = np.where(c1, -ry - rz, rx)
    rz = np.where(~c1 & ~c2, -rx - ry, rz)

    h = pd.DataFrame({"q": rx, "r": rz}).value_counts().reset_index(name="n")
    h["cx"] = s * np.sqrt(3) * (h["q"] + h["r"] / 2)
    h["cy"] = s * 1.5 * h["r"]
    h["rasio"] = h["n"] / h["n"].max()

    warna = ["#EAF2FF", "#CADDFB", "#98BBF7", "#4F88EE", "#1E40AF"]
    batas = [0.0, 0.15, 0.3, 0.55, 0.8, 1.01]
    ang = np.deg2rad(60 * np.arange(7) - 30)
    fig = go.Figure()
    for lv in range(5):
        sub = h[(h["rasio"] >= batas[lv]) & (h["rasio"] < batas[lv + 1])]
        if sub.empty:
            continue
        xs, ys = [], []
        for _, b in sub.iterrows():
            xs += list(b["cx"] + s * np.cos(ang)) + [None]
            ys += list(b["cy"] + s * np.sin(ang)) + [None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", fill="toself", fillcolor=warna[lv],
                                 line=dict(color="#FFFFFF", width=1.4), hoverinfo="skip"))
    fig.update_layout(height=215, showlegend=False, dragmode=False,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(t=0, b=0, l=0, r=0),
                      xaxis=dict(visible=False, fixedrange=True),
                      yaxis=dict(visible=False, scaleanchor="x", scaleratio=1, fixedrange=True))
    return fig


def grafik_mingguan(tr):
    akhir = tr["TANGGAL"].max().normalize()
    awal = akhir - pd.Timedelta(days=6)
    awal_prev = awal - pd.Timedelta(days=7)

    def harian(a, b):
        d = tr[(tr["TANGGAL"] >= a) & (tr["TANGGAL"] < b + pd.Timedelta(days=1))]
        s = d.groupby(d["TANGGAL"].dt.normalize())["HARGA_JUAL"].sum()
        return s.reindex(pd.date_range(a, b), fill_value=0)

    cur = harian(awal, akhir)
    prev = harian(awal_prev, awal - pd.Timedelta(days=1))
    label = [HARI[d.dayofweek] for d in cur.index]
    xs = list(range(7))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=prev.cumsum().values, mode="lines", line=dict(color="#BCD0F3", width=2, shape="spline"),
                             hovertemplate="Minggu lalu: %{y:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=xs, y=cur.cumsum().values, mode="lines", line=dict(color="#1E40AF", width=2.6, shape="spline"),
                             hovertemplate="Minggu ini: %{y:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[6], y=[cur.cumsum().values[-1]], mode="markers", hoverinfo="skip",
                             marker=dict(size=9, color="#FFFFFF", line=dict(color="#1E40AF", width=3))))
    fig.update_layout(
        height=210, showlegend=False, dragmode=False, separators=",.",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=6, b=4, l=4, r=8),
        font=dict(family="Urbanist, sans-serif", color="#94A3B8", size=11),
        hoverlabel=dict(bgcolor="#FFFFFF", font_size=12, bordercolor="#E6EDF7"),
        xaxis=dict(tickmode="array", tickvals=xs, ticktext=label, showgrid=False, zeroline=False, fixedrange=True),
        yaxis=dict(visible=False, fixedrange=True))
    rentang = f"{awal.day} {NAMA_BULAN[awal.month - 1][:3]} - {akhir.day} {NAMA_BULAN[akhir.month - 1][:3]}"
    return fig, float(cur.sum()), float(prev.sum()), rentang


def html_okupansi(tr):
    h = tr.groupby(tr["TANGGAL"].dt.dayofweek)["HARGA_JUAL"].sum().reindex(range(7), fill_value=0)
    mx = h.max() or 1.0
    puncak = int(h.idxmax())
    porsi = h[puncak] / (h.sum() or 1.0) * 100
    batang = ""
    for i in range(7):
        tinggi = max(h[i] / mx * 100, 7)
        kls = "bar peak" if i == puncak else "bar"
        badge = f'<span class="bar-badge">{format_rupiah_singkat(h[i])}</span>' if i == puncak else ""
        batang += (f'<div class="bar-col"><div class="bar-wrap"><div class="{kls}" style="height:{tinggi:.0f}%">{badge}</div></div>'
                   f'<div class="bar-lbl">{HARI[i]}</div></div>')
    return porsi, HARI_PANJANG[puncak], f'<div class="bars">{batang}</div>'


def html_status_segmen(rfm_f):
    hit = rfm_f["Segment_RFM"].value_counts().reindex(URUTAN_SEGMEN).dropna().astype(int)
    top = hit.sort_values(ascending=False).head(3)
    if top.empty:
        return '<div class="card-sub">Belum ada data segmen.</div>'
    warna = ["#3F7EF0", "#7FAAF6", "#B4CEFA"]
    pill = (f'<div class="pill-blue"><span>{top.index[0]}: {_id(top.iloc[0])} produk</span>'
            '<span class="pill-arrow">↗</span></div>')
    blok = '<div class="blocks">' + "".join(
        f'<div style="flex:{max(int(v), 1)};background:{warna[i]}"></div>' for i, v in enumerate(top)) + '</div>'
    leg = '<div class="legend3">' + "".join(
        f'<div><div class="lg-l"><i style="background:{warna[i]}"></i>{k}</div>'
        f'<div class="lg-v">{_id(v)} produk</div></div>' for i, (k, v) in enumerate(top.items())) + '</div>'
    return pill + blok + leg


def halaman_ringkasan():
    data = _data()
    tr = data["transaksi"].copy()
    tr["TANGGAL"] = pd.to_datetime(tr["TANGGAL"], errors="coerce")
    tr = tr.dropna(subset=["TANGGAL"])
    tr["BULAN"] = tr["TANGGAL"].dt.strftime("%Y-%m")
    rfm = data["rfm"]
    if tr.empty:
        judul_halaman("Ringkasan")
        st.warning("Data transaksi kosong.")
        return
    bulan_list = sorted(tr["BULAN"].unique())

    jt, jf1, jf2 = st.columns([5, 1.7, 1.7])
    with jt:
        st.markdown('<h1 class="page-title">Ringkasan</h1>', unsafe_allow_html=True)
    with jf1:
        periode = st.selectbox("Periode", ["ALL"] + bulan_list[::-1], key="flt_periode", label_visibility="collapsed",
                               format_func=lambda b: "Semua Periode" if b == "ALL" else nama_bulan_id(b))
    with jf2:
        seg = st.selectbox("Segmen", ["ALL"] + URUTAN_SEGMEN, key="flt_segmen", label_visibility="collapsed",
                           format_func=lambda s: "Semua Segmen" if s == "ALL" else s)

    tr_f = tr if periode == "ALL" else tr[tr["BULAN"] == periode]
    rfm_f = rfm if seg == "ALL" else rfm[rfm["Segment_RFM"] == seg]
    if tr_f.empty:
        st.warning("Tidak ada transaksi pada periode ini.")
        return

    # ── Jalur KPI ──
    acuan = bulan_list[-1] if periode == "ALL" else periode
    i = bulan_list.index(acuan)
    cur = _nilai_kpi(tr[tr["BULAN"] == acuan])
    prev = _nilai_kpi(tr[tr["BULAN"] == bulan_list[i - 1]]) if i > 0 else None
    delta = [_delta(c, p) for c, p in zip(cur, prev)] if prev else [None] * 4
    total = _nilai_kpi(tr_f)
    kpi_strip([("Total Revenue", format_rupiah_singkat(total[0]), "IDR", delta[0]),
               ("Total Invoice", _id(total[1]), "inv", delta[1]),
               ("Produk Terjual", _id(total[2]), "SKU", delta[2]),
               ("Customer Aktif", _id(total[3]), "cust", delta[3])])
    st.markdown(f'<div class="card-sub" style="margin:6px 0 14px 6px">Persentase membandingkan '
                f'{nama_bulan_id(acuan)} dengan bulan sebelumnya.</div>', unsafe_allow_html=True)

    # ── Baris 2: Laporan + Customer ──
    c1, c2 = st.columns([2.05, 1])
    with c1:
        with st.container(border=True):
            h1, h2 = st.columns([4, 1.3])
            h1.markdown('<div class="card-title">Laporan</div>', unsafe_allow_html=True)
            mode = h2.selectbox("Mode", ["Bulanan", "Mingguan"], key="mode_laporan", label_visibility="collapsed")
            hasil = grafik_laporan(tr_f, mode)
            if hasil is None:
                st.caption("Data belum cukup untuk menampilkan tren.")
            else:
                fig, rev, inv = hasil
                st.markdown(f'<div class="stat-row"><div><div class="stat-lbl">Revenue</div>'
                            f'<div class="stat-val">{format_rupiah_singkat(rev)}</div></div>'
                            f'<div><div class="stat-lbl">Invoice</div><div class="stat-val">{_id(inv)}</div></div></div>',
                            unsafe_allow_html=True)
                st.plotly_chart(fig, key="pc_laporan", config=CFG, **LEBAR)
    with c2:
        with st.container(border=True):
            rc = data["rfm_customer"]
            pakai_cust = (not rc.empty) and {"Frequency", "Monetary"}.issubset(rc.columns)
            sumber = rc if pakai_cust else rfm
            if seg != "ALL" and "Segment_RFM" in sumber.columns:
                sumber = sumber[sumber["Segment_RFM"] == seg]
            st.markdown(f'<span class="circle-btn">↗</span><div class="card-title">{"Customer" if pakai_cust else "Produk"}</div>',
                        unsafe_allow_html=True)
            fig_hex = grafik_hex(sumber)
            if fig_hex is None:
                st.caption("Data belum cukup.")
            else:
                st.plotly_chart(fig_hex, key="pc_hex", config=CFG, **LEBAR)
            top3 = sumber["Segment_RFM"].value_counts().head(3) if "Segment_RFM" in sumber.columns else pd.Series(dtype=int)
            wd = ["#1E40AF", "#3B82F6", "#BFDBFE"]
            st.markdown('<div class="legend">' + "".join(
                f'<div class="row"><span><span class="dot" style="background:{wd[j]}"></span>{k}</span>'
                f'<span class="val">{_id(v)}</span></div>' for j, (k, v) in enumerate(top3.items())) + '</div>',
                unsafe_allow_html=True)

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

    # ── Baris 3: Status Segmen · Penjualan per Hari · Ringkasan Mingguan ──
    b1, b2, b3 = st.columns(3)
    with b1:
        with st.container(border=True):
            st.markdown('<span class="circle-btn">↗</span><div class="card-title">Status Segmen</div>', unsafe_allow_html=True)
            st.markdown(html_status_segmen(rfm_f), unsafe_allow_html=True)
    with b2:
        with st.container(border=True):
            porsi, hari_top, bars = html_okupansi(tr_f)
            st.markdown('<span class="circle-btn">▢</span><div class="card-title">Penjualan per Hari</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="stat-lbl" style="margin-top:8px">Hari puncak: {hari_top}</div>'
                        f'<div class="stat-val">{_id(porsi, 0)}%</div>' + bars, unsafe_allow_html=True)
    with b3:
        with st.container(border=True):
            fig_w, w_cur, w_prev, rentang = grafik_mingguan(tr_f)
            d = _delta(w_cur, w_prev)
            dh = "" if d is None else (f'<span class="delta {"up" if d >= 0 else "down"}" style="margin-left:6px">'
                                       f'{"▲" if d >= 0 else "▼"} {_id(abs(d), 1)}%</span>')
            st.markdown(f'<span class="card-sub" style="float:right;margin-top:3px">{rentang}</span>'
                        '<div class="card-title">Ringkasan Mingguan</div>'
                        f'<div style="margin:8px 0 2px 0"><span class="stat-val" style="font-size:26px">'
                        f'{format_rupiah_singkat(w_cur)}</span>{dh}</div>', unsafe_allow_html=True)
            st.plotly_chart(fig_w, key="pc_mingguan", config=CFG, **LEBAR)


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


def _blok_klaster(data, rfm, kolom_nama, crosstab, label="produk", sil="kpi"):
    if "Segment_Cluster" not in rfm.columns:
        info_box("Hasil K-Means belum tersedia pada data ini.")
        return
    k = data["kpi"]
    nilai_sil = k["silhouette"] if isinstance(sil, str) else sil
    teks_sil = "-" if nilai_sil is None else f"{nilai_sil:.3f}".replace(".", ",")
    m1, m2, m3 = st.columns(3)
    with m1:
        with st.container(border=True): st.metric("Jumlah Klaster (K)", rfm["Segment_Cluster"].nunique())
    with m2:
        with st.container(border=True): st.metric(f"Silhouette ({label})", teks_sil)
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
# BAGIAN 6 — SEGMENTASI CUSTOMER  (DIPERBAIKI)
# ════════════════════════════════════════════════════════════════

def halaman_segmentasi_customer():
    judul_halaman("Segmentasi Customer", "Segmentasi pelanggan berdasarkan Recency, Frequency, Monetary.")
    data = _data(); rc = data["rfm_customer"]
    if rc.empty:
        info_box("Data <b>RFM_Customer</b> tidak ditemukan atau kolom Recency, Frequency, Monetary tidak lengkap. "
                 "Unggah ulang data lewat menu Upload Data.")
        return
    kolom_nama = "NAMA_CUSTOMER" if "NAMA_CUSTOMER" in rc.columns else rc.columns[0]

    crosstab_c = None
    if "Segment_Cluster" in rc.columns:
        crosstab_c = (pd.crosstab(rc["Segment_RFM"], rc["Segment_Cluster"])
                      .reindex([s for s in URUTAN_SEGMEN if s in set(rc["Segment_RFM"])]))

    t1, t2 = st.tabs(["Segmentasi RFM", "Klaster K-Means"])
    with t1:
        _blok_rfm(rc, "Customer", kolom_nama)
    with t2:
        _blok_klaster(data, rc, kolom_nama, crosstab_c, "customer", _silhouette_label(rc))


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
    pasangan = (corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack().rename_axis(["Produk A", "Produk B"])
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
