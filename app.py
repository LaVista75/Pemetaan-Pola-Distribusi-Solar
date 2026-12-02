from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="Dashboard Pemetaan Distribusi Solar", layout="wide")

from business_understanding import render_business_understanding
from understand_preparation import (
    baca_berkas,
    render_data_preparation,
    render_data_understanding,
)
from feature_eda import render_feature_engineering, render_eda, _page_header
from kmeans import render_kmeans
from kmeans_pso import render_kmeans_pso
from evaluation import render_evaluation

# KONFIGURASI DASAR
APP_TITLE = "Pemetaan Pola Distribusi Solar Berdasarkan Wilayah"
APP_SUBTITLE = "PT. Justin Bintang Samudera Mandiri (JBSM)"
APP_METHOD = ""

# (slug, judul, ikon, deskripsi singkat, berkas modul terkait)
NAV_ITEMS: list[tuple[str, str, str, str, str]] = [
    ("business_understanding", "1. Business Understanding", "",
     "Konteks bisnis, tujuan, masalah, dan ruang lingkup analisis", "business_understanding.py"),
    ("data_understanding", "2. Data Understanding", "",
     "Pemahaman struktur, sumber, dan karakteristik data", "understand_preparation.py"),
    ("data_preparation", "3. Data Preparation", "",
     "Pembersihan & penyiapan data sebelum analisis", "understand_preparation.py"),
    ("feature_engineering", "4. Feature Engineering", "",
     "Pembentukan & pemilihan fitur clustering", "feature_eda.py"),
    ("eda", "5. Exploratory Data Analysis", "",
     "Eksplorasi sebaran & hubungan antar variabel", "feature_eda.py"),
    ("modeling", "6. Data Modeling", "",
     "Pemodelan clustering menggunakan K-Means dan K-Means + PSO",
     "kmeans.py, kmeans+pso.py"),
    ("evaluation", "7. Evaluation", "",
     "Evaluasi & perbandingan kualitas hasil clustering", "evaluation.py"),
]

DEFAULT_PAGE = "business_understanding"

# TEMA SIDEBAR
def inject_style() -> None:
    """Gaya visual sidebar: latar gelap, aksen biru, tipografi rapi."""
    st.markdown(
        """
        <style>
        :root {
            --sf-bg: #0F172A;
            --sf-bg-2: #16213D;
            --sf-accent: #38BDF8;
            --sf-text: #E2E8F0;
            --sf-muted: #94A3B8;
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, var(--sf-bg) 0%, var(--sf-bg-2) 100%);
            border-right: 1px solid rgba(148,163,184,.25);
        }
        section[data-testid="stSidebar"] * { color: var(--sf-text); }
        section[data-testid="stSidebar"] hr { border-color: rgba(148,163,184,.25); }
        /* Spesifisitas dinaikkan agar menang dari CSS bawaan stMarkdownContainer p */
        section[data-testid="stSidebar"] .sf-brand {
            display:flex; align-items:flex-start; gap:.65rem; margin:.1rem 0 .8rem 0 !important;
        }
        section[data-testid="stSidebar"] .sf-brand .dot {
            width:9px; height:9px; flex:0 0 9px; margin-top:.38rem; border-radius:50%;
            background: var(--sf-accent); box-shadow:0 0 12px var(--sf-accent);
        }
        section[data-testid="stSidebar"] .sf-brand-copy { min-width:0; }
        section[data-testid="stSidebar"] .sf-brand h2 {
            margin:0 !important; padding:0 !important; font-size:1.12rem;
            line-height:1.25 !important; letter-spacing:.1px; color:#fff;
        }
        section[data-testid="stSidebar"] p.sf-brand-sub {
            display:block !important; font-size:.8rem; font-weight:500;
            line-height:1.35 !important;
            color:var(--sf-muted) !important;
            margin:.16rem 0 0 !important; padding:0 !important;
        }
        section[data-testid="stSidebar"] p.sf-brand-org {
            display:block !important; font-size:.72rem; font-weight:500;
            line-height:1.35 !important; color:var(--sf-muted) !important;
            margin:.2rem 0 0 !important; padding:0 !important;
        }
        /* Judul grup: lebih besar & lebih tebal daripada nama fitur di bawahnya */
        section[data-testid="stSidebar"] p.sf-group {
            display:block !important; font-size:1rem; font-weight:700;
            line-height:1.45 !important; letter-spacing:.01em; text-transform:none;
            color:#F8FAFC !important;
            margin:.7rem 0 .7rem .1rem !important; padding:0 !important;
        }
        section[data-testid="stSidebar"] p.sf-foot {
            font-size:.7rem; line-height:1.4 !important; color:var(--sf-muted) !important;
            margin:.3rem 0 0 0 !important;
        }
        p.sf-page-title {
            font-size:1.6rem !important; font-weight:700; line-height:1.45 !important;
            margin:0 0 .15rem 0 !important; padding:.08rem 0 !important;
            color:#F8FAFC !important; overflow:visible;
        }
        p.sf-page-sub {
            color:#CBD5E1 !important; font-size:.92rem !important; font-weight:600;
            line-height:1.45 !important;
            margin:0 0 1rem 0 !important; padding:0 !important;
        }
        section[data-testid="stMain"] .block-container {
            width:100%;
            max-width:none;
            margin:0;
            padding:3.25rem 1.25rem 2rem;
        }

        /* ---------- Navigasi sidebar (tombol, bukan radio) ---------- */
        section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] { gap:.2rem; }
        section[data-testid="stSidebar"] div.stButton { width:100%; padding-left:.25rem; }
        section[data-testid="stSidebar"] div.stButton > button {
            width:100%; display:flex; align-items:center; justify-content:flex-start;
            gap:.45rem; text-align:left; height:auto; min-height:2.2rem;
            padding:.35rem .5rem; white-space:normal; overflow:visible;
            background:transparent; border:1px solid transparent; border-radius:8px;
            color:#CBD5E1; font-size:.95rem; font-weight:400; box-shadow:none;
            transition:background .13s ease, border-color .13s ease;
        }
        section[data-testid="stSidebar"] div.stButton > button p {
            font-size:.95rem; font-weight:400; line-height:1.35; margin:0;
            color:inherit; white-space:normal; overflow:visible;
        }
        section[data-testid="stSidebar"] div.stButton > button:hover {
            background:rgba(56,189,248,.12);
            border-color:rgba(56,189,248,.32); color:#fff;
        }
        /* dot transparan pada item non-aktif: penjaga indentasi, tanpa warna */
        section[data-testid="stSidebar"] div.stButton > button::before {
            content:""; flex:0 0 auto; width:8px; height:8px;
            border-radius:50%; background:transparent;
        }
        /* SATU-SATUNYA titik merah: item yang sedang dipilih */
        section[data-testid="stSidebar"] div.stButton > button[kind="primary"],
        section[data-testid="stSidebar"] div.stButton > button[data-testid="stBaseButton-primary"] {
            background:rgba(239,68,68,.14);
            border-color:rgba(239,68,68,.55);
            color:#fff; font-weight:600;
        }
        section[data-testid="stSidebar"] div.stButton > button[kind="primary"]::before,
        section[data-testid="stSidebar"] div.stButton > button[data-testid="stBaseButton-primary"]::before {
            background:#EF4444; box-shadow:0 0 10px #EF4444;
        }
        section[data-testid="stSidebar"] div.stButton > button[kind="primary"] p,
        section[data-testid="stSidebar"] div.stButton > button[data-testid="stBaseButton-primary"] p {
            font-weight:600; color:#fff;
        }
        section[data-testid="stSidebar"] div.stButton > button[kind="primary"]:hover,
        section[data-testid="stSidebar"] div.stButton > button[data-testid="stBaseButton-primary"]:hover {
            background:rgba(239,68,68,.22); border-color:rgba(239,68,68,.75);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

# HELPER NAVIGASI
def _menu(slug: str) -> tuple[str, str, str, str]:
    """Kembalikan (judul, ikon, deskripsi, berkas_modul) untuk sebuah slug."""
    for s, judul, ikon, deskripsi, berkas in NAV_ITEMS:
        if s == slug:
            return judul, ikon, deskripsi, berkas
    return slug, "•", "", ""

def _set_page(slug: str) -> None:
    """Callback klik item nav — satu-satunya penentu halaman aktif."""
    st.session_state.page = slug

def init_state() -> None:
    st.session_state.setdefault("page", DEFAULT_PAGE)
    st.session_state.setdefault("raw_df", None)
    st.session_state.setdefault("nama_berkas", "-")
    st.session_state.setdefault("nama_sheet", "")
    st.session_state.setdefault("tanda_berkas", None)

# SIDEBAR
def render_sidebar() -> None:
    with st.sidebar:
        st.markdown(
            f'<div class="sf-brand"><span class="dot"></span><div class="sf-brand-copy">'
            f'<h2>{APP_TITLE}</h2><p class="sf-brand-sub">{APP_SUBTITLE}</p>'
            f'<p class="sf-brand-org">{APP_METHOD}</p></div></div>',
            unsafe_allow_html=True,
        )

        # 1) Upload berkas paling atas
        st.markdown('<p class="sf-group">Unggah Data</p>', unsafe_allow_html=True)
        berkas = st.file_uploader(
            "Unggah berkas data",
            type=["csv", "xlsx", "xls"],
            label_visibility="collapsed",
            help="Format didukung: CSV, XLSX, XLS.",
        )
        if berkas is not None:
            tanda = f"{berkas.name}:{berkas.size}"
            if tanda != st.session_state.tanda_berkas:
                try:
                    df, sheet = baca_berkas(berkas.getvalue(), berkas.name)
                    st.session_state.raw_df = df
                    st.session_state.nama_berkas = berkas.name
                    st.session_state.nama_sheet = sheet
                    st.session_state.tanda_berkas = tanda
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Gagal membaca berkas: {exc}")

        data = st.session_state.raw_df
        if data is not None:
            st.caption(
                f"**{st.session_state.nama_berkas}**  \n"
                f"{data.shape[0]:,} baris × {data.shape[1]:,} kolom".replace(",", ".")
            )
            if st.button("Hapus berkas", key="nav_hapus_berkas"):
                st.session_state.raw_df = None
                st.session_state.nama_berkas = "-"
                st.session_state.nama_sheet = ""
                st.session_state.tanda_berkas = None
                st.rerun()
        else:
            st.caption("Belum ada berkas diunggah.")

        # 2) Header siklus + 3) daftar siklus
        st.markdown('<p class="sf-group">SIKLUS DATA SAINS</p>', unsafe_allow_html=True)
        for slug, judul, ikon, _deskripsi, _berkas in NAV_ITEMS:
            label = judul.replace(". ", r"\. ", 1)
            st.button(
                f"{ikon}  {label}",
                key=f"nav_{slug}",
                type="primary" if st.session_state.page == slug else "secondary",
                on_click=_set_page,
                args=(slug,),
            )

        st.markdown('<p class="sf-group">Fadil Al Varis</p>', unsafe_allow_html=True)
        st.caption("")
        st.caption("")
        st.markdown(
            '<p class="sf-foot">Prototype Dashboard</p>', unsafe_allow_html=True
        )

# KONTEN HALAMAN (PLACEHOLDER)
def render_placeholder(slug: str) -> None:
    """Tampilkan judul halaman + kotak placeholder. Isi fitur menyusul."""
    judul, ikon, deskripsi, berkas = _menu(slug)

    st.markdown(
        f'<p class="sf-page-title">{ikon} {judul}</p>'
        f'<p class="sf-page-sub">{deskripsi}</p>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div style="border:1px dashed #CBD5E1;border-radius:12px;padding:2.4rem 1.4rem;
                    text-align:center;background:#F8FAFC;">
            <div style="font-size:2rem;">{ikon}</div>
            <div style="font-weight:700;color:#1E293B;margin-top:.4rem;">
                Halaman {judul} belum diisi
            </div>
            <div style="color:#475569;font-size:.88rem;font-weight:600;margin-top:.3rem;">
                {deskripsi}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(f"Modul terkait: `{berkas}`")

def main() -> None:
    init_state()
    inject_style()
    render_sidebar()

    slug = st.session_state.page
    if not any(s == slug for s, *_ in NAV_ITEMS):
        slug = DEFAULT_PAGE
        st.session_state.page = slug

    raw_df = st.session_state.raw_df
    cleaned_df = st.session_state.get("cleaned_df")
    prep_df = cleaned_df if cleaned_df is not None else raw_df
    if slug == "business_understanding":
        judul, _ikon, deskripsi, _berkas = _menu(slug)
        render_business_understanding(judul, deskripsi, raw_df)
    elif slug == "data_understanding":
        judul, _ikon, deskripsi, _berkas = _menu(slug)
        render_data_understanding(
            raw_df,
            st.session_state.nama_berkas,
            st.session_state.nama_sheet,
            judul,
            deskripsi,
        )
    elif slug == "data_preparation":
        judul, _ikon, deskripsi, _berkas = _menu(slug)
        render_data_preparation(
            raw_df,
            judul,
            deskripsi,
            st.session_state.nama_berkas,
            st.session_state.nama_sheet,
        )
    elif slug == "feature_engineering":
        judul, _ikon, deskripsi, _berkas = _menu(slug)
        render_feature_engineering(
            prep_df,
            judul,
            deskripsi,
            st.session_state.nama_berkas,
            st.session_state.nama_sheet,
        )
    elif slug == "eda":
        judul, _ikon, deskripsi, _berkas = _menu(slug)
        render_eda(
            prep_df,
            judul,
            deskripsi,
            st.session_state.nama_berkas,
            st.session_state.nama_sheet,
        )
    elif slug == "modeling":
        judul, _ikon, deskripsi, _berkas = _menu(slug)
        _page_header(judul, deskripsi)
        selected_model = st.selectbox(
            "Pilih model yang ingin dijalankan",
            [
                "K-Means+PSO with Outlier",
                "K-Means+PSO no Outlier",
                "K-Means+PSO_PCA",
                "K-Means with Outlier",
                "K-Means no Outlier",
                "K-Means_PCA",
            ],
            key="modeling_selected_model",
        )
        if selected_model == "K-Means+PSO with Outlier":
            render_kmeans_pso(
                prep_df,
                "K-Means+PSO with Outlier",
                "K-Means dengan centroid awal PSO menggunakan dataset cek outlier",
                st.session_state.nama_berkas,
                st.session_state.nama_sheet,
                model_df=st.session_state.get("fe_result"),
                session_prefix="kmeans_pso_wout",
                dataset_label="Dataset Cek Outlier",
            )
        elif selected_model == "K-Means+PSO no Outlier":
            render_kmeans_pso(
                prep_df,
                "K-Means+PSO no Outlier",
                "K-Means dengan centroid awal PSO menggunakan dataset setelah penanganan outlier",
                st.session_state.nama_berkas,
                st.session_state.nama_sheet,
                model_df=st.session_state.get("eda_after_outlier"),
                session_prefix="kmeans_pso_nooutlier",
                dataset_label="Dataset Setelah Penanganan Outlier",
            )
        elif selected_model == "K-Means+PSO_PCA":
            render_kmeans_pso(
                prep_df,
                "K-Means+PSO_PCA",
                "K-Means dengan centroid awal PSO menggunakan dataset denormalisasi PCA no Outlier",
                st.session_state.nama_berkas,
                st.session_state.nama_sheet,
                model_df=st.session_state.get("eda_denormalized"),
                session_prefix="kmeans_pso_pca",
                dataset_label="Dataset Denormalisasi PCA no Outlier",
            )
        elif selected_model == "K-Means with Outlier":
            render_kmeans(
                prep_df,
                "K-Means with Outlier",
                "K-Means menggunakan dataset cek outlier",
                st.session_state.nama_berkas,
                st.session_state.nama_sheet,
                model_df=st.session_state.get("fe_result"),
                session_prefix="kmeans_wout",
                dataset_label="Dataset Cek Outlier",
            )
        elif selected_model == "K-Means no Outlier":
            render_kmeans(
                prep_df,
                "K-Means no Outlier",
                "K-Means menggunakan dataset setelah penanganan outlier",
                st.session_state.nama_berkas,
                st.session_state.nama_sheet,
                model_df=st.session_state.get("eda_after_outlier"),
                session_prefix="kmeans_nooutlier",
                dataset_label="Dataset Setelah Penanganan Outlier",
            )
        else:
            render_kmeans(
                prep_df,
                "K-Means_PCA",
                "K-Means menggunakan dataset denormalisasi PCA no Outlier",
                st.session_state.nama_berkas,
                st.session_state.nama_sheet,
                model_df=st.session_state.get("eda_denormalized"),
                session_prefix="kmeans_pca",
                dataset_label="Dataset Denormalisasi PCA no Outlier",
            )

    elif slug == "evaluation":
        judul, _ikon, deskripsi, _berkas = _menu(slug)
        render_evaluation(
            prep_df,
            judul,
            deskripsi,
            st.session_state.nama_berkas,
            st.session_state.nama_sheet,
        )
    else:
        render_placeholder(slug)

if __name__ == "__main__":
    main()
