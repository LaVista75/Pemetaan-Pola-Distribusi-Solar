"""Halaman 1 (Data Understanding) dan 2 (Data Preparation)."""

from __future__ import annotations

import csv
import io
import re

import pandas as pd
import streamlit as st


# ---------------------------------------------------------------------------
# PEMBACAAN BERKAS (CSV / Excel)
# ---------------------------------------------------------------------------
def _decode_bytes(data: bytes) -> str:
    """Ubah bytes menjadi teks dengan beberapa kandidat encoding."""
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


def _sniff_sep(text: str) -> str:
    """Tebak pemisah kolom CSV (; , tab |)."""
    sample = "\n".join(text.splitlines()[:30])
    try:
        return csv.Sniffer().sniff(sample, delimiters=";,\t|").delimiter
    except csv.Error:
        counts = {sep: sample.count(sep) for sep in (";", ",", "\t", "|")}
        best = max(counts, key=counts.get)
        return best if counts[best] > 0 else ","


def _norm_col(name: object) -> str:
    """Rapikan nama kolom: hapus baris baru & spasi berlebih."""
    if name is None or (isinstance(name, float) and pd.isna(name)):
        return ""
    return re.sub(r"\s+", " ", str(name)).strip()


def _detect_header_row(raw: pd.DataFrame) -> int | None:
    """Cari baris header di antara baris-baris awal (abaikan judul/preamble)."""
    limit = min(len(raw), 20)
    best_idx: int | None = None
    best_score = 0
    for i in range(limit):
        vals = [_norm_col(v) for v in raw.iloc[i].tolist()]
        text_cells = [
            v for v in vals
            if v and not re.fullmatch(r"[-+]?\d+(?:[.,]\d+)?", v)
        ]
        if len(text_cells) > best_score:
            best_idx, best_score = i, len(text_cells)
    return best_idx if best_score >= 2 else None


def _frame_from_raw(raw: pd.DataFrame) -> pd.DataFrame:
    """Bangun DataFrame rapi dari tabel mentah (deteksi header, buang baris kosong)."""
    raw = raw.dropna(axis=1, how="all").reset_index(drop=True)
    if raw.empty:
        return pd.DataFrame()

    header_idx = _detect_header_row(raw)
    if header_idx is None:
        df = raw.copy()
        df.columns = [f"Kolom {i + 1}" for i in range(df.shape[1])]
    else:
        header = [_norm_col(v) for v in raw.iloc[header_idx].tolist()]
        # Isi header kosong dari baris di atasnya (mis. "STOCK" yang letaknya satu baris di atas)
        for j, h in enumerate(header):
            if h == "":
                for r in range(header_idx - 1, max(header_idx - 4, -1), -1):
                    val = _norm_col(raw.iloc[r, j]) if r >= 0 and j < raw.shape[1] else ""
                    if val and not re.fullmatch(r"[-+]?\d+(?:[.,]\d+)?", val):
                        header[j] = val
                        break
        df = raw.iloc[header_idx + 1:].reset_index(drop=True)
        df.columns = header

    keep = [
        col for col in df.columns
        if not (col == "" and df[col].isna().all())
    ]
    df = df.loc[:, keep].copy()

    seen: dict[str, int] = {}
    new_cols: list[str] = []
    for col in df.columns:
        name = col if col else "Kolom"
        if name in seen:
            seen[name] += 1
            name = f"{name}.{seen[name]}"
        else:
            seen[name] = 0
        new_cols.append(name)
    df.columns = new_cols

    df = df.dropna(axis=0, how="all").reset_index(drop=True)
    return df


def _read_csv(data: bytes) -> pd.DataFrame:
    text = _decode_bytes(data)
    sep = _sniff_sep(text)
    raw = pd.read_csv(
        io.StringIO(text),
        sep=sep,
        header=None,
        dtype=str,
        engine="python",
        skip_blank_lines=False,
    )
    return _frame_from_raw(raw)


def _read_excel(data: bytes) -> tuple[pd.DataFrame, str]:
    """Baca semua sheet Excel, pilih sheet dengan tabel data terbanyak."""
    xls = pd.ExcelFile(io.BytesIO(data))
    best_df: pd.DataFrame | None = None
    best_sheet = ""
    best_rows = -1
    for sheet in xls.sheet_names:
        raw = pd.read_excel(xls, sheet_name=sheet, header=None)
        df = _frame_from_raw(raw)
        if df.shape[0] > best_rows:
            best_df, best_sheet, best_rows = df, sheet, df.shape[0]
    return (best_df if best_df is not None else pd.DataFrame()), best_sheet


def baca_berkas(data: bytes, nama: str) -> tuple[pd.DataFrame, str]:
    """Baca berkas CSV/XLSX/XLS menjadi (DataFrame, nama_sheet)."""
    if nama.lower().endswith(".csv"):
        stem = nama.rsplit(".", 1)[0] if "." in nama else nama
        return _read_csv(data), stem
    return _read_excel(data)


# ---------------------------------------------------------------------------
# REKAPAN DATA UNDERSTANDING
# ---------------------------------------------------------------------------
def _to_numeric(series: pd.Series) -> pd.Series:
    """Konversi kolom ke angka, mendukung format ribuan Indonesia (1.234,5)."""
    if not pd.api.types.is_numeric_dtype(series):
        text = series.astype("string").str.strip()
        thousands = text.str.match(r"^-?\d{1,3}(?:\.\d{3})+$", na=False)
        decimal_comma = text.str.match(r"^-?\d+(?:,\d+)?$", na=False)
        text = text.mask(thousands, text.str.replace(".", "", regex=False))
        text = text.mask(decimal_comma, text.str.replace(",", ".", regex=False))
        series = text
    return pd.to_numeric(series, errors="coerce")


def _infer_type(series: pd.Series) -> str:
    """Tebak tipe data kolom untuk keperluan rekapan."""
    non_null = series.dropna()
    if non_null.empty:
        return "Kosong"
    if _to_numeric(non_null).notna().mean() >= 0.9:
        return "Angka"
    try:
        parsed = pd.to_datetime(
            non_null, errors="coerce", dayfirst=True, format="mixed"
        )
    except (ValueError, TypeError):
        parsed = pd.to_datetime(non_null, errors="coerce", dayfirst=True)
    if parsed.notna().mean() >= 0.9:
        return "Tanggal"
    return "Teks"


def _format_int(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def _page_header(judul: str, deskripsi: str) -> None:
    with st.container(border=True):
        st.markdown(
            f'<p class="sf-page-title">{judul}</p>'
            f'<p class="sf-page-sub">{deskripsi}</p>',
            unsafe_allow_html=True,
        )


def _placeholder_box(judul: str, deskripsi: str) -> None:
    with st.container(border=True):
        st.markdown(f"**Halaman {judul} belum diisi**")
        st.write(deskripsi)


def _find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Cari kolom berdasarkan nama (case-insensitive)."""
    for col in df.columns:
        low = str(col).lower()
        for cand in candidates:
            if cand in low:
                return col
    return None


def _parse_dates(series: pd.Series) -> pd.Series:
    """Parse kolom tanggal dengan format dayfirst."""
    return pd.to_datetime(series, errors="coerce", dayfirst=True, format="mixed")


def _fmt_date(value) -> str:
    if pd.isna(value):
        return "-"
    return pd.Timestamp(value).strftime("%d/%m/%Y")


def _format_number(value: object) -> str:
    if pd.isna(value):
        return "-"
    number = float(value)
    if number.is_integer():
        return _format_int(int(number))
    return f"{number:,.2f}".replace(",", "_").replace(".", ",").replace("_", ".")


def _stock_col(data: pd.DataFrame) -> str | None:
    return _find_col(data, ["stock", "stok", "persediaan"])


def _render_data_understanding_tabs(data: pd.DataFrame, nama_berkas: str, nama_sheet: str) -> None:
    """Render ringkasan, pratinjau data, dan pemeriksaan kualitas dataset."""
    import plotly.graph_objects as go

    date_col = _find_col(data, ["tanggal", "date", "waktu", "bulan", "month"])
    dates = _parse_dates(data[date_col]) if date_col else pd.Series(dtype="datetime64[ns]")
    valid_dates = dates.dropna()

    # Nilai filter dari sesi sebelumnya (default: semua periode)
    use_all_period = st.session_state.get("use_all_period", True)
    if use_all_period or valid_dates.empty:
        filtered = data.copy()
        filtered_dates = dates
    else:
        min_date = valid_dates.min().date()
        max_date = valid_dates.max().date()
        selected = st.session_state.get("understanding_preview_dates", (min_date, max_date))
        if isinstance(selected, tuple) and len(selected) == 2:
            start_date, end_date = selected
        else:
            start_date, end_date = min_date, max_date
        mask = dates.dt.date.between(start_date, end_date)
        filtered = data.loc[mask.fillna(False)].copy()
        filtered_dates = dates.loc[mask.fillna(False)]

    filtered_valid_dates = filtered_dates.dropna()
    if filtered_valid_dates.empty:
        period_text = "-"
    else:
        period_text = (
            f"{_fmt_date(filtered_valid_dates.min())} – {_fmt_date(filtered_valid_dates.max())}"
        )

    masuk_col = _find_col(filtered, ["masuk"])
    keluar_col = _find_col(filtered, ["keluar"])
    masuk_total = _to_numeric(filtered[masuk_col]).sum() if masuk_col else None
    keluar_total = _to_numeric(filtered[keluar_col]).sum() if keluar_col else None
    dup_count = int(filtered.duplicated().sum())

    summary_tab, preview_tab = st.tabs(["Ringkasan Data", "Pratinjau Data"])

    # ---------- Tab 1: Ringkasan Data ----------
    with summary_tab:
        st.markdown(
            """
            <style>
            .st-key-understanding_metrics [data-testid="stVerticalBlockBorderWrapper"] {
                height: 8.5rem !important;
                min-height: 8.5rem !important;
                box-sizing: border-box;
            }
            .st-key-understanding_metrics .stMetric {
                min-height: 5rem;
            }
            .st-key-understanding_metrics [data-testid="stMetricLabel"],
            .st-key-understanding_metrics [data-testid="stMetricLabel"] p {
                font-size: 0.9rem !important;
                line-height: 1.2;
                white-space: normal !important;
                overflow: visible !important;
                text-overflow: clip !important;
            }
            .st-key-understanding_metrics [data-testid="stMetricValue"],
            .st-key-understanding_metrics [data-testid="stMetricValue"] p {
                font-size: 1.1rem !important;
                line-height: 1.2;
                white-space: nowrap !important;
                overflow: visible !important;
                text-overflow: clip !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        metric_values = [
            ("Jumlah Baris", _format_int(len(filtered))),
            ("Jumlah Kolom", _format_int(filtered.shape[1])),
            ("Periode Data", period_text),
            ("Data Duplikat", _format_int(dup_count)),
            ("Total Missing Value", _format_int(int(filtered.isna().sum().sum()))),
            ("Total Solar Masuk (Liter)", _format_number(masuk_total) if masuk_total is not None else "-"),
            ("Total Solar Keluar (Liter)", _format_number(keluar_total) if keluar_total is not None else "-"),
        ]
        with st.container(key="understanding_metrics"):
            row1 = metric_values[:5]
            row2 = metric_values[5:]
            for column, (label, value) in zip(st.columns(5, gap="small"), row1):
                with column.container(border=True):
                    st.metric(label, value)

            for column, (label, value) in zip(st.columns(2, gap="small"), row2):
                with column.container(border=True):
                    st.metric(label, value)

        st.markdown("### Sumber Dataset:")
        with st.container(border=True):
            st.markdown(f"**Nama File:** {nama_berkas}")
            if nama_sheet:
                st.markdown(f"**Sheet:** {nama_sheet}")
            else:
                st.markdown("**Format:** CSV (tanpa sheet)")

        # Pilihan jumlah baris (dinamis)
        base_options = [10, 20, 50, 100]
        allowed = [n for n in base_options if n <= len(filtered)]
        row_options: list = allowed + ["Semua"]
        n_rows = st.selectbox(
            "Tampilkan baris",
            row_options,
            index=0,
            key="understanding_preview_rows",
        )
        if n_rows == "Semua":
            view = filtered
        else:
            view = filtered.head(int(n_rows))

        # Kontrol periode (di bawah menu tampilkan baris)
        use_all_period_widget = st.checkbox(
            "Gunakan semua periode", value=use_all_period, key="use_all_period"
        )
        if not use_all_period_widget and not valid_dates.empty:
            min_date = valid_dates.min().date()
            max_date = valid_dates.max().date()
            st.date_input(
                "Rentang tanggal",
                value=st.session_state.get("understanding_preview_dates", (min_date, max_date)),
                min_value=min_date,
                max_value=max_date,
                key="understanding_preview_dates",
            )

        with st.container(border=True):
            st.markdown(
                "Tabel di bawah menampilkan isi dataset sesuai jumlah baris dan "
                "periode yang dipilih. Data masih berasal dari file yang diunggah "
                "dan belum melalui proses pembersihan pada tahap Data Preparation."
            )
        st.dataframe(view, width="stretch", height=440)
        st.caption(f"Menampilkan {len(view)} dari {_format_int(len(filtered))} baris (total data: {_format_int(len(data))}).")

    # ---------- Tab 2: Pratinjau Data (Kualitas) ----------
    with preview_tab:
        total_rows = len(filtered)
        missing_rows = []
        for col in filtered.columns:
            missing_count = int(filtered[col].isna().sum())
            missing_rows.append({
                "Kolom": col,
                "Jumlah Kosong": missing_count,
                "Persen Kosong": (missing_count / total_rows * 100) if total_rows else 0.0,
            })
        missing_df = pd.DataFrame(missing_rows)
        st.subheader("Missing Value per Kolom")
        with st.container(border=True):
            st.markdown(
                "Tabel dan grafik berikut menunjukkan jumlah serta persentase "
                "data kosong pada setiap kolom. Informasi ini membantu mengenali "
                "kolom yang perlu diperiksa sebelum analisis."
            )
        st.dataframe(missing_df, width="stretch", hide_index=True)

        if not missing_df.empty:
            # Tabel: Kolom, Terisi, Kosong, Persen Kosong
            detail_rows = []
            for col in filtered.columns:
                miss = int(filtered[col].isna().sum())
                filled = int(filtered[col].notna().sum())
                total = miss + filled
                detail_rows.append({
                    "Kolom": col,
                    "Terisi": filled,
                    "Kosong": miss,
                    "Persen Kosong": f"{(miss / total * 100):.1f}%" if total else "0.0%",
                })
            detail_df = pd.DataFrame(detail_rows)
            st.dataframe(detail_df, width="stretch", hide_index=True)

            # Bar chart horizontal stacked 100%
            chart_df = detail_df.iloc[::-1].reset_index(drop=True)
            fig = go.Figure()
            fig.add_trace(go.Bar(
                y=chart_df["Kolom"],
                x=chart_df["Terisi"],
                name="Terisi",
                orientation="h",
                marker_color="#22C55E",
                text=[f"<b>{(r['Terisi']/(r['Terisi']+r['Kosong'])*100):.1f}%</b>" if (r['Terisi']+r['Kosong']) else "0.0%" for _, r in chart_df.iterrows()],
                textposition="inside",
                textfont=dict(color="white", size=11),
            ))
            fig.add_trace(go.Bar(
                y=chart_df["Kolom"],
                x=chart_df["Kosong"],
                name="Kosong",
                orientation="h",
                marker_color="#EF4444",
                text=[f"<b>{(r['Kosong']/(r['Terisi']+r['Kosong'])*100):.1f}%</b>" if (r['Terisi']+r['Kosong']) else "0.0%" for _, r in chart_df.iterrows()],
                textposition="inside",
                textfont=dict(color="white", size=11),
            ))
            longest_label = max(len(str(column)) for column in chart_df["Kolom"])
            chart_left_margin = max(110, min(260, int(longest_label * 6.2 + 28)))
            fig.update_layout(
                barmode="stack",
                barnorm="percent",
                xaxis_title="Persentase (%)",
                yaxis_title="",
                yaxis=dict(tickangle=0, automargin=True, tickfont=dict(size=12, color="#FFFFFF")),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
                margin=dict(t=30, b=40, l=chart_left_margin, r=12),
                height=max(380, 40 * len(chart_df)),
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Statistik Dasar Kolom Angka")
        with st.container(border=True):
            st.markdown(
                "Tabel berikut menampilkan nilai minimum, maksimum, dan rata-rata "
                "pada kolom MASUK, KELUAR, dan STOCK untuk menggambarkan rentang nilainya."
            )
        stock_col = _stock_col(filtered)
        statistic_cols = [
            ("MASUK", masuk_col),
            ("KELUAR", keluar_col),
            ("STOCK", stock_col),
        ]
        stat_rows = []
        for label, col in statistic_cols:
            if col is None:
                continue
            values = _to_numeric(filtered[col])
            stat_rows.append({
                "Kolom": label,
                "Minimum": values.min(),
                "Maksimum": values.max(),
                "Rata-rata": values.mean(),
            })
        if stat_rows:
            st.dataframe(pd.DataFrame(stat_rows), width="stretch", hide_index=True)
        else:
            st.write("Kolom MASUK, KELUAR, dan STOCK tidak ditemukan.")


def render_data_understanding(
    data: pd.DataFrame | None,
    nama_berkas: str = "-",
    nama_sheet: str = "",
    judul: str = "1. Data Understanding",
    deskripsi: str = "Pemahaman struktur, sumber, dan karakteristik data",
) -> None:
    """Halaman 1: ringkasan dan pemeriksaan dataset yang diunggah."""
    with st.container(border=True):
        st.markdown(f"### {judul}")
        st.write(deskripsi)

    if data is None:
        with st.container(border=True):
            st.write("Unggah berkas CSV atau Excel melalui sidebar untuk melihat analisis data.")
        return
    if data.empty:
        st.warning("Berkas berhasil dibaca, tetapi tidak ada baris data yang terdeteksi.")
        return

    _render_data_understanding_tabs(data, nama_berkas, nama_sheet)


def render_data_preparation(
    data: pd.DataFrame | None,
    judul: str = "Tahap 2. Data Preparation",
    deskripsi: str = "Pembersihan & penyiapan data sebelum analisis",
    nama_berkas: str = "-",
    nama_sheet: str = "",
) -> None:
    """Halaman 2: pembersihan & penyiapan data sebelum analisis."""
    _page_header(judul, deskripsi)

    if data is None:
        st.info("Unggah berkas data pada sidebar terlebih dahulu.")
        return
    if data.empty:
        st.warning("Berkas berhasil dibaca, tetapi tidak ada baris data yang terdeteksi.")
        return

    st.markdown("<style>.stMetric{min-height:5.5rem;} [data-testid='stMetricValue']{font-size:0.95rem !important;} [data-testid='stMetricLabel']{font-size:0.75rem !important;}</style>", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Data Sebelum Cleaning", "Proses Cleaning", "Data Sesudah Cleaning", "Perbandingan Visual"]
    )

    # ---------- Tab 1: Data Sebelum Cleaning ----------
    with tab1:
        st.subheader("Data Mentah (Sebelum Cleaning)")

        # Kotak ringkasan (sama seperti Data Understanding)
        date_col = _find_col(data, ["tanggal", "date", "waktu", "bulan", "month"])
        dates = _parse_dates(data[date_col]) if date_col else pd.Series(dtype="datetime64[ns]")
        valid_dates = dates.dropna()
        if valid_dates.empty:
            period_text = "-"
        else:
            period_text = f"{_fmt_date(valid_dates.min())} – {_fmt_date(valid_dates.max())}"

        masuk_col = _find_col(data, ["masuk"])
        keluar_col = _find_col(data, ["keluar"])
        masuk_total = _to_numeric(data[masuk_col]).sum() if masuk_col else None
        keluar_total = _to_numeric(data[keluar_col]).sum() if keluar_col else None
        dup_count = int(data.duplicated().sum())

        metrics = st.columns(6)
        metric_values = [
            ("Jumlah Baris", _format_int(len(data))),
            ("Jumlah Kolom", _format_int(data.shape[1])),
            ("Periode Data", period_text),
            ("Data Duplikat", _format_int(dup_count)),
            ("Total Missing Value", _format_int(int(data.isna().sum().sum()))),
            ("Total Volume Keluar (Liter)", _format_number(keluar_total) if keluar_total is not None else "-"),
        ]
        for column, (label, value) in zip(metrics, metric_values):
            with column.container(border=True):
                st.metric(label, value, help=period_text if label == "Periode Data" else None)

        st.markdown("### Sumber Dataset:")
        with st.container(border=True):
            st.markdown(f"**Nama File:** {nama_berkas}")
            if nama_sheet:
                st.markdown(f"**Sheet:** {nama_sheet}")
            else:
                st.markdown("**Format:** CSV (tanpa sheet)")

        # Filter jumlah baris (seperti Data Understanding)
        base_options = [10, 20, 50, 100]
        allowed = [n for n in base_options if n <= len(data)]
        row_options = allowed + ["Semua"]
        n_rows = st.selectbox(
            "Tampilkan baris",
            row_options,
            index=0,
            key="prep_preview_rows",
        )
        if n_rows == "Semua":
            view = data
        else:
            view = data.head(int(n_rows))
        with st.container(border=True):
            st.markdown(
                "Dataset pada tab ini merupakan data awal yang akan digunakan "
                "dalam proses cleaning."
            )
        st.dataframe(view, width="stretch", height=400)
        st.caption(f"Menampilkan {len(view)} dari {_format_int(len(data))} baris.")

    # ---------- Tab 2: Proses Cleaning ----------
    with tab2:
        st.subheader("Pilih Variabel & Tangani Missing Value")
        with st.container(border=True):
            st.markdown(
                "Kolom yang dipilih akan digunakan pada dataset hasil cleaning. "
                "Jika penanganan missing value diaktifkan, baris dengan nilai "
                "kosong pada kolom terpilih akan dihapus."
            )

        def _sync_select_all():
            val = st.session_state.get("prep_select_all", True)
            for c in data.columns:
                st.session_state[f"prep_var_{c}"] = val

        def _sync_individual():
            st.session_state["prep_select_all"] = all(
                st.session_state.get(f"prep_var_{c}", False) for c in data.columns
            )

        # Persisted selection survives page switches (Streamlit clears widget state when unrendered)
        if "prep_selected_cols" not in st.session_state:
            st.session_state["prep_selected_cols"] = list(data.columns)
        persisted_selected = [c for c in st.session_state["prep_selected_cols"] if c in data.columns]
        persisted_select_all = (len(persisted_selected) == len(data.columns))

        # Restore widget state from persisted selection
        if "prep_select_all" not in st.session_state:
            st.session_state["prep_select_all"] = persisted_select_all
        for c in data.columns:
            key = f"prep_var_{c}"
            if key not in st.session_state:
                st.session_state[key] = c in persisted_selected
        if "prep_handle_missing" not in st.session_state:
            st.session_state["prep_handle_missing"] = True

        st.checkbox("Pilih Semua Variabel", key="prep_select_all", on_change=_sync_select_all)

        st.markdown("**Pilih variabel yang digunakan:**")
        _display_labels = {
            "KETERANGAN": "KETERANGAN (Armada Pengangkut Solar)",
            "MASUK": "MASUK (Volume Solar Masuk)",
            "KELUAR": "KELUAR (Volume Solar Keluar)",
            "VOLUME MASUK": "MASUK (Volume Solar Masuk)",
            "VOLUME KELUAR": "KELUAR (Volume Solar Keluar)",
        }
        def _label(col_name):
            up = str(col_name).strip().upper()
            for key, val in _display_labels.items():
                if key in up:
                    return val
            return col_name
        selected_cols = []
        cols = st.columns(3)
        for i, col_name in enumerate(data.columns):
            with cols[i % 3]:
                if st.checkbox(_label(col_name), key=f"prep_var_{col_name}", on_change=_sync_individual):
                    selected_cols.append(col_name)
        # Persist selection so it survives page switches
        st.session_state["prep_selected_cols"] = list(selected_cols) if selected_cols else persisted_selected
        handle_missing = st.checkbox("Tangani missing value", key="prep_handle_missing")

        if st.button("Jalankan Cleaning", key="prep_run_cleaning"):
            if not selected_cols:
                st.warning("Pilih minimal satu variabel.")
            else:
                working = data[selected_cols].copy()
                before_rows = len(data)
                before_cols = len(data.columns)
                if handle_missing:
                    working = working.dropna().reset_index(drop=True)
                st.session_state.cleaned_df = working
                st.session_state.cleaned_cols = selected_cols
                st.session_state.cleaned_summary = f"Data berhasil di-cleaning. Sisa {len(working)} baris dari {before_rows} baris, {len(working.columns)} kolom dari {before_cols} kolom."

                st.session_state.cleaning_summary_table = pd.DataFrame(
                    [
                        {"Item": "Jumlah Baris", "Sebelum Cleaning": before_rows, "Di Hapus": before_rows - len(working), "Sesudah Cleaning": len(working)},
                        {"Item": "Jumlah Kolom", "Sebelum Cleaning": before_cols, "Di Hapus": before_cols - len(working.columns), "Sesudah Cleaning": len(working.columns)},
                    ]
                )

        if "cleaned_df" in st.session_state and st.session_state.cleaned_df is not None:
            if st.session_state.get("cleaned_summary"):
                st.success(st.session_state.cleaned_summary)
            st.markdown("### Tabel Ringkasan :")
            with st.container(border=True):
                st.markdown(
                    "Tabel ini merangkum perubahan jumlah baris dan kolom "
                    "setelah proses cleaning."
                )
            if "cleaning_summary_table" in st.session_state:
                st.dataframe(st.session_state.cleaning_summary_table, width="stretch", hide_index=True)

    # ---------- Tab 3: Data Sesudah Cleaning ----------
    with tab3:
        cleaned = st.session_state.get("cleaned_df", data.drop_duplicates().reset_index(drop=True))

        # Sub menu Data Sesudah Cleaning
        st.markdown("### Data Sesudah Cleaning :")
        date_col_c = _find_col(cleaned, ["tanggal", "date", "waktu", "bulan", "month"])
        dates_c = _parse_dates(cleaned[date_col_c]) if date_col_c else pd.Series(dtype="datetime64[ns]")
        valid_dates_c = dates_c.dropna()
        period_text_c = (
            f"{_fmt_date(valid_dates_c.min())} – {_fmt_date(valid_dates_c.max())}"
            if not valid_dates_c.empty
            else "-"
        )
        keluar_col_c = _find_col(cleaned, ["keluar"])
        keluar_total_c = _to_numeric(cleaned[keluar_col_c]).sum() if keluar_col_c else None
        dup_count_c = int(cleaned.duplicated().sum())
        total_missing_c = int(cleaned.isna().sum().sum())

        metrics_after = st.columns(6)
        metric_vals_after = [
            ("Jumlah Baris", _format_int(len(cleaned))),
            ("Jumlah Kolom", _format_int(cleaned.shape[1])),
            ("Periode Data", period_text_c),
            ("Data Duplikat", _format_int(dup_count_c)),
            ("Total Missing Value", _format_int(total_missing_c)),
            ("Total Volume Keluar (Liter)", _format_number(keluar_total_c) if keluar_total_c is not None else "-"),
        ]
        for column, (label, value) in zip(metrics_after, metric_vals_after):
            with column.container(border=True):
                st.metric(label, value, help=period_text_c if label == "Periode Data" else None)

        # Tabel Data Sesudah Cleaning
        st.markdown("### Tabel Data Sesudah Cleaning :")
        base_options = [10, 20, 50, 100]
        allowed = [n for n in base_options if n <= len(cleaned)]
        row_options = allowed + ["Semua"]
        n_rows = st.selectbox("Tampilkan baris", row_options, index=0, key="post_clean_rows")
        view = cleaned if n_rows == "Semua" else cleaned.head(int(n_rows))
        with st.container(border=True):
            if isinstance(st.session_state.get("cleaned_df"), pd.DataFrame):
                st.markdown(
                    "Tabel ini menampilkan hasil cleaning sesuai kolom dan "
                    "pengaturan missing value yang dipilih."
                )
            else:
                st.markdown(
                    "Proses cleaning belum dijalankan. Tabel sementara menampilkan "
                    "data awal dengan baris duplikat dihapus."
                )
        st.dataframe(view, width="stretch", height=400)
        st.caption(f"Menampilkan {len(view)} dari {_format_int(len(cleaned))} baris.")
        from io import BytesIO
        buf = BytesIO()
        cleaned.to_excel(buf, index=False, engine="openpyxl")
        st.download_button(
            "Unduh data sesudah cleaning (XLSX)",
            buf.getvalue(),
            "data_sesudah_cleaning.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="dl_cleaned_xlsx",
        )

    # ---------- Tab 4: Perbandingan Visual ----------
    with tab4:
        cleaned = st.session_state.get("cleaned_df", data.drop_duplicates().reset_index(drop=True))
        st.markdown("### Perbandingan Visual - Sebelum vs Sesudah Cleaning :")
        with st.container(border=True):
            if isinstance(st.session_state.get("cleaned_df"), pd.DataFrame):
                st.markdown(
                    "Grafik berikut membandingkan jumlah baris dan kolom, total "
                    "volume keluar, serta missing value sebelum dan sesudah cleaning."
                )
            else:
                st.markdown(
                    "Cleaning belum dijalankan. Perbandingan sementara menggunakan "
                    "data awal dan data setelah baris duplikat dihapus."
                )

        # Compute metrics
        date_col = _find_col(data, ["tanggal", "date", "waktu", "bulan", "month"])
        dates = _parse_dates(data[date_col]) if date_col else pd.Series(dtype="datetime64[ns]")
        valid_dates = dates.dropna()
        keluar_col = _find_col(data, ["keluar"])
        keluar_total_bef = _to_numeric(data[keluar_col]).sum() if keluar_col else None

        date_col_c = _find_col(cleaned, ["tanggal", "date", "waktu", "bulan", "month"])
        dates_c = _parse_dates(cleaned[date_col_c]) if date_col_c else pd.Series(dtype="datetime64[ns]")
        valid_dates_c = dates_c.dropna()
        keluar_col_c = _find_col(cleaned, ["keluar"])
        keluar_total_aft = _to_numeric(cleaned[keluar_col_c]).sum() if keluar_col_c else keluar_total_bef

        # Data for charts
        import plotly.graph_objects as go
        items = [
            ("Jumlah Baris", len(data), len(cleaned)),
            ("Jumlah Kolom", len(data.columns), len(cleaned.columns)),
            ("Total Volume Keluar (Liter)", float(keluar_total_bef) if keluar_total_bef is not None else 0, float(keluar_total_aft) if keluar_total_aft is not None else 0),
            ("Total Missing Value", int(data.isna().sum().sum()), int(cleaned.isna().sum().sum())),
        ]

        c1, c2 = st.columns(2)
        c3, c4 = st.columns(2)
        cols = [c1, c2, c3, c4]
        for idx, (label, val_before, val_after) in enumerate(items):
            with cols[idx % 4]:
                fig = go.Figure(data=[
                    go.Bar(name="Sebelum Cleaning", x=[label], y=[val_before], marker_color="#EF4444", text=[f"{val_before:,.0f}" if isinstance(val_before, (int,float)) and not isinstance(val_before,bool) else str(val_before)], textposition="inside"),
                    go.Bar(name="Sesudah Cleaning", x=[label], y=[val_after], marker_color="#22C55E", text=[f"{val_after:,.0f}" if isinstance(val_after, (int,float)) and not isinstance(val_after,bool) else str(val_after)], textposition="inside"),
                ])
                fig.update_layout(barmode="group", xaxis_title="", yaxis_title="Value", height=320, margin=dict(t=30, b=40), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5))
                st.plotly_chart(fig, use_container_width=True)


def render_feature_engineering(
    data: pd.DataFrame | None,
    judul: str = "3. Feature Engineering",
    deskripsi: str = "Pembentukan & pemilihan fitur clustering",
    nama_berkas: str = "-",
    nama_sheet: str = "",
) -> None:  
    """Halaman 3: placeholder tahap rekayasa fitur."""
    _page_header(judul, deskripsi)
    if data is None:
        st.info("Unggah berkas data pada sidebar terlebih dahulu.")
        return
    _placeholder_box(judul, deskripsi)
