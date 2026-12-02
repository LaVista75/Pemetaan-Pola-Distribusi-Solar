"""Feature Engineering dan EDA."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px


def _format_int(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def _page_header(judul: str, deskripsi: str) -> None:
    with st.container(border=True):
        st.markdown(f"### {judul}")
        st.write(deskripsi)


def _denormalized_table(
    reconstructed: pd.DataFrame,
    source: pd.DataFrame,
) -> pd.DataFrame:
    identity_order = ["No", "KELURAHAN/DESA", "KECAMATAN", "KABUPATEN/KOTA"]
    metadata_cols = [column for column in identity_order if column in source.columns]
    metadata_cols.extend(
        column for column in source.columns
        if column not in metadata_cols and column not in reconstructed.columns
    )
    metadata = source[metadata_cols].reset_index(drop=True)
    return pd.concat([metadata, reconstructed.reset_index(drop=True)], axis=1)


def _denormalized_component_table(
    scores: pd.DataFrame,
    source: pd.DataFrame,
    components: list[str],
) -> pd.DataFrame:
    identity_order = ["No", "KELURAHAN/DESA", "KECAMATAN", "KABUPATEN/KOTA"]
    metadata_cols = [column for column in identity_order if column in source.columns]
    metadata = source[metadata_cols].reset_index(drop=True)
    component_scores = scores[components]
    means = component_scores.mean()
    standard_deviations = component_scores.std(ddof=1)
    denormalized_scores = (
        component_scores.mul(standard_deviations)
        .add(means)
        .reset_index(drop=True)
    )
    return pd.concat([metadata, denormalized_scores], axis=1)


def render_feature_engineering(
    data: pd.DataFrame | None,
    judul: str = "3. Feature Engineering",
    deskripsi: str = "Pembentukan & pemilihan fitur clustering",
    nama_berkas: str = "-",
    nama_sheet: str = "",
) -> None:
    """Halaman 3: Feature Engineering."""
    _page_header(judul, deskripsi)

    if data is None:
        st.info("Unggah berkas data pada sidebar terlebih dahulu.")
        return
    if data.empty:
        st.warning("Berkas berhasil dibaca, tetapi tidak ada baris data yang terdeteksi.")
        return

    st.markdown("<style>.stMetric{min-height:5.5rem;} [data-testid='stMetricValue']{font-size:1.2rem !important;}</style>", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(
        ["Data Sebelum Feature Engineering", "Proses Feature Engineering", "Data Setelah Feature Engineering"]
    )

    with tab1:
        st.subheader("Data Sebelum Feature Engineering")

        date_col = None
        for c in data.columns:
            low = str(c).lower()
            if "tanggal" in low or "date" in low or "waktu" in low:
                date_col = c
                break
        dates = None
        period_text = "-"
        if date_col is not None:
            try:
                dates = pd.to_datetime(data[date_col], errors="coerce", dayfirst=True)
                valid_dates = dates.dropna()
                if not valid_dates.empty:
                    period_text = f"{valid_dates.min().strftime('%d/%m/%Y')} – {valid_dates.max().strftime('%d/%m/%Y')}"
            except Exception:
                period_text = "-"

        keluar_col = None
        for c in data.columns:
            if "keluar" in str(c).lower():
                keluar_col = c
                break
        keluar_total = None
        if keluar_col is not None:
            try:
                s = data[keluar_col]
                if s.dtype == object:
                    text = s.astype("string").str.strip()
                    text = text.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
                    s = pd.to_numeric(text, errors="coerce")
                else:
                    s = pd.to_numeric(s, errors="coerce")
                keluar_total = s.sum()
            except Exception:
                keluar_total = None

        st.markdown("<style>.stMetric{min-height:5.5rem;} [data-testid='stMetricValue']{font-size:1.2rem !important;}</style>", unsafe_allow_html=True)
        m = st.columns(4)
        with m[0].container(border=True):
            st.metric("Jumlah Baris", _format_int(len(data)))
        with m[1].container(border=True):
            st.metric("Jumlah Kolom", _format_int(data.shape[1]))
        with m[2].container(border=True):
            st.metric("Periode Data", period_text)
        with m[3].container(border=True):
            st.metric("Total Volume Keluar (Liter)", _format_int(int(keluar_total)) if keluar_total is not None and not pd.isna(keluar_total) else "-")

        base_options = [10, 20, 50, 100]
        allowed = [n for n in base_options if n <= len(data)]
        row_options = allowed + ["Semua"]
        n_rows = st.selectbox("Tampilkan baris", row_options, index=0, key="fe_preview_rows")
        view = data if n_rows == "Semua" else data.head(int(n_rows))
        with st.container(border=True):
            st.markdown(
                "Dataset pada tab ini menjadi masukan untuk proses Feature Engineering."
            )
        st.dataframe(view, width="stretch", height=400)
        st.caption(f"Menampilkan {len(view)} dari {_format_int(len(data))} baris.")

    with tab2:
        with st.container(border=True):
            st.markdown(
                "Proses ini mengelompokkan data berdasarkan wilayah dan membentuk "
                "enam fitur: total volume, frekuensi pengiriman, volume per pengiriman, "
                "jarak rata-rata antar pengiriman, jumlah bulan aktif, dan jumlah armada."
            )
        st.markdown("### Langkah Feature Engineering")
        st.markdown(
            "1. Pecah LOKASI menjadi Desa, Kecamatan, Kabupaten/Kota\n"
            "2. Samakan ejaan nama desa\n"
            "3. Buat kunci wilayah (Desa | Kecamatan | Kabupaten/Kota)\n"
            "4. Hitung Total Volume\n"
            "5. Hitung Frekuensi\n"
            "6. Hitung Jumlah Bulan Aktif\n"
            "7. Hitung Jarak Hari Pengiriman (rata-rata)\n"
            "8. Hitung Jumlah Armada\n"
            "9. Hitung Liter/Kirim"
        )
        with st.expander("Penjelasan Langkah Feature Engineering", expanded=False):
            st.markdown(
                "**Pecah LOKASI menjadi Desa, Kecamatan, Kabupaten/Kota** : memecah isi LOKASI ASAL/TUJUAN menjadi tiga bagian.\n\n"
                "**Samakan ejaan nama desa** : agar satu desa tidak tercatat dengan beberapa ejaan berbeda di LOKASI ASAL/TUJUAN.\n\n"
                "**Buat kunci wilayah (Desa | Kecamatan | Kabupaten/Kota)** : menggabungkan ketiga bagian hasil pecahan LOKASI ASAL/TUJUAN agar desa bernama sama di tempat berbeda tidak tertukar.\n\n"
                "**Hitung Total Volume** : menjumlahkan liter solar keluar dari JUMLAH (LITER) KELUAR untuk setiap desa pada LOKASI ASAL/TUJUAN.\n\n"
                "**Hitung Frekuensi** : menghitung berapa kali JUMLAH (LITER) KELUAR terisi untuk setiap desa pada LOKASI ASAL/TUJUAN, yaitu jumlah pengirimannya.\n\n"
                "**Hitung Jumlah Bulan Aktif** : menghitung jumlah bulan berbeda, Januari sampai September, dari TANGGAL pengiriman untuk setiap desa.\n\n"
                "**Hitung Jarak Hari Pengiriman (rata-rata)** : menghitung selisih hari antar TANGGAL pengiriman yang berurutan untuk setiap desa, lalu merata-ratakannya.\n\n"
                "**Hitung Jumlah Armada** : memisahkan isi KETERANGAN berdasarkan tanda koma, lalu menghitung jumlah armada yang berbeda untuk setiap desa.\n\n"
                "**Hitung Liter/Kirim** : membagi Total Volume dengan Frekuensi untuk mendapat rata-rata liter per pengiriman setiap desa."
            )
        st.markdown("### Pilih Variabel Baru yang Akan Dibuat")

        fe_feature_options = [
            "TOTAL VOLUME",
            "FREKUENSI PENGIRIMAN",
            "LITER/KIRIM",
            "JARAK HARI PENGIRIMAN (Rata2)",
            "JUMLAH BULAN AKTIF",
            "JUMLAH ARMADA",
        ]

        def _sync_fe_select_all():
            val = st.session_state.get("fe_select_all", True)
            for feat in fe_feature_options:
                st.session_state[f"fe_feat_{feat}"] = val

        def _sync_fe_individual():
            st.session_state["fe_select_all"] = all(
                st.session_state.get(f"fe_feat_{feat}", False) for feat in fe_feature_options
            )

        # Persisted selection survives page switches (Streamlit clears widget state when unrendered)
        if "fe_selected_features" not in st.session_state:
            st.session_state["fe_selected_features"] = list(fe_feature_options)

        # Restore widget state from persisted selection
        persisted_selected = [f for f in st.session_state["fe_selected_features"] if f in fe_feature_options]
        persisted_select_all = (len(persisted_selected) == len(fe_feature_options))
        if "fe_select_all" not in st.session_state:
            st.session_state["fe_select_all"] = persisted_select_all
        for feat in fe_feature_options:
            key = f"fe_feat_{feat}"
            if key not in st.session_state:
                st.session_state[key] = feat in persisted_selected
        if "fe_handle_missing" not in st.session_state:
            st.session_state["fe_handle_missing"] = True

        st.checkbox("Pilih Semua Variabel", key="fe_select_all", on_change=_sync_fe_select_all)
        selected_features = []
        cols = st.columns(3)
        for idx, feat in enumerate(fe_feature_options):
            with cols[idx % 3]:
                if st.checkbox(feat, key=f"fe_feat_{feat}", on_change=_sync_fe_individual):
                    selected_features.append(feat)
        # Persist selection so it survives page switches
        st.session_state["fe_selected_features"] = list(selected_features)
        handle_missing = st.checkbox("Jalankan Missing Value", key="fe_handle_missing")

        if not selected_features:
            st.warning("Pilih minimal satu variabel untuk Feature Engineering.")
        if st.button("Jalankan Feature Engineering", key="run_fe"):
            if not selected_features:
                st.error("Pilih minimal satu variabel sebelum menjalankan Feature Engineering.")
            else:
                st.session_state.fe_selected_features_run = list(selected_features)
                st.session_state.fe_handle_missing_run = bool(handle_missing)
                st.session_state.fe_run_requested = True
                st.session_state.fe_done = True
                st.success("Feature Engineering berhasil dijalankan.")

        if st.session_state.get("fe_run_requested"):
            st.markdown("### Hasil")
            df_fe = data.copy()

            loc_col = None
            for c in df_fe.columns:
                low = str(c).lower()
                if "lokasi" in low and ("asal" in low or "tujuan" in low):
                    loc_col = c
                    break
            if loc_col is None:
                for c in df_fe.columns:
                    if "lokasi" in str(c).lower():
                        loc_col = c
                        break

            def _split_lokasi(val):
                if pd.isna(val):
                    return "", "", ""
                s = str(val)
                desa = kec = kab = ""
                if ", kec" in s.lower():
                    try:
                        desa = s.lower().split(", kec")[0]
                        # get original case
                        idx = s.lower().find(", kec")
                        desa = s[:idx].strip()
                    except Exception:
                        desa = s.strip()
                else:
                    desa = s.strip()
                for part in s.split(","):
                    p = part.strip()
                    pl = p.lower()
                    if pl.startswith("kec") or "kecamatan" in pl:
                        kec = p
                        break
                for part in s.split(","):
                    p = part.strip()
                    pl = p.lower()
                    if pl.startswith("kab") or pl.startswith("kota") or "kabupaten" in pl:
                        kab = p
                        break
                return desa, kec, kab

            if loc_col is not None:
                sp = df_fe[loc_col].apply(_split_lokasi)
                df_fe["_desa"] = sp.apply(lambda x: x[0])
                df_fe["_kec"] = sp.apply(lambda x: x[1])
                df_fe["_kab"] = sp.apply(lambda x: x[2])
            else:
                df_fe["_desa"] = ""
                df_fe["_kec"] = ""
                df_fe["_kab"] = ""

            keluar_col = None
            for c in df_fe.columns:
                if str(c).strip().upper() == "KELUAR":
                    keluar_col = c
                    break
            if keluar_col is None:
                for c in df_fe.columns:
                    if "keluar" in str(c).lower():
                        keluar_col = c
                        break

            tanggal_col = None
            for c in df_fe.columns:
                low = str(c).lower()
                if "tanggal" in low or "date" in low:
                    tanggal_col = c
                    break

            truk_col = None
            for c in df_fe.columns:
                if "truk" in str(c).lower() or "armada" in str(c).lower() or "kapal" in str(c).lower() or "keterangan" in str(c).lower():
                    truk_col = c
                    break

            def _to_num_series(s):
                if pd.api.types.is_numeric_dtype(s):
                    return pd.to_numeric(s, errors="coerce")
                text = s.astype("string").str.strip()
                text = text.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
                return pd.to_numeric(text, errors="coerce")

            BOBOT_ARMADA = {
                "MOBIL": 1,
                "KM": 2,
                "JBSM": 3,
                "JMO": 3,
                "TB": 5,
                "SPOB": 5,
            }

            def _hitung_bobot_armada(text_val):
                if pd.isna(text_val):
                    return 0
                s = str(text_val).upper()
                # hitung jumlah armada berdasarkan entry armada (pisahkan koma)
                parts = [p.strip() for p in s.split(',')]
                total = 0
                for p in parts:
                    if not p:
                        continue
                    kode = ""
                    if p.startswith('SPOB'):
                        kode = 'SPOB'
                    elif p.startswith('JBSM'):
                        kode = 'JBSM'
                    elif p.startswith('JMO'):
                        kode = 'JMO'
                    elif p.startswith('MOBIL'):
                        kode = 'MOBIL'
                    elif p.startswith('TB'):
                        kode = 'TB'
                    elif p.startswith('KM'):
                        kode = 'KM'
                    if kode in BOBOT_ARMADA:
                        total += BOBOT_ARMADA[kode]
                return total

            df_fe["_bobot_armada"] = df_fe[truk_col].apply(_hitung_bobot_armada) if truk_col is not None else 0

            df_fe["_keluar_num"] = _to_num_series(df_fe[keluar_col]) if keluar_col is not None else 0
            df_fe["_tanggal_dt"] = pd.to_datetime(df_fe[tanggal_col], errors="coerce", dayfirst=True) if tanggal_col is not None else pd.NaT

            base = df_fe[df_fe["_desa"].astype(str).str.strip() != ""].copy()
            base["_desa_up"] = base["_desa"].astype(str).str.strip().str.upper()
            base["_kec_up"] = base["_kec"].astype(str).str.strip().str.upper()
            base["_kab_up"] = base["_kab"].astype(str).str.strip().str.upper()

            grp = base.groupby(["_desa_up", "_kec_up", "_kab_up"])
            rows = []
            for (desa_up, kec_up, kab_up), g in grp:
                total_vol = g["_keluar_num"].sum()
                frek = len(g)
                liter_kirim = total_vol / frek if frek > 0 else 0
                if pd.notna(g["_tanggal_dt"]).any():
                    bulan_aktif = g["_tanggal_dt"].dropna().dt.to_period("M").nunique()
                    dates_sorted = g["_tanggal_dt"].dropna().sort_values()
                    if len(dates_sorted) >= 2:
                        jarak_rata = dates_sorted.diff().dropna().dt.days.mean()
                    else:
                        jarak_rata = 0
                else:
                    bulan_aktif = 0
                    jarak_rata = 0
                jml_armada = g["_bobot_armada"].sum()
                kec_mode = g["_kec"].mode()
                kab_mode = g["_kab"].mode()
                full_row = {
                    "KELURAHAN/DESA": desa_up,
                    "KECAMATAN": kec_up,
                    "KABUPATEN/KOTA": kab_up,
                    "TOTAL VOLUME": int(round(total_vol)) if pd.notna(total_vol) else 0,
                    "LITER/KIRIM": int(round(liter_kirim)) if pd.notna(liter_kirim) else 0,
                    "FREKUENSI PENGIRIMAN": int(frek),
                    "JARAK HARI PENGIRIMAN (Rata2)": round(float(jarak_rata), 2),
                    "JUMLAH BULAN AKTIF": int(bulan_aktif),
                    "JUMLAH ARMADA": int(jml_armada) if pd.notna(jml_armada) else 0,
                }
                selected = st.session_state.get("fe_selected_features_run")
                if selected is None:
                    selected = st.session_state.get("fe_selected_features") or [
                        "TOTAL VOLUME", "FREKUENSI PENGIRIMAN", "LITER/KIRIM",
                        "JARAK HARI PENGIRIMAN (Rata2)", "JUMLAH BULAN AKTIF",
                        "JUMLAH ARMADA",
                    ]
                row_out = {
                    "KELURAHAN/DESA": desa_up,
                    "KECAMATAN": kec_up,
                    "KABUPATEN/KOTA": kab_up,
                }
                for feat in selected:
                    if feat in full_row:
                        row_out[feat] = full_row[feat]
                rows.append(row_out)
            fe_result = pd.DataFrame(rows)
            if st.session_state.get("fe_handle_missing_run", True) and not fe_result.empty and "JARAK HARI PENGIRIMAN (Rata2)" in fe_result.columns:
                fe_result = fe_result[fe_result["JARAK HARI PENGIRIMAN (Rata2)"] != 0].copy()
            if not fe_result.empty and "KELURAHAN/DESA" in fe_result.columns:
                fe_result = fe_result.sort_values("KELURAHAN/DESA").reset_index(drop=True)
            else:
                fe_result = fe_result.reset_index(drop=True)
            if not fe_result.empty:
                fe_result.insert(0, "No", range(1, len(fe_result) + 1))
            else:
                selected = st.session_state.get("fe_selected_features_run") or st.session_state.get("fe_selected_features") or [
                    "TOTAL VOLUME", "FREKUENSI PENGIRIMAN", "LITER/KIRIM",
                    "JARAK HARI PENGIRIMAN (Rata2)", "JUMLAH BULAN AKTIF",
                    "JUMLAH ARMADA",
                ]
                fe_result = pd.DataFrame(columns=["No", "KELURAHAN/DESA", "KECAMATAN", "KABUPATEN/KOTA"] + selected)
            st.caption(f"Ditemukan {len(fe_result)} desa/kelurahan unik")
            st.dataframe(fe_result, width="stretch", hide_index=True)
            st.session_state.fe_result = fe_result
            st.session_state.fe_run_requested = False

    with tab3:
        st.subheader("Data Setelah Feature Engineering")
        fe_result = st.session_state.get("fe_result")
        if fe_result is None or (isinstance(fe_result, pd.DataFrame) and fe_result.empty):
            st.info("Jalankan Feature Engineering di tab Proses terlebih dahulu.")
        else:
            date_col = None
            for c in data.columns:
                low = str(c).lower()
                if "tanggal" in low or "date" in low or "waktu" in low:
                    date_col = c
                    break
            period_text = "-"
            if date_col is not None:
                try:
                    dates = pd.to_datetime(data[date_col], errors="coerce", dayfirst=True)
                    valid = dates.dropna()
                    if not valid.empty:
                        period_text = f"{valid.min().strftime('%d/%m/%Y')} – {valid.max().strftime('%d/%m/%Y')}"
                except Exception:
                    period_text = "-"
            m = st.columns(5)
            with m[0].container(border=True):
                st.metric("Periode Data", period_text, help=period_text)
            with m[1].container(border=True):
                st.metric("Total Kelurahan/Desa", _format_int(len(fe_result)))
            with m[2].container(border=True):
                st.metric("Total Kecamatan", _format_int(fe_result["KECAMATAN"].nunique()) if "KECAMATAN" in fe_result.columns else "-")
            with m[3].container(border=True):
                st.metric("Total Kabupaten/Kota", _format_int(fe_result["KABUPATEN/KOTA"].nunique()) if "KABUPATEN/KOTA" in fe_result.columns else "-")
            with m[4].container(border=True):
                _keluar_total = int(fe_result["TOTAL VOLUME"].sum()) if "TOTAL VOLUME" in fe_result.columns else 0
                st.metric("Total Volume Keluar (Liter)", _format_int(_keluar_total))
            with st.container(border=True):
                st.markdown(
                    "Dataset ini berisi fitur hasil pengolahan per desa/kelurahan "
                    "dan akan digunakan pada tahap analisis berikutnya."
                )
            st.dataframe(fe_result, width="stretch", hide_index=True)
            from io import BytesIO
            buf = BytesIO()
            fe_result.to_excel(buf, index=False, engine="openpyxl")
            st.download_button(
                "Unduh data setelah feature engineering (XLSX)",
                buf.getvalue(),
                "data_setelah_feature_engineering.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="dl_fe_result_xlsx",
            )


def render_eda(
    data: pd.DataFrame | None,
    judul: str = "4. Exploratory Data Analysis",
    deskripsi: str = "Eksplorasi sebaran & hubungan antar variabel",
    nama_berkas: str = "-",
    nama_sheet: str = "",
) -> None:
    """Halaman 4: EDA."""
    _page_header(judul, deskripsi)
    if data is None:
        st.info("Unggah berkas data pada sidebar terlebih dahulu.")
        return
    if data.empty:
        st.warning("Berkas berhasil dibaca, tetapi tidak ada baris data yang terdeteksi.")
        return

    fe_result = st.session_state.get("fe_result")
    if fe_result is None or (isinstance(fe_result, pd.DataFrame) and fe_result.empty):
        st.info("Jalankan Feature Engineering di tab Proses terlebih dahulu.")
        return

    df = fe_result.copy()

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Rekapan Wilayah", "Cek Outlier", "Penanganan Outlier", "Setelah Penanganan Outlier", "PCA no Outlier"]
    )

    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != "No"]
    ident_cols = [c for c in df.columns if c in ("KELURAHAN/DESA", "KECAMATAN", "KABUPATEN/KOTA")]

    date_col = next(
        (
            column for column in data.columns
            if any(token in str(column).lower() for token in ("tanggal", "date", "waktu"))
        ),
        None,
    )
    period_text = "-"
    if date_col is not None:
        dates = pd.to_datetime(data[date_col], errors="coerce", dayfirst=True).dropna()
        if not dates.empty:
            period_text = (
                f"{dates.min().strftime('%d/%m/%Y')} – "
                f"{dates.max().strftime('%d/%m/%Y')}"
            )

    def _render_eda_summary_cards(frame: pd.DataFrame) -> None:
        volume = (
            _format_int(int(pd.to_numeric(frame["TOTAL VOLUME"], errors="coerce").sum()))
            if "TOTAL VOLUME" in frame.columns
            else "-"
        )
        metrics = [
            ("Jumlah Baris", _format_int(len(frame))),
            ("Jumlah Kolom", _format_int(frame.shape[1])),
            ("Periode Data", period_text),
            ("Total Volume Keluar (Liter)", volume),
        ]
        for column, (label, value) in zip(st.columns(4), metrics):
            with column.container(border=True):
                st.metric(label, value, help=period_text if label == "Periode Data" else None)

    with tab1:
        st.subheader("Rekapan Wilayah")
        with st.container(border=True):
            st.markdown(
                "Bagian ini menampilkan nilai atribut terpilih pada setiap "
                "desa/kelurahan. Grafik menunjukkan desa dengan nilai tertinggi "
                "sesuai filter, sedangkan tabel menampilkan data wilayah yang cocok."
            )
        if {"KABUPATEN/KOTA", "KELURAHAN/DESA"}.issubset(df.columns):
            feature_options = [
                column for column in numeric_cols
                if column != "No"
            ]
            if not feature_options:
                st.info("Tidak ditemukan atribut numerik untuk ditampilkan.")
            else:
                filter_col, feature_col, limit_col = st.columns(3)
                kabupaten_options = ["Semua Kabupaten/Kota"] + sorted(
                    df["KABUPATEN/KOTA"].dropna().astype(str).unique().tolist()
                )
                with filter_col:
                    selected_kabupaten = st.selectbox(
                        "Filter Kabupaten/Kota",
                        kabupaten_options,
                        key="eda_volume_kabupaten",
                    )
                with feature_col:
                    selected_feature = st.selectbox(
                        "Atribut",
                        feature_options,
                        key="eda_village_feature",
                    )
                with limit_col:
                    top_n = st.selectbox(
                        "Jumlah desa pada grafik",
                        [10, 20, "Semua"],
                        key="eda_volume_top_n",
                    )

                village_df = df.copy()
                village_df[selected_feature] = pd.to_numeric(
                    village_df[selected_feature], errors="coerce"
                )
                if selected_kabupaten != "Semua Kabupaten/Kota":
                    village_df = village_df[
                        village_df["KABUPATEN/KOTA"].astype(str) == selected_kabupaten
                    ]

                if village_df.empty:
                    st.info("Tidak ada data desa/kelurahan untuk filter yang dipilih.")
                else:
                    village_df["Wilayah"] = village_df[
                        "KELURAHAN/DESA"
                    ].astype(str)
                    if "KECAMATAN" in village_df.columns:
                        village_df["Wilayah"] += (
                            " — " + village_df["KECAMATAN"].astype(str)
                        )
                    _top = None if top_n == "Semua" else int(top_n)
                    _filtered = village_df.dropna(subset=[selected_feature])
                    if _top is None:
                        chart_df = _filtered.sort_values(selected_feature, ascending=False).head(len(_filtered)).sort_values(selected_feature, ascending=True)
                    else:
                        chart_df = _filtered.nlargest(_top, selected_feature).sort_values(selected_feature, ascending=True)
                    hover_data = {
                        column: (":,.2f" if column == selected_feature else True)
                        for column in (
                            "KELURAHAN/DESA", "KECAMATAN", "KABUPATEN/KOTA",
                            selected_feature,
                        )
                        if column in chart_df.columns
                    }
                    hover_data["Wilayah"] = False
                    fig = px.bar(
                        chart_df,
                        x=selected_feature,
                        y="Wilayah",
                        orientation="h",
                        title=f"Top {len(chart_df)} Desa/Kelurahan berdasarkan {selected_feature}",
                        hover_data=hover_data,
                    )
                    fig.update_layout(
                        xaxis_title=selected_feature,
                        yaxis_title="",
                        yaxis={
                            "categoryorder": "array",
                            "categoryarray": chart_df["Wilayah"].tolist(),
                            "automargin": True,
                        },
                        height=max(400, 32 * len(chart_df)),
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    st.markdown("#### Data seluruh Desa/Kelurahan")
                    st.caption(
                        f"{len(village_df):,} desa/kelurahan cocok dengan filter. "
                        "Pilih Semua untuk menampilkan seluruh baris dalam tabel."
                    )
                    table_limit = st.selectbox(
                        "Jumlah desa pada tabel",
                        [20, 50, 100, "Semua"],
                        key="eda_village_table_limit",
                    )
                    table_df = village_df.drop(columns=["Wilayah"]).sort_values(
                        selected_feature,
                        ascending=False,
                        na_position="last",
                    )
                    if table_limit != "Semua":
                        table_df = table_df.head(int(table_limit))
                    st.dataframe(
                        table_df,
                        width="stretch",
                        hide_index=True,
                        height=520,
                    )

    with tab2:
        st.subheader("Rekapan Data")
        with st.container(border=True):
            st.markdown(
                "Tabel ini menampilkan dataset hasil Feature Engineering yang "
                "menjadi dasar pemeriksaan sebaran dan outlier."
            )
        st.dataframe(df, width="stretch", hide_index=True)
        st.markdown("#### Statistik")
        with st.container(border=True):
            st.markdown(
                "Tabel ini merangkum jumlah data, rata-rata, nilai minimum, dan "
                "maksimum pada setiap atribut numerik."
            )
        if numeric_cols:
            st.dataframe(df[numeric_cols].describe().T, width="stretch")
        st.markdown("#### Box & Whisker")
        with st.container(border=True):
            st.markdown(
                "Box plot menunjukkan median, rentang kuartil, dan sebaran nilai. "
                "Titik di luar whisker merupakan nilai yang terindikasi sebagai outlier."
            )
        if numeric_cols:
            for chunk in [numeric_cols[i:i+3] for i in range(0, len(numeric_cols), 3)]:
                cols = st.columns(3)
                for colw, c in zip(cols, chunk):
                    with colw:
                        fig = px.box(df, y=c, title=c)
                        st.plotly_chart(
                            fig,
                            use_container_width=True,
                            key=f"eda_outlier_box_{c}",
                        )

        st.markdown("#### Korelasi")
        if len(numeric_cols) >= 2:
            corr = df[numeric_cols].corr(numeric_only=True)
            fig = px.imshow(corr, text_auto=True, title="Heatmap Korelasi", width=900, height=700, color_continuous_scale="Inferno")
            fig.update_traces(textfont=dict(weight="bold"))
            st.plotly_chart(
                fig,
                use_container_width=True,
                key="eda_outlier_correlation",
            )

    with tab3:
        st.markdown("#### Langkah - Langkah Penanganan Outlier")
        st.markdown("##### 1. Menghitung Q1, Q3, IQR, Batas Bawah, Batas Atas")
        with st.container(border=True):
            st.markdown(
                "Q1, Q3, dan IQR digunakan untuk menentukan batas bawah dan batas "
                "atas setiap atribut."
            )
        def _qexc(series, q):
            arr = np.sort(series.dropna().values.astype(float))
            n = len(arr)
            pos = (n + 1) * q
            if pos < 1 or pos > n:
                return float("nan")
            lo = int(np.floor(pos)) - 1
            hi = int(np.ceil(pos)) - 1
            if lo == hi:
                return float(arr[lo])
            frac = pos - (lo + 1)
            return float(arr[lo] + frac * (arr[hi] - arr[lo]))
        if numeric_cols:
            rows = []
            for c in numeric_cols:
                q1 = float(np.percentile(df[c].dropna(), 25))
                q3 = float(np.percentile(df[c].dropna(), 75))
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                rows.append((c, q1, q3, iqr, lower, upper))
            for chunk in [rows[i:i+3] for i in range(0, len(rows), 3)]:
                cols = st.columns(3)
                for colw, r in zip(cols, chunk):
                    with colw:
                        c, q1, q3, iqr, lower, upper = r
                        t = pd.DataFrame({"Statistik": ["Q1", "Q3", "IQR", "Batas Bawah", "Batas Atas"], "Nilai": [q1, q3, iqr, lower, upper]})
                        st.markdown(f"**{c}**")
                        st.dataframe(t, width="stretch", hide_index=True)

        st.markdown("##### 2. Cek Outlier Tiap Variabel")
        with st.container(border=True):
            st.markdown(
                "Nilai di luar batas tersebut ditandai sebagai outlier. Tabel "
                "menunjukkan rentang dan jumlah nilai yang terdeteksi pada setiap atribut."
            )
        if numeric_cols:
            rows2 = []
            for c in numeric_cols:
                q1 = float(np.percentile(df[c].dropna(), 25))
                q3 = float(np.percentile(df[c].dropna(), 75))
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                mask = (df[c] < lower) | (df[c] > upper)
                outs = df.loc[mask, c]
                if len(outs) > 0:
                    minv = float(outs.min())
                    maxv = float(outs.max())
                    rng = f"{minv:,.0f} - {maxv:,.0f}".replace(",", ".")
                else:
                    rng = "-"
                rows2.append((c, rng, "Outlier", int(mask.sum())))
            for chunk in [rows2[i:i+3] for i in range(0, len(rows2), 3)]:
                cols = st.columns(3)
                for colw, r in zip(cols, chunk):
                    with colw:
                        c, rng, status, nout = r
                        st.markdown(f"**{c}**")
                        t2 = pd.DataFrame({"Range Nilai Outlier": [rng], "Status": [status], "Total Rows": [nout]})
                        st.dataframe(t2, width="stretch", hide_index=True)

        st.markdown("##### 3. Contoh Nilai yang Berubah")
        with st.container(border=True):
            st.markdown(
                "Nilai outlier dibatasi ke batas terdekat agar nilainya tidak terlalu "
                "ekstrem, tanpa menghapus baris data."
            )
        if numeric_cols:
            rows3 = []
            changed_rows = []
            identity_cols = [
                column for column in ["No", *ident_cols]
                if column in df.columns
            ]
            for c in numeric_cols:
                values = df[c].dropna()
                if values.empty:
                    continue
                q1 = float(np.percentile(values, 25))
                q3 = float(np.percentile(values, 75))
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                before_max = float(df[c].max())
                lower_mask = df[c] < lower
                upper_mask = df[c] > upper
                changed_mask = lower_mask | upper_mask
                changed = int(changed_mask.sum())
                capped = df[c].clip(lower=lower, upper=upper)
                after_max = float(capped.max())
                rows3.append((c, before_max, after_max, changed))

                for row_index in df.index[changed_mask]:
                    row = {
                        column: df.at[row_index, column]
                        for column in identity_cols
                    }
                    row.update(
                        {
                            "Atribut": c,
                            "Nilai Sebelum": df.at[row_index, c],
                            "Batas Diterapkan": (
                                lower if lower_mask.at[row_index] else upper
                            ),
                            "Nilai Sesudah": capped.at[row_index],
                            "Jenis Outlier": (
                                "Di bawah batas"
                                if lower_mask.at[row_index]
                                else "Di atas batas"
                            ),
                        }
                    )
                    changed_rows.append(row)
            t3 = pd.DataFrame(rows3, columns=["Variabel", "Nilai Tertinggi Sebelum", "Nilai Tertinggi Sesudah", "Jumlah Nilai Diubah"])
            st.dataframe(t3, width="stretch", hide_index=True)

            st.markdown("###### Detail Dataset Nilai yang Berubah")
            with st.container(border=True):
                n_entries = len(changed_rows)
                n_desa = len({tuple(r.get(c) for c in identity_cols) for r in changed_rows}) if changed_rows else 0
                st.markdown(
                    f"Tabel ini menampilkan nilai yang disesuaikan: nilai awal, "
                    f"batas yang diterapkan, dan nilai setelah penyesuaian. "
                    f"Sebanyak {n_desa} desa/kelurahan terdampak dengan {n_entries} "
                    f"nilai atribut yang melebihi batas wajar (IQR) dan dibatasi ke "
                    f"batas terdekat; baris data tidak dihapus."
                )
            if changed_rows:
                st.caption(
                    "Atur atribut dan jumlah baris untuk menelusuri perubahan."
                )
                filter_col, limit_col = st.columns(2)
                with filter_col:
                    selected_attribute = st.selectbox(
                        "Filter atribut",
                        ["Semua Atribut"] + numeric_cols,
                        key="eda_outlier_attribute",
                    )
                with limit_col:
                    sample_limit = st.selectbox(
                        "Jumlah baris",
                        [10, 20, "Semua"],
                        index=1,
                        key="eda_outlier_sample_limit",
                    )
                changed_df = pd.DataFrame(changed_rows)
                if selected_attribute != "Semua Atribut":
                    changed_df = changed_df[
                        changed_df["Atribut"] == selected_attribute
                    ]
                if sample_limit != "Semua":
                    if selected_attribute == "Semua Atribut":
                        changed_df = changed_df.groupby(
                            "Atribut", sort=False, group_keys=False
                        ).head(int(sample_limit))
                    else:
                        changed_df = changed_df.head(int(sample_limit))
                st.dataframe(
                    changed_df,
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.success("Tidak ditemukan nilai outlier yang perlu diubah.")

    with tab4:
        st.markdown("#### Data Setelah Penanganan Outlier")
        df_cap = df.copy()
        if numeric_cols:
            def _qexc2(series, q):
                arr = np.sort(series.dropna().values.astype(float))
                n = len(arr)
                pos = (n + 1) * q
                if pos < 1 or pos > n:
                    return float("nan")
                lo = int(np.floor(pos)) - 1
                hi = int(np.ceil(pos)) - 1
                if lo == hi:
                    return float(arr[lo])
                frac = pos - (lo + 1)
                return float(arr[lo] + frac * (arr[hi] - arr[lo]))
            for c in numeric_cols:
                q1 = float(np.percentile(df[c].dropna(), 25))
                q3 = float(np.percentile(df[c].dropna(), 75))
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                df_cap[c] = df[c].clip(lower=lower, upper=upper)
        with st.container(border=True):
            st.markdown(
                "Tabel ini menampilkan dataset setelah nilai outlier dibatasi "
                "menggunakan batas IQR. Jumlah baris tetap sama."
            )
        st.dataframe(df_cap, width="stretch", hide_index=True)
        from io import BytesIO
        buf = BytesIO()
        df_cap.to_excel(buf, index=False, engine="openpyxl")
        st.download_button(
            "Unduh data setelah penanganan outlier (XLSX)",
            buf.getvalue(),
            "data_setelah_penanganan_outlier.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="dl_after_outlier_xlsx",
        )
        st.markdown("#### Statistik")
        with st.container(border=True):
            st.markdown(
                "Tabel ini merangkum jumlah data, rata-rata, nilai minimum, "
                "maksimum, dan kuartil setiap atribut setelah penanganan outlier."
            )
        if numeric_cols:
            st.dataframe(df_cap[numeric_cols].describe().T, width="stretch")
        st.session_state["eda_after_outlier"] = df_cap.copy()
        st.markdown("#### Box & Whisker")
        with st.container(border=True):
            st.markdown(
                "Box plot menampilkan sebaran nilai setelah penanganan, sehingga "
                "perubahan rentang dan titik di luar whisker dapat diamati."
            )
        if numeric_cols:
            for chunk in [numeric_cols[i:i+3] for i in range(0, len(numeric_cols), 3)]:
                cols = st.columns(3)
                for colw, c in zip(cols, chunk):
                    with colw:
                        fig = px.box(df_cap, y=c, title=c)
                        st.plotly_chart(
                            fig,
                            use_container_width=True,
                            key=f"eda_after_outlier_box_{c}",
                        )

        st.markdown("#### Korelasi")
        if len(numeric_cols) >= 2:
            corr = df_cap[numeric_cols].corr(numeric_only=True)
            fig = px.imshow(corr, text_auto=True, title="Heatmap Korelasi", width=900, height=700, color_continuous_scale="Inferno")
            fig.update_traces(textfont=dict(weight="bold"))
            st.plotly_chart(
                fig,
                use_container_width=True,
                key="eda_after_outlier_correlation",
            )

    with tab5:
        st.markdown("#### Data Masukan")
        df_in = st.session_state.get("eda_after_outlier")
        if df_in is None or (isinstance(df_in, pd.DataFrame) and df_in.empty):
            st.info("Jalankan penanganan outlier terlebih dahulu.")
        else:
            num_cols = [c for c in df_in.columns if pd.api.types.is_numeric_dtype(df_in[c]) and c != "No"]
            st.caption(f"Jumlah baris data: {len(df_in)}")
            st.dataframe(df_in, width="stretch", hide_index=True)
            st.markdown("PCA digunakan karena keenam atribut saling berkorelasi tinggi, sehingga perlu direduksi menjadi komponen utama.")

        st.markdown("#### Standarisasi Z-Score")
        st.markdown("Data distandarisasi agar atribut dengan skala besar seperti Total Volume tidak mendominasi. Rumus: Z = (X − μ) / σ, dengan σ memakai pembagi n−1.")
        df_in = st.session_state.get("eda_after_outlier")
        if df_in is not None and not (isinstance(df_in, pd.DataFrame) and df_in.empty):
            num_cols = [c for c in df_in.columns if pd.api.types.is_numeric_dtype(df_in[c]) and c != "No"]
            stats_df = pd.DataFrame({
                "Atribut": num_cols,
                "Mean (μ)": [df_in[c].mean() for c in num_cols],
                "Std (σ, n-1)": [df_in[c].std(ddof=1) for c in num_cols],
            })
            st.markdown("**Mean dan Standar Deviasi Tiap Atribut**")
            st.dataframe(stats_df, width="stretch", hide_index=True)

            z_df = df_in.copy()
            for c in num_cols:
                mu = df_in[c].mean()
                sd = df_in[c].std(ddof=1)
                z_df[c] = (df_in[c] - mu) / sd
            st.markdown("**Hasil Z-Score**")
            st.dataframe(z_df, width="stretch", hide_index=True)
            from io import BytesIO
            buf = BytesIO()
            z_df.to_excel(buf, index=False, engine="openpyxl")
            st.download_button(
                "Unduh hasil Z-Score (XLSX)",
                buf.getvalue(),
                "z_score.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="dl_zscore_xlsx",
            )

            check_df = pd.DataFrame({
                "Atribut": num_cols,
                "Mean Z": [z_df[c].mean() for c in num_cols],
                "Std Z": [z_df[c].std(ddof=1) for c in num_cols],
            })
            st.markdown("**Verifikasi (Mean ≈ 0, Std ≈ 1)**")
            st.dataframe(check_df, width="stretch", hide_index=True)
            st.session_state["eda_zscore"] = z_df.copy()

        st.markdown("#### Matriks Kovarians")
        st.markdown("Rumus kovarians dengan pembagi n−1. Karena data sudah distandarisasi, nilainya sama dengan matriks korelasi, dengan diagonal bernilai 1.")
        z_df = st.session_state.get("eda_zscore")
        if z_df is not None and not (isinstance(z_df, pd.DataFrame) and z_df.empty):
            num_cols = [c for c in z_df.columns if pd.api.types.is_numeric_dtype(z_df[c]) and c != "No"]
            ident_cols = [c for c in z_df.columns if c in ("KELURAHAN/DESA", "KECAMATAN", "KABUPATEN/KOTA")]
            Z = z_df[num_cols].values.astype(float)
            n = Z.shape[0]
            cov = (Z.T @ Z) / (n - 1)
            cov_df = pd.DataFrame(cov, index=num_cols, columns=num_cols)
            st.markdown("**Matriks Kovarians 6×6**")
            st.dataframe(cov_df, width="stretch")
            st.session_state["eda_cov"] = cov_df

        st.markdown("#### Eigenvalue dan Eigenvector")
        st.markdown("Eigenvalue menunjukkan besarnya varians tiap komponen dan eigenvector menunjukkan bobot atribut pada komponen itu.")
        from numpy.linalg import eig
        cov_df = st.session_state.get("eda_cov")
        if cov_df is not None and not (isinstance(cov_df, pd.DataFrame) and cov_df.empty):
            vals, vecs = eig(cov_df.values.astype(float))
            # sort? keep original order for now
            order = np.argsort(vals)[::-1] if False else list(range(len(vals)))
            vals = np.real(vals)
            vecs = np.real(vecs)
            D = np.diag(vals)
            st.markdown("**Matriks D (Eigenvalue pada diagonal)**")
            st.dataframe(pd.DataFrame(D, index=[f"λ{i+1}" for i in range(len(vals))], columns=[f"λ{i+1}" for i in range(len(vals))]), width="stretch")
            st.markdown("**Matriks V (Eigenvector)**")
            st.dataframe(pd.DataFrame(vecs, index=num_cols, columns=[f"PC{i+1}" for i in range(len(vals))]), width="stretch")
            st.caption(f"Jumlah seluruh eigenvalue = {vals.sum():.4f} (jumlah atribut = {len(num_cols)})")
            st.session_state["eda_eigvals"] = vals
            st.session_state["eda_eigvecs"] = vecs
            st.session_state["eda_num_cols"] = num_cols

        st.markdown("#### Pengurutan dan Vektor Fitur")
        vals = st.session_state.get("eda_eigvals")
        vecs = st.session_state.get("eda_eigvecs")
        num_cols = st.session_state.get("eda_num_cols")
        if vals is not None and vecs is not None:
            idx = np.argsort(vals)[::-1]
            vals2 = vals[idx]
            vecs2 = vecs[:, idx]
            st.markdown("**Eigenvalue terurut (D2)**")
            st.dataframe(pd.DataFrame({"Eigenvalue": vals2}, index=[f"PC{i+1}" for i in range(len(vals2))]), width="stretch")
            st.markdown("**Eigenvector terurut (V2)**")
            st.dataframe(pd.DataFrame(vecs2, index=num_cols, columns=[f"PC{i+1}" for i in range(len(vals2))]), width="stretch")
            st.session_state["eda_vals2"] = vals2
            st.session_state["eda_vecs2"] = vecs2

        st.markdown("#### Pemilihan Komponen")
        vals2 = st.session_state.get("eda_vals2")
        if vals2 is not None:
            var_pct = vals2 / vals2.sum() * 100
            cum = np.cumsum(var_pct)
            sel_df = pd.DataFrame({
                "Komponen": [f"PC{i+1}" for i in range(len(vals2))],
                "Eigenvalue": vals2,
                "Varians (%)": var_pct,
                "Varians Kumulatif (%)": cum,
            })
            st.dataframe(sel_df, width="stretch", hide_index=True)
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[f"PC{i+1}" for i in range(len(vals2))], y=vals2, mode="lines+markers", name="Eigenvalue"))
            fig.add_trace(go.Scatter(x=[f"PC{i+1}" for i in range(len(vals2))], y=cum, mode="lines+markers", name="Kumulatif %", yaxis="y2"))
            fig.update_layout(title="Scree Plot & Kumulatif Varians", yaxis2=dict(overlaying="y", side="right"))
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("Kriteria: kumulatif varians sekitar 90%. Jumlah komponen dipilih otomatis sesuai jumlah atribut.")
            n_attr = len(num_cols)
            k = min(3, n_attr) if n_attr >= 1 else 1
            if n_attr == 1:
                k = 1
            # ensure k not exceeding available components
            k = min(k, len(vals2))
            if k < 1:
                k = 1
            st.markdown(f"Kesimpulan: {len(num_cols)} atribut direduksi menjadi {k} komponen yang menjelaskan {cum[k-1]:.1f}% varians.")
            st.session_state["eda_k"] = k

        st.markdown("#### Hasil PCA (Skor Komponen)")
        z_df = st.session_state.get("eda_zscore")
        vecs2 = st.session_state.get("eda_vecs2")
        vals2 = st.session_state.get("eda_vals2")
        k = st.session_state.get("eda_k", 3)
        if z_df is not None and vecs2 is not None:
            num_cols = [c for c in z_df.columns if pd.api.types.is_numeric_dtype(z_df[c]) and c != "No"]
            Z = z_df[num_cols].values.astype(float)
            F = vecs2[:, :k]
            scores = Z @ F
            score_df = pd.DataFrame(scores, columns=[f"PC{i+1}" for i in range(k)])
            meta_cols = [c for c in z_df.columns if c not in num_cols]
            score_df = pd.concat([z_df[meta_cols].reset_index(drop=True), score_df.reset_index(drop=True)], axis=1)
            st.markdown("Rumus proyeksi: Z-score × F")
            st.dataframe(score_df, width="stretch", hide_index=True)
            st.session_state["eda_scores"] = score_df

            # loading
            loadings = np.corrcoef(Z.T, scores.T)[:len(num_cols), len(num_cols):]
            loading_df = pd.DataFrame(loadings, index=num_cols, columns=[f"PC{i+1}" for i in range(k)])
            st.markdown("**Loading (korelasi atribut dengan tiap PC)**")
            st.dataframe(loading_df, width="stretch")
            st.markdown("Interpretasi: PC1 menggambarkan tingkat aktivitas distribusi secara umum, PC2 membedakan pola Liter/Kirim dari frekuensi, PC3 menggambarkan jarak antar pengiriman.")

            st.markdown("#### Denormalisasi")
            st.markdown("Setiap skor komponen dikembalikan skalanya secara terpisah dengan rumus PC_denormalisasi = PC × std(PC) + mean(PC).")
            score_df = st.session_state.get("eda_scores")
            df_in = st.session_state.get("eda_after_outlier")
            k = st.session_state.get("eda_k", 3)
            component_cols = [f"PC{i+1}" for i in range(k)]
            if (
                score_df is not None
                and df_in is not None
                and all(column in score_df.columns for column in component_cols)
            ):
                rec_df = _denormalized_component_table(score_df, df_in, component_cols)
                st.session_state["eda_denormalized"] = rec_df.copy()
                st.dataframe(rec_df, width="stretch", hide_index=True)
                if st.button("Unduh hasil denormalisasi (XLSX)", key="dl_denorm_wout"):
                    from io import BytesIO
                    buf = BytesIO()
                    rec_df.to_excel(buf, index=False, engine="openpyxl")
                    st.download_button("Download", buf.getvalue(), "denormalized.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

