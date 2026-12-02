"""Evaluation and comparison page for clustering results."""
from __future__ import annotations

from io import BytesIO

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import davies_bouldin_score, silhouette_score, adjusted_rand_score

from kmeans import _cluster_color

FEATURE_ENGINEERING_COLUMNS = [
    "TOTAL VOLUME",
    "FREKUENSI PENGIRIMAN",
    "LITER/KIRIM",
    "JARAK HARI PENGIRIMAN (Rata2)",
    "JUMLAH BULAN AKTIF",
    "JUMLAH ARMADA",
]

FEATURE_DISPLAY = {
    "TOTAL VOLUME": ("Total volume", "liter"),
    "FREKUENSI PENGIRIMAN": ("Frekuensi pengiriman", "kali"),
    "LITER/KIRIM": ("Volume per pengiriman", "liter"),
    "JARAK HARI PENGIRIMAN (Rata2)": ("Jarak antar pengiriman", "hari"),
    "JUMLAH BULAN AKTIF": ("Bulan aktif", "bulan"),
    "JUMLAH ARMADA": ("Jumlah armada", "unit"),
}


def _page_header(judul: str, deskripsi: str) -> None:
    with st.container(border=True):
        st.markdown(f"### {judul}")
        st.write(deskripsi)


def _feature_columns(result: pd.DataFrame) -> list[str]:
    pc_cols = [
        column for column in result.columns
        if str(column).startswith("PC") and pd.api.types.is_numeric_dtype(result[column])
    ]
    if pc_cols:
        return pc_cols

    identity_columns = {
        "NO",
        "ID",
        "KELURAHAN/DESA",
        "KECAMATAN",
        "KABUPATEN/KOTA",
        "KAB_KOTA",
        "KABUPATEN",
        "DESA_KELUR",
        "CLUSTER",
    }
    return [
        column for column in result.columns
        if str(column).strip().upper() not in identity_columns
        and pd.api.types.is_numeric_dtype(result[column])
    ]


def _evaluate_result(
    method: str,
    feature_space: str,
    result: pd.DataFrame,
    metrics: pd.DataFrame | None,
    selected_k: int | None,
    pso_particles: int | None = None,
    pso_iterations: int | None = None,
    runtime: float | None = None,
) -> dict[str, object] | None:
    cluster_col = next(
        (column for column in result.columns if str(column).lower() == "cluster"),
        None,
    )
    feature_cols = _feature_columns(result)
    if cluster_col is None or not feature_cols:
        return None

    working = result.dropna(subset=[cluster_col, *feature_cols]).copy()
    labels = working[cluster_col].to_numpy()
    X = working[feature_cols].to_numpy(dtype=float)
    if len(working) < 3 or not np.isfinite(X).all():
        return None

    unique_labels = np.unique(labels)
    k = len(unique_labels)
    if k < 2 or k >= len(working):
        return None

    cluster_index = np.searchsorted(unique_labels, labels)
    centers = np.array([X[labels == label].mean(axis=0) for label in unique_labels])
    inertia = float(((X - centers[cluster_index]) ** 2).sum())
    try:
        silhouette = float(silhouette_score(X, labels))
        dbi = float(davies_bouldin_score(X, labels))
    except ValueError:
        return None

    row: dict[str, object] = {
        "Metode": method,
        "Ruang Fitur": feature_space,
        "Jumlah Desa/Kelurahan": len(working),
        "k terpilih": int(selected_k) if selected_k is not None else k,
        "WCSS (inertia)": inertia,
        "Silhouette Score": silhouette,
        "Davies-Bouldin Index": dbi,
        "Data Cluster": working,
        "Kolom Cluster": cluster_col,
        "Kolom Fitur": feature_cols,
        "Labels": labels,
        "X": X,
        "Centers": centers,
        "Runtime": runtime,
    }

    if pso_particles is not None:
        row["Jumlah Partikel"] = pso_particles
        row["Iterasi PSO"] = pso_iterations

    if isinstance(metrics, pd.DataFrame) and not metrics.empty:
        row["Metrik Kandidat k"] = metrics.copy()
        if pso_particles is not None and "PSO WCSS awal" in metrics.columns:
            pso_row = metrics.loc[metrics["k"] == row["k terpilih"]]
            row["PSO WCSS awal"] = (
                float(pso_row["PSO WCSS awal"].iloc[0]) if not pso_row.empty else np.nan
            )

    cluster_sizes = (
        pd.Series(labels, name="Cluster")
        .value_counts()
        .sort_index()
        .rename_axis("Cluster")
        .reset_index(name="Jumlah Desa/Kelurahan")
    )
    cluster_sizes["Metode"] = method
    cluster_sizes["Persentase (%)"] = (
        cluster_sizes["Jumlah Desa/Kelurahan"] / len(working) * 100
    )
    row["Ukuran Cluster"] = cluster_sizes

    profiles = working.groupby(cluster_col)[feature_cols].mean().reset_index()
    profiles = profiles.rename(columns={cluster_col: "Cluster"})
    profiles = profiles.merge(
        cluster_sizes[["Cluster", "Jumlah Desa/Kelurahan", "Persentase (%)"]],
        on="Cluster",
        how="left",
    )
    profiles.insert(0, "Ruang Fitur", feature_space)
    profiles.insert(1, "Metode", method)
    row["Profil Cluster"] = profiles
    return row


def _silhouette_per_cluster(result: pd.DataFrame, feature_cols, cluster_col) -> pd.DataFrame:
    from sklearn.metrics import silhouette_samples

    X = result[feature_cols].to_numpy(dtype=float)
    labels = result[cluster_col].to_numpy()
    samples = silhouette_samples(X, labels)
    out = pd.DataFrame({
        "Cluster": labels,
        "Silhouette": samples,
    })
    agg = out.groupby("Cluster").agg(
        ["mean", "min", "max", "count"]
    )
    agg.columns = ["Mean", "Min", "Max", "Jumlah"]
    return agg.reset_index()


def _cluster_feature_characteristics(
    clustered_data: pd.DataFrame,
    feature_source: pd.DataFrame | None,
    cluster_col: str,
) -> pd.DataFrame:
    if not isinstance(feature_source, pd.DataFrame) or feature_source.empty:
        return pd.DataFrame()

    identity_cols = [
        column for column in ("KELURAHAN/DESA", "KECAMATAN", "KABUPATEN/KOTA")
        if column in clustered_data.columns and column in feature_source.columns
    ]
    feature_cols = [
        column for column in FEATURE_ENGINEERING_COLUMNS
        if column in feature_source.columns
    ]
    if not identity_cols or not feature_cols:
        return pd.DataFrame()

    labels = clustered_data[identity_cols + [cluster_col]].copy()
    features = feature_source[identity_cols + feature_cols].copy()
    key_cols = [f"_identity_{index}" for index in range(len(identity_cols))]
    for column, key in zip(identity_cols, key_cols):
        labels[key] = labels[column].astype("string").fillna("").str.strip().str.upper()
        features[key] = features[column].astype("string").fillna("").str.strip().str.upper()
    labels = labels.loc[labels[key_cols].ne("").all(axis=1), key_cols + [cluster_col]]
    features = features.loc[features[key_cols].ne("").all(axis=1), key_cols + feature_cols]

    if labels.duplicated(key_cols).any() or features.duplicated(key_cols).any():
        raise ValueError("Identitas wilayah tidak unik; karakteristik cluster tidak dapat dipasangkan dengan aman.")

    matched = labels.merge(features, on=key_cols, how="inner", validate="one_to_one")
    if matched.empty:
        return pd.DataFrame()

    rows = []
    for cluster, cluster_data in matched.groupby(cluster_col, sort=True):
        for feature in feature_cols:
            values = pd.to_numeric(cluster_data[feature], errors="coerce").dropna()
            rows.append({
                "Cluster": cluster,
                "Jumlah Wilayah": len(cluster_data),
                "Fitur": feature,
                "Minimum": values.min() if not values.empty else np.nan,
                "Mean": values.mean() if not values.empty else np.nan,
                "Maksimum": values.max() if not values.empty else np.nan,
            })
    return pd.DataFrame(rows)


def _format_feature_value(feature: str, value: float) -> str:
    if pd.isna(value):
        return "—"
    if feature == "JUMLAH ARMADA":
        number = f"{int(round(value)):,}".replace(",", ".")
    elif float(value).is_integer():
        number = f"{int(value):,}".replace(",", ".")
    else:
        number = f"{value:,.2f}".replace(",", "_").replace(".", ",").replace("_", ".")
    _, unit = FEATURE_DISPLAY.get(feature, (feature, ""))
    return f"{number} {unit}".strip()


def _format_feature_number(value: float, feature: str = "") -> str:
    if pd.isna(value):
        return "—"
    if feature == "JUMLAH ARMADA":
        return f"{int(round(value)):,}".replace(",", ".")
    if float(value).is_integer():
        return f"{int(value):,}".replace(",", ".")
    return f"{value:,.2f}".replace(",", "_").replace(".", ",").replace("_", ".")


def _characteristic_display_tables(
    characteristics: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if characteristics.empty:
        return pd.DataFrame(), pd.DataFrame()

    clusters = sorted(characteristics["Cluster"].dropna().unique().tolist())
    volume = characteristics.loc[characteristics["Fitur"] == "TOTAL VOLUME"]
    volume_medians = volume.set_index("Cluster")["Mean"].to_dict()
    ranked_volume = sorted(
        volume_medians,
        key=lambda cluster: (volume_medians[cluster], str(cluster)),
    )
    volume_labels = {}
    for index, cluster in enumerate(ranked_volume):
        if len(ranked_volume) == 1:
            label = "Volume"
        elif index == 0:
            label = "Volume kecil"
        elif index == len(ranked_volume) - 1:
            label = "Volume besar"
        else:
            label = "Volume sedang"
        volume_labels[cluster] = label

    cluster_headers = {}
    for cluster in clusters:
        rows = characteristics[characteristics["Cluster"] == cluster]
        count = int(rows["Jumlah Wilayah"].max())
        cluster_headers[cluster] = (
            f"Cluster {cluster} ({count:,} Wilayah)".replace(",", ".")
        )

    summary = pd.DataFrame({"Fitur": [
        FEATURE_DISPLAY.get(feature, (feature, ""))[0]
        for feature in FEATURE_ENGINEERING_COLUMNS
        if feature in characteristics["Fitur"].unique()
    ]})
    ranges = summary.copy()
    for cluster in clusters:
        cluster_rows = characteristics[characteristics["Cluster"] == cluster].set_index("Fitur")
        summary_values = []
        range_values = []
        for feature in FEATURE_ENGINEERING_COLUMNS:
            if feature not in cluster_rows.index:
                continue
            row = cluster_rows.loc[feature]
            summary_values.append(_format_feature_value(feature, row["Mean"]))
            unit = FEATURE_DISPLAY.get(feature, (feature, ""))[1]
            minimum = _format_feature_number(row["Minimum"], feature)
            maximum = _format_feature_number(row["Maksimum"], feature)
            range_values.append(f"{minimum} – {maximum} {unit}".strip())
        header = cluster_headers[cluster]
        summary[header] = summary_values
        ranges[header] = range_values
    return summary, ranges


def _evaluation_workbook(
    clustered_data: pd.DataFrame,
    characteristics: pd.DataFrame,
    ranges: pd.DataFrame,
    profile: pd.DataFrame,
) -> bytes:
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        clustered_data.to_excel(writer, sheet_name="Data Cluster", index=False)
        characteristics.to_excel(writer, sheet_name="Karakteristik Fitur", index=False)
        ranges.to_excel(writer, sheet_name="Rentang Fitur", index=False)
        profile.to_excel(writer, sheet_name="Profil Cluster", index=False)
    return output.getvalue()


def _k_context(prefix: str, item: dict, k: int) -> dict:
    """Bangkitkan tampilan model untuk suatu k tertentu (label, centroid, metrik, ukuran)."""
    labels_by_k = st.session_state.get(f"{prefix}_labels_by_k") or {}
    centers_by_k_all = st.session_state.get(f"{prefix}_centers_by_k") or {}
    metrics_df = st.session_state.get(f"{prefix}_metrics")
    base = item["Data Cluster"].copy()
    cluster_col = item["Kolom Cluster"]
    base[cluster_col] = (labels_by_k[k] + 1).astype(int)
    mrow = None
    if isinstance(metrics_df, pd.DataFrame) and not metrics_df.empty:
        mm = metrics_df[metrics_df["k"].astype(int) == k]
        if not mm.empty:
            mrow = mm.iloc[0]
    silhouette = float(mrow["Silhouette Score"]) if mrow is not None else float("nan")
    dbi = float(mrow["Davies-Bouldin Index"]) if mrow is not None else float("nan")
    wcss = float(mrow["WCSS (inertia)"]) if mrow is not None else float("nan")
    centers = centers_by_k_all.get(k, item["Centers"])
    ukuran = base[cluster_col].value_counts().sort_index().reset_index()
    ukuran.columns = ["Cluster", "Jumlah Desa/Kelurahan"]
    return {
        "k": int(k),
        "cluster_col": cluster_col,
        "feature_cols": item["Kolom Fitur"],
        "data_cluster": base,
        "centers": centers,
        "silhouette": silhouette,
        "dbi": dbi,
        "wcss": wcss,
        "ukuran": ukuran,
        "runtime": item.get("Runtime"),
        "particles": item.get("Jumlah Partikel"),
        "iterations": item.get("Iterasi PSO"),
    }


def _k_options(prefix: str) -> list[int]:
    labels_by_k = st.session_state.get(f"{prefix}_labels_by_k") or {}
    metrics_df = st.session_state.get(f"{prefix}_metrics")
    opts = set()
    if labels_by_k:
        opts |= {int(k) for k in labels_by_k.keys()}
    if isinstance(metrics_df, pd.DataFrame) and not metrics_df.empty:
        opts |= {int(k) for k in metrics_df["k"].tolist()}
    return sorted(opts)

def render_evaluation(
    data: pd.DataFrame | None,
    judul: str = "7. Evaluation",
    deskripsi: str = "Evaluasi kualitas, karakteristik, dan hasil clustering",
    nama_berkas: str = "-",
    nama_sheet: str = "",
) -> None:
    _page_header(judul, deskripsi)

    model_specs = [
        ("kmeans_wout", "K-Means", "Data dengan outlier (sebelum IQR)", False, "fe_result"),
        ("kmeans_nooutlier", "K-Means", "Data setelah penanganan IQR", False, "eda_after_outlier"),
        ("kmeans_pca", "K-Means", "Data hasil reduksi PCA", False, "eda_after_outlier"),
        ("kmeans_pso_wout", "K-Means+PSO", "Data dengan outlier (sebelum IQR)", True, "fe_result"),
        ("kmeans_pso_nooutlier", "K-Means+PSO", "Data setelah penanganan IQR", True, "eda_after_outlier"),
        ("kmeans_pso_pca", "K-Means+PSO", "Data hasil reduksi PCA", True, "eda_after_outlier"),
    ]
    methods = []
    missing_models = []
    for prefix, method, feature_space, uses_pso, source_key in model_specs:
        result = st.session_state.get(f"{prefix}_result")
        if not isinstance(result, pd.DataFrame) or result.empty:
            missing_models.append(f"{method} - {feature_space}")
            continue
        evaluated = _evaluate_result(
            method,
            feature_space,
            result,
            st.session_state.get(f"{prefix}_metrics"),
            st.session_state.get(f"{prefix}_k"),
            st.session_state.get(f"{prefix}_particles_value") if uses_pso else None,
            st.session_state.get(f"{prefix}_iterations_value") if uses_pso else None,
            st.session_state.get(f"{prefix}_runtime"),
        )
        if evaluated is not None:
            evaluated["Prefix"] = prefix
            evaluated["Sumber Fitur Asli"] = st.session_state.get(source_key)
            methods.append(evaluated)

    if missing_models:
        st.info(
            "Evaluation menampilkan model yang sudah dijalankan. Untuk perbandingan "
            "lengkap, jalankan model-model berikut di Data Modeling: "
            + ", ".join(missing_models)
        )

    if not methods:
        st.info(
            "Belum ada hasil evaluasi. Jalankan model pada siklus 6. "
            "Data Modeling terlebih dahulu."
        )
        return

    tabs = st.tabs([
        "Ringkasan Hasil",
        "Hasil & Profil Cluster",
        "Data Anggota Cluster",
    ])

    dataset_labels = list(dict.fromkeys(str(item["Ruang Fitur"]) for item in methods))
    algo_labels = ["K-Means", "K-Means+PSO"]

    def _find(method, dataset):
        for m in methods:
            if m["Metode"] == method and m["Ruang Fitur"] == dataset:
                return m
        return None

    # Tab 1: Ringkasan Hasil
    with tabs[0]:
        st.subheader("Ringkasan Hasil")
        with st.container(border=True):
            st.markdown(
                "Tabel ini merangkum nilai metrik setiap model pada nilai k yang "
                "dipilih. Model yang belum dijalankan ditandai 'belum tersedia'."
            )
        # urutan: kondisi dataset dulu, lalu algoritma (K-Means lalu K-Means+PSO)
        ordered_specs = [
            ("kmeans_wout", "K-Means", "Data dengan outlier (sebelum IQR)", False, "fe_result"),
            ("kmeans_pso_wout", "K-Means+PSO", "Data dengan outlier (sebelum IQR)", True, "fe_result"),
            ("kmeans_nooutlier", "K-Means", "Data setelah penanganan IQR", False, "eda_after_outlier"),
            ("kmeans_pso_nooutlier", "K-Means+PSO", "Data setelah penanganan IQR", True, "eda_after_outlier"),
            ("kmeans_pca", "K-Means", "Data hasil reduksi PCA", False, "eda_after_outlier"),
            ("kmeans_pso_pca", "K-Means+PSO", "Data hasil reduksi PCA", True, "eda_after_outlier"),
        ]
        k_opts_all = [2, 3, 4]
        k_sel = st.selectbox("Pilih k", k_opts_all, index=0, key="summary_k")
        # keterangan ringkas di atas tabel
        first_item = methods[0] if methods else None
        n_data = first_item["Jumlah Desa/Kelurahan"] if first_item else "-"
        pso_item = next((m for m in methods if m["Metode"] == "K-Means+PSO"), None)
        partikel = pso_item.get("Jumlah Partikel") if pso_item else "-"
        iterasi = pso_item.get("Iterasi PSO") if pso_item else "-"
        st.caption(
            f"k = {k_sel}  |  Jumlah data = {n_data}."
        )

        # struktur tabel: satu baris per kondisi dataset
        conditions = [
            "Data dengan outlier (sebelum IQR)",
            "Data setelah penanganan IQR",
            "Data hasil reduksi PCA",
        ]
        cond_label = {
            "Data dengan outlier (sebelum IQR)": "Data dengan outlier (sebelum IQR)",
            "Data setelah penanganan IQR": "Data setelah penanganan IQR",
            "Data hasil reduksi PCA": "Data hasil reduksi PCA",
        }
        rows = []
        for feature_space in conditions:
            km = next((m for m in methods if m["Metode"] == "K-Means" and m["Ruang Fitur"] == feature_space), None)
            pso = next((m for m in methods if m["Metode"] == "K-Means+PSO" and m["Ruang Fitur"] == feature_space), None)
            if km is None and pso is None:
                rows.append({
                    "Kondisi Dataset": cond_label.get(feature_space, feature_space),
                    "Silhouette (K-Means)": "belum tersedia",
                    "Silhouette (K-Means+PSO)": "belum tersedia",
                    "DBI (K-Means)": "belum tersedia",
                    "DBI (K-Means+PSO)": "belum tersedia",
                    "Parameter PSO": "belum tersedia",
                })
                continue
            def _sil(m): 
                if m is None: return "belum tersedia"
                ctx = _k_context(m.get("Prefix"), m, k_sel) if m.get("Prefix") else None
                return (ctx["silhouette"] if ctx else m["Silhouette Score"])
            def _dbi(m):
                if m is None: return "belum tersedia"
                ctx = _k_context(m.get("Prefix"), m, k_sel) if m.get("Prefix") else None
                return (ctx["dbi"] if ctx else m["Davies-Bouldin Index"])
            pso_params = "-"
            if pso is not None:
                pso_params = f"{pso.get('Jumlah Partikel')} partikel, {pso.get('Iterasi PSO')} iterasi"
            rows.append({
                "Kondisi Dataset": cond_label.get(feature_space, feature_space),
                "Silhouette (K-Means)": _sil(km),
                "Silhouette (K-Means+PSO)": _sil(pso),
                "DBI (K-Means)": _dbi(km),
                "DBI (K-Means+PSO)": _dbi(pso),
                "Parameter PSO": pso_params,
            })
        comp = pd.DataFrame(rows)
        format_cols = {}
        for col in ("Silhouette (K-Means)", "Silhouette (K-Means+PSO)", "DBI (K-Means)", "DBI (K-Means+PSO)"):
            if col in comp.columns:
                format_cols[col] = "{:.4f}"
        st.dataframe(
            comp.style.format(format_cols, na_rep="-"),
            width="stretch",
            hide_index=True,
        )

        algorithm_comparison_rows = []
        for dataset in dataset_labels:
            km = _find("K-Means", dataset)
            pso = _find("K-Means+PSO", dataset)
            if (
                km is None
                or pso is None
                or k_sel not in _k_options(km["Prefix"])
                or k_sel not in _k_options(pso["Prefix"])
            ):
                algorithm_comparison_rows.append({
                    "Kondisi Dataset": dataset,
                    "Silhouette tertinggi": "Belum tersedia",
                    "DBI terendah": "Belum tersedia",
                    "Ringkasan": "Jalankan kedua algoritma pada k yang sama",
                })
                continue
            km_context = _k_context(km["Prefix"], km, k_sel)
            pso_context = _k_context(pso["Prefix"], pso, k_sel)
            def _metric_winner(kmeans_value, pso_value, higher_is_better):
                if not np.isfinite(kmeans_value) or not np.isfinite(pso_value):
                    return "Tidak tersedia"
                if np.isclose(kmeans_value, pso_value):
                    return "Setara"
                kmeans_wins = (
                    kmeans_value > pso_value
                    if higher_is_better
                    else kmeans_value < pso_value
                )
                return "K-Means" if kmeans_wins else "K-Means+PSO"

            silhouette_winner = _metric_winner(
                km_context["silhouette"],
                pso_context["silhouette"],
                higher_is_better=True,
            )
            dbi_winner = _metric_winner(
                km_context["dbi"],
                pso_context["dbi"],
                higher_is_better=False,
            )
            if "Tidak tersedia" in (silhouette_winner, dbi_winner):
                conclusion = "Metrik belum lengkap untuk dibandingkan"
            elif silhouette_winner == dbi_winner == "Setara":
                conclusion = "Nilai kedua metrik setara"
            elif silhouette_winner == dbi_winner:
                conclusion = f"{silhouette_winner} lebih baik pada kedua metrik"
            else:
                metric_summaries = []
                if silhouette_winner == "Setara":
                    metric_summaries.append("Silhouette setara")
                else:
                    metric_summaries.append(
                        f"Silhouette mendukung {silhouette_winner}"
                    )
                if dbi_winner == "Setara":
                    metric_summaries.append("DBI setara")
                else:
                    metric_summaries.append(f"DBI mendukung {dbi_winner}")
                conclusion = "; ".join(metric_summaries)
                if silhouette_winner != "Setara" and dbi_winner != "Setara":
                    conclusion = f"Trade-off: {conclusion}"
            algorithm_comparison_rows.append({
                "Kondisi Dataset": dataset,
                "Silhouette tertinggi": silhouette_winner,
                "DBI terendah": dbi_winner,
                "Ringkasan": conclusion,
            })

        if algorithm_comparison_rows:
            st.markdown(f"**Perbandingan algoritma pada k={k_sel}**")
            st.dataframe(
                pd.DataFrame(algorithm_comparison_rows),
                width="stretch",
                hide_index=True,
            )
        st.caption(
            "Silhouette yang lebih tinggi dan DBI yang lebih rendah umumnya "
            "menunjukkan pemisahan cluster yang lebih baik. Persebaran merata "
            "hanya menggambarkan kesamaan ukuran cluster, bukan kualitas cluster. "
            "Hasil PCA berada pada ruang fitur berbeda, sehingga tidak menjadi "
            "peringkat langsung terhadap dataset berskala asli."
        )

        # grafik sederhana membandingkan Silhouette & DBI antar algoritma pada kondisi yang sama
        chart_rows = []
        for item in methods:
            prefix = item.get("Prefix")
            ctx = _k_context(prefix, item, k_sel) if prefix else None
            sil = ctx["silhouette"] if ctx else item["Silhouette Score"]
            dbi = ctx["dbi"] if ctx else item["Davies-Bouldin Index"]
            short_label = {
                "Data dengan outlier (sebelum IQR)": "Dengan Outlier",
                "Data setelah penanganan IQR": "Tanpa Outlier",
                "Data hasil reduksi PCA": "PCA",
            }.get(item["Ruang Fitur"], item["Ruang Fitur"])
            chart_rows.append({
                "Kondisi Dataset": short_label,
                "Algoritma": item["Metode"],
                "Silhouette Score": sil,
                "Davies-Bouldin Index": dbi,
            })
        if chart_rows:
            cdf = pd.DataFrame(chart_rows)
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("#### Visual Silhouette Score")
                with st.container(border=True):
                    st.markdown(
                        "Grafik ini membandingkan Silhouette Score K-Means dan "
                        "K-Means+PSO pada tiga kondisi data. Semakin tinggi "
                        "nilainya (maksimum 1), semakin tepat anggota berada di "
                        "cluster-nya dan semakin jelas pemisahannya dari cluster lain."
                    )
                fig = px.bar(
                    cdf,
                    x="Kondisi Dataset",
                    y="Silhouette Score",
                    color="Algoritma",
                    barmode="group",
                    title="Silhouette Score per kondisi dataset",
                    text_auto=".4f",
                )
                st.plotly_chart(fig, use_container_width=True)
            with c2:
                st.markdown("#### Visual DBI")
                with st.container(border=True):
                    st.markdown(
                        "Grafik ini membandingkan Davies-Bouldin Index (DBI) K-Means "
                        "dan K-Means+PSO pada tiga kondisi data. Semakin rendah "
                        "nilainya, semakin rapat anggota di dalam cluster dan semakin "
                        "berjauhan antar cluster."
                    )
                fig = px.bar(
                    cdf,
                    x="Kondisi Dataset",
                    y="Davies-Bouldin Index",
                    color="Algoritma",
                    barmode="group",
                    title="Davies-Bouldin Index per kondisi dataset",
                    text_auto=".4f",
                )
                st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Insight Eksperimen")

        candidate_rows = []
        for item in methods:
            prefix = item.get("Prefix")
            if not prefix:
                continue
            for candidate_k in _k_options(prefix):
                ctx = _k_context(prefix, item, candidate_k)
                counts = ctx["ukuran"]["Jumlah Desa/Kelurahan"].to_numpy(dtype=float)
                total_count = counts.sum()
                spread_pp = (
                    float((counts.max() - counts.min()) / total_count * 100)
                    if total_count > 0 and len(counts) > 1
                    else float("nan")
                )
                candidate_rows.append({
                    "item": item,
                    "k": candidate_k,
                    "context": ctx,
                    "spread_pp": spread_pp,
                })

        if candidate_rows:
            silhouette_candidates = [
                row for row in candidate_rows
                if np.isfinite(row["context"]["silhouette"])
            ]
            dbi_candidates = [
                row for row in candidate_rows
                if np.isfinite(row["context"]["dbi"])
            ]
            balanced_candidates = [
                row for row in candidate_rows
                if np.isfinite(row["spread_pp"])
            ]

            insight_cols = st.columns(3)
            if silhouette_candidates:
                best_silhouette = max(
                    silhouette_candidates,
                    key=lambda row: row["context"]["silhouette"],
                )
                best_item = best_silhouette["item"]
                best_ctx = best_silhouette["context"]
                with insight_cols[0].container(border=True, height=320):
                    st.markdown("**Silhouette tertinggi**")
                    st.write(
                        f"{best_item['Metode']} — {best_item['Ruang Fitur']}, "
                        f"k={best_silhouette['k']}"
                    )
                    st.metric("Silhouette", f"{best_ctx['silhouette']:.4f}")
            if dbi_candidates:
                best_dbi = min(
                    dbi_candidates,
                    key=lambda row: row["context"]["dbi"],
                )
                best_item = best_dbi["item"]
                best_ctx = best_dbi["context"]
                with insight_cols[1].container(border=True, height=320):
                    st.markdown("**DBI terendah**")
                    st.write(
                        f"{best_item['Metode']} — {best_item['Ruang Fitur']}, "
                        f"k={best_dbi['k']}"
                    )
                    st.metric("DBI", f"{best_ctx['dbi']:.4f}")
            if balanced_candidates:
                most_balanced = min(
                    balanced_candidates,
                    key=lambda row: row["spread_pp"],
                )
                best_item = most_balanced["item"]
                best_ctx = most_balanced["context"]
                total_count = best_ctx["ukuran"]["Jumlah Desa/Kelurahan"].sum()
                cluster_shares = ", ".join(
                    f"C{int(row['Cluster'])}: "
                    f"{int(row['Jumlah Desa/Kelurahan'])} "
                    f"({row['Jumlah Desa/Kelurahan'] / total_count * 100:.1f}%)"
                    for _, row in best_ctx["ukuran"].iterrows()
                )
                with insight_cols[2].container(border=True, height=320):
                    st.markdown("**Persebaran paling merata**")
                    st.write(
                        f"{best_item['Metode']} — {best_item['Ruang Fitur']}, "
                        f"k={most_balanced['k']}"
                    )
                    st.metric(
                        "Selisih cluster (%)",
                        f"{most_balanced['spread_pp']:.1f} %",
                    )
                    st.caption(
                        "Rincian anggota pada konfigurasi paling merata: "
                        + cluster_shares
                    )


    # Tab 2: Hasil & Profil Cluster
    with tabs[1]:
        st.subheader("Hasil dan Profil Cluster")
        with st.container(border=True):
            st.markdown(
                "Bagian ini merangkum metrik, sebaran wilayah, dan karakteristik "
                "cluster dari model serta nilai k yang dipilih."
            )
        _ordered_prefixes = [
            "kmeans_pso_wout", "kmeans_pso_nooutlier", "kmeans_pso_pca",
            "kmeans_wout", "kmeans_nooutlier", "kmeans_pca",
        ]
        ordered_methods = [m for p in _ordered_prefixes for m in methods if m.get("Prefix") == p]
        model_options = [f"{item['Metode']} - {item['Ruang Fitur']}" for item in ordered_methods]
        selected_model = st.selectbox("Model", model_options, key="profile_model")
        prefix = item.get("Prefix")
        k_opts = _k_options(prefix) if prefix else [2, 3, 4]
        default_k = int(item["k terpilih"])
        if default_k not in k_opts:
            default_k = k_opts[0]
        k_sel = st.selectbox(
            "Pilih k",
            k_opts,
            index=k_opts.index(default_k),
            key=f"profile_k_{prefix or selected_model}",
        )
        ctx = _k_context(prefix, item, k_sel) if prefix else None
        k_show = ctx["k"] if ctx else int(item["k terpilih"])
        data_cluster = ctx["data_cluster"] if ctx else item["Data Cluster"]
        cluster_col = ctx["cluster_col"] if ctx else item["Kolom Cluster"]
        ukuran = ctx["ukuran"] if ctx else item["Ukuran Cluster"]

        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Jumlah Cluster (k)", k_show)
        with m2:
            st.metric("Silhouette Score", f"{ctx['silhouette']:.4f}" if ctx else f"{item['Silhouette Score']:.4f}")
        with m3:
            st.metric("Davies-Bouldin Index", f"{ctx['dbi']:.4f}" if ctx else f"{item['Davies-Bouldin Index']:.4f}")
        if item["Metode"] == "K-Means+PSO":
            st.caption(
                f"Parameter PSO: {ctx['particles'] if ctx else item.get('Jumlah Partikel')} partikel, "
                f"{ctx['iterations'] if ctx else item.get('Iterasi PSO')} iterasi."
            )

        st.markdown(f"#### Profil Cluster (k={k_show})")
        with st.container(border=True):
            st.markdown(
                "Tabel ini merangkum rata-rata fitur pada setiap cluster."
            )
        characteristics_error = False
        try:
            characteristics = _cluster_feature_characteristics(
                data_cluster,
                item.get("Sumber Fitur Asli"),
                cluster_col,
            )
        except ValueError as exc:
            st.error(f"Gagal menyusun karakteristik fitur per cluster: {exc}")
            characteristics = pd.DataFrame()
            characteristics_error = True
        if characteristics.empty:
            if not characteristics_error:
                st.info(
                    "Karakteristik fitur belum tersedia. Pastikan Feature Engineering sudah dijalankan "
                    "dan hasil model memiliki identitas wilayah yang cocok."
                )
        else:
            summary_table, range_table = _characteristic_display_tables(characteristics)
            st.dataframe(summary_table, width="stretch", hide_index=True)
            with st.expander("Lihat rentang (min-max)", expanded=False):
                st.dataframe(range_table, width="stretch", hide_index=True)

        st.markdown(f"#### Rekapan Jumlah Desa per Cluster (k={k_show})")
        with st.container(border=True):
            st.markdown(
                "Tabel ini merangkum jumlah dan persentase desa/kelurahan pada "
                "setiap cluster."
            )
        rekapan = ukuran.copy()
        if "Persentase (%)" not in rekapan.columns:
            total = rekapan["Jumlah Desa/Kelurahan"].sum()
            rekapan["Persentase (%)"] = rekapan["Jumlah Desa/Kelurahan"] / total * 100
        st.dataframe(
            rekapan[["Cluster", "Jumlah Desa/Kelurahan", "Persentase (%)"]].style.format(
                {"Persentase (%)": "{:.2f}%"}
            ),
            width="stretch",
            hide_index=True,
        )

        # grafik jumlah/persentase wilayah per cluster
        ukuran_plot = ukuran.copy()
        total = ukuran_plot["Jumlah Desa/Kelurahan"].sum()
        ukuran_plot["Persentase (%)"] = ukuran_plot["Jumlah Desa/Kelurahan"] / total * 100
        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.markdown(
                    "Grafik batang menunjukkan jumlah wilayah pada setiap cluster "
                    "untuk melihat sebaran anggotanya."
                )
            fig = px.bar(
                ukuran_plot,
                x="Cluster",
                y="Jumlah Desa/Kelurahan",
                color="Cluster",
                title=f"Jumlah wilayah per cluster (k={k_show})",
                text_auto=True,
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            with st.container(border=True):
                st.markdown(
                    "Grafik lingkaran menunjukkan persentase wilayah pada setiap "
                    "cluster dari keseluruhan data."
                )
            fig = px.pie(
                ukuran_plot,
                names="Cluster",
                values="Jumlah Desa/Kelurahan",
                title=f"Persentase wilayah per cluster (k={k_show})",
            )
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Sebaran Cluster 2D")
        with st.container(border=True):
            st.markdown(
                "Scatter plot menunjukkan sebaran wilayah berdasarkan dua fitur. "
                "Warna menandai cluster dan bintang menandai centroid; visual ini "
                "hanya menampilkan dua dimensi."
            )
        feature_cols = ctx["feature_cols"] if ctx else item["Kolom Fitur"]
        centers = ctx["centers"] if ctx else item["Centers"]
        is_pca = any(str(c).startswith("PC") for c in feature_cols)
        if is_pca:
            x_col, y_col = (feature_cols[0], feature_cols[1]) if len(feature_cols) >= 2 else (feature_cols[0], feature_cols[0])
            st.caption("Model menggunakan PCA, sumbu grafik memakai PC1 dan PC2.")
        else:
            if len(feature_cols) >= 2:
                pick_cols = st.columns(2)
                with pick_cols[0]:
                    x_col = st.selectbox("Sumbu X", feature_cols, index=0, key=f"scatter_x_{prefix or selected_model}")
                with pick_cols[1]:
                    y_col = st.selectbox("Sumbu Y", feature_cols, index=1 if len(feature_cols) > 1 else 0, key=f"scatter_y_{prefix or selected_model}")
                st.caption(
                    "Grafik 2D hanya menunjukkan dua fitur yang dipilih, "
                    "sedangkan clustering mungkin memakai lebih banyak fitur."
                )
            else:
                x_col = y_col = feature_cols[0]
        if len(feature_cols) >= 1:
            plot_df = data_cluster.copy()
            plot_df["Cluster Visual"] = plot_df[cluster_col].map(lambda label: f"Cluster {label}")
            cluster_labels = sorted(plot_df["Cluster Visual"].unique())
            color_map = {label: _cluster_color(index + 1) for index, label in enumerate(cluster_labels)}
            hover_cols = [c for c in ("KELURAHAN/DESA", "KECAMATAN", "KABUPATEN/KOTA") if c in plot_df.columns]
            scatter = px.scatter(
                plot_df,
                x=x_col,
                y=y_col,
                color="Cluster Visual",
                color_discrete_map=color_map,
                hover_data=hover_cols,
                title=f"Sebaran cluster 2D (k={k_show})",
            )
            try:
                scatter.add_trace(go.Scatter(
                    x=centers[:, feature_cols.index(x_col)] if x_col in feature_cols else centers[:, 0],
                    y=centers[:, feature_cols.index(y_col)] if y_col in feature_cols else centers[:, 1],
                    mode="markers+text",
                    marker={"symbol": "star", "size": 18, "color": "#111827", "line": {"color": "white", "width": 1.5}},
                    text=[f"C{i + 1}" for i in range(len(centers))],
                    textposition="top center",
                    name="Centroid",
                ))
            except Exception:
                pass
            scatter.update_layout(xaxis_title=x_col, yaxis_title=y_col, height=480)
            st.plotly_chart(scatter, use_container_width=True, key=f"profile_scatter_{prefix or selected_model}_{k_show}")

    # Tab 3: Data Anggota Cluster
    with tabs[2]:
        st.subheader("Data Anggota Cluster")
        with st.container(border=True):
            st.markdown(
                "Tabel ini menampilkan desa/kelurahan beserta label clusternya "
                "sesuai model dan nilai k yang dipilih. Data dapat difilter "
                "berdasarkan cluster atau nama wilayah."
            )
        _ordered_prefixes = [
            "kmeans_pso_wout", "kmeans_pso_nooutlier", "kmeans_pso_pca",
            "kmeans_wout", "kmeans_nooutlier", "kmeans_pca",
        ]
        ordered_methods = [m for p in _ordered_prefixes for m in methods if m.get("Prefix") == p]
        model_options = [f"{item['Metode']} - {item['Ruang Fitur']}" for item in ordered_methods]
        selected_model = st.selectbox("Model", model_options, key="member_model")
        item = next(
            item for item in ordered_methods
            if f"{item['Metode']} - {item['Ruang Fitur']}" == selected_model
        )
        prefix = item.get("Prefix")
        k_opts = _k_options(prefix) if prefix else [2, 3, 4]
        default_k = int(item["k terpilih"])
        if default_k not in k_opts:
            default_k = k_opts[0]
        k_sel = st.selectbox(
            "Pilih k",
            k_opts,
            index=k_opts.index(default_k),
            key=f"member_k_{prefix or selected_model}",
        )
        ctx = _k_context(prefix, item, k_sel) if prefix else None
        k_show = ctx["k"] if ctx else int(item["k terpilih"])
        data_cluster = ctx["data_cluster"] if ctx else item["Data Cluster"]
        cluster_col = ctx["cluster_col"] if ctx else item["Kolom Cluster"]

        # filter cluster
        clusters = sorted(data_cluster[cluster_col].unique().tolist())
        cluster_filter = st.multiselect(
            "Filter cluster",
            clusters,
            default=clusters,
            key=f"member_cluster_filter_{prefix or selected_model}",
        )
        # filter wilayah (by name if available)
        name_col = None
        for cand in ("KELURAHAN/DESA", "DESA_KELUR", "DESA"):
            if cand in data_cluster.columns:
                name_col = cand
                break
        if name_col is not None:
            keyword = st.text_input(
                f"Cari {name_col}",
                key=f"member_keyword_{prefix or selected_model}",
            )
        else:
            keyword = ""

        view = data_cluster.copy()
        if cluster_filter:
            view = view[view[cluster_col].isin(cluster_filter)]
        if keyword and name_col is not None:
            view = view[view[name_col].astype(str).str.contains(keyword, case=False, na=False)]

        st.caption(f"Menampilkan {len(view)} dari {len(data_cluster)} baris.")
        st.dataframe(view, width="stretch", hide_index=True)

        workbook = _evaluation_workbook(
            data_cluster,
            pd.DataFrame(),
            pd.DataFrame(),
            item["Profil Cluster"],
        )
        st.download_button(
            "Unduh hasil evaluasi (Excel)",
            workbook,
            "hasil_evaluasi_cluster.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="download_evaluation_cluster_xlsx_member",
        )
