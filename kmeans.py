"""K-Means modeling page."""
from __future__ import annotations

import io
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import re

import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_samples, silhouette_score
from streamlit_folium import st_folium
import folium


SHP_PATH = r"data\BATAS DESA DESEMBER 2019 DUKCAPIL KALIMANTAN TIMUR\BATAS_DESA_DESEMBER_2019_DUKCAPIL_KALIMANTAN_TIMUR.shp"


def _norm(s) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(s).upper())


def _norm_kec(s) -> str:
    s = re.sub(r"^(KECAMATAN|KEC\.?)\s*", "", str(s).upper().strip())
    return _norm(s)


def _norm_kab(s) -> str:
    s = re.sub(r"^(KABUPATEN|KAB\.?|KOTA)\s*", "", str(s).upper().strip())
    return _norm(s)


def _feature_match_keys(fe: pd.DataFrame) -> pd.Series:
    desa = fe["KELURAHAN/DESA"].map(_norm)
    aliases = {
        "LOABAHU": "LOKBAHU",
        "MUARAJAWAPESISIR": "MUARAJAWAILIR",
        "SRIRAHARJABARU": "SRIRAHARJA",
        "TENUN": "TENUNSAMARINDA",
        "JONGGONJAYA": "JONGGONDESA",
        "TELIHAN": "GUNUNGTELIHAN",
    }
    desa = desa.replace(aliases)
    kec = fe["KECAMATAN"].map(_norm_kec) if "KECAMATAN" in fe.columns else ""
    kab_col = next(
        (column for column in ["KABUPATEN/KOTA", "KAB_KOTA", "KABUPATEN"] if column in fe.columns),
        None,
    )
    kab = fe[kab_col].map(_norm_kab) if kab_col else ""
    return desa + "|" + kec + "|" + kab


@st.cache_data(show_spinner=False)
def _load_shp() -> gpd.GeoDataFrame:
    g = gpd.read_file(SHP_PATH)
    if g.crs is not None and g.crs.to_epsg() != 4326:
        g = g.to_crs(epsg=4326)
    g["_desa"] = g["DESA_KELUR"].map(_norm)
    g["_kec"] = g["KECAMATAN"].map(_norm_kec)
    g["_kab"] = g["KAB_KOTA"].map(_norm_kab)
    g["_key"] = g["_desa"] + "|" + g["_kec"] + "|" + g["_kab"]
    return g


def _match_fe(shp: gpd.GeoDataFrame, fe: pd.DataFrame) -> tuple[gpd.GeoDataFrame, set]:
    shp = shp.copy()
    shp["in_fe"] = False
    shp["DESA_FE"] = shp["DESA_KELUR"]
    shp["KEC_FE"] = shp["KECAMATAN"]
    shp["KAB_FE"] = shp["KAB_KOTA"]
    if "Cluster" in fe.columns:
        shp["Cluster"] = pd.NA

    fe = fe.copy()
    fe["_desa"] = fe["KELURAHAN/DESA"].map(_norm)
    if "KECAMATAN" in fe.columns:
        fe["_kec"] = fe["KECAMATAN"].map(_norm_kec)
    else:
        fe["_kec"] = ""
    kab_col = None
    for c in ["KABUPATEN/KOTA", "KAB_KOTA", "KABUPATEN"]:
        if c in fe.columns:
            kab_col = c
            break
    fe["_kab"] = fe[kab_col].map(_norm_kab) if kab_col else ""
    fe["_d_disp"] = fe["KELURAHAN/DESA"].astype(str).str.strip().str.title()
    fe["_k_disp"] = (fe["KECAMATAN"].astype(str).str.strip().str.title() if "KECAMATAN" in fe.columns else "")
    fe["_b_disp"] = (fe[kab_col].astype(str).str.strip().str.title() if kab_col else "")

    fe["_key"] = _feature_match_keys(fe)

    lookup = {}
    for _, r in fe.iterrows():
        cluster = r["Cluster"] if "Cluster" in fe.columns else None
        lookup[r["_key"]] = (r["_d_disp"], r["_k_disp"], r["_b_disp"], cluster)

    matched_fe_keys: set = set()
    matched_keys = set(fe["_key"]) & set(shp["_key"])
    for idx in shp.index[shp["_key"].isin(matched_keys)]:
        shp.loc[idx, "in_fe"] = True
        key = shp.loc[idx, "_key"]
        if key in lookup:
            d, k, b, cluster = lookup[key]
            shp.loc[idx, "DESA_FE"] = d
            shp.loc[idx, "KEC_FE"] = k
            shp.loc[idx, "KAB_FE"] = b
            if "Cluster" in fe.columns:
                shp.loc[idx, "Cluster"] = cluster
    matched_fe_keys.update(matched_keys)

    import difflib

    for key in [k for k in fe["_key"].unique() if k not in matched_fe_keys]:
        fr = fe[fe["_key"] == key].iloc[0]
        d = fr["_desa"]
        kec = fr["_kec"]
        kab = fr["_kab"]

        cand = shp
        if kab:
            c = cand[cand["_kab"] == kab]
            if not c.empty:
                cand = c
        if kec:
            c = cand[cand["_kec"] == kec]
            if not c.empty:
                cand = c
        cand = cand[~cand["in_fe"]]

        target_idx = None
        exact = cand[cand["_desa"] == d]
        if not exact.empty:
            target_idx = exact.index[0]
        else:
            desa_rows = shp[(shp["_desa"] == d) & (~shp["in_fe"])]
            if len(desa_rows) == 1:
                target_idx = desa_rows.index[0]
            else:
                if cand.empty:
                    cand = shp[~shp["in_fe"]]
                    if kab:
                        c = cand[cand["_kab"] == kab]
                        if not c.empty:
                            cand = c
                    if kec:
                        c = cand[cand["_kec"] == kec]
                        if not c.empty:
                            cand = c
                best = None
                best_ratio = 0.0
                for idx2, sr in cand.iterrows():
                    r = difflib.SequenceMatcher(None, d, sr["_desa"]).ratio()
                    if r > best_ratio:
                        best_ratio = r
                        best = idx2
                if best is not None and best_ratio >= 0.78:
                    target_idx = best

        if target_idx is not None:
            shp.loc[target_idx, "in_fe"] = True
            shp.loc[target_idx, "DESA_FE"] = fr["_d_disp"]
            shp.loc[target_idx, "KEC_FE"] = fr["_k_disp"]
            shp.loc[target_idx, "KAB_FE"] = fr["_b_disp"]
            if "Cluster" in fe.columns:
                shp.loc[target_idx, "Cluster"] = fr["Cluster"]
            matched_fe_keys.add(key)

    return shp, matched_fe_keys


def _page_header(judul: str, deskripsi: str) -> None:
    with st.container(border=True):
        st.markdown(f"### {judul}")
        st.write(deskripsi)


def _model_data() -> pd.DataFrame | None:
    df = st.session_state.get("eda_scores")
    if not isinstance(df, pd.DataFrame) or df.empty:
        return None
    return df.copy()


def _cluster_metrics(
    df: pd.DataFrame,
    pc_cols: list[str],
) -> tuple[pd.DataFrame, dict[int, np.ndarray], dict[int, np.ndarray], dict[int, float]]:
    X = df[pc_cols].to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise ValueError("Skor komponen berisi nilai kosong atau tidak terbatas.")
    if len(X) < 3:
        raise ValueError("Minimal 3 baris data diperlukan untuk menghitung silhouette.")

    k_elbow_max = min(8, len(X) - 1)
    k_sil_max = min(4, len(X) - 1)
    rows = []
    labels_by_k = {}
    centers_by_k = {}
    wcss_by_k = {}
    one_cluster = KMeans(n_clusters=1, random_state=42, n_init=10).fit(X)
    wcss_by_k[1] = float(one_cluster.inertia_)
    for k in range(2, k_elbow_max + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(X)
        if len(np.unique(labels)) != k:
            raise ValueError(f"K-Means tidak menghasilkan tepat {k} cluster; periksa duplikasi skor PCA.")
        wcss_by_k[k] = float(model.inertia_)
        if k <= k_sil_max:
            labels_by_k[k] = labels
            centers_by_k[k] = model.cluster_centers_
            rows.append({
                "k": k,
                "WCSS (inertia)": float(model.inertia_),
                "Silhouette Score": float(silhouette_score(X, labels)),
                "Davies-Bouldin Index": float(davies_bouldin_score(X, labels)),
            })
    return pd.DataFrame(rows), labels_by_k, centers_by_k, wcss_by_k


def _elbow_candidate(wcss_by_k: dict[int, float]) -> int:
    ks = np.array(sorted(wcss_by_k), dtype=float)
    values = np.array([wcss_by_k[int(k)] for k in ks], dtype=float)
    points = np.column_stack((ks, values))
    start, end = points[0], points[-1]
    line = end - start
    offsets = points - start
    distances = np.abs(line[0] * offsets[:, 1] - line[1] * offsets[:, 0]) / np.linalg.norm(line)
    distances[[0, -1]] = -1
    return int(ks[int(np.argmax(distances))])


def _highlight_best(series: pd.Series) -> list[str]:
    values = pd.to_numeric(series, errors="coerce")
    if values.isna().all():
        return [""] * len(series)
    best = values.max() if series.name == "Silhouette Score" else values.min()
    return [
        "background-color: #DCFCE7; color: #166534; font-weight: bold" if value == best else ""
        for value in values
    ]


def _cluster_color(cluster: int) -> str:
    fixed = {1: "#EF4444", 2: "#EAB308", 3: "#22C55E", 4: "#3B82F6"}
    if cluster in fixed:
        return fixed[cluster]
    colors = px.colors.qualitative.Safe
    return colors[(cluster - 5) % len(colors)]


def render_kmeans(
    data: pd.DataFrame | None,
    judul: str = "K-Means",
    deskripsi: str = "Pemodelan clustering K-Means",
    nama_berkas: str = "-",
    nama_sheet: str = "",
    model_df: pd.DataFrame | None = None,
    session_prefix: str = "kmeans",
    dataset_label: str = "Dataset Cluster no Outlier",
) -> None:
    _page_header(judul, deskripsi)

    if model_df is not None:
        df = model_df.copy()
    else:
        if session_prefix in ("kmeans_nooutlier",):
            data_key = "eda_after_outlier"
        elif session_prefix in ("kmeans_wout",):
            data_key = "fe_result"
        elif session_prefix in ("kmeans_pca",):
            data_key = "eda_denormalized"
        else:
            data_key = "eda_scores"
        df = st.session_state.get(data_key)
        if isinstance(df, pd.DataFrame):
            df = df.copy()
    if df is None:
        if session_prefix in ("kmeans_nooutlier",):
            st.info("Jalankan penanganan outlier pada siklus 5. Exploratory Data Analysis hingga tersedia Dataset Setelah Penanganan Outlier.")
        elif session_prefix in ("kmeans_wout",):
            st.info("Jalankan Cek Outlier pada siklus 5. Exploratory Data Analysis hingga tersedia data asli.")
        else:
            st.info("Jalankan PCA pada siklus 5. Exploratory Data Analysis hingga tersedia Dataset Cluster no Outlier.")
        return

    if not isinstance(df, pd.DataFrame) or df.empty:
        st.info("Dataset untuk pemodelan belum tersedia atau masih kosong.")
        return

    pc_cols = [
        col for col in df.columns
        if str(col).startswith("PC") and pd.api.types.is_numeric_dtype(df[col])
    ]
    feature_cols = pc_cols or [
        col for col in df.columns
        if col != "No" and pd.api.types.is_numeric_dtype(df[col])
    ]
    if not feature_cols:
        st.error(f"{dataset_label} tidak memiliki kolom fitur numerik untuk clustering.")
        return

    _t0 = time.perf_counter()
    try:
        metrics, labels_by_k, centers_by_k, wcss_by_k = _cluster_metrics(df, feature_cols)
    except ValueError as exc:
        st.error(f"Gagal menghitung evaluasi K-Means: {exc}")
        return
    _runtime = time.perf_counter() - _t0

    selected_k = int(metrics.loc[metrics["Silhouette Score"].idxmax(), "k"])
    result_df = df.copy()
    result_df["Cluster"] = labels_by_k[selected_k] + 1
    st.session_state[f"{session_prefix}_result"] = result_df
    st.session_state[f"{session_prefix}_k"] = selected_k
    st.session_state[f"{session_prefix}_metrics"] = metrics.copy()
    st.session_state[f"{session_prefix}_centers"] = centers_by_k[selected_k].copy()
    st.session_state[f"{session_prefix}_centers_by_k"] = {
        int(k): centers.copy() for k, centers in centers_by_k.items()
    }
    st.session_state[f"{session_prefix}_labels_by_k"] = labels_by_k
    st.session_state[f"{session_prefix}_runtime"] = _runtime
    tabs = st.tabs([
        "1. Dataset Cluster",
        "2. Elbow Method",
        "3. Silhouette Score",
        "4. Davies-Bouldin Index",
        "5. Peta",
    ])

    with tabs[0]:
        st.subheader(dataset_label)
        st.caption(f"Dataset dari siklus 5. Exploratory Data Analysis | {len(df)} baris | Fitur: {', '.join(feature_cols)}")
        if not pc_cols:
            st.info(
                "Dataset menggunakan fitur asli (belum direduksi dengan PCA)."
            )
        st.dataframe(df, width="stretch", hide_index=True)

    with tabs[1]:
        st.subheader("Elbow Method")
        elbow_df = pd.DataFrame({
            "k": list(wcss_by_k),
            "WCSS (inertia)": list(wcss_by_k.values()),
        })
        st.dataframe(elbow_df, width="stretch", hide_index=True)
        elbow_k = _elbow_candidate(wcss_by_k)
        fig = go.Figure(go.Scatter(
            x=elbow_df["k"], y=elbow_df["WCSS (inertia)"], mode="lines+markers",
            name="WCSS (inertia)",
            line={"color": "#2C7FB8", "width": 2},
            marker={"size": 8},
        ))
        fig.add_vrect(
            x0=max(1, elbow_k - 0.5),
            x1=min(max(wcss_by_k), elbow_k + 0.5),
            fillcolor="#22C55E",
            opacity=0.12,
            line_width=0,
            layer="below",
        )
        fig.add_vline(
            x=elbow_k,
            line={"color": "#16A34A", "width": 2, "dash": "dot"},
            annotation_text=f"Kandidat siku: k={elbow_k}",
            annotation_position="top",
        )
        fig.update_layout(
            title="Elbow Method",
            xaxis_title="Jumlah cluster (k)",
            yaxis_title="WCSS / inertia",
            xaxis={"tickmode": "linear", "dtick": 1},
            height=460,
        )
        st.plotly_chart(fig, use_container_width=True, key=f"{session_prefix}_elbow_plot")
        st.write(
            f"Titik tempat penurunan WCSS mulai melandai adalah kandidat k (penanda otomatis: k={elbow_k}); "
            "pembacaan siku tetap dapat bersifat subjektif."
        )

    with tabs[2]:
        st.subheader("Silhouette Score")
        silhouette_df = metrics[["k", "Silhouette Score"]]
        st.dataframe(
            silhouette_df.style.apply(_highlight_best, subset=["Silhouette Score"]),
            width="stretch",
            hide_index=True,
        )
        score_fig = go.Figure(go.Scatter(
            x=metrics["k"], y=metrics["Silhouette Score"], mode="lines+markers",
            name="Silhouette Score",
        ))
        score_fig.add_trace(go.Scatter(
            x=[selected_k], y=[metrics.loc[metrics["k"] == selected_k, "Silhouette Score"].iloc[0]],
            mode="markers", marker={"size": 13, "color": "#16A34A"},
            name=f"Nilai tertinggi (k={selected_k})",
        ))
        score_fig.update_layout(
            title="Silhouette Score per k",
            xaxis_title="Jumlah cluster (k)",
            yaxis_title="Silhouette Score",
            height=380,
        )
        st.plotly_chart(score_fig, use_container_width=True, key=f"{session_prefix}_silhouette_score_plot")
        st.caption("Nilai silhouette tertinggi ditandai warna hijau.")

        X = df[feature_cols].to_numpy(dtype=float)
        silhouette_candidates = metrics["k"].astype(int).tolist()
        if not silhouette_candidates:
            st.info("Silhouette plot tidak tersedia untuk k=2 sampai k=4 pada jumlah data ini.")
        for silhouette_k in silhouette_candidates:
            labels = labels_by_k[silhouette_k]
            sample_scores = silhouette_samples(X, labels)
            silhouette_fig = go.Figure()
            y_ticks = []
            y_labels = []
            y_lower = 10
            for cluster in range(silhouette_k):
                cluster_scores = np.sort(sample_scores[labels == cluster])
                y_upper = y_lower + len(cluster_scores)
                color = _cluster_color(cluster + 1)
                silhouette_fig.add_trace(go.Scatter(
                    x=cluster_scores,
                    y=np.arange(y_lower, y_upper),
                    mode="lines",
                    line={"color": color, "width": 1},
                    fill="tozerox",
                    name=f"Cluster {cluster + 1}",
                    hovertemplate="Silhouette: %{x:.3f}<extra>Cluster "
                    f"{cluster + 1}</extra>",
                ))
                y_ticks.append((y_lower + y_upper) / 2)
                y_labels.append(f"Cluster {cluster + 1}")
                y_lower = y_upper + 10
            average_silhouette = float(metrics.loc[metrics["k"] == silhouette_k, "Silhouette Score"].iloc[0])
            silhouette_fig.add_vline(
                x=average_silhouette,
                line={"color": "#2563EB", "width": 2, "dash": "dash"},
                annotation_text=f"Rata-rata: {average_silhouette:.4f}",
                annotation_position="top",
            )
            silhouette_fig.update_layout(
                title=f"Silhouette Plot untuk k={silhouette_k}",
                xaxis={"title": "Koefisien silhouette", "range": [-1, 1], "zeroline": True},
                yaxis={"title": "Cluster", "tickmode": "array", "tickvals": y_ticks, "ticktext": y_labels},
                showlegend=False,
                height=460,
            )
            st.plotly_chart(
                silhouette_fig,
                use_container_width=True,
                key=f"{session_prefix}_silhouette_plot_k_{silhouette_k}",
            )

    with tabs[3]:
        st.subheader("Davies-Bouldin Index")
        dbi_df = metrics[["k", "Davies-Bouldin Index"]]
        st.dataframe(
            dbi_df.style.apply(_highlight_best, subset=["Davies-Bouldin Index"]),
            width="stretch",
            hide_index=True,
        )
        best_dbi_k = int(metrics.loc[metrics["Davies-Bouldin Index"].idxmin(), "k"])
        fig = go.Figure(go.Scatter(
            x=metrics["k"], y=metrics["Davies-Bouldin Index"], mode="lines+markers",
            name="Davies-Bouldin Index",
        ))
        fig.add_trace(go.Scatter(
            x=[best_dbi_k], y=[metrics.loc[metrics["k"] == best_dbi_k, "Davies-Bouldin Index"].iloc[0]],
            mode="markers", marker={"size": 13, "color": "#16A34A"},
            name=f"Nilai terendah (k={best_dbi_k})",
        ))
        fig.add_vline(
            x=best_dbi_k,
            line={"color": "#16A34A", "width": 2, "dash": "dot"},
            annotation_text=f"Terendah: k={best_dbi_k}",
            annotation_position="top",
        )
        fig.update_layout(
            title="Davies-Bouldin Index per k",
            xaxis_title="Jumlah cluster (k)",
            yaxis_title="Davies-Bouldin Index",
            xaxis={"tickmode": "linear", "dtick": 1},
            height=420,
        )
        st.plotly_chart(fig, use_container_width=True, key=f"{session_prefix}_dbi_plot")
        st.write("Semakin kecil nilai Davies-Bouldin Index, semakin baik pemisahan cluster.")

    with tabs[4]:
        st.subheader("Peta hasil K-Means")
        map_options = metrics["k"].astype(int).tolist()
        map_state_key = f"{session_prefix}_map_k_value"
        saved_map_k = int(st.session_state.get(map_state_key, selected_k))
        if saved_map_k not in map_options:
            saved_map_k = selected_k
        map_k = st.selectbox(
            "Pilih jumlah cluster untuk peta",
            options=map_options,
            index=map_options.index(saved_map_k),
            key=f"{session_prefix}_map_k",
        )
        st.session_state[map_state_key] = map_k
        map_df = df.copy()
        map_df["Cluster"] = labels_by_k[map_k] + 1
        try:
            shp = _load_shp()
        except Exception as exc:
            st.error(f"Gagal memuat SHP: {exc}")
            return

        shp, _matched_fe_keys = _match_fe(shp, map_df)
        n_matched = int(shp["in_fe"].sum())
        st.caption(f"Menampilkan {n_matched} dari {len(df)} desa/kelurahan dengan label cluster untuk k={map_k}.")
        bounds = shp[shp["in_fe"]].total_bounds if shp["in_fe"].any() else shp.total_bounds
        center = [(bounds[1] + bounds[3]) / 2, (bounds[0] + bounds[2]) / 2]
        m = folium.Map(location=center, zoom_start=8, tiles="OpenStreetMap")
        color_by_cluster = {
            cluster: _cluster_color(cluster)
            for cluster in range(1, map_k + 1)
        }
        legend = " ".join(
            f'<span style="display:inline-block;margin:0 .7rem .4rem 0">'
            f'<span style="color:{color}">■</span> Cluster {cluster}</span>'
            for cluster, color in color_by_cluster.items()
        )
        st.markdown(f"**Cluster:** {legend}", unsafe_allow_html=True)

        def style(feature):
            cluster = feature["properties"].get("Cluster")
            if feature["properties"].get("in_fe") and cluster is not None:
                try:
                    fill_color = color_by_cluster[int(cluster)]
                except (KeyError, TypeError, ValueError):
                    fill_color = "#3B82F6"
                return {"fillColor": fill_color, "color": fill_color, "weight": 0.8, "fillOpacity": 0.65}
            return {"fillColor": "#F1F5F9", "color": "#CBD5E1", "weight": 0.4, "fillOpacity": 0.25}

        folium.GeoJson(
            shp[["geometry", "in_fe", "DESA_FE", "KEC_FE", "KAB_FE", "Cluster"]],
            style_function=style,
            tooltip=folium.GeoJsonTooltip(
                fields=["DESA_FE", "KEC_FE", "KAB_FE", "Cluster"],
                aliases=["Desa/Kelurahan", "Kecamatan", "Kabupaten/Kota", "Cluster"],
            ),
        ).add_to(m)
        c1, c2, c3 = st.columns([1, 6, 1])
        with c2:
            st_folium(m, width=820, height=520, returned_objects=[], key=f"{session_prefix}_map")

        map_df["_map_key"] = _feature_match_keys(map_df)
        shown = (
            map_df.loc[map_df["_map_key"].isin(_matched_fe_keys), [
                "KELURAHAN/DESA", "KECAMATAN", "KABUPATEN/KOTA", "Cluster",
            ]]
            .drop_duplicates(subset=["KELURAHAN/DESA", "KECAMATAN", "KABUPATEN/KOTA"])
            .rename(columns={
                "KELURAHAN/DESA": "DESA_KELUR",
                "KABUPATEN/KOTA": "KAB_KOTA",
            })
            .reset_index(drop=True)
        )
        shown.insert(0, "No", range(1, len(shown) + 1))
        st.dataframe(shown, width="stretch", hide_index=True)

        st.markdown("#### Unduh Peta Hasil Clustering")
        try:
            plot_shp = shp[shp["in_fe"]].copy()
            if not plot_shp.empty and "Cluster" in plot_shp.columns:
                cluster_list = sorted(int(c) for c in plot_shp["Cluster"].dropna().unique())
                color_list = [_cluster_color(c) for c in cluster_list]
                cmap = ListedColormap(color_list)
                fig, ax = plt.subplots(figsize=(10, 8))
                plot_shp.plot(
                    column="Cluster",
                    cmap=cmap,
                    ax=ax,
                    edgecolor="white",
                    linewidth=0.4,
                    legend=True,
                    missing_kwds={"color": "#F1F5F9", "label": "Tidak ada data"},
                )
                ax.set_title(f"Peta Hasil Clustering K-Means — k={map_k}", fontsize=12)
                ax.set_axis_off()
                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
                plt.close(fig)
                buf.seek(0)
                st.download_button(
                    "Unduh peta (PNG)",
                    data=buf,
                    file_name=f"peta_kmeans_k{map_k}.png",
                    mime="image/png",
                    key=f"{session_prefix}_download_map_png",
                )
        except Exception as exc:
            st.warning(f"Gagal menyusun peta untuk diunduh: {exc}")
