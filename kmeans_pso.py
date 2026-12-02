"""K-Means initialized with PSO centroids."""
from __future__ import annotations

import io
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_samples, silhouette_score
from streamlit_folium import st_folium
import folium

from kmeans import (
    _cluster_color,
    _feature_match_keys,
    _load_shp,
    _match_fe,
    _model_data,
)


@st.cache_data(show_spinner=False)
def _pso_kmeans_metrics(
    X: np.ndarray,
    n_particles: int = 30,
    iterations: int = 100,
) -> tuple[
    pd.DataFrame,
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    dict[int, float],
]:
    if not np.isfinite(X).all():
        raise ValueError("Skor komponen berisi nilai kosong atau tidak terbatas.")
    if len(X) < 3:
        raise ValueError("Minimal 3 baris data diperlukan untuk menghitung silhouette.")
    if n_particles < 2 or iterations < 1:
        raise ValueError("PSO memerlukan minimal 2 partikel dan 1 iterasi.")

    k_elbow_max = min(8, len(X) - 1)
    k_sil_max = min(4, len(X) - 1)
    if k_elbow_max < 2:
        raise ValueError("Minimal 3 baris data diperlukan untuk menguji k mulai dari 2.")

    lower = X.min(axis=0)
    upper = X.max(axis=0)
    span = upper - lower
    velocity_limit = np.where(span > 0, span * 0.2, 1.0)
    rows = []
    labels_by_k = {}
    initial_centers_by_k = {}
    centers_by_k = {}
    convergence_by_k = {}
    wcss_by_k = {}
    baseline = KMeans(n_clusters=1, random_state=42, n_init=10).fit(X)
    wcss_by_k[1] = float(baseline.inertia_)

    for k in range(2, k_elbow_max + 1):
        rng = np.random.default_rng(42 + k + n_particles * 7 + iterations * 13)
        swarm = np.stack([
            X[rng.choice(len(X), size=k, replace=False)]
            for _ in range(n_particles)
        ])
        velocities = rng.uniform(
            low=-velocity_limit,
            high=velocity_limit,
            size=(n_particles, k, X.shape[1]),
        )
        personal_best = swarm.copy()
        personal_scores = np.full(n_particles, np.inf)
        global_best = swarm[0].copy()
        global_score = float("inf")
        convergence = []

        for iteration in range(iterations):
            for particle in range(n_particles):
                squared_distances = np.sum(
                    (X[:, None, :] - swarm[particle][None, :, :]) ** 2,
                    axis=2,
                )
                score = float(np.min(squared_distances, axis=1).sum())
                if score < personal_scores[particle]:
                    personal_scores[particle] = score
                    personal_best[particle] = swarm[particle].copy()
                if score < global_score:
                    global_score = score
                    global_best = swarm[particle].copy()

            convergence.append(global_score)
            inertia = 0.9 - 0.5 * iteration / max(iterations - 1, 1)
            r1 = rng.random((n_particles, k, X.shape[1]))
            r2 = rng.random((n_particles, k, X.shape[1]))
            velocities = (
                inertia * velocities
                + 1.7 * r1 * (personal_best - swarm)
                + 1.7 * r2 * (global_best[None, :, :] - swarm)
            )
            velocities = np.clip(velocities, -velocity_limit, velocity_limit)
            swarm = np.clip(swarm + velocities, lower, upper)

        initial_centers_by_k[k] = global_best.copy()
        convergence_by_k[k] = np.asarray(convergence, dtype=float)
        model = KMeans(
            n_clusters=k,
            init=global_best,
            n_init=1,
            random_state=42,
            max_iter=300,
        )
        labels = model.fit_predict(X)
        if len(np.unique(labels)) != k:
            raise ValueError(
                f"K-Means menghasilkan kurang dari {k} cluster setelah inisialisasi PSO; "
                "periksa apakah skor PC memiliki banyak nilai duplikat."
            )

        wcss_by_k[k] = float(model.inertia_)
        if k <= k_sil_max:
            labels_by_k[k] = labels
            centers_by_k[k] = model.cluster_centers_
            rows.append({
                "k": k,
                "WCSS (inertia)": float(model.inertia_),
                "Silhouette Score": float(silhouette_score(X, labels)),
                "Davies-Bouldin Index": float(davies_bouldin_score(X, labels)),
                "PSO WCSS awal": global_score,
                "Iterasi PSO": iterations,
            })

    return (
        pd.DataFrame(rows),
        labels_by_k,
        initial_centers_by_k,
        centers_by_k,
        convergence_by_k,
        wcss_by_k,
    )


def _highlight_best(series: pd.Series) -> list[str]:
    values = pd.to_numeric(series, errors="coerce")
    if values.isna().all():
        return [""] * len(series)
    best = values.max() if series.name == "Silhouette Score" else values.min()
    return [
        "background-color: #DCFCE7; color: #166534; font-weight: bold" if value == best else ""
        for value in values
    ]


def render_kmeans_pso(
    data: pd.DataFrame | None,
    judul: str = "5. Data Modeling - K-Means + PSO",
    deskripsi: str = "Pemodelan clustering K-Means + PSO",
    nama_berkas: str = "-",
    nama_sheet: str = "",
    model_df: pd.DataFrame | None = None,
    session_prefix: str = "kmeans_pso",
    dataset_label: str = "Dataset Cluster no Outlier",
) -> None:
    with st.container(border=True):
        st.markdown(f"### {judul}")
        st.write(deskripsi)

    if model_df is not None:
        df = model_df.copy()
    elif session_prefix in ("kmeans_pso_nooutlier",):
        df = st.session_state.get("eda_after_outlier")
        if isinstance(df, pd.DataFrame):
            df = df.copy()
    elif session_prefix in ("kmeans_pso_wout",):
        df = st.session_state.get("fe_result")
        if isinstance(df, pd.DataFrame):
            df = df.copy()
    elif session_prefix in ("kmeans_pso_pca",):
        df = st.session_state.get("eda_denormalized")
        if isinstance(df, pd.DataFrame):
            df = df.copy()
    else:
        df = _model_data()
    if df is None:
        if session_prefix in ("kmeans_pso_nooutlier",):
            st.info("Jalankan penanganan outlier pada siklus 5. Exploratory Data Analysis terlebih dahulu.")
        elif session_prefix in ("kmeans_pso_wout",):
            st.info("Jalankan Cek Outlier pada siklus 5. Exploratory Data Analysis terlebih dahulu.")
        else:
            st.info("Jalankan PCA pada siklus 5. Exploratory Data Analysis hingga tersedia Dataset Cluster no Outlier.")
        return

    if not isinstance(df, pd.DataFrame) or df.empty:
        st.info("Dataset untuk pemodelan belum tersedia atau masih kosong.")
        return

    pc_cols = [
        column for column in df.columns
        if str(column).startswith("PC") and pd.api.types.is_numeric_dtype(df[column])
    ]
    feature_cols = pc_cols or [
        column for column in df.columns
        if column != "No" and pd.api.types.is_numeric_dtype(df[column])
    ]
    if not feature_cols:
        st.error(f"{dataset_label} tidak memiliki kolom fitur numerik untuk clustering.")
        return
    feature_description = "skor komponen PCA" if pc_cols else "fitur asli"

    particles_state_key = f"{session_prefix}_particles_value"
    iterations_state_key = f"{session_prefix}_iterations_value"
    saved_particles = int(st.session_state.get(particles_state_key, 20))
    saved_iterations = int(st.session_state.get(iterations_state_key, 50))

    controls1, controls2 = st.columns(2)
    with controls1:
        n_particles = st.slider(
            "Jumlah partikel PSO",
            min_value=5,
            max_value=60,
            value=min(60, max(5, saved_particles)),
            step=1,
            key=f"{session_prefix}_particles",
        )
    with controls2:
        iterations = st.slider(
            "Iterasi PSO",
            min_value=10,
            max_value=200,
            value=min(200, max(10, saved_iterations)),
            step=1,
            key=f"{session_prefix}_iterations",
        )
    st.session_state[particles_state_key] = n_particles
    st.session_state[iterations_state_key] = iterations

    _t0 = time.perf_counter()
    try:
        with st.spinner("PSO mencari centroid awal, lalu K-Means menyempurnakan cluster..."):
            (
                metrics,
                labels_by_k,
                initial_centers_by_k,
                centers_by_k,
                convergence_by_k,
                wcss_by_k,
            ) = _pso_kmeans_metrics(
                df[feature_cols].to_numpy(dtype=float),
                n_particles,
                iterations,
            )
    except ValueError as exc:
        st.error(f"Gagal menjalankan K-Means + PSO: {exc}")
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
        "2. Inisialisasi Centroid PSO",
        "3. Elbow Method",
        "4. Silhouette Score",
        "5. Davies-Bouldin Index",
        "6. Peta",
    ])

    with tabs[0]:
        st.subheader(dataset_label)
        st.caption(
            f"Dataset dari siklus 5. Exploratory Data Analysis | {len(df)} baris | "
            f"Fitur: {', '.join(feature_cols)}"
        )
        if not pc_cols:
            st.info(
                "Dataset menggunakan fitur asli (belum direduksi dengan PCA)."
            )
        st.dataframe(df, width="stretch", hide_index=True)

    with tabs[1]:
        st.subheader("PSO menentukan centroid awal")
        st.write(
            "Partikel PSO merepresentasikan kumpulan centroid kandidat. PSO meminimalkan WCSS awal; "
            "centroid terbaik kemudian menjadi `init` K-Means, yang menjalankan satu inisialisasi "
            "dan memperbarui centroid hingga konvergen."
        )
        pso_k = st.selectbox(
            "Pilih k untuk melihat proses PSO",
            options=metrics["k"].astype(int).tolist(),
            index=metrics["k"].astype(int).tolist().index(selected_k),
            key=f"{session_prefix}_detail_k",
        )
        curve = convergence_by_k[pso_k]
        fig = go.Figure(go.Scatter(
            x=np.arange(1, len(curve) + 1),
            y=curve,
            mode="lines+markers",
            name="WCSS terbaik PSO",
            line={"color": "#7C3AED", "width": 2},
        ))
        fig.update_layout(
            title=f"Konvergensi PSO untuk k={pso_k}",
            xaxis_title="Iterasi",
            yaxis_title="WCSS kandidat centroid",
            height=420,
        )
        st.plotly_chart(fig, use_container_width=True, key=f"{session_prefix}_convergence_plot")
        centroid_df = pd.DataFrame(initial_centers_by_k[pso_k], columns=feature_cols)
        centroid_df.insert(0, "Centroid awal PSO", [f"C{i + 1}" for i in range(pso_k)])
        final_centroid_df = pd.DataFrame(centers_by_k[pso_k], columns=feature_cols)
        final_centroid_df.insert(0, "Centroid akhir K-Means", [f"C{i + 1}" for i in range(pso_k)])
        with st.expander("Lihat centroid awal hasil PSO dan centroid setelah diperbarui K-Means", expanded=False):
            st.markdown("**Centroid awal hasil PSO**")
            st.dataframe(centroid_df, width="stretch", hide_index=True)
            st.markdown("**Centroid setelah diperbarui K-Means**")
            st.dataframe(final_centroid_df, width="stretch", hide_index=True)
        st.caption(f"Konfigurasi PSO: {n_particles} partikel, {iterations} iterasi; random seed tetap untuk hasil yang reproducible.")

    with tabs[2]:
        st.subheader("Elbow Method")
        elbow_df = pd.DataFrame({
            "k": list(wcss_by_k),
            "WCSS (inertia)": list(wcss_by_k.values()),
        })
        st.dataframe(elbow_df, width="stretch", hide_index=True)
        ks = np.asarray(list(wcss_by_k), dtype=float)
        values = np.asarray(list(wcss_by_k.values()), dtype=float)
        points = np.column_stack((ks, values))
        line = points[-1] - points[0]
        offsets = points - points[0]
        distances = np.abs(line[0] * offsets[:, 1] - line[1] * offsets[:, 0]) / np.linalg.norm(line)
        distances[[0, -1]] = -1
        elbow_k = int(ks[int(np.argmax(distances))])
        fig = go.Figure(go.Scatter(
            x=elbow_df["k"],
            y=elbow_df["WCSS (inertia)"],
            mode="lines+markers",
            name="WCSS setelah K-Means",
            line={"color": "#2C7FB8", "width": 2},
        ))
        fig.add_vline(
            x=elbow_k,
            line={"color": "#16A34A", "width": 2, "dash": "dot"},
            annotation_text=f"Kandidat siku: k={elbow_k}",
            annotation_position="top",
        )
        fig.update_layout(
            title="Elbow Method: K-Means dengan inisialisasi PSO",
            xaxis_title="Jumlah cluster (k)",
            yaxis_title="WCSS / inertia",
            xaxis={"tickmode": "linear", "dtick": 1},
            height=440,
        )
        st.plotly_chart(fig, use_container_width=True, key=f"{session_prefix}_elbow_plot")
        st.write(
            f"Titik saat penurunan WCSS mulai melandai adalah kandidat k (penanda otomatis: k={elbow_k}); "
            "pembacaan siku dapat bersifat subjektif."
        )

    with tabs[3]:
        st.subheader("Silhouette Score")
        st.dataframe(
            metrics[["k", "Silhouette Score"]].style.apply(
                _highlight_best,
                subset=["Silhouette Score"],
            ),
            width="stretch",
            hide_index=True,
        )
        fig = go.Figure(go.Scatter(
            x=metrics["k"],
            y=metrics["Silhouette Score"],
            mode="lines+markers",
            name="Silhouette Score",
        ))
        best_silhouette = metrics.loc[metrics["Silhouette Score"].idxmax()]
        fig.add_trace(go.Scatter(
            x=[best_silhouette["k"]],
            y=[best_silhouette["Silhouette Score"]],
            mode="markers",
            marker={"size": 13, "color": "#16A34A"},
            name=f"Tertinggi (k={int(best_silhouette['k'])})",
        ))
        fig.update_layout(
            title="Silhouette Score per k",
            xaxis_title="Jumlah cluster (k)",
            yaxis_title="Silhouette Score",
            xaxis={"tickmode": "linear", "dtick": 1},
            height=380,
        )
        st.plotly_chart(fig, use_container_width=True, key=f"{session_prefix}_silhouette_score_plot")

        X = df[feature_cols].to_numpy(dtype=float)
        for silhouette_k in metrics["k"].astype(int).tolist():
            labels = labels_by_k[silhouette_k]
            sample_scores = silhouette_samples(X, labels)
            silhouette_fig = go.Figure()
            y_ticks = []
            y_labels = []
            y_lower = 10
            for cluster in range(silhouette_k):
                cluster_scores = np.sort(sample_scores[labels == cluster])
                y_upper = y_lower + len(cluster_scores)
                silhouette_fig.add_trace(go.Scatter(
                    x=cluster_scores,
                    y=np.arange(y_lower, y_upper),
                    mode="lines",
                    line={"color": _cluster_color(cluster + 1), "width": 1},
                    fill="tozerox",
                    name=f"Cluster {cluster + 1}",
                    hovertemplate=f"Silhouette: %{{x:.3f}}<extra>Cluster {cluster + 1}</extra>",
                ))
                y_ticks.append((y_lower + y_upper) / 2)
                y_labels.append(f"Cluster {cluster + 1}")
                y_lower = y_upper + 10
            avg = float(metrics.loc[metrics["k"] == silhouette_k, "Silhouette Score"].iloc[0])
            silhouette_fig.add_vline(
                x=avg,
                line={"color": "#2563EB", "width": 2, "dash": "dash"},
                annotation_text=f"Rata-rata: {avg:.4f}",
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

    with tabs[4]:
        st.subheader("Davies-Bouldin Index")
        st.dataframe(
            metrics[["k", "Davies-Bouldin Index"]].style.apply(
                _highlight_best,
                subset=["Davies-Bouldin Index"],
            ),
            width="stretch",
            hide_index=True,
        )
        best_dbi = metrics.loc[metrics["Davies-Bouldin Index"].idxmin()]
        fig = go.Figure(go.Scatter(
            x=metrics["k"],
            y=metrics["Davies-Bouldin Index"],
            mode="lines+markers",
            name="Davies-Bouldin Index",
        ))
        fig.add_trace(go.Scatter(
            x=[best_dbi["k"]],
            y=[best_dbi["Davies-Bouldin Index"]],
            mode="markers",
            marker={"size": 13, "color": "#16A34A"},
            name=f"Terendah (k={int(best_dbi['k'])})",
        ))
        fig.add_vline(
            x=int(best_dbi["k"]),
            line={"color": "#16A34A", "width": 2, "dash": "dot"},
            annotation_text=f"Terendah: k={int(best_dbi['k'])}",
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

    with tabs[5]:
        st.subheader("Peta hasil K-Means + PSO")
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

        shp, matched_keys = _match_fe(shp, map_df)
        n_matched = int(shp["in_fe"].sum())
        st.caption(f"Menampilkan {n_matched} dari {len(df)} desa/kelurahan dengan label cluster untuk k={map_k}.")
        bounds = shp[shp["in_fe"]].total_bounds if shp["in_fe"].any() else shp.total_bounds
        center = [(bounds[1] + bounds[3]) / 2, (bounds[0] + bounds[2]) / 2]
        map_object = folium.Map(location=center, zoom_start=8, tiles="OpenStreetMap")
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
        ).add_to(map_object)
        _, map_column, _ = st.columns([1, 6, 1])
        with map_column:
            st_folium(map_object, width=820, height=520, returned_objects=[], key=f"{session_prefix}_map")

        map_df["_map_key"] = _feature_match_keys(map_df)
        shown = (
            map_df.loc[map_df["_map_key"].isin(matched_keys), [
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
                ax.set_title(f"Peta Hasil Clustering K-Means + PSO — k={map_k}", fontsize=12)
                ax.set_axis_off()
                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
                plt.close(fig)
                buf.seek(0)
                st.download_button(
                    "Unduh peta (PNG)",
                    data=buf,
                    file_name=f"peta_kmeans_pso_k{map_k}.png",
                    mime="image/png",
                    key=f"{session_prefix}_download_map_png",
                )
        except Exception as exc:
            st.warning(f"Gagal menyusun peta untuk diunduh: {exc}")
