"""Business understanding page for the diesel distribution clustering project."""
from __future__ import annotations

import pandas as pd
import streamlit as st


def render_business_understanding(
    judul: str = "1. Business Understanding",
    deskripsi: str = "Memahami kebutuhan bisnis, tujuan analisis, dan ruang lingkup solusi",
    data: pd.DataFrame | None = None,
) -> None:
    with st.container(border=True):
        st.markdown(
            f'<p class="sf-page-title">{judul}</p>'
            f'<p class="sf-page-sub">{deskripsi}</p>',
            unsafe_allow_html=True,
        )

    if data is None:
        st.info("Silakan unggah file CSV atau XLSX melalui bagian Unggah Data di sidebar untuk membuka konten Business Understanding.")
        return
    if data.empty:
        st.warning("File berhasil dimuat, tetapi tidak berisi baris data. Unggah file CSV atau XLSX yang berisi data.")
        return

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Latar Belakang", "Rumusan Masalah & Tujuan", "Data & Ruang Lingkup", "Pendekatan & Kriteria Keberhasilan"]
    )

    with tab1:
        st.markdown(
            """
PT Justin Bintang Samudera Mandiri (JBSM) merupakan perusahaan yang bergerak di bidang distribusi solar industri dengan wilayah pengiriman yang tersebar di berbagai daerah. Setiap pengiriman tercatat dalam data distribusi, namun jumlah dan pola pengirimannya berbeda-beda di setiap wilayah tujuan.

Selama ini data distribusi hanya digunakan sebagai catatan transaksi. Akibatnya, perusahaan kesulitan mengidentifikasi pola distribusi solar di setiap wilayah tujuan, sehingga proses evaluasi dan pengambilan keputusan distribusi menjadi kurang optimal.

Sistem ini dibangun untuk menganalisis data distribusi solar dan mengelompokkan wilayah berdasarkan karakteristik pola distribusinya menggunakan K-Means yang dioptimasi dengan Particle Swarm Optimization (PSO). Hasil pengelompokan ditampilkan dalam bentuk peta, sehingga pihak manajemen dapat melihat pola distribusi dan menentukan wilayah yang perlu mendapat perhatian lebih.
            """
        )

    with tab2:
        st.subheader("Rumusan Masalah")
        st.markdown(
            "Bagaimana menganalisis data historis distribusi solar untuk mengidentifikasi pola distribusi pada setiap wilayah?\n\n"
            "Bagaimana mengelompokkan wilayah berdasarkan karakteristik pola distribusi solar menggunakan K-Means yang dioptimasi dengan PSO?\n\n"
            "Bagaimana hasil pengelompokan tersebut divisualisasikan secara spasial agar mudah dipahami oleh pihak manajemen dalam pengambilan keputusan?"
        )
        st.subheader("Tujuan")
        st.markdown(
            "Menganalisis data historis distribusi solar PT JBSM dan membentuk fitur yang menggambarkan pola distribusi pada setiap wilayah.\n\n"
            "Mengelompokkan wilayah distribusi berdasarkan karakteristik pola distribusi menggunakan K-Means dan K-Means + PSO, serta membandingkan kualitas hasil kedua metode.\n\n"
            "Memvisualisasikan hasil pengelompokan dalam bentuk peta choropleth sebagai bahan pertimbangan perencanaan distribusi dan pengelolaan stok solar."
        )

    with tab3:
        st.subheader("Sumber Data")
        st.markdown(
            "Data stok dan distribusi solar PT JBSM periode Januari sampai September 2026 yang berasal dari mitra, serta data geografis berupa shapefile batas administrasi desa."
        )
        st.subheader("Unit Analisis")
        st.markdown("Desa/kelurahan tujuan pengiriman.")
        st.subheader("Variabel yang Digunakan")
        st.markdown(
            "Setelah proses cleaning, digunakan empat variabel, yaitu tanggal, keterangan (armada), lokasi tujuan, dan volume solar keluar (liter). Dari empat variabel tersebut dibentuk enam fitur pada setiap desa/kelurahan melalui Feature Engineering, yaitu Total Volume, Frekuensi Pengiriman, Liter/Kirim, Jarak Hari Pengiriman (rata-rata), Jumlah Bulan Aktif, dan Jumlah Armada. Seluruh fitur kemudian diringkas menggunakan PCA sebelum diproses oleh algoritma clustering."
        )
        st.subheader("Ruang Lingkup dan Batasan")
        st.markdown(
            "Data yang dianalisis hanya transaksi pengiriman keluar yang memiliki lokasi tujuan desa/kelurahan. Stok awal, stok masuk, dan transaksi tanpa tujuan wilayah tidak diikutsertakan.\n\n"
            "Periode data terbatas pada Januari sampai September 2026.\n\n"
            "Metode yang digunakan adalah K-Means dan K-Means yang dioptimasi dengan PSO, dengan evaluasi menggunakan Silhouette Score, Davies-Bouldin Index (DBI), dan SSE.\n\n"
            "Hasil berupa pengelompokan wilayah dan peta, bukan prediksi permintaan solar."
        )

    with tab4:
        st.subheader("Alur Pendekatan")
        st.markdown(
            "Data distribusi solar dibersihkan (Data Preparation), kemudian dibentuk fitur per desa/kelurahan (Feature Engineering). Fitur dianalisis melalui pengecekan outlier, korelasi, standarisasi, dan PCA (EDA). Hasilnya dikelompokkan dengan K-Means dan K-Means + PSO (Data Modeling), dibandingkan kualitasnya (Model Evaluation), lalu divisualisasikan dalam bentuk peta."
        )
        st.subheader("Hipotesis")
        st.markdown(
            "Metode K-Means yang dioptimasi menggunakan PSO dapat digunakan untuk mengolah data historis distribusi solar sehingga wilayah tujuan dapat dikelompokkan berdasarkan karakteristik pola distribusi.\n\n"
            "Dengan memanfaatkan hasil clustering dan data shapefile wilayah, pola distribusi solar antar wilayah dapat diidentifikasi dan divisualisasikan dalam bentuk peta."
        )
        st.subheader("Kriteria Keberhasilan")
        st.markdown(
            "Seluruh wilayah tujuan berhasil dikelompokkan berdasarkan karakteristik pola distribusi.\n\n"
            "K-Means + PSO menghasilkan kualitas cluster yang lebih baik atau setara dibandingkan K-Means, yang ditunjukkan oleh nilai Silhouette Score yang lebih tinggi serta nilai DBI dan SSE yang lebih rendah.\n\n"
            "Hasil pengelompokan berhasil ditampilkan dalam bentuk peta choropleth."
        )
        st.subheader("Hasil yang Diharapkan")
        st.markdown(
            "Pengelompokan wilayah distribusi solar berdasarkan karakteristik pola distribusi.\n\n"
            "Peta choropleth yang menampilkan sebaran wilayah berdasarkan kategori hasil clustering.\n\n"
            "Informasi wilayah prioritas sebagai bahan pertimbangan perencanaan distribusi dan pengelolaan stok solar.\n\n"
            "Rekomendasi berbasis data yang mendukung pihak manajemen PT JBSM dalam mengambil keputusan secara lebih cepat dan objektif."
        )
