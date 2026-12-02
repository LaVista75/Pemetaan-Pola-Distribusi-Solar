# Pemetaan Pola Distribusi Solar Berdasarkan Wilayah

Dashboard interaktif berbasis **Streamlit** untuk menganalisis data historis distribusi solar
PT. Justin Bintang Samudera Mandiri (JBSM) dan mengelompokkan desa/kelurahan tujuan berdasarkan
karakteristik pola distribusinya. Pengelompokan dilakukan dengan **K-Means** dan **K-Means yang
dioptimasi menggunakan Particle Swarm Optimization (PSO)**, lalu divisualisasikan dalam bentuk peta.

Proyek ini disusun mengikuti alur **CRISP-DM** yang dibagi menjadi tujuh siklus kerja, mulai dari
Business Understanding hingga Evaluation.

---

## Daftar Isi

- [Fitur Utama](#fitur-utama)
- [Alur Sistem (7 Siklus)](#alur-sistem-7-siklus)
- [Teknologi](#teknologi)
- [Struktur Proyek](#struktur-proyek)
- [Instalasi](#instalasi)
- [Menjalankan Aplikasi](#menjalankan-aplikasi)
- [Format Data Masukan](#format-data-masukan)
- [Alur Penggunaan](#alur-penggunaan)
- [Model yang Tersedia](#model-yang-tersedia)
- [Metrik Evaluasi](#metrik-evaluasi)
- [Catatan](#catatan)
- [Penulis](#penulis)

---

## Fitur Utama

- **Unggah data fleksibel** — mendukung berkas `CSV`, `XLSX`, dan `XLS` dengan deteksi header otomatis.
- **Pembersihan data** — pemilihan variabel, penanganan *missing value*, dan ringkasan hasil cleaning.
- **Feature Engineering otomatis** — membentuk enam fitur pola distribusi per desa/kelurahan.
- **Exploratory Data Analysis** — rekapan wilayah, deteksi & penanganan outlier (IQR), standarisasi
  Z-Score, serta reduksi dimensi dengan PCA.
- **Dua pendekatan clustering** — K-Means konvensional dan K-Means + PSO (centroid awal dicari PSO).
- **Enam skenario pemodelan** — kombinasi algoritma dengan kondisi data (dengan outlier, tanpa
  outlier, dan hasil PCA).
- **Evaluasi & perbandingan** — Silhouette Score, Davies-Bouldin Index (DBI), dan SSE/WCSS.
- **Visualisasi spasial** — peta choropleth berbasis shapefile batas administrasi desa.
- **Ekspor hasil** — unduh dataset hasil cleaning/FE/outlier/Z-Score/PCA (XLSX), peta (PNG), dan
  hasil evaluasi (Excel).
- **Antarmuka bertema** — sidebar navigasi gelap dengan penanda halaman aktif.

---

## Alur Sistem (7 Siklus)

| Siklus | Halaman | Ringkasan |
|--------|---------|-----------|
| 1 | **Business Understanding** | Latar belakang, rumusan masalah & tujuan, data & ruang lingkup, pendekatan & kriteria keberhasilan. |
| 2 | **Data Understanding** | Ringkasan data (jumlah baris/kolom, tipe data, missing value, statistik) dan pratinjau data. |
| 3 | **Data Preparation** | Data sebelum cleaning, proses cleaning (pilih variabel & tangani missing value), data sesudah cleaning, dan perbandingan visual. |
| 4 | **Feature Engineering** | Data sebelum FE, proses pembentukan 6 fitur per wilayah, dan data setelah FE. |
| 5 | **Exploratory Data Analysis** | Rekapan wilayah, cek outlier, penanganan outlier (IQR), data setelah penanganan, serta standarisasi & PCA. |
| 6 | **Data Modeling** | K-Means dan K-Means + PSO pada dataset dengan/tanpa outlier maupun hasil PCA, lengkap dengan elbow, Silhouette, DBI, dan peta. |
| 7 | **Evaluation** | Ringkasan hasil, profil cluster, dan data anggota cluster beserta unduhan hasil evaluasi. |

### Detail singkat tiap siklus

**1. Business Understanding**
Berisi empat tab: *Latar Belakang*, *Rumusan Masalah & Tujuan*, *Data & Ruang Lingkup*, serta
*Pendekatan & Kriteria Keberhasilan*.

**2. Data Understanding**
Dua tab: *Ringkasan Data* (dimensi, tipe kolom, missing value per kolom, statistik dasar) dan
*Pratinjau Data*.

**3. Data Preparation**
Empat tab: *Data Sebelum Cleaning*, *Proses Cleaning*, *Data Sesudah Cleaning*, dan
*Perbandingan Visual*. Pada proses cleaning, pengguna memilih variabel yang dipertahankan,
mengaktifkan penanganan missing value, lalu menekan **Jalankan Cleaning**. Hasilnya berupa tabel
ringkasan jumlah baris/kolom sebelum dan sesudah cleaning, serta unduhan dataset bersih (XLSX).

**4. Feature Engineering**
Tiga tab. Proses FE membentuk enam fitur per desa/kelurahan:

1. Total Volume
2. Frekuensi Pengiriman
3. Liter/Kirim
4. Jarak Hari Pengiriman (rata-rata)
5. Jumlah Bulan Aktif
6. Jumlah Armada

Feature Engineering baru dijalankan setelah pengguna memilih variabel dan menekan tombol proses.
Hasilnya dapat diunduh dalam format XLSX.

**5. Exploratory Data Analysis**
Lima tab:

- **Rekapan Wilayah** — grafik dan tabel atribut per desa/kelurahan, dengan filter Kabupaten/Kota,
  atribut, dan jumlah desa (`10`, `20`, `Semua`).
- **Cek Outlier** — box plot dan heatmap korelasi.
- **Penanganan Outlier** — perhitungan Q1, Q3, IQR, batas bawah/atas, serta nilai yang diubah
  (*capping* tanpa menghapus baris).
- **Setelah Penanganan Outlier** — dataset hasil penanganan, statistik, box plot, korelasi, dan
  unduhan XLSX.
- **PCA no Outlier** — standarisasi Z-Score, matriks kovarians, eigenvalue/eigenvector, pemilihan
  komponen, skor PCA, *loading*, dan denormalisasi (unduhan XLSX).

**6. Data Modeling**
Pengguna memilih salah satu dari enam model melalui dropdown. Setiap model menyediakan tab:

- K-Means: *Dataset Cluster*, *Elbow Method*, *Silhouette Score*, *Davies-Bouldin Index*, *Peta*.
- K-Means + PSO: *Dataset Cluster*, *Inisialisasi Centroid PSO*, *Elbow Method*,
  *Silhouette Score*, *Davies-Bouldin Index*, *Peta*.

Jumlah partikel dan iterasi PSO dapat diatur melalui slider. Peta hasil clustering dapat diunduh
sebagai PNG.

**7. Evaluation**
Tiga tab:

- **Ringkasan Hasil** — tabel perbandingan Silhouette dan DBI antara K-Means dan K-Means+PSO untuk
  tiap kondisi dataset, tabel perbandingan algoritma, bar chart, serta kartu ringkasan.
- **Hasil & Profil Cluster** — karakteristik dan profil tiap cluster.
- **Data Anggota Cluster** — daftar desa/kelurahan beserta label cluster, dengan filter model,
  nilai `k`, cluster, dan pencarian wilayah. Hasil evaluasi dapat diunduh dalam format Excel.

---

## Teknologi

- **Python 3.13**
- **Streamlit** — kerangka aplikasi web
- **pandas** & **NumPy** — pengolahan data
- **scikit-learn** — K-Means dan metrik clustering
- **Plotly** & **Matplotlib** — visualisasi
- **Folium** & **streamlit-folium** — peta interaktif
- **GeoPandas** — pembacaan shapefile batas desa
- **openpyxl** — ekspor Excel

---

## Struktur Proyek

```
SISTEM4/
├── app.py                      # Entry point: navigasi, sidebar, routing halaman
├── business_understanding.py   # Siklus 1: Business Understanding
├── understand_preparation.py   # Siklus 2 & 3: Data Understanding, Data Preparation
├── feature_eda.py              # Siklus 4 & 5: Feature Engineering, EDA
├── kmeans.py                   # Siklus 6: pemodelan K-Means
├── kmeans_pso.py               # Siklus 6: pemodelan K-Means + PSO
├── evaluation.py               # Siklus 7: Evaluation
├── Laporan_Stok_Solar_JBSM_2026.csv
├── Laporan_Stok_Solar_JBSM_2026.xlsx
├── data/
│   └── BATAS DESA DESEMBER 2019 DUKCAPIL KALIMANTAN TIMUR/
│       ├── *.shp / *.shx / *.dbf / *.prj / *.cpg
│       └── ...
└── README.md
```

> Shapefile batas desa digunakan untuk mencocokkan nama wilayah dengan data hasil clustering
> sebelum ditampilkan pada peta.

---

## Instalasi

Disarankan menggunakan *virtual environment*.

```bash
# 1. Masuk ke direktori proyek
cd "SISTEM4"

# 2. (Opsional) Buat & aktifkan virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

# 3. Instal dependensi
pip install streamlit pandas numpy scikit-learn plotly matplotlib folium streamlit-folium geopandas openpyxl
```

Jika ingin menyimpan dependensi ke berkas:

```bash
pip freeze > requirements.txt
```

---

## Menjalankan Aplikasi

```bash
streamlit run app.py
```

Aplikasi akan terbuka otomatis di browser (biasanya `http://localhost:8501`).

---

## Format Data Masukan

- Format berkas: **CSV**, **XLSX**, atau **XLS**.
- Pemisah CSV dideteksi otomatis (`;`, `,`, tab, atau `|`).
- Baris header dideteksi otomatis; baris judul/preamble di atas header akan diabaikan.
- Kolom yang umum digunakan antara lain:
  - `TANGGAL` — tanggal transaksi
  - `KETERANGAN` — armada pengangkut solar
  - `LOKASI ASAL/TUJUAN` — lokasi tujuan pengiriman
  - `MASUK` / `KELUAR` — volume solar masuk/keluar (liter)

Contoh data bawaan: `Laporan_Stok_Solar_JBSM_2026.csv` dan
`Laporan_Stok_Solar_JBSM_2026.xlsx` (periode Januari–September 2026).

---

## Alur Penggunaan

1. **Unggah data** melalui panel *Unggah Data* di sidebar.
2. Buka **Business Understanding** untuk memahami konteks dan tujuan analisis.
3. Lanjut ke **Data Understanding** untuk memeriksa struktur dan kualitas data.
4. Pada **Data Preparation**, pilih variabel, tangani missing value, lalu jalankan cleaning.
5. Pada **Feature Engineering**, pilih fitur yang akan dibentuk dan jalankan prosesnya.
6. Pada **EDA**, lakukan cek outlier, penanganan outlier, lalu standarisasi dan PCA.
7. Pada **Data Modeling**, pilih model dan jalankan clustering; atur parameter PSO bila diperlukan.
8. Pada **Evaluation**, bandingkan kualitas model dan telusuri profil serta anggota cluster.

> **Penting:** urutan siklus harus dijalankan karena setiap tahap menggunakan hasil dari tahap
> sebelumnya. Jika suatu tahap belum dijalankan, aplikasi akan menampilkan pesan untuk
> menyelesaikannya terlebih dahulu.

---

## Model yang Tersedia

Dropdown model pada siklus **Data Modeling** (urutan sama dengan filter di Evaluation):

| No | Model | Dataset |
|----|-------|---------|
| 1 | K-Means+PSO with Outlier | Dataset cek outlier (sebelum IQR) |
| 2 | K-Means+PSO no Outlier | Dataset setelah penanganan outlier |
| 3 | K-Means+PSO_PCA | Dataset denormalisasi PCA no Outlier |
| 4 | K-Means with Outlier | Dataset cek outlier (sebelum IQR) |
| 5 | K-Means no Outlier | Dataset setelah penanganan outlier |
| 6 | K-Means_PCA | Dataset denormalisasi PCA no Outlier |

Nilai `k` terbaik dipilih otomatis berdasarkan **Silhouette Score** tertinggi, dan tetap dapat
ditelusuri per nilai `k` pada tab evaluasi.

---

## Metrik Evaluasi

- **Silhouette Score** — semakin tinggi semakin baik (mendekati 1).
- **Davies-Bouldin Index (DBI)** — semakin rendah semakin baik.
- **SSE / WCSS (inertia)** — semakin rendah semakin rapat cluster.

Evaluasi membandingkan K-Means dan K-Means + PSO pada kondisi dataset yang sama, sehingga
pengaruh optimasi PSO terhadap kualitas cluster dapat diamati secara langsung.

---

## Catatan

- Data disimpan di `st.session_state`, sehingga hasil antar siklus tetap tersedia selama sesi
  browser berjalan. Memuat ulang halaman akan mengosongkan state.
- Peta memerlukan shapefile batas desa pada folder `data/`. Pastikan seluruh berkas
  (`.shp`, `.shx`, `.dbf`, `.prj`, `.cpg`) tersedia.
- Nama wilayah pada data dan shapefile dinormalisasi agar pencocokan tetap akurat meskipun
  terdapat perbedaan ejaan.
- Aplikasi ini merupakan **prototype dashboard** untuk keperluan analisis dan demonstrasi, bukan
  sistem produksi.

---

## Penulis

**Fadillah Nur Al Varista**
Capstone Project — Sistem Informasi, Semester 5
