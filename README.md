# Praktikum Data Mining: Evaluasi Model Klasifikasi

Confusion Matrix, Accuracy, Precision, Recall, dan F1-Score menggunakan Python dan scikit-learn.

Repositori ini berisi kode dan dataset untuk laporan praktikum mata kuliah **Data Mining**, Program Studi Informatika, Departemen Teknik Elektronika, Fakultas Teknik, Universitas Negeri Padang (2026).

| | |
|---|---|
| Nama | Duta Fanroza |
| NIM | 24343005 |
| Dosen pengampu | Dr. Yeka Hendriyani, S.Kom., M.Kom. |

## Isi Repositori

| Berkas | Keterangan |
|---|---|
| [`Praktikum_Modul_Evaluasi_Model_Klasifikasi.ipynb`](Praktikum_Modul_Evaluasi_Model_Klasifikasi.ipynb) | Praktikum utama: Bagian 4.1 sampai 4.8 modul dan Tugas 1 sampai 4 pada data **fraud sintetis**. |
| [`Praktikum_Studi_Kasus _Evaluasi_Model_ISPU_DKI.ipynb`](Praktikum_Studi_Kasus%20_Evaluasi_Model_ISPU_DKI.ipynb) | Studi kasus mandiri pada data nyata **ISPU DKI Jakarta** (stasiun DKI1 Bunderan HI). |
| [`ispu_dki1.xls`](ispu_dki1.xls) | Dataset ISPU DKI1. Meskipun berekstensi `.xls`, isinya berformat teks **CSV**. |
| `README.md` | Dokumentasi ini. |

## Ringkasan Praktikum

Alur yang dipakai pada kedua notebook sama dengan modul:

1. Siapkan dataset dan tentukan label (kelas positif adalah kelas yang jarang muncul).
2. Bagi data latih dan uji 70:30 dengan `stratify`, `random_state=42`.
3. Latih `DecisionTreeClassifier(max_depth=4, class_weight='balanced', random_state=42)`.
4. Hitung confusion matrix `[[TN, FP], [FN, TP]]` dan metrik evaluasi secara manual, lalu verifikasi dengan scikit-learn.
5. Bandingkan dengan baseline "semua prediksi kelas negatif".
6. Uji pengaruh threshold probabilitas dan pilih threshold untuk skenario biaya FN lebih tinggi daripada FP.

### Dataset 1: Fraud sintetis (praktikum utama)

Data transaksi pembayaran digital yang dibangkitkan oleh kode dengan `numpy.random.default_rng(42)`, sehingga **tidak ada berkas dataset terpisah**: menjalankan notebook akan menghasilkan data yang sama persis. Data ini adalah simulasi pembelajaran, bukan data transaksi riil.

- 500 transaksi, 5 kolom (`amount`, `hour`, `new_device`, `foreign_ip`, `isFraud`)
- 484 transaksi normal dan 16 fraud (3,2%)
- Data uji: 150 transaksi, berisi 5 fraud

| Ukuran | Nilai |
|---|---|
| TP / TN / FP / FN | 2 / 113 / 32 / 3 |
| Accuracy | 0,767 |
| Precision | 0,059 |
| Recall | 0,400 |
| F1-score | 0,103 |
| Accuracy baseline (semua normal) | 0,967 (recall fraud = 0) |

### Dataset 2: ISPU DKI Jakarta (studi kasus mandiri)

Data harian Indeks Standar Pencemar Udara stasiun DKI1 (Bunderan HI), 5.173 baris dan 11 kolom, rentang 1 Januari 2010 sampai 28 Februari 2025.

- Sumber: [Air Quality Index in Jakarta 2010-2021 (Kaggle)](https://www.kaggle.com/datasets/senadu34/air-quality-index-in-jakarta-2010-2021)
- Kasus: memprediksi hari **TIDAK SEHAT** (kelas positif = 1) dibanding hari BAIK/SEDANG (kelas 0)
- Data bersih: 5.059 hari, dengan 186 hari tidak sehat (3,68%)
- Fitur: `pm10`, `so2`, `co`, `o3`, `no2`, `month`. Kolom `pm25` (kosong ±78%) tidak dipakai; `max`, `critical`, dan `categori` tidak dipakai karena menyebabkan kebocoran label.
- Nilai kosong fitur diisi median **data latih**.
- Data uji: 1.518 hari, berisi 56 hari tidak sehat

| Ukuran | Nilai |
|---|---|
| TP / TN / FP / FN | 53 / 1.421 / 41 / 3 |
| Accuracy | 0,971 |
| Precision | 0,564 |
| Recall | 0,946 |
| F1-score | 0,707 |
| Accuracy baseline (semua negatif) | 0,963 (recall hari tidak sehat = 0) |

Keempat threshold modul (0,2; 0,4; 0,5; 0,7) menghasilkan nilai yang sama karena probabilitas pohon hanya memiliki lima nilai unik. Sapuan threshold yang lebih lebar memperlihatkan pertukaran recall dan alarm palsu:

| Threshold | Precision | Recall | TP | FN | FP |
|---|---|---|---|---|---|
| 0,03 | 0,180 | 0,964 | 54 | 2 | 246 |
| 0,10 sampai 0,50 | 0,564 | 0,946 | 53 | 3 | 41 |
| 0,80 | 0,658 | 0,929 | 52 | 4 | 27 |
| 0,95 | 1,000 | 0,696 | 39 | 17 | 0 |

Untuk skenario biaya FN lebih tinggi daripada FP, threshold **0,2** direkomendasikan.

### Temuan utama

- Accuracy dapat menyesatkan pada data tidak seimbang: baseline yang tidak pernah mendeteksi kelas positif tetap memperoleh accuracy 0,963 sampai 0,967.
- Dengan proporsi kelas positif yang mirip (3,2% dan 3,68%), kualitas deteksi kedua kasus sangat berbeda (recall 0,400 dibanding 0,946). Ketidakseimbangan kelas bukan satu-satunya penentu; sifat label dan jumlah kasus positif pada data uji ikut berpengaruh.
- Pada dataset ISPU, fitur yang dipakai adalah nilai polutan yang menjadi dasar penentuan kategori, sehingga hasil yang tinggi tidak berarti model mampu memprediksi kualitas udara hari berikutnya.

## Cara Menjalankan

### Google Colab

1. Buka notebook dari GitHub melalui menu **File > Open notebook > GitHub** di Colab.
2. Untuk notebook ISPU, unggah `ispu_dki1.xls` lewat panel **Files**.

### Lokal

```bash
git clone https://github.com/DUTAFANROZA15/Data_Mining_Praktikum_Evaluasi_Model_Klasifikasi.git
cd Data_Mining_Praktikum_Evaluasi_Model_Klasifikasi
pip install numpy pandas scikit-learn matplotlib jupyter
jupyter notebook
```

Notebook dijalankan dengan Python 3.10 atau lebih baru. Versi pustaka yang tercatat pada notebook ISPU: numpy 2.5.3, pandas 3.0.5, dan scikit-learn 1.9.1.

### Catatan berkas dataset ISPU

Notebook ISPU membaca berkas bernama `ispu_dki1.csv`, sedangkan berkas pada repositori bernama `ispu_dki1.xls` (isinya tetap teks CSV, jadi **bukan** dibaca dengan `pd.read_excel`). Ada dua cara:

- salin atau ubah nama `ispu_dki1.xls` menjadi `ispu_dki1.csv` di folder yang sama dengan notebook, atau
- ubah baris pemuatan data pada notebook menjadi `raw = pd.read_csv('ispu_dki1.xls')`.

## Referensi

- Han, J., Kamber, M., & Pei, J. (2012). *Data mining: Concepts and techniques* (3rd ed.). Morgan Kaufmann.
- Kementerian Lingkungan Hidup dan Kehutanan Republik Indonesia. (2020). *Peraturan Menteri Lingkungan Hidup dan Kehutanan Nomor P.14/MENLHK/SETJEN/KUM.1/7/2020 tentang Indeks Standar Pencemar Udara*.
- Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825-2830.
- scikit-learn developers. (n.d.). *Model evaluation: Quantifying the quality of predictions*. https://scikit-learn.org/stable/modules/model_evaluation.html
- senadu34. (n.d.). *Air quality index in Jakarta 2010-2021* [Data set]. Kaggle. https://www.kaggle.com/datasets/senadu34/air-quality-index-in-jakarta-2010-2021
- Tan, P.-N., Steinbach, M., Karpatne, A., & Kumar, V. (2019). *Introduction to data mining* (2nd ed.). Pearson.
