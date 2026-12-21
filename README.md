# NoDiabeto

Aplikasi web **Diabetes Risk Classification**. Pengguna mengisi 10 pertanyaan kesehatan, lalu aplikasi
menghitung skor risiko diabetes, menampilkan level risiko beserta faktor yang paling berpengaruh, dan
menyimpan riwayatnya per akun.

Model XGBoost dilatih di notebook (`eda/classification_v3_executed.ipynb`), lalu diekspor ke array numpy
(`backend/model/model.pkl`) sehingga server hanya butuh `fastapi`, `uvicorn`, dan `numpy`. Backend (FastAPI)
juga menyajikan file frontend di alamat yang sama.

> Alat skrining awal dan edukasi, **bukan** pengganti diagnosis medis.

## Struktur repo

```
backend/             server FastAPI, model, pengujian
  app/               kode backend
    main.py            aplikasi FastAPI + penyajian frontend
    config.py          pengaturan dan batas level risiko
    database.py        penyimpanan SQLite (library standar)
    security.py        hash password dan token sesi
    schemas.py         bentuk data request dan response
    features.py        5 fitur turunan + scaling (menggantikan pipeline notebook, hanya numpy)
    boost.py           model XGBoost yang berjalan hanya dengan numpy
    arrays.py          menyimpan array numpy di model.pkl sebagai bytes biasa
    ml_service.py      muat model.pkl, skor risiko, penjelasan faktor
    content.py         teks makna level, saran tindak lanjut
    auth_service.py    akun dan sesi login
    prediction_service.py   riwayat dan dashboard
    routers/           endpoint /api/... (auth, predictions, dashboard)
  ml/export_model.py mengubah diabetes_model.joblib dari notebook -> model/model.pkl
  model/             model.pkl dan model_metrics.json
  docs/API.md        dokumentasi endpoint
  tests/             pengujian
  requirements.txt   dependensi server (3 library)
  requirements-train.txt   dependensi tambahan, hanya untuk ekspor model di komputer sendiri
frontend/            halaman web (HTML, CSS, JavaScript biasa)
  login.html, signup.html, home.html, questionnaire.html, dashboard.html, history.html
  script.js, style.css, Jogging1.png, Jogging2.png
eda/                 notebook EDA dan klasifikasi, serta dataset BRFSS 2015 (train.csv, test.csv, dst.)
```

## Ukuran

Hanya 3 library yang dipasang di server: `fastapi`, `uvicorn`, `numpy`. scikit-learn, xgboost, scipy,
dan pandas **tidak** dipakai saat berjalan, karena model sudah dieksport ke array numpy.

| Komponen | Ukuran |
|---|---|
| Kode + model + dokumentasi backend | sekitar 0,3 MB |
| numpy terpasang (termasuk library pendukungnya) | sekitar 70 MB (diukur) |
| fastapi + uvicorn + dependensinya (pydantic, starlette, dst.) | sekitar 20 MB (perkiraan) |
| File frontend | sekitar 0,3 MB |
| **Total** | **sekitar 90 MB** |

Folder `eda/` (sekitar 25 MB, berisi notebook dan CSV) tidak dibutuhkan saat deployment.

## Menjalankan di komputer sendiri

1. Letakkan `backend/`, `frontend/`, dan `eda/` sejajar seperti di repo ini. Backend otomatis menemukan
   `../frontend`, tidak perlu pengaturan. Jika frontend ada di tempat lain, isi variabel `FRONTEND_DIR`.
2. Masuk ke folder backend (`cd backend`), lalu buat virtual environment dan pasang dependensi:
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Jalankan dari folder `backend`:
   ```bash
   uvicorn app.main:app --reload
   ```
4. Buka **http://localhost:8000** (jangan klik dua kali file HTML, karena frontend memanggil API lewat
   alamat relatif `/api`). Dokumentasi interaktif ada di `/docs`.
   `http://localhost:8000/api/health` menampilkan nama model yang sedang dipakai.

Dokumentasi endpoint lengkap ada di [`backend/docs/API.md`](backend/docs/API.md).

## Memasang model dari notebook

`model.pkl` hanya berisi array numpy, bukan objek scikit-learn. Untuk membuatnya dari notebook:

1. Dari hasil notebook (folder `/kaggle/working`), unduh `diabetes_model.joblib`,
   `diabetes_features.py`, dan `model_metadata.json`. Taruh ketiganya di satu folder.
2. Di komputer sendiri (bukan di server), dari folder `backend`:
   ```bash
   pip install -r requirements-train.txt
   python ml/export_model.py --model C:\lokasi\diabetes_model.joblib
   ```
   Skrip ini memakai `eda/train.csv` dan `eda/test.csv` secara otomatis.
3. Skrip membandingkan salinan numpy dengan pipeline asli pada seluruh data test. Jika selisih
   probabilitas lebih dari 0,0001, skrip berhenti dan **tidak** menyimpan apa pun. Jika berhasil,
   `model/model.pkl` dan `model/model_metrics.json` diganti.

Model sudah dilatih di notebook, jadi tidak ada proses training di sini. Skrip ekspor hanya menangani
model akhir XGBoost. Jika notebook dijalankan ulang dan model akhirnya berganti jenis, skrip ekspor
perlu disesuaikan.

## Pertanyaan dan fitur model

Form mengirim 10 jawaban: `GenHlth`, `HighBP`, `BMI`, `HighChol`, `DiffWalk`, `Age`,
`HeartDiseaseorAttack`, `PhysHlth`, `Education`, `PhysActivity`. BMI dihitung frontend dari tinggi dan berat.

Pipeline di notebook menambah 5 fitur turunan sendiri, jadi frontend tidak perlu mengirimnya. Backend
menghitung ulang dengan rumus yang sama (`backend/app/features.py`), lalu menerapkan scaling yang sama:

| Fitur turunan | Rumus |
|---|---|
| `poor_health` | GenHlth 4 atau 5 |
| `poor_and_limited` | poor_health dan DiffWalk |
| `bp_and_chol` | HighBP dan HighChol |
| `low_education` | Education 4 atau kurang |
| `inactive_obese` | PhysActivity = 0 dan BMI 30 atau lebih |

Kecocokan dengan kode notebook diuji di `backend/tests/test_features.py`.

## Hasil di notebook

XGBoost (hasil tuning, 15 fitur), dievaluasi sekali pada test set (13.812 baris, threshold 0,5):

| Accuracy | Precision | Recall | F1 macro | AUC-ROC |
|---|---|---|---|---|
| 0,743 | 0,726 | 0,794 | 0,742 | 0,818 |

Pada jawaban yang "yakin" (di luar zona ragu), cakupan sekitar 77% dan akurasi sekitar 80%.
Setelah menjalankan `export_model.py`, angka dari model yang benar-benar terpasang ada di
`backend/model/model_metrics.json`.

## Hasil yang dikirim ke frontend

* **Skor risiko** = probabilitas diabetes dari model, dalam persen. Skala ini mengikuti data latih 50/50.
  `realWorldRisk` adalah perkiraan peluang pada populasi sebenarnya (rumus `adjust_to_prevalence` notebook,
  prevalensi 13,93%). Frontend saat ini belum menampilkannya.
* **Level** (batas di `RISK_LEVELS`, `backend/app/config.py`, diambil dari notebook bagian 13):

  | Level | Skor | Arti |
  |---|---|---|
  | Low | di bawah 39 | model cukup yakin: tidak diabetes |
  | Moderate | 39 sampai 50 | zona ragu, condong tidak |
  | High | 51 sampai 63 | zona ragu, condong ya |
  | Very high | 64 ke atas | model cukup yakin: diabetes |

  Zona ragu di notebook adalah 0,385 sampai 0,635; dibulatkan ke 39 dan 64 karena frontend menampilkan
  bilangan bulat. Semua level di atas Low menyarankan tes gula darah.
* **Penjelasan faktor (explainable AI)**: nilai Shapley eksak untuk 10 jawaban, dibandingkan dengan 32
  responden tanpa diabetes yang dipilih merata menurut skor model, sehingga skor dasarnya sama dengan
  rata-rata semua responden tanpa diabetes. Positif = menaikkan skor.
* **Saran**: berbasis aturan (`backend/app/content.py`) dari jawaban dan level risiko.

Satu prediksi memakan sekitar 1 detik di laptop, hampir seluruhnya untuk penjelasan faktor. Jumlah
responden acuan diatur lewat `BACKGROUND_SIZE` di `backend/ml/export_model.py`.

## Pengaturan (environment variable)

| Variabel | Default | Fungsi |
|---|---|---|
| `COOKIE_SECURE` | `false` | Isi `true` bila situs memakai HTTPS (wajib saat deploy) |
| `DATABASE_PATH` | `backend/data/nodiabeto.db` | Lokasi file SQLite |
| `MODEL_PATH` | `backend/model/model.pkl` | Lokasi model |
| `FRONTEND_DIR` | `backend/frontend`, jika tidak ada `frontend/` di root repo | Lokasi file frontend |
| `SESSION_DAYS` | `7` | Lama login |

Path relatif dihitung dari folder `backend`.

## Deploy

Atur *root directory* layanan hosting ke `backend`. Perintah start:
`uvicorn app.main:app --host 0.0.0.0 --port $PORT`. Set `COOKIE_SECURE=true`.

Database adalah file SQLite

## Pengujian

Dari folder `backend`:

```bash
python -m unittest discover -s tests -t .
```

Satu tes membandingkan fitur dengan kode notebook dan dilewati otomatis bila scikit-learn dan pandas
tidak terpasang. Tes lainnya hanya butuh numpy.

## Keterbatasan

* Dataset (BRFSS 2015, Amerika Serikat) berupa sampel 50/50, jadi skor adalah indikator risiko relatif,
  bukan peluang pada populasi. Untuk peluang perkiraan, lihat `realWorldRisk`.
* Label 1 hanya diabetes yang terdiagnosis. Responden prediabetes ada di label 0.
* `GenHlth`, `DiffWalk`, dan `PhysHlth` bisa sebagian merupakan akibat dari diagnosis (catatan di notebook),
  jadi klaim "memprediksi sebelum diagnosis" perlu hati-hati.
* Akurasi keseluruhan sekitar 74%. Hasil adalah tingkat risiko untuk skrining, bukan diagnosis.
