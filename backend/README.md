# NoDiabeto Backend

Backend (FastAPI) untuk aplikasi web **Diabetes Risk Classification**. Backend ini menjalankan model
Random Forest (`model.pkl`), menyimpan akun dan riwayat prediksi di SQLite, dan sekaligus menyajikan
file frontend di alamat yang sama.

> Alat skrining awal dan edukasi, **bukan** pengganti diagnosis medis.

## Struktur

```
app/                 kode backend
  main.py            aplikasi FastAPI + penyajian frontend
  features.py        4 fitur hitung manual (dipakai training DAN prediksi)
  forest.py          Random Forest yang berjalan hanya dengan numpy
  ml_service.py      muat model.pkl, skor risiko, penjelasan faktor
  content.py         teks makna level, saran tindak lanjut
  auth_service.py    akun & sesi login
  prediction_service.py   riwayat, dashboard
  routers/           endpoint /api/...
ml/train_model.py    melatih ulang model -> model/model.pkl
model/               model.pkl dan model_metrics.json
docs/API.md          dokumentasi endpoint
tests/               pengujian
```

## Ukuran (batas 200 MB)

Hanya 3 library yang dipasang di server: `fastapi`, `uvicorn`, `numpy`. scikit-learn, scipy, dan pandas
**tidak** dipakai saat berjalan, karena model sudah diekspor ke array numpy (lihat bagian Model).

| Komponen | Ukuran |
|---|---|
| Kode + model + dokumentasi (repo ini) | 3,5 MB |
| numpy terpasang (termasuk library pendukungnya) | sekitar 70 MB (diukur) |
| fastapi + uvicorn + dependensinya (pydantic, starlette, dst.) | sekitar 20 MB (perkiraan) |
| File frontend | sekitar 0,3 MB |
| **Total** | **sekitar 100 MB** |

Frontend (HTML, CSS, JS, 2 gambar) hanya sekitar 0,3 MB. Jika scikit-learn ikut dipasang di server,
totalnya naik menjadi sekitar 300 MB, jadi jangan lakukan itu.

## Menjalankan di komputer sendiri

1. Folder ini diletakkan sejajar dengan `frontend/` dan `eda/` di repo (`repo/backend`, `repo/frontend`,
   `repo/eda`). Backend otomatis menemukan `../frontend`, tidak perlu pengaturan. Jika frontend ada di
   tempat lain, isi variabel `FRONTEND_DIR`.
2. Masuk ke folder backend (`cd backend`), lalu buat virtual environment dan pasang dependensi:
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Jalankan:
   ```bash
   uvicorn app.main:app --reload
   ```
4. Buka **http://localhost:8000** (jangan klik dua kali file HTML). Dokumentasi interaktif: `/docs`.

## Fitur model

Dari form diambil 7 jawaban: `Age`, `BMI`, `GenHlth`, `HighBP`, `HighChol`, `Stroke`, `HeartDiseaseorAttack`.
Backend menghitung 4 fitur (`app/features.py`), lalu 8 fitur ini masuk ke model:

| Fitur | Rumus |
|---|---|
| `age_bmi_interaction` | kode Age x BMI |
| `poor_health` | 1 jika GenHlth 4 atau 5, selain itu 0 |
| `cardio_burden` | HighBP + HighChol + Stroke + HeartDiseaseorAttack (0 sampai 4) |
| `bp_and_chol` | 1 jika HighBP = 1 **dan** HighChol = 1, selain itu 0 |
| `GenHlth`, `HighBP`, `BMI`, `Age` | langsung dari form |

## Model dan evaluasi

Random Forest (200 pohon, `max_depth=10`, `min_samples_leaf=25`), dilatih dari `train.csv` hasil EDA,
dievaluasi sekali pada `test.csv` (13.812 baris, threshold 0,5):

| Accuracy | Precision | Recall | F1 | AUC-ROC |
|---|---|---|---|---|
| 0,741 | 0,727 | 0,784 | 0,755 | 0,815 |

Hiperparameter dipilih lewat 3-fold CV di data train saja. Setelah training, `train_model.py` menyalin
pohon-pohonnya ke array numpy biasa dan menyimpannya di `model.pkl` (3,5 MB), lalu memastikan probabilitasnya
sama dengan scikit-learn (selisih maksimum 5e-9) sebelum menyimpan. Server membaca array ini lewat
`app/forest.py`, sehingga tidak butuh scikit-learn dan tidak terpengaruh perbedaan versinya. Detail tambahan (confusion matrix, feature
importance) ada di `model/model_metrics.json`.

## Hasil yang dikirim ke frontend

* **Skor risiko** = probabilitas kelas 1 (diabetes atau prediabetes) dalam persen.
* **Level**: Low (<30), Moderate (30-49), High (50-69), Very high (70+). Batas bisa diubah di
  `RISK_LEVELS` pada `app/config.py`. Pada test set, tingkat diabetes sebenarnya di keempat band ini
  sekitar 13%, 42%, 61%, dan 81%.
* **Penjelasan faktor (explainable AI)**: nilai Shapley eksak untuk 7 jawaban, dibandingkan dengan responden
  tanpa diabetes pada sampel acuan yang disimpan di `model.pkl`. Positif = menaikkan skor.
* **Saran**: berbasis aturan (`app/content.py`) dari jawaban dan level risiko.

## Melatih ulang model

Hanya bila ingin mengubah pengaturan atau data model. Lakukan di komputer sendiri, bukan di server.

```bash
pip install -r requirements-train.txt
# otomatis memakai ../eda/train.csv dan ../eda/test.csv
python ml/train_model.py
```

Muat file `.pkl` hanya dari sumber yang Anda percaya, karena pickle dapat menjalankan kode.

## Pengaturan (environment variable)

| Variabel | Default | Fungsi |
|---|---|---|
| `COOKIE_SECURE` | `false` | Isi `true` bila situs memakai HTTPS (wajib saat deploy) |
| `DATABASE_PATH` | `data/nodiabeto.db` | Lokasi file SQLite |
| `MODEL_PATH` | `model/model.pkl` | Lokasi model |
| `FRONTEND_DIR` | `frontend` | Lokasi file frontend |
| `SESSION_DAYS` | `7` | Lama login |

## Deploy

Atur *root directory* layanan hosting ke `backend`. Perintah start: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`. Pada layanan seperti Render atau
Railway, disk bersifat sementara, sehingga file SQLite hilang saat redeploy. Pasang persistent disk dan
arahkan `DATABASE_PATH` ke sana, atau ganti ke database terkelola.

## Pengujian

```bash
python -m unittest discover -s tests -t .
```

## Keterbatasan

* Dataset (BRFSS 2015, Amerika Serikat) berupa sampel 50/50, jadi skor **bukan** peluang sebenarnya
  pada populasi, melainkan indikator risiko relatif.
* Kelas 1 menggabungkan diabetes dan prediabetes.
* Model hanya memakai 7 jawaban; hasil tidak menggantikan tes gula darah.
