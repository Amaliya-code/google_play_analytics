# DataLens BI — Analytics & Data Visualization Dashboard (Django + CRISP-DM)

Aplikasi web **Analytics & Data Visualization Dashboard** berbasis **Python & Django** dengan pengolahan data **Pandas / NumPy**, visualisasi interaktif **Plotly**, dan export laporan **CSV / PDF (ReportLab)** yang dirancang mengikuti metodologi **CRISP-DM**.

## Prinsip Utama
- **Tanpa Data Dummy:** Saat pertama kali dijalankan tanpa dataset, dashboard menampilkan **Empty State** (*"Belum Ada Dataset"*). Seluruh KPI, grafik, EDA, dan insight dihitung 100% dari dataset CSV aktif yang diunggah Administrator.
- **Pemisahan Hak Akses:**
  - **Administrator (wajib login):** Upload/impor CSV, preview data, pembersihan data Pandas (original vs cleaned tersimpan terpisah), konfigurasi analisis & CRISP-DM Business Understanding, manajemen dataset (aktifkan/ganti/hapus), serta export CSV/PDF.
  - **Viewer (tanpa login):** Melihat Dashboard Overview, Business Understanding, EDA, Visualisasi Interaktif, Insight & Rekomendasi, serta menggunakan seluruh filter dinamis tanpa akses menu atau endpoint administrasi.

## Struktur Project Modular
- `config/` — Konfigurasi Django (`settings.py`, `urls.py`, `wsgi.py`).
- `accounts/` — Autentikasi Admin dan proteksi `@admin_required`.
- `datasets/` — Model (`Dataset`, `DatasetMetadata`, `UploadHistory`, `CleaningReport`, `AnalysisConfig`), validasi upload CSV, preview, dan pipeline pembersihan data Pandas.
- `dashboard/` — Dashboard Overview (Viewer/Empty State) dan Admin Panel.
- `analytics/` — Mesin filter dinamis, KPI dinamis, 6 jenis visualisasi Plotly (Line, Bar, Histogram, Boxplot, Scatter, Heatmap), dan modul EDA lengkap.
- `insights/` — Model CRISP-DM Tahap 1 (`BusinessUnderstanding`, `AnalyticalQuestion`) serta generator insight objektif non-kausal berbasis data aktual.
- `reports/` — Export CSV aman dan laporan PDF lengkap (ReportLab + grafik Matplotlib dari data terfilter).

## Cara Menjalankan Secara Lokal

1. **Aktifkan virtual environment** (dari direktori project `analytics-dashboard`):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
   *(Atau jalankan langsung menggunakan `.\.venv\Scripts\python.exe`)*

2. **Instal dependensi (jika belum terpasang):**
   ```powershell
   python -m pip install -r requirements.txt
   ```

3. **Siapkan konfigurasi environment (`.env`):**
   Salin `.env.example` menjadi `.env` lalu sesuaikan `SECRET_KEY`, `DEBUG`, dan `ALLOWED_HOSTS`.

4. **Jalankan migrasi database SQLite:**
   ```powershell
   python manage.py migrate
   ```

5. **Buat akun Administrator:**
   ```powershell
   python manage.py createsuperuser
   ```

6. **Jalankan server pengembangan:**
   ```powershell
   python manage.py runserver
   ```
   Buka `http://127.0.0.1:8000/` untuk melihat halaman Viewer, atau `http://127.0.0.1:8000/accounts/login/` untuk login sebagai Administrator.

## Pengujian Otomatis
Jalankan seluruh 16 skenario pengujian:
```powershell
python manage.py test
```

## Persiapan Deployment Produksi
1. Set `DEBUG=False`, isi `SECRET_KEY` acak yang kuat, dan atur `ALLOWED_HOSTS` pada `.env`.
2. Kumpulkan file statis untuk WhiteNoise:
   ```powershell
   python manage.py collectstatic --noinput
   ```
3. Pastikan direktori `media/` bersifat persistent (volume/disk tetap) dan **tidak** diekspos langsung ke publik.
4. Jalankan aplikasi melalui WSGI server (mis. `gunicorn config.wsgi:application` di Linux atau `waitress` di Windows) di belakang reverse proxy HTTPS.
