# Diabetes Insight — Streamlit

Dashboard pembelajaran klasifikasi diabetes menggunakan dataset BRFSS 2015 yang disediakan.

## Struktur
- `aph.py`: aplikasi Streamlit.
- `style.css`: tema tampilan.
- `data/`: dataset CSV.

## Menjalankan secara lokal
1. Pastikan Python 3.10 atau lebih baru terpasang.
2. Buka terminal pada folder project.
3. Buat virtual environment (opsional tetapi disarankan):
   ```bash
   python -m venv .venv
   ```
4. Aktifkan environment:
   - Windows: `.venv\\Scripts\\activate`
   - macOS/Linux: `source .venv/bin/activate`
5. Install library:
   ```bash
   pip install -r requirements.txt
   ```
6. Jalankan:
   ```bash
   streamlit run aph.py
   ```

## Catatan
Aplikasi ini merupakan baseline implementasi berdasarkan CSV. Sesuaikan urutan preprocessing,
algoritma, parameter, dan hasil dengan notebook tugas yang menjadi acuan. Aplikasi bukan alat diagnosis medis.
