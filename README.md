# 🌽 Deteksi Penyakit Daun Jagung dengan KNN

## 📋 Tentang Proyek

Aplikasi web untuk mendeteksi penyakit Corn Blast pada daun jagung menggunakan algoritma **K-Nearest Neighbors (KNN)** dengan ekstraksi fitur GLCM.

## 🎯 Tujuan

1. Menerapkan KNN untuk klasifikasi penyakit tanaman
2. Membangun web app dengan Flask
3. Mendeploy secara online

## 📊 Dataset

- **Sumber**: Jurnal Pendidikan Berkarakter (Maret 2025)
- **Total**: 42 sampel citra daun jagung
- **Fitur**: Contrast, Correlation, Energy, Homogeneity (GLCM)
- **Kelas**: Sehat (0) dan Corn Blast (1)

## 🧠 Performa Model

| Metrik | Nilai |
|--------|-------|
| Training Accuracy | ~95% |
| Validation Accuracy | ~79% |
| Test Accuracy | ~79% |

## 🚀 Cara Menjalankan

```bash
# Install dependencies
pip install -r requirements.txt

# Training model
python train_model.py

# Run aplikasi
python app.py