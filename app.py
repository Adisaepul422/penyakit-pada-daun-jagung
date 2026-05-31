"""
FLASK WEB APPLICATION - DETEKSI PENYAKIT DAUN JAGUNG DENGAN KNN
Menggunakan model KNN yang sudah dilatih dengan ekstraksi fitur GLCM
"""

from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
import os

app = Flask(__name__)
app.config['SECRET_KEY'] = 'corn-disease-detection-secret'

# Load model dan scaler yang sudah dilatih
model = joblib.load('models/knn_corn_model.pkl')
scaler = joblib.load('models/scaler.pkl')

# Mapping prediksi
DISEASE_MAP = {
    0: '🌽 SEHAT (Healthy)',
    1: '⚠️ CORN BLAST (Terinfeksi)'
}

# Rekomendasi penanganan
TREATMENT = {
    0: {
        'status': '✅ Tanaman Jagung dalam kondisi SEHAT',
        'action': 'Lakukan perawatan rutin: penyiraman teratur, pemupukan, dan pengendalian gulma.',
        'icon': 'fa-check-circle',
        'color': 'success'
    },
    1: {
        'status': '⚠️ Tanaman Jagung Terdeteksi CORN BLAST',
        'action': '1. Segera lakukan isolasi tanaman yang terinfeksi\n2. Gunakan fungisida berbahan aktif Mancozeb atau Propiconazole\n3. Cabut dan bakar daun yang terinfeksi parah\n4. Lakukan rotasi tanaman untuk musim tanam berikutnya',
        'icon': 'fa-exclamation-triangle',
        'color': 'danger'
    }
}

# Deskripsi fitur (untuk edukasi)
FEATURE_DESCRIPTION = {
    'contrast': 'Kontras - Tingkat perbedaan warna pada daun',
    'correlation': 'Korelasi - Keterkaitan antar piksel daun',
    'energy': 'Energi - Tingkat keseragaman tekstur daun',
    'homogeneity': 'Homogenitas - Kemiripan tekstur antar area daun'
}

@app.route('/')
def index():
    """Halaman utama dengan form input"""
    return render_template('index.html', features=FEATURE_DESCRIPTION)

@app.route('/predict', methods=['POST'])
def predict():
    """Menerima input dari form dan melakukan prediksi"""
    try:
        # Ambil data dari form
        contrast = float(request.form['contrast'])
        correlation = float(request.form['correlation'])
        energy = float(request.form['energy'])
        homogeneity = float(request.form['homogeneity'])
        
        # Validasi input (rentang berdasarkan dataset)
        validasi = []
        if not (0.05 <= contrast <= 0.60):
            validasi.append(f"Contrast ({contrast}) tidak valid. Rentang: 0.05 - 0.60")
        if not (0.70 <= correlation <= 1.00):
            validasi.append(f"Correlation ({correlation}) tidak valid. Rentang: 0.70 - 1.00")
        if not (0.45 <= energy <= 0.90):
            validasi.append(f"Energy ({energy}) tidak valid. Rentang: 0.45 - 0.90")
        if not (0.80 <= homogeneity <= 1.00):
            validasi.append(f"Homogeneity ({homogeneity}) tidak valid. Rentang: 0.80 - 1.00")
        
        if validasi:
            return render_template('index.html', error=", ".join(validasi), features=FEATURE_DESCRIPTION)
        
        # Buat array fitur
        features = np.array([[contrast, correlation, energy, homogeneity]])
        
        # Normalisasi fitur
        features_scaled = scaler.transform(features)
        
        # Prediksi
        prediction = model.predict(features_scaled)[0]
        probabilities = model.predict_proba(features_scaled)[0]
        
        # Dapatkan confidence (probabilitas tertinggi)
        confidence = max(probabilities) * 100
        
        # Dapatkan 3 tetangga terdekat
        distances, indices = model.kneighbors(features_scaled, n_neighbors=3)
        
        # Siapkan hasil
        result = {
            'disease': DISEASE_MAP[prediction],
            'disease_key': 'blast' if prediction == 1 else 'healthy',
            'confidence': f'{confidence:.2f}%',
            'treatment': TREATMENT[prediction],
            'contrast': contrast,
            'correlation': correlation,
            'energy': energy,
            'homogeneity': homogeneity,
            'neighbors': indices[0].tolist(),
            'neighbors_distances': [f'{d:.4f}' for d in distances[0]],
            'prob_healthy': f'{probabilities[0]*100:.2f}%',
            'prob_blast': f'{probabilities[1]*100:.2f}%'
        }
        
        return render_template('result.html', result=result)
        
    except Exception as e:
        return render_template('index.html', error=f'Terjadi kesalahan: {str(e)}', features=FEATURE_DESCRIPTION)

@app.route('/predict_api', methods=['POST'])
def predict_api():
    """API endpoint untuk prediksi (JSON)"""
    try:
        data = request.get_json()
        features = np.array([[
            data['contrast'],
            data['correlation'],
            data['energy'],
            data['homogeneity']
        ]])
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]
        probabilities = model.predict_proba(features_scaled)[0].tolist()
        
        return jsonify({
            'success': True,
            'prediction': int(prediction),
            'disease_name': DISEASE_MAP[prediction],
            'confidence': max(probabilities) * 100,
            'probabilities': {
                'healthy': probabilities[0],
                'corn_blast': probabilities[1]
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/about')
def about():
    """Halaman tentang algoritma KNN dan dataset"""
    return render_template('about.html')

if __name__ == '__main__':
    os.makedirs('static', exist_ok=True)
    app.run(debug=True, host='0.0.0.0', port=5000)