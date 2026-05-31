"""
TRAINING MODEL KNN UNTUK DETEKSI PENYAKIT DAUN JAGUNG
Menggunakan dataset dari penelitian Jurnal Pendidikan Berkarakter (2025)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Membuat folder jika belum ada
os.makedirs('models', exist_ok=True)
os.makedirs('static', exist_ok=True)
os.makedirs('data', exist_ok=True)

print("="*60)
print("🌽 TRAINING MODEL KNN - DETEKSI PENYAKIT DAUN JAGUNG")
print("="*60)

# 1. LOAD DATASET
print("\n1️⃣ Loading dataset...")
df = pd.read_csv('data/corn_disease.csv')
print(f"   ✅ Dataset loaded: {df.shape[0]} samples, {df.shape[1]} columns")
print(f"   📋 Columns: {list(df.columns)}")
print(f"\n   📊 Distribusi kelas:")
print(df['label'].value_counts().map({0: 'Sehat', 1: 'Corn Blast'}))
print(f"   - Kelas 0 (Sehat): {(df['label']==0).sum()} sampel")
print(f"   - Kelas 1 (Corn Blast): {(df['label']==1).sum()} sampel")

# 2. SPLIT DATA (70% train, 15% val, 15% test)
print("\n2️⃣ Splitting data (70% train, 15% val, 15% test)...")
feature_cols = ['contrast', 'correlation', 'energy', 'homogeneity']
X = df[feature_cols]
y = df['label']

# Split pertama: 70% train, 30% temp
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Split kedua: 15% val, 15% test dari temp
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

print(f"   ✅ Train set: {len(X_train)} samples ({len(X_train)/len(df)*100:.0f}%)")
print(f"   ✅ Validation set: {len(X_val)} samples ({len(X_val)/len(df)*100:.0f}%)")
print(f"   ✅ Test set: {len(X_test)} samples ({len(X_test)/len(df)*100:.0f}%)")

# Simpan split data ke CSV
train_df = pd.concat([X_train, y_train], axis=1)
val_df = pd.concat([X_val, y_val], axis=1)
test_df = pd.concat([X_test, y_test], axis=1)

train_df.to_csv('data/train.csv', index=False)
val_df.to_csv('data/val.csv', index=False)
test_df.to_csv('data/test.csv', index=False)
print(f"\n   💾 Data saved to data/train.csv, val.csv, test.csv")

# 3. NORMALISASI DATA
print("\n3️⃣ Normalizing data with StandardScaler...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)
print(f"   ✅ Scaling completed")

# 4. MENCARI NILAI K OPTIMAL (Elbow Method)
print("\n4️⃣ Finding optimal k value using Elbow Method...")
k_values = range(1, 11)
val_accuracies = []
train_accuracies = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
    knn.fit(X_train_scaled, y_train)
    
    y_pred_train = knn.predict(X_train_scaled)
    y_pred_val = knn.predict(X_val_scaled)
    
    train_acc = accuracy_score(y_train, y_pred_train)
    val_acc = accuracy_score(y_val, y_pred_val)
    
    train_accuracies.append(train_acc)
    val_accuracies.append(val_acc)
    
    print(f"   k={k} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

# Plot Elbow Method
plt.figure(figsize=(10, 6))
plt.plot(k_values, train_accuracies, 'bo-', label='Training Accuracy', linewidth=2)
plt.plot(k_values, val_accuracies, 'ro-', label='Validation Accuracy', linewidth=2)
plt.xlabel('Nilai k (Jumlah Tetangga)', fontsize=12)
plt.ylabel('Akurasi', fontsize=12)
plt.title('Pemilihan Nilai k Optimal dengan Elbow Method\nDeteksi Penyakit Daun Jagung', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)
plt.xticks(k_values)
plt.savefig('static/elbow_method.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"\n   📊 Elbow method plot saved to static/elbow_method.png")

# Pilih k terbaik
best_k = k_values[np.argmax(val_accuracies)]
best_val_acc = max(val_accuracies)
print(f"\n   ✅ Nilai k terbaik: {best_k} dengan Validation Accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")

# 5. TRAINING MODEL DENGAN K TERBAIK
print(f"\n5️⃣ Training final model with k={best_k}...")
best_knn = KNeighborsClassifier(n_neighbors=best_k, metric='euclidean')
best_knn.fit(X_train_scaled, y_train)

# 6. EVALUASI PADA TEST SET
print("\n6️⃣ Evaluating model on test set...")
y_pred_test = best_knn.predict(X_test_scaled)
test_accuracy = accuracy_score(y_test, y_pred_test)
print(f"\n   🎯 TEST ACCURACY: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

print("\n   📋 CLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred_test, target_names=['Sehat (0)', 'Corn Blast (1)']))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred_test)
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Sehat', 'Corn Blast'],
            yticklabels=['Sehat', 'Corn Blast'])
plt.title('Confusion Matrix - KNN Deteksi Penyakit Daun Jagung', fontsize=14)
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)
plt.savefig('static/confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"\n   📊 Confusion matrix saved to static/confusion_matrix.png")

# 7. SIMPAN MODEL DAN SCALER
print("\n7️⃣ Saving model and scaler...")
joblib.dump(best_knn, 'models/knn_corn_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
print(f"   ✅ Model saved to models/knn_corn_model.pkl")
print(f"   ✅ Scaler saved to models/scaler.pkl")

# 8. RINGKASAN HASIL
print("\n" + "="*60)
print("📊 RINGKASAN HASIL TRAINING")
print("="*60)
print(f"""
Dataset: Deteksi Penyakit Daun Jagung (Corn Blast)
Sumber: Jurnal Pendidikan Berkarakter (Maret 2025)
Total samples: 42
Fitur: Contrast, Correlation, Energy, Homogeneity (GLCM)
Target: 0 = Sehat, 1 = Corn Blast

Split Data:
- Train: {len(X_train)} samples (70%)
- Validation: {len(X_val)} samples (15%)
- Test: {len(X_test)} samples (15%)

Parameter KNN:
- k = {best_k}
- Metric = Euclidean Distance
- Weight = Uniform

Performa Model:
- Training Accuracy: {train_accuracies[best_k-1]:.4f} ({train_accuracies[best_k-1]*100:.2f}%)
- Validation Accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)
- Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)

File yang dihasilkan:
✅ data/train.csv
✅ data/val.csv  
✅ data/test.csv
✅ models/knn_corn_model.pkl
✅ models/scaler.pkl
✅ static/elbow_method.png
✅ static/confusion_matrix.png
""")

print("🎉 TRAINING SELESAI! Model siap digunakan untuk prediksi.\n")