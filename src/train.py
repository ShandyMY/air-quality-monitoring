import os
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score

def main():
    print("=== Memulai Proses Machine Learning Pipeline ===")
    
    # 1. Load Dataset
    dataset_path = "dataset/air_quality_dataset.csv" 
    if not os.path.exists(dataset_path):
        print(f"Error: File {dataset_path} tidak ditemukan!")
        return
        
    df = pd.read_csv(dataset_path)
    
    # 2. Preprocessing & Handling Missing Values
    features = ['pm25', 'pm10', 'so2', 'co', 'o3', 'no2']
    target = 'categori'
    
    # Hapus baris jika kolom target kosong
    df = df.dropna(subset=[target])
    
    # Bersihkan nilai string pada target dan ubah ke kapital
    df[target] = df[target].astype(str).str.strip().str.upper()
    df = df[df[target] != '']
    
    # --- PROTEKSI KELAS MINORITAS (PEMBERSIHAN DATA LANGKA) ---
    # Hitung jumlah kemunculan setiap kategori
    class_counts = df[target].value_counts()
    # Ambil kategori yang jumlah barisnya minimal 2
    valid_classes = class_counts[class_counts >= 2].index
    # Filter dataset hanya menyimpan kategori yang valid
    df = df[df[target].isin(valid_classes)]
    # -----------------------------------------------------------
    
    # Mengisi nilai polutan yang kosong dengan median masing-masing kolom
    for col in features:
        df[col] = pd.to_numeric(df[col], errors='coerce') 
        df[col] = df[col].fillna(df[col].median())
    
    X = df[features]
    y = df[target]
    
    # 3. Encode Target menggunakan LabelEncoder standar
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # Hitung jumlah kelas setelah difilter
    num_classes = len(label_encoder.classes_)
    
    # Split Data (80% Training, 20% Testing) dengan stratify aman
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    # Standardisasi Fitur
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 4. Training Random Forest
    print("\nTraining Random Forest...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train_scaled, y_train)
    rf_preds = rf_model.predict(X_test_scaled)
    print(f"Akurasi Random Forest: {accuracy_score(y_test, rf_preds):.4f}")
    
    # 5. Training XGBoost
    print("\nTraining XGBoost...")
    xgb_model = XGBClassifier(
        n_estimators=100, 
        random_state=42, 
        eval_metric='mlogloss',
        objective='multi:softprob',
        num_class=num_classes
    )
    xgb_model.fit(X_train_scaled, y_train)
    xgb_preds = xgb_model.predict(X_test_scaled)
    print(f"Akurasi XGBoost: {accuracy_score(y_test, xgb_preds):.4f}")
    
    # 6. Cetak Laporan Evaluasi Akhir
    print("\n[Evaluasi Akhir XGBoost]")
    print(classification_report(y_test, xgb_preds, target_names=label_encoder.classes_, zero_division=0))
    
    # 7. Menyimpan Artefak Model
    os.makedirs('models', exist_ok=True)
    with open('models/random_forest_model.pkl', 'wb') as f:
        pickle.dump(rf_model, f)
    with open('models/xgboost_model.pkl', 'wb') as f:
        pickle.dump(xgb_model, f)
    with open('models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    with open('models/label_encoder.pkl', 'wb') as f:
        pickle.dump(label_encoder, f)
        
    print("\n=== Pipeline Selesai! Model Berhasil Disimpan ===")

if __name__ == "__main__":
    main()