import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

st.set_page_config(page_title="Air Quality Monitor AI", layout="wide", page_icon="🍃")

@st.cache_resource
def load_ml_components():
    with open('models/random_forest_model.pkl', 'rb') as f:
        rf = pickle.load(f)
    with open('models/xgboost_model.pkl', 'rb') as f:
        xgb = pickle.load(f)
    with open('models/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('models/label_encoder.pkl', 'rb') as f:
        le = pickle.load(f)
    return rf, xgb, scaler, le

if not os.path.exists('models/xgboost_model.pkl'):
    st.error("⚠️ Model belum terdeteksi. Silakan jalankan script `train.py` terlebih dahulu di terminal Anda!")
else:
    rf_model, xgb_model, scaler, label_encoder = load_ml_components()

    st.title("🍃 Dashboard Pemantauan & Prediksi Kualitas Udara")
    st.markdown("Sistem berbasis Web dengan komparasi algoritma *Ensemble Learning* **XGBoost** & **Random Forest**.")
    st.write("---")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("📊 Input Parameter Polutan")
        
        # Menggunakan nilai default aman yang menyerupai sebaran data normal
        pm25 = st.number_input("PM2.5 (µg/m³)", min_value=0.0, max_value=1000.0, value=35.0, step=0.1)
        pm10 = st.number_input("PM10 (µg/m³)", min_value=0.0, max_value=1000.0, value=60.0, step=0.1)
        so2 = st.number_input("SO2 (ppb)", min_value=0.0, max_value=500.0, value=4.0, step=0.1)
        co = st.number_input("CO (ppm)", min_value=0.0, max_value=500.0, value=73.0, step=0.1)
        o3 = st.number_input("O3 (ppb)", min_value=0.0, max_value=500.0, value=27.0, step=0.1)
        no2 = st.number_input("NO2 (ppb)", min_value=0.0, max_value=500.0, value=14.0, step=0.1)
        
        pilihan_model = st.selectbox("Pilih Algoritma ML:", ["XGBoost (Rekomendasi)", "Random Forest"])

    with col2:
        st.subheader("🔮 Hasil Analisis & Prediksi Real-time")
        
        if st.button("Analisis Kualitas Udara", type="primary"):
            input_data = np.array([[pm25, pm10, so2, co, o3, no2]])
            input_scaled = scaler.transform(input_data)
            
            if pilihan_model == "XGBoost (Rekomendasi)":
                pred_code = xgb_model.predict(input_scaled)[0]
                probabilitas = xgb_model.predict_proba(input_scaled)[0]
            else:
                pred_code = rf_model.predict(input_scaled)[0]
                probabilitas = rf_model.predict_proba(input_scaled)[0]
            
            hasil_label = label_encoder.inverse_transform([pred_code])[0]
            
            # Skema Pewarnaan standar ISPU/Kualitas Udara
            warna_box = "#2E7D32" # Hijau (BAIK)
            if hasil_label in ['SEDANG', 'MODERATE']:
                warna_box = "#EF6C00" # Orange
            elif hasil_label in ['TIDAK SEHAT', 'UNHEALTHY', 'POOR', 'SANGAT TIDAK SEHAT']:
                warna_box = "#C62828" # Merah
            elif hasil_label in ['BERBAHAYA', 'HAZARDOUS']:
                warna_box = "#4A148C" # Ungu

            st.markdown(
                f"""
                <div style="background-color:{warna_box}; padding:20px; border-radius:10px; text-align:center;">
                    <h2 style="color:white; margin:0;">Kategori Udara: {hasil_label}</h2>
                    <p style="color:white; margin:5px 0 0 0;">Dianalisis menggunakan {pilihan_model}</p>
                </div>
                """, 
                unsafe_allow_html=True
            )
            
            st.write("")
            st.write("📈 **Keyakinan Model (Confidence Score):**")
            chart_data = pd.DataFrame({
                'Kategori': label_encoder.classes_,
                'Probabilitas (%)': probabilitas * 100
            })
            st.bar_chart(data=chart_data, x='Kategori', y='Probabilitas (%)')
        else:
            st.info("Silakan sesuaikan angka polutan di menu kiri lalu klik tombol **Analisis Kualitas Udara**.")