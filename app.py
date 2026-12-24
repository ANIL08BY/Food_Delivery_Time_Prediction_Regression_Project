import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from huggingface_hub import hf_hub_download

st.set_page_config(page_title="Yemek Teslimat Süresi Tahmini", page_icon="🛵", layout="centered")

# Hugging Face Model Repo ID'si
HF_REPO_ID = "Anl08By/Food_Delivery_Time_Prediction"

MODEL_FILES = {
    "Random Forest Regressor": "Random_Forest.joblib",
    "XGBRegressor": "XGBRegressor.joblib",
    "Deep Learning (ANN)": "ANN_Model.keras",
    "Gradient Boosting": "Gradient_Boosting.joblib",
    "Decision Tree": "Decision_Tree.joblib",
    "KNeighbors Regressor": "KNeighbors.joblib",
    "Extra Tree": "Extra_Tree.joblib",
    "Linear Regression": "Linear_Regression.joblib",
    "Ridge": "Ridge.joblib",
    "ElasticNet": "ElasticNet.joblib",
    "Lasso": "Lasso.joblib"
}

@st.cache_resource
def load_preprocessors():
    scaler_path = hf_hub_download(repo_id=HF_REPO_ID, filename="scaler.joblib")
    cols_path = hf_hub_download(repo_id=HF_REPO_ID, filename="feature_columns.joblib")
    return joblib.load(scaler_path), joblib.load(cols_path)

@st.cache_resource
def load_selected_model(model_name):
    filename = MODEL_FILES[model_name]
    model_path = hf_hub_download(repo_id=HF_REPO_ID, filename=filename)
    if filename.endswith(".keras"):
        return tf.keras.models.load_model(model_path)
    return joblib.load(model_path)

st.title("🛵 Yemek Teslimat Süresi Tahmini")
st.write("Sipariş, kurye, trafik ve mesafe bilgilerini girerek tahmini teslimat süresini (dakika) hesaplayın.")

selected_model_name = st.selectbox("Tahmin Modelini Seçin", list(MODEL_FILES.keys()))

col1, col2 = st.columns(2)
with col1:
    age = st.slider("Kurye Yaşı", 18, 50, 29)
    ratings = st.slider("Kurye Puanı", 1.0, 5.0, 4.7, 0.1)
    distance = st.number_input("Teslimat Mesafesi (km)", min_value=0.5, max_value=60.0, value=7.5, step=0.5)
    prep_time = st.slider("Restoran Hazırlık Süresi (dk)", 5, 60, 10, 5)
    multiple_deliveries = st.selectbox("Aynı Anda Teslimat Sayısı", [0, 1, 2, 3], index=1)
    vehicle_condition = st.selectbox("Araç Kondisyonu (0: Kötü -> 3: Çok İyi)", [0, 1, 2, 3], index=1)

with col2:
    weather = st.selectbox("Hava Durumu", ["Sunny", "Cloudy", "Windy", "Fog", "Stormy", "Sandstorms"])
    traffic = st.selectbox("Trafik Yoğunluğu", ["Low", "Medium", "High", "Jam"], index=1)
    order_type = st.selectbox("Sipariş Türü", ["Snack", "Meal", "Drinks", "Buffet"])
    vehicle_type = st.selectbox("Araç Tipi", ["motorcycle", "scooter", "electric_scooter"])
    city = st.selectbox("Şehir Tipi", ["Metropolitian", "Urban", "Semi-Urban"])
    order_hour = st.slider("Sipariş Saati (0-23)", 0, 23, 19)
    is_weekend = st.checkbox("Hafta Sonu Siparişi mi?", value=False)
    festival = st.selectbox("Resmi Tatil / Festival Günü mü?", ["No", "Yes"])

if st.button("Teslimat Süresini Tahmin Et", type="primary"):
    scaler, feature_columns = load_preprocessors()
    model = load_selected_model(selected_model_name)

    is_rush_hour = 1 if (11 <= order_hour <= 14 or 18 <= order_hour <= 22) else 0

    # Tüm sütunları başlangıçta 0/False ile oluşturuyoruz
    input_df = pd.DataFrame(0, index=[0], columns=feature_columns)

    # Sayısal özellikleri atıyoruz
    input_df['Delivery_person_Age'] = float(age)
    input_df['Delivery_person_Ratings'] = float(ratings)
    input_df['Vehicle_condition'] = int(vehicle_condition)
    input_df['multiple_deliveries'] = float(multiple_deliveries)
    input_df['distance'] = float(distance)
    input_df['is_weekend'] = int(is_weekend)
    input_df['order_hour'] = float(order_hour)
    input_df['is_rush_hour'] = int(is_rush_hour)
    input_df['prep_time_min'] = float(prep_time)

    # One-Hot Encoding sütunlarını (eğitimdeki sütun isimleriyle eşleşiyorsa) aktif ediyoruz
    categorical_Selections = [
        f"Weather_conditions_{weather}",
        f"Road_traffic_density_{traffic}",
        f"Road_traffic_density_{traffic} ",
        f"Type_of_order_{order_type}",
        f"Type_of_vehicle_{vehicle_type}",
        f"Festival_{festival}",
        f"Festival_{festival} ",
        f"City_{city}",
        f"City_{city} "
    ]
    for col_name in categorical_Selections:
        if col_name in input_df.columns:
            input_df[col_name] = 1

    scaled_input = scaler.transform(input_df)

    if selected_model_name == "Deep Learning (ANN)":
        pred_minutes = float(model.predict(scaled_input, verbose=0).flatten()[0])
    else:
        pred_minutes = float(model.predict(scaled_input)[0])

    st.success(f"**{selected_model_name}** Tahmini Teslimat Süresi: **{pred_minutes:.1f} dakika**")