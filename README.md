# 🛵 Food Delivery Time Prediction (Yemek Teslimat Süresi Tahmini)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://anil-food-delivery-prediction.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-green)

Kurye demografisi, restoran hazırlık süresi, teslimat mesafesi, hava durumu ve anlık trafik yoğunluğu gibi operasyonel verileri kullanarak siparişin kaç dakikada teslim edileceğini tahmin eden Makine Öğrenmesi ve Derin Öğrenme projesidir.

🔗 **Canlı Uygulama (Live Demo):** [https://anil-food-delivery-prediction.streamlit.app/](https://anil-food-delivery-prediction.streamlit.app/)

---

## 📌 Proje Özeti ve Özellik Mühendisliği (Feature Engineering)

Teslimat operasyonlarındaki gecikmeleri doğru modelleyebilmek için ham veriler üzerinde aşağıdaki mühendislik adımları gerçekleştirilmiştir:

- **Mesafe ve Zaman Çıkarımı:** Restoran ile teslimat noktası arasındaki coğrafi mesafe (`distance` - km) ve sipariş verme ile kuryenin paketi teslim alması arasındaki hazırlık süresi (`prep_time_min`) hesaplanmıştır.
- **Zaman Dilimi Analizi:**
  - `order_hour`: Siparişin verildiği saat dilimi ($0 - 23$)
  - `is_rush_hour`: Öğle ($11:00 - 14:00$) ve akşam ($18:00 - 22:00$) yoğun saat göstergesi
  - `is_weekend`: Hafta sonu sipariş durumu
- **Çevresel ve Operasyonel Faktörler:** Hava durumu (`Weather_conditions`), trafik yoğunluğu (`Road_traffic_density`), araç kondisyonu, aynı anda taşınan paket sayısı (`multiple_deliveries`), şehir yapısı ve festival/tatil günü etkileri modele dahil edilmiştir.

---

## 🤖 Kullanılan Modeller (11 Farklı Model)

Canlı arayüz üzerinden tek tıkla geçiş yapılarak tahmin sonuçları kıyaslanabilen **10 Makine Öğrenmesi** ve **1 Derin Öğrenme (ANN)** modeli:

1. **Random Forest Regressor**
2. **XGBRegressor**
3. **Deep Learning (Keras / TensorFlow ANN)**
4. **Gradient Boosting Regressor**
5. **Decision Tree Regressor**
6. **K-Neighbors Regressor (KNN)**
7. **Extra Tree Regressor**
8. **Linear Regression**
9. **Ridge Regression**
10. **Lasso Regression**
11. **ElasticNet**

> **Mimari Notu:** Eğitilmiş model ağırlıkları (`.joblib` ve `.keras`) ile veri ölçekleyici (`StandardScaler`), **Hugging Face Model Hub** üzerinden gerçek zamanlı önbellekleme (`@st.cache_resource`) ile Streamlit uygulamasına aktarılmaktadır.

---

## 📂 Depo Yapısı

```text
├── Food_Delivery_Time_Prediction_Regression_Project_Solution.ipynb  # EDA, FE ve model eğitimi
├── app.py                                                  # Streamlit web uygulaması
├── requirements.txt                                        # Gerekli Python kütüphaneleri
└── README.md                                               # Proje dokümantasyonu
```

---

## 🚀 Yerel Kurulum (Local Setup)

Projeyi kendi bilgisayarınızda çalıştırmak için:

```bash
git clone https://github.com/ANIL08BY/Food_Delivery_Time_Prediction_Regression_Project.git
cd Food_Delivery_Time_Prediction_Regression_Project
pip install -r requirements.txt
streamlit run app.py
```
