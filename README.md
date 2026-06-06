# 🩺 MedPredict: Real-World Multi-Disease AI Diagnostic Engine

MedPredict is an end-to-end Machine Learning and web application pipeline designed to predict risk profiles for four major chronic conditions: **Diabetes, Heart Disease, Chronic Kidney Disease (CKD), and Liver Disease**. 

Unlike standard prototype apps built on perfectly clean synthetic structures, this platform is powered by production-grade estimators trained entirely on **authentic clinical patient data records** (sourced from standard UCI and Kaggle registries). The backend features a dynamic feature-mapping pipeline that converts raw medical categorizations, missing variables, and text features into predictive metrics, complete with integrated frontend diagnostic matrix dashboards.

---

## 🚀 Key Features

* **Multi-Disease Inference Matrix:** Centralized predictive modeling routing for four independent clinical systems.
* **Robust Categorical Data Engineering:** Custom pre-processing wrappers that handle missing record cells, string cleanups, and dynamic integer mapping.
* **Dynamic Flask Model Binding:** A scalable backend that dynamically detects active estimator footprints, loaded feature arrays, and shapes input shapes out-of-the-box.
* **Integrated Model Evaluation Dashboards:** Direct front-end integration of Matplotlib and Seaborn validation confusion matrix plots to communicate statistical performance metrics transparently.

---

## 📁 System Architecture & Directory Tree

```text
MedPredict/
│
├── datasets/                      # Authentic clinical CSV data repositories
│   ├── diabetes.csv
│   ├── HeartDiseaseTrain-Test.csv
│   ├── kidney_disease.csv
│   └── Indian Liver Patient Dataset (ILPD).csv
│
├── models/                        # Auto-generated pipeline artifact payloads (.pkl)
│
├── reports/                       # Auto-generated classification metrics evaluation sheets
│
├── static/                        # Layout design sheets and performance assets
│   ├── style.css
│   └── plots/                     # Auto-generated evaluation confusion matrix charts (.png)
│
├── templates/                     # User-facing HTML views
│   ├── index.html, result.html
│   └── diabetes.html, heart.html, kidney.html, liver.html
│
├── utils/                         # Technical background execution helpers
│   ├── preprocess.py              # Precision cleaning & textual mapping engines
│   └── model_utils.py             # Global asset read/write serialization wrappers
│
├── app.py                         # Production Flask App & dynamic model routing server
├── train_all.py                   # Consolidated automated training script
└── requirements.txt              # System dependencies configuration list
'''

