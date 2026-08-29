# 📄 Project Summary — Intelligent Disease Prediction Platform

This document provides concise summary formats for resumes, portfolios, and quick technical overviews of the **Intelligent Disease Prediction Platform**.

---

## 📌 One-Line Project Description

An end-to-end, leak-free Machine Learning clinical decision-support platform that maps 134 patient symptom features to 42 medical conditions using a serialized Random Forest pipeline with model explainability and an interactive Streamlit dashboard.

---

## 📝 Resume Version — 2 Lines

Architected an audited machine learning disease prediction application using Python, Scikit-learn, Random Forest, and Streamlit, evaluating 6 algorithms across 134 binary symptoms. Discovered and resolved 100% dataset-level data leakage, establishing a leak-free 5-fold stratified cross-validation pipeline with sub-second serialized inference and model explainability.

---

## 📋 Resume Version — 3-4 Bullet Points

- **Engineered ML Diagnostic Pipeline**: Evaluated 6 classifier architectures (Random Forest, MLP Neural Network, SVM, XGBoost, Gradient Boosting, Decision Tree) across 134 binary symptom features and 42 disease categories.
- **Audited & Eliminated Data Leakage**: Discovered 100% row overlap in raw test data; deduplicated datasets into 306 unique records and implemented an 80/20 stratified split with leak-free Pipeline cross-validation (achieving 1.0000 mean CV F1-score).
- **Productionized Streamlit Dashboard**: Built an interactive clinical decision-support interface featuring sub-second serialized model inference (`joblib`), symptom presets, emergency risk alerts, specialist recommendations, and top-3 model predictions.
- **Implemented Model Explainability & Automated Testing**: Integrated global Gini feature importance ranking, local symptom attribution explanations, and a 10-test automated integration suite verifying artifact integrity, schema order, and probability constraints.

---

## 🛠️ Technical Skills Demonstrated

- **Core Technologies**: Python, Pandas, NumPy, Scikit-learn, Random Forest, Streamlit, Plotly, Joblib
- **Machine Learning**: Machine Learning, Supervised Classification, Model Evaluation & Comparison, Model Serialization
- **Validation Methodology**: Cross-Validation (5-Fold Stratified K-Fold), Data Leakage Detection & Auditing, Feature Scaling Pipelines (`sklearn.pipeline`), Data Deduplication
- **Explainability & Software Testing**: Model Explainability (Global Gini Importance & Local Symptom Attribution), Software Testing (`unittest` / `pytest`), Cross-Platform Development, Technical Documentation

---

## ⚕️ Medical Disclaimer & Non-Exaggeration Notice

> **Note**: This application is an educational AI decision-support demonstration. It is built on a curated binary symptom dataset and is **not** a clinically validated medical diagnostic system. Benchmark metrics evaluate pattern separation power on curated features and do not represent real-world clinical diagnostic accuracy.
