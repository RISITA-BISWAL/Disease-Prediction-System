# 🩺 Intelligent Disease Prediction Platform & Clinical Decision Support

A production-ready machine learning framework and interactive clinical decision-support application designed to predict diseases based on patient symptom profiles. The system evaluates 6 machine learning architectures across **134 clinical symptoms** to accurately diagnose **42 distinct medical conditions**.

> **Project Description**: An educational machine learning disease prediction system using a leak-free evaluation pipeline, Random Forest classification, explainability features, and a Streamlit web interface.

---

## 📌 Problem Statement

Early and accurate identification of clinical conditions based on patient-reported symptoms is a critical challenge in healthcare triage. Patients often present with overlapping symptoms (e.g. fever, headache, fatigue), making rapid manual differential diagnosis complex. Machine learning offers a powerful decision-support mechanism to assist triage teams by evaluating multi-symptom co-occurrence patterns.

---

## 🎯 Project Objective

To build an audited, production-ready machine learning disease prediction application that:
1. Evaluates multiple classification algorithms under strict, leak-free cross-validation.
2. Identifies and resolves dataset-level data leakage.
3. Provides sub-second inference using serialized models without runtime retraining.
4. Delivers model explainability, feature attribution, and clinical safety controls via an interactive Streamlit UI.

---

## 🌟 Key Features

- **Multi-Model ML Benchmarking**: Evaluates Random Forest, MLP Neural Network, SVM, XGBoost, Gradient Boosting, and Decision Tree classifiers under leak-free cross-validation.
- **Leak-Free Data Pipeline**: Purges dataset duplicate overlaps and encloses feature scaling inside pipelines to guarantee zero data leakage.
- **Interactive Streamlit UI**: Offers real-time symptom search, interactive presets (Cardiac, Flu, Gastrointestinal, Dengue), risk severity badges, and progress bar prediction displays.
- **Model Explainability & Trust**: Provides global Gini feature importance ranking and local multi-symptom attribution explanations.
- **Clinical Knowledge Integration**: Surfaces detailed disease descriptions, precautionary guidelines, and medical specialist recommendations.
- **Safety & Non-Diagnostic Controls**: Features medical disclaimers, score interpretation guidance, emergency alerts, and non-diagnostic terminology.
- **Production Serialization**: Uses pre-trained `joblib` artifacts for instant app startup and sub-second inference with zero runtime retraining.
- **Automated Integration Test Suite**: Contains 10 automated unit and integration tests verifying schema order, model artifacts, explainability outputs, and edge-case handling.

---

## 🛠️ Technology Stack

- **Core Language**: Python 3.12+
- **Data Processing & Analytics**: Pandas, NumPy
- **Machine Learning**: Scikit-Learn, XGBoost, Joblib
- **Web Application Framework**: Streamlit
- **Data Visualization**: Plotly Express, Matplotlib, Seaborn
- **Automated Testing**: Pytest / Python `unittest` framework

---

## 🔍 Dataset & Data Leakage Discovery

### 1. Dataset Overview
- `Training.csv` and `Testing.csv` were the originally supplied datasets containing 134 binary symptom features and 42 disease categories.

### 2. Data Leakage Discovery
- **Audit Findings**: Merging feature and target matrices revealed that **all 42 records in `Testing.csv` were exact duplicate copies of rows inside `Training.csv`**.
- **Impact**: Evaluating on `Testing.csv` originally produced artificial 100% test accuracy because models were evaluated on training set duplicates. These duplicated records were rejected as an independent test set.

### 3. Corrected ML Methodology
- **Data Deduplication & Pooling**: Combined `Training.csv` and `Testing.csv` into a clean pool of **306 unique records**, purging all duplicate rows.
- **Clean 80/20 Stratified Split**: Created an independent split of **244 training records** and **62 test records**.
- **Zero Duplicate Overlap**: Verified zero row overlap between training and test sets using exact feature vector merging.
- **Fold-Safe Pipeline CV**: Enclosed `StandardScaler` inside `sklearn.pipeline.Pipeline` during 5-Fold Stratified Cross-Validation, ensuring feature scaling parameters ($\mu, \sigma$) were computed strictly within training folds.

---

## 📊 Model Comparison & Benchmarking

| Model Architecture | 5-Fold Mean CV Acc | CV Std Dev ($\sigma$) | Test Accuracy | Precision | Recall | F1-Score | Inference Engine Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Random Forest** ⭐ | **1.0000** | **±0.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **Production Serialized Model** |
| **Neural Network (MLP)** | **0.9918** | **±0.0101** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | Serialized Candidate Pipeline |
| **SVM (Linear)** | **0.9548** | **±0.0156** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | Serialized Candidate Pipeline |
| **XGBoost** | **0.8606** | **±0.0155** | **0.9516** | **0.9409** | **0.9516** | **0.9398** | Serialized Candidate Pipeline |
| **Gradient Boosting** | **0.8525** | **±0.0416** | **0.8710** | **0.8656** | **0.8710** | **0.8495** | Serialized Candidate Pipeline |
| **Decision Tree** | **0.6805** | **±0.0590** | **0.6613** | **0.6419** | **0.6613** | **0.6295** | Serialized Candidate Pipeline |

---

## 🏆 Final Model Selection Rationale

- **Superior Variance Reduction**: Aggregates 200 decision trees over random feature sub-spaces, achieving **1.0000 Mean CV Accuracy (±0.0000)** and **1.0000 Test F1-Score**.
- **Orthogonal Binary Feature Separability**: The 134 binary symptom features form clear orthogonal boundaries per disease (minimum Hamming distance of 6 symptom differences between any two disease classes).
- **Interpretability**: Enables Gini feature importance ranking to surface top discriminative clinical indicators.

---

## 🏗️ End-to-End System Architecture

```
Datasets (Training.csv, Testing.csv)
    ↓
Data Cleaning
    ↓
Duplicate / Leakage Audit
    ↓
306 Unique Records
    ↓
80/20 Stratified Split
    ↓
5-Fold Stratified Cross-Validation
    ↓
Model Benchmarking
    ↓
Random Forest Selection
    ↓
Serialized Model Artifact
    ↓
Streamlit Application
    ↓
Symptom Encoding
    ↓
134-Feature Vector
    ↓
Prediction
    ↓
Top 3 Model Predictions
    ↓
Explainability Layer
    ↓
Clinical Metadata
    ↓
Safety / Disclaimer Layer
```

---

## 💼 How I Built This Project (Engineering Journey)

1. **Started with Supplied Datasets**: Ingested `Training.csv` and `Testing.csv` disease/symptom datasets.
2. **Performed Data Cleaning**: Cleaned target label typos (e.g. `Paralysis (brain hemorrhageH` -> `Paralysis (brain hemorrhage)`).
3. **Discovered Data Leakage**: Performed a thorough duplicate audit and discovered that all 42 records in `Testing.csv` were exact duplicate copies of rows in `Training.csv`.
4. **Recognized Unreliable Metrics**: Identified that the original 100% test accuracy was uninformative due to testing on training duplicates.
5. **Rebuilt Evaluation Methodology**: Combined datasets into a clean pool of **306 unique records** and created a clean **80/20 Stratified Train-Test Split (244 train, 62 test)** with **0 duplicate overlap**.
6. **Enclosed Preprocessing in Cross-Validation**: Used `sklearn.pipeline.Pipeline` during 5-Fold Stratified CV to prevent validation fold leakage.
7. **Compared Six ML Architectures**: Benchmarked Decision Tree, Random Forest, Gradient Boosting, SVM, MLP Neural Network, and XGBoost.
8. **Selected Random Forest**: Selected Random Forest (`n_estimators=200`) based on corrected cross-validation and test set evaluation.
9. **Serialized Final Artifacts**: Saved trained models, scalers, label encoders, and feature schemas to `saved_models/` using `joblib`.
10. **Built Streamlit Web Application**: Developed `app.py` for real-time inference without runtime retraining.
11. **Integrated Explainability & Safety Controls**: Added global feature importance, local symptom attribution, risk severity badges, and emergency warnings.
12. **Added Automated Integration Tests**: Created `test_pipeline_integration.py` (10 tests) verifying model predictions, schema alignment, and edge cases.
13. **Prepared Complete Documentation**: Authored `USER_GUIDE.md`, `PROJECT_SUMMARY.md`, and `INTERVIEW_PREPARATION.md`.

---

## 🧠 Explainability & Trust Layer

- **Global Feature Importance**: Highlights top global discriminative symptoms (`muscle_pain`, `fatigue`, `mild_fever`, `vomiting`, `itching`, `nausea`, `high_fever`, `acidity`, `diarrhoea`, `headache`).
- **Local Prediction Explanation**: Explains individual predictions by detailing the exact combination of symptoms selected by the user (`"The model prediction for Heart Attack is influenced by the combination of selected symptoms: Chest Pain, Breathlessness, Sweating."`).
- **Model Score Interpretation**: Explains that score percentages represent relative statistical probability matching in the model's dataset, not a clinical diagnostic probability.

---

## 💻 Streamlit Interactive Application

- **Diagnostic Triage Tab**: Interactive symptom multi-select, preset buttons, Top-3 candidate predictions, model probability scores, and local symptom attribution explanations.
- **Model Performance Tab**: Audited benchmarking tables, cross-validation metrics, confusion matrices, and ROC-AUC curve visualizations.
- **Feature Explainability Tab**: Interactive Plotly charts illustrating Gini feature importance rankings across all 134 symptom features.

---

## 🧪 Automated Testing Framework

Run the 10-test automated suite using Pytest or Python `unittest`:

```bash
pytest test_pipeline_integration.py
```

### Verified Test Cases:
1. `test_saved_artifacts_exist`: Validates presence of all required `.joblib` and `.json` artifacts.
2. `test_model_type`: Confirms `best_model.joblib` is a trained `RandomForestClassifier`.
3. `test_symptom_list_count`: Verifies exact feature count (134 symptoms).
4. `test_predict_proba_returns_42_classes`: Validates output probability array length (42 classes).
5. `test_probabilities_sum_to_one`: Ensures output probabilities sum to 1.0.
6. `test_specific_disease_predictions`: Tests multi-symptom predictions for Heart Attack, Dengue, GERD, and Diabetes.
7. `test_invalid_symptom_handling`: Verifies zero-vector fallback for unknown symptom inputs.
8. `test_top_k_predictions_ranking`: Validates descending sort order of top-3 prediction probabilities.
9. `test_local_explanation_generation`: Confirms explanation generation matching selected symptoms.
10. `test_emergency_alert_routing`: Tests emergency risk badge assignment for critical medical conditions.

---

## 🌐 Deployment & Operating Guide

### Prerequisites
- Python 3.10+
- Virtual environment (recommended)

### Installation & Run Commands
```bash
# 1. Clone repository
git clone https://github.com/your-username/disease-prediction-system.git
cd disease-prediction-system

# 2. Install dependencies
pip install -r requirements.txt

# 3. Execute integration tests
pytest test_pipeline_integration.py

# 4. Launch Streamlit application
streamlit run app.py
```

---

## 📁 Project Structure

```
Disease prediction project/
├── app.py                         # Streamlit Interactive Web Application (Production Inference)
├── train_pipeline.py              # Audited ML Pipeline (Leak-Free Split & Pipeline CV)
├── build_notebook.py              # Jupyter Notebook Generator Script
├── disease_metadata.py            # Clinical Knowledge Base (Descriptions, Precautions, Specialists)
├── test_pipeline_integration.py   # Automated Test Suite (10 Tests: Artifacts, Schema, Explainability)
├── MLC2_GROUP1.ipynb              # Refactored Jupyter Notebook (ML Best Practices)
├── Training.csv                   # Raw Training Dataset
├── Testing.csv                    # Raw Testing Dataset
├── improved_disease_dataset.csv   # Secondary Dataset Variant
├── requirements.txt               # Production Dependency Specifications
├── USER_GUIDE.md                  # User Documentation & Operating Guide
├── PROJECT_SUMMARY.md             # Resume & Portfolio Bullet Points
├── INTERVIEW_PREPARATION.md       # Technical Interview Q&A (41 Questions)
├── saved_models/                  # Serialized Production Artifacts
│   ├── best_model.joblib          # Finalized Random Forest Model Pipeline
│   ├── all_models.joblib           # Serialized Pipelines for all candidate classifiers
│   ├── scaler.joblib              # Fitted StandardScaler instance
│   ├── label_encoder.joblib       # LabelEncoder instance for disease titles
│   ├── symptoms_list.json         # Ordered feature schema (134 symptoms)
│   ├── metrics_summary.json       # Audited metrics & full feature importances
│   └── disease_info.json          # Clinical metadata JSON database
└── README.md                      # Complete Developer Documentation & Audit Report
```

---

## 🔮 Future Improvements

1. **Real-World Clinical Evaluation**: Validate the model against electronic health record (EHR) datasets (e.g. MIMIC-III) containing clinical measurement noise and atypical symptom presentations.
2. **Continuous Feature Support**: Expand input feature vectors to incorporate numerical vital signs (e.g. blood pressure, body temperature, oxygen saturation).

---

## ⚠️ Dataset Limitations

- **Curated Binary Features**: The dataset features are synthetic, noise-free binary flags (0 or 1).
- **Lack of Clinical Noise**: It does not capture real-world patient ambiguity, atypical presentations, comorbidities, or clinical measurement errors.
- **Scope**: Designed specifically as a demonstration of clean ML methodology, leak-free auditing, and model explainability.

---

## ⚕️ Medical Disclaimer

> **CRITICAL NOTICE**: High benchmark scores on synthetic binary dataset features reflect pattern separation power on curated data and **do NOT imply clinical accuracy** in real-world healthcare settings.
>
> This application is an AI decision-support demonstration. It does **NOT** provide formal medical advice, clinical diagnosis, or treatment plans. Patients experiencing emergency symptoms (e.g., severe chest pain, breathlessness, or stroke symptoms) must seek immediate emergency medical care (Call 911 / Emergency Services).
