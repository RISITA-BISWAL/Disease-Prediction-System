# 📘 User Guide — Intelligent Disease Prediction Platform

Welcome to the **Intelligent Disease Prediction Platform**! This user guide provides simple, step-by-step instructions on how to operate the application, select symptoms, interpret model prediction scores, understand decision explanations, and follow medical safety guidelines.

---

## 1. What the Application Does

This application is an **AI-powered clinical decision-support tool**. It analyzes a combination of patient-reported symptoms and evaluates them against 42 medical conditions using a trained **Random Forest Machine Learning Model**. 

For every symptom combination you select, the application:
- Evaluates the symptom pattern using pre-trained machine learning algorithms.
- Ranks the **Top Model Predictions** with relative prediction scores.
- Displays a **Local Prediction Explanation** explaining why the model predicted that condition based on your selected symptoms.
- Categorizes **Risk Severity** (Low, Moderate, High, Critical) and highlights emergency alerts if urgent care is required.
- Provides actionable **Precautionary Steps** and recommends appropriate **Medical Specialists** (e.g. Cardiologist, Neurologist).

---

## 2. How to Start the Application

### Step 1: Open Terminal / Command Prompt
Navigate to the project directory:

```bash
cd "Disease prediction project"
```

### Step 2: Launch Streamlit
Execute the following command:

```bash
streamlit run app.py
```

### Step 3: Access in Browser
Your web browser will automatically open to `http://localhost:8501`.

---

## 3. How to Select Symptoms

1. Go to the **🏥 Diagnostic Triage & Prediction** tab.
2. Click on the **"Search and select symptoms"** input box.
3. Type any symptom name (e.g. `Chest Pain`, `High Fever`, `Vomiting`, `Cough`).
4. Select symptoms from the dropdown list.
5. You can select multiple symptoms. **Select at least 2 symptoms** for a reliable prediction.
6. Click the blue **"🚀 Analyze Symptoms & Predict"** button to run the evaluation.

---

## 4. How to Use Preset Symptom Groups

If you want to quickly test common clinical symptom scenarios, use the **Sidebar Presets**:
- **🫀 Cardiac Warning Preset**: Automatically selects `Chest Pain`, `Breathlessness`, and `Sweating`.
- **🌡️ Flu / Infection Preset**: Automatically selects `High Fever`, `Chills`, `Cough`, `Headache`, and `Malaise`.
- **🤢 Gastrointestinal Preset**: Automatically selects `Vomiting`, `Abdominal Pain`, `Nausea`, and `Diarrhoea`.
- **🦟 Dengue / Viral Preset**: Automatically selects `Skin Rash`, `High Fever`, `Joint Pain`, `Pain Behind The Eyes`, and `Back Pain`.
- **🧹 Clear All Selections**: Clears all current symptom choices.

---

## 5. How to Interpret the Top Model Predictions

After clicking predict, the application displays:
- **Top Predicted Condition**: The single medical condition that received the highest statistical output score from the model.
- **Top Model Predictions (Top 3)**: A ranked list of the 3 most likely matching conditions based on the model's pattern recognition. Progress bars illustrate relative score distribution among the top candidate diseases.

---

## 6. How to Interpret the Model Prediction Score

- **What it means**: The **Model Prediction Score** (e.g., `80.0%`) represents the relative statistical confidence assigned by the Random Forest classifier based on symptom patterns in its dataset.
- **What it does NOT mean**: It is **NOT** a clinical diagnostic certainty or a percentage chance of having the disease in a real-world clinical setting.
- **Expandable Help**: Click on **"❓ How to interpret this result"** under the prediction output for detailed guidance.

---

## 7. How to Read the Explanation Section

Under the prediction output, look for the **💡 Local Prediction Explanation** card:
- It highlights the exact combination of symptoms you selected.
- It provides a plain-English summary: *"The model prediction is influenced by the combination of your selected symptoms: Chest Pain, Breathlessness, Sweating."*
- **Important Note**: No single symptom independently proves a disease. The prediction is derived from the overall co-occurrence pattern evaluated by the machine learning model.

---

## 8. How to View Risk Severity

Conditions are tagged with visual **Risk Severity Badges**:
- 🟢 **LOW**: Mild, self-limiting conditions (e.g. Acne, Fungal Infection, Common Cold).
- 🟡 **MODERATE**: Conditions requiring standard medical management (e.g. GERD, Migraine, Arthritis).
- 🟠 **HIGH**: Serious medical conditions requiring prompt physician consultation (e.g. Diabetes, Dengue, Pneumonia).
- 🔴 **CRITICAL**: Life-threatening emergencies (e.g. Heart Attack, Stroke/Paralysis).

> **Emergency Warning Banner**: For Critical or High severity conditions, a red alert banner appears advising immediate emergency care.

---

## 9. How to Interpret Precautions & Specialist Recommendations

- **Recommended Specialist**: Indicates which clinical field (e.g. *Cardiologist*, *Neurologist*, *Dermatologist*, *Gastroenterologist*) specializes in treating the predicted condition.
- **Actionable Precautions**: Bullet points providing general self-care, hygiene, hydration, and monitoring guidance.
- **Emergency Responder Note**: Any mention of emergency steps (e.g. taking medication or positioning) must be followed under explicit instruction from licensed emergency medical personnel.

---

## 10. ⚕️ Important Medical Disclaimer

> **PLEASE READ CAREFULLY**:
> - This application is an **educational and technical decision-support demonstration**.
> - It does **NOT** provide medical diagnoses, treatment plans, or clinical healthcare advice.
> - Model scores reflect pattern matching on curated datasets and must **NOT** replace evaluation by a licensed physician.
> - If you or someone you are assisting is experiencing severe symptoms such as chest pain, severe difficulty breathing, sudden weakness, or loss of consciousness, **call emergency services (911/112) immediately**.
