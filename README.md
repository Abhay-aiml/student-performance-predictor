# 🎓 AI-Based Student Performance Predictor

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://student-performance-predictor-abhay.streamlit.app/)

🔗 **Live Demo:** [student-performance-predictor-abhay.streamlit.app](https://student-performance-predictor-abhay.streamlit.app/)

An end-to-end Machine Learning web application that predicts a student's final academic grade (**G3**), assesses whether they are **at academic risk**, and highlights the top factors influencing student performance through an interactive Streamlit dashboard.

## 🚀 Features
- **Final Grade Prediction:** Predicts a student's final score (`G3 / 20`) using a trained **Random Forest Regressor** pipeline.
- **Academic Risk Assessment:** Classifies whether a student is at risk of failing (`G3 < 10`) along with a risk probability score using a **Random Forest Classifier**.
- **Key Factor Insights:** Displays the top 15 features influencing student performance (e.g., previous grades, absences, study time, family & lifestyle factors).
- **Personalized Observations:** Generates actionable feedback based on attendance, study habits, grade trends, and past failures.
- **Interactive Dashboard:** Built with **Streamlit** for real-time predictions.

## 🛠️ Tech Stack
- **Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Machine Learning:** Scikit-learn (`ColumnTransformer`, `Pipeline`, `StandardScaler`, `OneHotEncoder`, `LinearRegression`, `RandomForestRegressor`, `RandomForestClassifier`)
- **Visualization:** Matplotlib, Seaborn
- **Web App / Dashboard:** Streamlit
- **Model Persistence:** Joblib

## 📊 Dataset
This project uses the **UCI Student Performance Dataset** (`data/student-mat.csv`), containing **395 student records** and **32 input features** (15 numerical, 17 categorical) covering demographics, family background, study habits, absences, and period grades (`G1`, `G2`, `G3`).

> **Note:** The dataset does not include explicit columns for *sleep schedule*, *assignment completion*, or *practice hours*; instead, it uses proxies like `studytime`, `absences`, `health`, `goout`, and `freetime`.

## 📈 Model Performance

| Model | MAE | RMSE | R² Score |
| :--- | :---: | :---: | :---: |
| Linear Regression | 1.65 | 2.38 | 0.72 |
| **Random Forest Regressor** | **1.20** | **2.01** | **0.80** |

### Top Influencing Factors
- **`G2` (Period 2 Grade):** ~78.7%
- **`absences`:** ~11.4%
- **`reason_home`:** ~1.9%
- **`age`:** ~0.9%
- **`G1` (Period 1 Grade):** ~0.6%

*(Because prior grades heavily dominate predictions, future improvements can include an "Early Warning" model trained without `G1`/`G2` to focus purely on behavioral and attendance factors.)*

## 📁 Project Structure
```text
student-performance-predictor/
├── data/
│   ├── student-mat.csv
│   └── student-por.csv
├── notebooks/
│   └── 01_data_understanding.py
├── app.py
├── feature_defaults.pkl
├── feature_importance.csv
├── requirements.txt
├── student_reg_pipeline.pkl
├── student_risk_pipeline.pkl
├── .gitignore
└── README.md



