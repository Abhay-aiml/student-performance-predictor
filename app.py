import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Student Performance Predictor", layout="wide")

st.title("🎓 AI-Based Student Performance Predictor")
st.markdown("Predict final marks (**G3**), assess **academic risk**, and inspect key influencing factors.")

# --- Load Saved Artifacts ---
@st.cache_resource
def load_artifacts():
    reg_pipe = joblib.load("student_reg_pipeline.pkl")
    clf_pipe = joblib.load("student_risk_pipeline.pkl")
    defaults = joblib.load("feature_defaults.pkl")
    feat_imp = pd.read_csv("feature_importance.csv")
    return reg_pipe, clf_pipe, defaults, feat_imp

try:
    reg_pipeline, clf_pipeline, defaults, feature_importance = load_artifacts()
except FileNotFoundError:
    st.error("Model files not found! Run your training script first to generate `.pkl` and `.csv` files.")
    st.stop()

# --- Sidebar: Key Student Inputs ---
st.sidebar.header("Enter Student Details")

g1 = st.sidebar.slider("Period 1 Grade (G1)", 0, 20, int(defaults["G1"]))
g2 = st.sidebar.slider("Period 2 Grade (G2)", 0, 20, int(defaults["G2"]))
absences = st.sidebar.number_input("Total Absences", 0, 93, int(defaults["absences"]))
studytime = st.sidebar.selectbox(
    "Weekly Study Time",
    [1, 2, 3, 4],
    index=int(defaults["studytime"]) - 1,
    format_func=lambda x: {1: "<2 hrs", 2: "2–5 hrs", 3: "5–10 hrs", 4: ">10 hrs"}[x]
)
failures = st.sidebar.selectbox("Past Class Failures", [0, 1, 2, 3], index=int(defaults["failures"]))
age = st.sidebar.slider("Age", 15, 22, int(defaults["age"]))
health = st.sidebar.slider("Health Status (1=Very Bad, 5=Very Good)", 1, 5, int(defaults["health"]))
famrel = st.sidebar.slider("Family Relationship Quality (1–5)", 1, 5, int(defaults["famrel"]))
goout = st.sidebar.slider("Going Out with Friends (1–5)", 1, 5, int(defaults["goout"]))
walc = st.sidebar.slider("Weekend Alcohol Consumption (1–5)", 1, 5, int(defaults["Walc"]))

# Build single-row DataFrame using defaults + user inputs
input_data = defaults.copy()
input_data.update({
    "G1": g1, "G2": g2, "absences": absences, "studytime": studytime,
    "failures": failures, "age": age, "health": health,
    "famrel": famrel, "goout": goout, "Walc": walc
})
input_df = pd.DataFrame([input_data])

# --- Prediction Section ---
col1, col2 = st.columns(2)

if st.sidebar.button("Predict Performance", type="primary"):
    pred_grade = round(float(reg_pipeline.predict(input_df)[0]), 2)
    risk_class = int(clf_pipeline.predict(input_df)[0])
    risk_prob = float(clf_pipeline.predict_proba(input_df)[0][1]) * 100

    with col1:
        st.subheader("Prediction Result")
        st.metric("Predicted Final Grade (G3 / 20)", f"{pred_grade} / 20")
        st.metric("Probability of Academic Risk (G3 < 10)", f"{risk_prob:.1f}%")

        if risk_class == 1 or pred_grade < 10:
            st.error("⚠️ **Status: At Academic Risk** — Early intervention recommended.")
        else:
            st.success("✅ **Status: On Track** — Low risk of failing.")

    with col2:
        st.subheader("Key Observations")
        if absences > 10:
            st.write("• **Absences:** High number of missed classes may lower final grade.")
        if studytime < 2:
            st.write("• **Study Time:** Less than 2 hrs/week detected; increasing study hours could help.")
        if g2 < g1:
            st.write("• **Grade Trend:** Performance dipped from G1 to G2.")
        if failures > 0:
            st.write("• **Past Failures:** Previous failures increase academic risk.")
        if risk_class == 0 and absences <= 10 and g2 >= g1:
            st.write("• Strong consistency across grades and attendance.")

# --- Insights Section ---
st.divider()
st.subheader("📊 Top 15 Factors Influencing Student Performance")

fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(data=feature_importance.head(15), x="Importance", y="Feature", ax=ax, color="#2e7d9f")
ax.set_xlabel("Feature Importance")
ax.set_ylabel("Feature")
plt.tight_layout()
st.pyplot(fig)