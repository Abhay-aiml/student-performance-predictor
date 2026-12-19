import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor

# Load student dataset
data = pd.read_csv("data/student-mat.csv", sep=";")

# Display first 5 records
print("\nFIRST 5 STUDENT RECORDS:")
print(data.head())

# Display dataset dimensions
print("\nDATASET SHAPE:")
print(data.shape)

# Display column names
print("\nDATASET COLUMNS:")
print(data.columns.tolist())

# Dataset information
print("\nDATASET INFORMATION:")
data.info()

# Check missing values
print("\nMISSING VALUES:")
print(data.isnull().sum())

# Statistical summary
print("\nSTATISTICAL SUMMARY:")
print(data.describe())

import matplotlib.pyplot as plt
import seaborn as sns

# 1. Distribution of final grades
plt.figure(figsize=(8, 5))
sns.histplot(data["G3"], bins=20, kde=True)
plt.title("Distribution of Final Student Grades")
plt.xlabel("Final Grade (G3)")
plt.ylabel("Number of Students")
plt.show()


# 2. Study time vs final grade
plt.figure(figsize=(8, 5))
sns.boxplot(x="studytime", y="G3", data=data)
plt.title("Study Time vs Final Grade")
plt.xlabel("Study Time")
plt.ylabel("Final Grade")
plt.show()


# 3. Previous grades vs final grade
plt.figure(figsize=(8, 5))
sns.scatterplot(x="G2", y="G3", data=data)
plt.title("Previous Grade (G2) vs Final Grade (G3)")
plt.xlabel("G2")
plt.ylabel("G3")
plt.show()


# 4. Correlation between numerical features
plt.figure(figsize=(12, 8))
sns.heatmap(
    data.select_dtypes(include="number").corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Feature Correlation Heatmap")
plt.show()

# STEP 4: FEATURE SELECTION

# Target variable
y = data["G3"]

# Input features
X = data.drop("G3", axis=1)

print("\nFEATURES:")
print(X.head())

print("\nTARGET:")
print(y.head())

print("\nFEATURE SHAPE:", X.shape)
print("TARGET SHAPE:", y.shape) 

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTRAINING DATA:", X_train.shape)
print("TESTING DATA:", X_test.shape)

# STEP 5: IDENTIFY FEATURE TYPES

categorical_features = X.select_dtypes(
    include=["object", "str", "string"]
).columns.tolist()

numerical_features = X.select_dtypes(
    include="number"
).columns.tolist()

print("\nCATEGORICAL FEATURES:")
print(categorical_features)

print("\nNUMBER OF CATEGORICAL FEATURES:", len(categorical_features))

print("\nNUMERICAL FEATURES:")
print(numerical_features)

print("\nNUMBER OF NUMERICAL FEATURES:", len(numerical_features))

# STEP 6: DATA PREPROCESSING

preprocessor = ColumnTransformer(
    transformers=[
        ("numerical", StandardScaler(), numerical_features),

        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# Learn transformations from training data
X_train_processed = preprocessor.fit_transform(X_train)

# Apply the same transformations to testing data
X_test_processed = preprocessor.transform(X_test)

print("\nBEFORE PREPROCESSING:")
print("Training:", X_train.shape)
print("Testing:", X_test.shape)

print("\nAFTER PREPROCESSING:")
print("Training:", X_train_processed.shape)
print("Testing:", X_test_processed.shape)

# STEP 7: TRAIN LINEAR REGRESSION MODEL

# Create model
model = LinearRegression()

# Train model
model.fit(X_train_processed, y_train)

# Make predictions
y_pred = model.predict(X_test_processed)

# Evaluate model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nLINEAR REGRESSION RESULTS")

print("MAE:", round(mae, 2))
print("MSE:", round(mse, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 2))

# Compare actual and predicted grades
comparison = pd.DataFrame({
    "Actual Grade": y_test.values,
    "Predicted Grade": np.round(y_pred, 2)
})

print("\nACTUAL VS PREDICTED GRADES:")
print(comparison.head(10))

# STEP 9: ERROR ANALYSIS

comparison = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": np.round(y_pred, 2)
})

comparison["Error"] = (
    comparison["Actual"] - comparison["Predicted"]
)

comparison["Absolute Error"] = comparison["Error"].abs()

print("\n10 LARGEST PREDICTION ERRORS:")
print(
    comparison.sort_values(
        by="Absolute Error",
        ascending=False
    ).head(10)
)

print("\nPREDICTIONS WITH ERROR ABOVE 3 MARKS:")
print(comparison[comparison["Absolute Error"] > 3])

# STEP 11: INVESTIGATE ZERO-GRADE STUDENTS

zero_indices = y_test[y_test == 0].index

print("\nSTUDENTS WITH ZERO FINAL GRADES:")

zero_students = data.loc[
    zero_indices,
    ["age", "studytime", "failures", "absences", "G1", "G2", "G3"]
]

print(zero_students)

# STEP 13: RANDOM FOREST REGRESSION

rf_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=None,
    random_state=42
)

# Train
rf_model.fit(X_train_processed, y_train)

# Predict
rf_pred = rf_model.predict(X_test_processed)

# Evaluate
rf_mae = mean_absolute_error(y_test, rf_pred)
rf_mse = mean_squared_error(y_test, rf_pred)
rf_rmse = np.sqrt(rf_mse)
rf_r2 = r2_score(y_test, rf_pred)

print("\nRANDOM FOREST RESULTS")

print("MAE:", round(rf_mae, 2))
print("MSE:", round(rf_mse, 2))
print("RMSE:", round(rf_rmse, 2))
print("R2 Score:", round(rf_r2, 2))

# MODEL COMPARISON

results = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest"],
    "MAE": [mae, rf_mae],
    "RMSE": [rmse, rf_rmse],
    "R2 Score": [r2, rf_r2]
})

print("\nMODEL COMPARISON:")
print(results)

# STEP 15: FEATURE IMPORTANCE

feature_names = preprocessor.get_feature_names_out()

importance = rf_model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 15 IMPORTANT FEATURES:")
print(feature_importance.head(15))
plt.figure(figsize=(10, 7))

sns.barplot(
    data=feature_importance.head(15),
    x="Importance",
    y="Feature"
)

plt.title("Top 15 Features Influencing Student Performance")
plt.xlabel("Feature Importance")
plt.ylabel("Feature")

plt.tight_layout()
plt.show()

import joblib
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# --- 1. Wrap Regression Preprocessor + Model into a Pipeline ---
reg_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", rf_model)
])

# --- 2. Train Risk Classification Model (At Risk if G3 < 10) ---
y_train_risk = (y_train < 10).astype(int)
y_test_risk = (y_test < 10).astype(int)

clf_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(n_estimators=200, random_state=42))
])
clf_pipeline.fit(X_train, y_train_risk)

risk_pred = clf_pipeline.predict(X_test)
print("\nACADEMIC RISK CLASSIFICATION REPORT (1 = At Risk, 0 = Safe):")
print(classification_report(y_test_risk, risk_pred))

# --- 3. Save Everything for Streamlit ---
joblib.dump(reg_pipeline, "student_reg_pipeline.pkl")
joblib.dump(clf_pipeline, "student_risk_pipeline.pkl")
feature_importance.to_csv("feature_importance.csv", index=False)

# Save default values (mode/median) so Streamlit doesn't need 32 manual inputs
defaults = {}
for col in X.columns:
    if col in numerical_features:
        defaults[col] = float(X[col].median())
    else:
        defaults[col] = X[col].mode()[0]
joblib.dump(defaults, "feature_defaults.pkl")

print("\n✅ Models, feature importance, and defaults saved successfully!")

