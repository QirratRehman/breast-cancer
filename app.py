import streamlit as st
import joblib
import numpy as np
import pandas as pd

# Load models and scaler
rf_all = joblib.load("rf_all.pkl")          
rf_selected = joblib.load("rf_selected.pkl")  
scaler = joblib.load("scaler.pkl")

# Define feature sets
all_features = [
    'mean radius','mean texture','mean perimeter','mean area','mean smoothness',
    'mean compactness','mean concavity','mean concave points','mean symmetry','mean fractal dimension',
    'radius error','texture error','perimeter error','area error','smoothness error',
    'compactness error','concavity error','concave points error','symmetry error','fractal dimension error',
    'worst radius','worst texture','worst perimeter','worst area','worst smoothness',
    'worst compactness','worst concavity','worst concave points','worst symmetry','worst fractal dimension'
]

selected_features = [
    'mean radius','mean perimeter','mean area','mean concavity',
    'mean concave points','worst radius','worst perimeter',
    'worst area','worst concavity','worst concave points'
]

# Sidebar layout
st.sidebar.title("📊 Enter Feature Values")

# Choose model
model_type = st.sidebar.radio(
    "Choose Model:",
    ["Without Feature Selection (30 features)", "With Feature Selection (10 features)"]
)

if model_type == "Without Feature Selection (30 features)":
    model = rf_all
    features = all_features
else:
    model = rf_selected
    features = selected_features

# Collect inputs
inputs = []
for f in features:
    val = st.sidebar.number_input(f"{f}", value=1.0)
    inputs.append(val)

# ✅ Convert user inputs into DataFrame
X_input_df = pd.DataFrame([inputs], columns=features)

# ✅ Reindex to always match all_features (missing features = 0)
X_input_full = X_input_df.reindex(columns=all_features, fill_value=0)

# ✅ Scale the full feature set
X_input_scaled_all = scaler.transform(X_input_full)

# ✅ If model needs 30 features → use all
if model_type == "Without Feature Selection (30 features)":
    X_input_scaled = X_input_scaled_all

# ✅ If model needs only 10 features → pick selected ones
else:
    X_scaled_all_df = pd.DataFrame(X_input_scaled_all, columns=all_features)
    X_input_scaled = X_scaled_all_df[selected_features].values

# -------------------------------
# Main Area (Desktop)
# -------------------------------
st.markdown("<h1 style='text-align: center; color: #2E86C1;'>🔬 Breast Cancer Classification</h1>", unsafe_allow_html=True)

st.markdown("<p style='text-align: center; font-size:18px;'>Compare models with and without Feature Selection</p>", unsafe_allow_html=True)

if st.button("🔮 Predict"):
    prediction = model.predict(X_input_scaled)[0]
    prob = model.predict_proba(X_input_scaled)[0]


    # Prediction Result
    st.subheader("Prediction Result")
    if prediction == 0:
        st.error("⚠️ Malignant (Cancerous)")
    else:
        st.success("✅ Benign (Non-cancerous)")

    # Probability Scores with nice chart
    st.subheader("📈 Probability Scores")
    df_prob = pd.DataFrame({
        "Class": ["Malignant", "Benign"],
        "Probability": prob
    })
    st.bar_chart(df_prob.set_index("Class"))

# Footer note
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; font-size:14px; color:grey;'>Developed for ML Task 4 — Feature Selection & Classification</p>", unsafe_allow_html=True)
