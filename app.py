import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Optional: for explainability
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

# Set page configuration
st.set_page_config(
    page_title="Medical Diagnosis Assistant",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load model and required files
@st.cache_resource
def load_model_files():
    try:
        model = joblib.load('disease_predictor_model.joblib')
        feature_order = joblib.load('feature_order.joblib')
        label_encoder = joblib.load('label_encoder1.joblib')
        return model, feature_order, label_encoder
    except Exception as e:
        st.error(f"Error loading model files: {str(e)}")
        return None, None, None

# Main title and description
st.title("👩‍⚕️ Disease Test Recommendations")
st.markdown("""
This system helps predict whether a patient might have Malaria, Typhoid, or LRD based on symptoms.
Please note that this is a screening tool and not a substitute for professional medical diagnosis.
""")

# Create columns for better layout
col1, col2 = st.columns(2)

# First column of symptoms
with col1:
    st.subheader("Primary Symptoms")
    fever_temp = st.number_input("Body Temperature (°C)", min_value=35.0, max_value=42.0, value=37.0, step=0.1)
    age = st.number_input("Age", min_value=0, max_value=120, value=30)
    symptoms_col1 = {
        'headache': 'Headache',
        'cough': 'Cough',
        'chest_pain': 'Chest Pain',
        'diarrhea': 'Diarrhea',
        'vomiting': 'Vomiting',
        'rash': 'Rash',
        'Chills/rigors': 'Chills/Rigors',
        'Night sweats': 'Night Sweats',
        'Fatigue/body weakness': 'Fatigue/Body Weakness'
    }

# Second column of symptoms
with col2:
    st.subheader("Additional Symptoms")
    symptoms_col2 = {
        'Anemia': 'Anemia',
        'Abdominal pain': 'Abdominal Pain',
        'Constipation': 'Constipation',
        'Loss of appetite': 'Loss of Appetite',
        'Abdominal tenderness': 'Abdominal Tenderness',
        'Shortness of breath/difficulty breathing': 'Shortness of Breath/Difficulty Breathing',
        'Sputum/phlegm': 'Sputum/Phlegm',
        'Wheezing': 'Wheezing',
        'Fatigue': 'General Fatigue'
    }

# Collect inputs
input_data = {'fever_temp': fever_temp, 'age': age}
with col1:
    for key, label in symptoms_col1.items():
        input_data[key] = st.checkbox(label, key=f"symptom_{key}")
with col2:
    for key, label in symptoms_col2.items():
        input_data[key] = st.checkbox(label, key=f"symptom_{key}")

# Prediction
if st.button("Predict Test", type="primary"):
    model, feature_order, label_encoder = load_model_files()

    if model and feature_order and label_encoder:
        try:
            # Prepare input
            input_df = pd.DataFrame([input_data])
            input_df = input_df[feature_order].astype(float)
            # Set feature names explicitly
            input_df.columns = feature_order

            # Prediction
            prediction = model.predict(input_df)
            probabilities = model.predict_proba(input_df)[0]
            predicted_disease = label_encoder.inverse_transform(prediction)[0]

            # Confidence threshold
            confidence = max(probabilities)
            st.markdown("### Results")

            if confidence < 0.7:
                st.warning("Prediction confidence is low. Please consult a doctor for accurate diagnosis.")
            else:
                st.success(f"Predicted Test: {predicted_disease}")

            # Probability distribution
            st.markdown("#### Probability Distribution")
            for disease, prob in zip(label_encoder.classes_, probabilities):
                st.markdown(f"**{disease}**: {prob:.1%}")
                st.progress(prob)

            # Explainability with SHAP (if available)
            if SHAP_AVAILABLE:
                st.markdown("### Symptom Impact (Explainability)")
                explainer = shap.Explainer(model, input_df)
                shap_values = explainer(input_df)
                st.pyplot(shap.summary_plot(shap_values, input_df, plot_type="bar", show=False))

            # Recommendations
            st.markdown("### Recommendations")
            st.info("""
            🏥 Please consult a healthcare provider for proper diagnosis and treatment.
            
            Important Notes:
            - This is a screening tool only
            - Results should be verified by a medical professional
            - Seek immediate medical attention if symptoms are severe
            """)

        except Exception as e:
            st.error(f"Error during prediction: {str(e)}")
            st.info("Please make sure all required information is provided correctly.")
    else:
        st.error("Could not load the required model files. Please check the system configuration.")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <small>
        <strong>Disclaimer:</strong> This tool is for educational and screening purposes only. 
        It is not a substitute for professional medical diagnosis or advice.
        Always consult with qualified healthcare providers for medical conditions.
    </small>
</div>
""", unsafe_allow_html=True)
