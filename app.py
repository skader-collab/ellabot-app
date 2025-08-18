import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import joblib

# Load the trained model and label encoder
try:
    model = joblib.load('disease_predictor_model.joblib')
    label_encoder = joblib.load('label_encoder1.joblib')
except Exception as e:
    st.error("Error loading model files. Please ensure disease_predictor_model.joblib and label_encoder1.joblib are in the same directory as the app.")
    st.stop()

# Page configuration
st.set_page_config(
    page_title="AI Disease Predictor",
    page_icon="🏥",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stAlert {
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 0.5rem;
    }
    div.stButton > button {
        width: 100%;
        padding: 0.5rem;
        font-size: 1.1rem;
    }
    .prediction-card {
        padding: 1.5rem;
        background-color: #f0f2f6;
        border-radius: 0.5rem;
        margin: 1rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    </style>
""", unsafe_allow_html=True)

# Title and description
st.title("🏥 AI Disease Predictor")
st.subheader("Malaria, Typhoid, Lower Respiratory Disease (LRD)")

# Important medical disclaimer at the top
st.error("""
⚠️ IMPORTANT MEDICAL DISCLAIMER

This is an AI-powered prediction tool and should NOT be used as a substitute for professional medical diagnosis.
The results are based on machine learning patterns and may not be 100% accurate.
ALWAYS consult a qualified healthcare professional for proper diagnosis and treatment.
""")

# Sidebar for user inputs
with st.sidebar:
    st.header("Patient Symptoms")
    
    # Numeric inputs
    temperature = st.number_input("Body Temperature (°F)", 
                                min_value=95.0, 
                                max_value=108.0, 
                                value=98.6,
                                step=0.1)
    
    age = st.number_input("Age", 
                         min_value=0, 
                         max_value=120, 
                         value=30)
    
    # Symptom checkboxes
    st.subheader("Symptoms")
    fever = st.checkbox("Fever")
    tiredness = st.checkbox("Tiredness")
    headache = st.checkbox("Headache")
    cough = st.checkbox("Cough")
    chest_pain = st.checkbox("Chest Pain")
    difficult_breathing = st.checkbox("Difficult Breathing")
    sore_throat = st.checkbox("Sore Throat")
    fast_heartrate = st.checkbox("Fast Heart Rate")
    diarrhea = st.checkbox("Diarrhea")
    vomiting = st.checkbox("Vomiting")
    rash = st.checkbox("Rash")
    muscle_pain = st.checkbox("Muscle Pain")
    joint_pain = st.checkbox("Joint Pain")
    loss_of_appetite = st.checkbox("Loss of Appetite")
    abdominal_pain = st.checkbox("Abdominal Pain")
    yellowing_of_eyes = st.checkbox("Yellowing of Eyes")
    yellowing_of_skin = st.checkbox("Yellowing of Skin")
    constipation = st.checkbox("Constipation")
    dark_urine = st.checkbox("Dark Urine")

# Disease information dictionary
disease_info = {
    'Malaria': {
        'description': 'A mosquito-borne disease caused by parasites, characterized by fever, chills, and flu-like symptoms.',
        'recommendations': [
            "🏥 Seek immediate medical attention",
            "💊 Complete the prescribed antimalarial medication course",
            "🌡️ Monitor temperature regularly",
            "💧 Stay hydrated",
            "🛏️ Get plenty of rest"
        ],
        'prevention': [
            "🦟 Use mosquito nets and repellents",
            "👕 Wear long-sleeved clothing",
            "🏠 Keep surroundings clean and free of stagnant water"
        ]
    },
    'Typhoid': {
        'description': 'A bacterial infection spread through contaminated food and water, causing fever and gastrointestinal symptoms.',
        'recommendations': [
            "🏥 Consult a doctor immediately",
            "💊 Complete the full course of antibiotics",
            "💧 Stay well hydrated",
            "🥣 Eat easily digestible foods",
            "🧼 Maintain strict hand hygiene"
        ],
        'prevention': [
            "🥤 Drink only purified water",
            "🍽️ Eat properly cooked food",
            "🧼 Practice good hand hygiene"
        ]
    },
    'LRD': {
        'description': 'Lower Respiratory Disease affects the lungs and can cause breathing difficulties and chest pain.',
        'recommendations': [
            "🏥 Seek medical evaluation promptly",
            "💊 Follow prescribed medication",
            "😷 Rest and avoid strenuous activities",
            "💨 Avoid smoke and pollutants",
            "🌬️ Use prescribed inhalers if recommended"
        ],
        'prevention': [
            "🚭 Avoid smoking and second-hand smoke",
            "😷 Wear masks in polluted areas",
            "💪 Maintain good physical activity",
            "🧘‍♀️ Practice breathing exercises"
        ]
    }
}

# Main content area with two columns
col1, col2 = st.columns([2, 1])

with col1:
    # Prediction section
    st.markdown("### 📊 Disease Prediction")
    
    if st.button("Predict Disease", key="predict"):
        # Input validation
        if not any([fever, tiredness, headache, cough, chest_pain, difficult_breathing, 
                   sore_throat, fast_heartrate, diarrhea, vomiting, rash, muscle_pain,
                   joint_pain, loss_of_appetite, abdominal_pain, yellowing_of_eyes,
                   yellowing_of_skin, constipation, dark_urine]):
            st.warning("⚠️ Please select at least one symptom")
        elif temperature < 97.0 or temperature > 105.0:
            st.warning("⚠️ The temperature entered is outside normal range")
        else:
            try:
                # Create feature vector
                features = np.array([[
                    temperature,
                    age,
                    int(fever),
                    int(tiredness),
                    int(headache),
                    int(cough),
                    int(chest_pain),
                    int(difficult_breathing),
                    int(sore_throat),
                    int(fast_heartrate),
                    int(diarrhea),
                    int(vomiting),
                    int(rash),
                    int(muscle_pain),
                    int(joint_pain),
                    int(loss_of_appetite),
                    int(abdominal_pain),
                    int(yellowing_of_eyes),
                    int(yellowing_of_skin),
                    int(constipation),
                    int(dark_urine)
                ]])
                
                # Get prediction and probabilities
                prediction = model.predict(features)[0]
                probabilities = model.predict_proba(features)[0]
                
                # Convert numeric prediction back to disease name
                predicted_disease = label_encoder.inverse_transform([prediction])[0]
                
                # Display prediction
                st.markdown("#### 🔍 Prediction Results")
                
                # Create prediction card
                st.markdown(f"""
                <div class="prediction-card">
                    <h3 style='color: #1f77b4;'>Predicted Disease: {predicted_disease}</h3>
                    <p style='font-size: 1.1rem;'>Confidence: {max(probabilities)*100:.1f}%</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Display disease information
                st.markdown(f"### About {predicted_disease}:")
                st.info(disease_info[predicted_disease]['description'])
                
                # Recommendations
                st.markdown("### 📋 Recommended Actions:")
                for rec in disease_info[predicted_disease]['recommendations']:
                    st.write(rec)
                
                # Prevention
                st.markdown("### 🛡️ Prevention Tips:")
                for prev in disease_info[predicted_disease]['prevention']:
                    st.write(prev)
                
                # Additional warning
                st.warning("⚠️ These recommendations are AI-generated and for informational purposes only. Please consult a healthcare professional for proper medical advice and treatment.")
                
                # Create bar chart using plotly
                diseases = label_encoder.classes_
                fig = go.Figure(data=[
                    go.Bar(
                        x=diseases,
                        y=probabilities,
                        marker_color=['#1f77b4' if disease == predicted_disease else '#7fdbff' for disease in diseases]
                    )
                ])
                
                fig.update_layout(
                    title="Disease Probability Distribution",
                    xaxis_title="Disease",
                    yaxis_title="Probability",
                    yaxis_range=[0, 1],
                    showlegend=False,
                    height=400
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
            except Exception as e:
                st.error(f"An error occurred during prediction: {str(e)}")

with col2:
    # About section
    st.markdown("### ℹ️ About this App")
    with st.expander("Learn More"):
        st.write("""
        This AI-powered disease prediction app uses machine learning to assess the likelihood of three diseases:
        
        - **Malaria**
        - **Typhoid**
        - **Lower Respiratory Disease (LRD)**
        
        The model analyzes various symptoms and patient characteristics including:
        - Body temperature
        - Age
        - Presence of common symptoms
        
        **Important Limitations:**
        - This is an AI tool, not a medical device
        - Predictions are based on limited input parameters
        - The app cannot replace professional medical diagnosis
        - Results should be discussed with healthcare providers
        - Emergency symptoms require immediate medical attention
        
        **When to Seek Immediate Medical Care:**
        - Very high fever (>103°F/39.4°C)
        - Severe difficulty breathing
        - Chest pain
        - Severe dehydration
        - Loss of consciousness
        """)

# Footer with additional disclaimer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p><strong>🏥 MEDICAL DISCLAIMER</strong></p>
    <p>This application is for educational and informational purposes only. It is not intended to replace professional medical advice, diagnosis, or treatment.</p>
    <p>Always seek the advice of your physician or other qualified health provider with any questions you may have regarding a medical condition.</p>
</div>
""", unsafe_allow_html=True)


