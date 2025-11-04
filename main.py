import streamlit as st
import speech_recognition as sr
from gtts import gTTS
import joblib
import numpy as np
import pandas as pd
import os
import time
import pygame.mixer
import tempfile

# Initialize pygame mixer
pygame.mixer.init()

# Page configuration
st.set_page_config(
    page_title="EllaBot - Your Health Assistant",
    page_icon="👩‍⚕️",
    layout="wide"
)

# Custom CSS for chat bubbles
st.markdown("""
<style>
.chat-bubble {
    padding: 15px;
    border-radius: 15px;
    margin: 5px 0;
    max-width: 80%;
}
.user-bubble {
    background-color: #007AFF;
    color: white;
    margin-left: auto;
}
.bot-bubble {
    background-color: #E9ECEF;
    color: black;
    margin-right: auto;
}
.stButton button {
    width: 100%;
    border-radius: 20px;
}
</style>
""", unsafe_allow_html=True)

# Add button to switch to text interface
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    if st.button("📝 Switch to Text Interface", help="Click here if you prefer typing your symptoms"):
        import subprocess
        import sys
        subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py"])
        st.stop()

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'greeted' not in st.session_state:
    st.session_state.greeted = False
if 'current_symptoms' not in st.session_state:
    st.session_state.current_symptoms = []
if 'symptoms_df' not in st.session_state:
    st.session_state.symptoms_df = None
if 'collecting_symptoms' not in st.session_state:
    st.session_state.collecting_symptoms = False

# Text to speech function using gTTS
def speak_text(text, lang='en'):
    try:
        # Create a temporary file with a unique name in the system's temp directory
        with tempfile.NamedTemporaryFile(suffix='.mp3', delete=False) as temp_file:
            temp_path = temp_file.name
            
        # Generate speech
        tts = gTTS(text=text, lang=lang, slow=False)
        tts.save(temp_path)
        
        # Play the audio using pygame
        pygame.mixer.music.load(temp_path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            time.sleep(0.1)
        
        # Remove temporary file after playing
        try:
            os.remove(temp_path)
        except Exception:
            pass  # Ignore cleanup errors
            
    except Exception as e:
        st.error(f"Error with text-to-speech: {str(e)}")

# Speech recognition function
def listen_to_speech():
    r = sr.Recognizer()
    with sr.Microphone() as source:
        st.info("🎤 Listening... Please describe one symptom clearly.")
        try:
            # Adjust for ambient noise
            r.adjust_for_ambient_noise(source, duration=0.5)
            # Listen for speech
            audio = r.listen(source, timeout=5, phrase_time_limit=15)
            # Convert speech to text
            text = r.recognize_google(audio)
            return text
        except sr.WaitTimeoutError:
            st.warning("⏱️ No speech detected. Please try again.")
            return None
        except sr.UnknownValueError:
            st.warning("❌ Could not understand the audio. Please try again.")
            return None
        except Exception as e:
            st.error(f"🚫 Error: {str(e)}")
            return None

# Extract symptoms from text
def extract_symptoms(text, feature_list):
    # Convert text to lowercase for better matching
    text = text.lower()
    
    # Create a DataFrame with zeros
    symptoms_dict = {feature: 0 for feature in feature_list}
    
    # Create a mapping of symptoms to their variations
    symptom_variations = {
        'fever_temp': ['fever', 'high temperature', 'feeling hot', 'temperature'],
        'headache': ['headache', 'head pain', 'head ache'],
        'cough': ['cough', 'coughing'],
        'chest_pain': ['chest pain', 'pain in chest'],
        'diarrhea': ['diarrhea', 'loose stools', 'watery stools'],
        'vomiting': ['vomiting', 'throwing up', 'vomit'],
        'rash': ['rash', 'skin rash', 'spots'],
        'Chills/rigors': ['chills', 'feeling cold', 'shivering', 'rigors'],
        'Night sweats': ['night sweats', 'sweating at night', 'sweating'],
        'Fatigue/body weakness': ['fatigue', 'tired', 'exhausted', 'weakness', 'body weakness'],
        'Anemia': ['anemia', 'anaemia'],
        'Abdominal pain': ['abdominal pain', 'stomach pain', 'belly pain'],
        'Constipation': ['constipation', 'constipated'],
        'Loss of appetite': ['loss of appetite', 'not hungry', 'poor appetite'],
        'Abdominal tenderness': ['abdominal tenderness', 'tender abdomen', 'tender stomach'],
        'Shortness of breath/difficulty breathing': ['shortness of breath', 'difficulty breathing', 'hard to breathe'],
        'Sputum/phlegm': ['sputum', 'phlegm', 'mucus'],
        'Wheezing': ['wheezing', 'wheeze'],
        'Fatigue': ['fatigue', 'tired', 'exhausted']
    }
    
    # Keep track of detected symptoms
    detected_symptoms = []
    
    # Process each word/phrase in the text
    for feature_name, variations in symptom_variations.items():
        if feature_name in feature_list:
            # Check each variation of the symptom
            for variation in variations:
                if variation in text:
                    symptoms_dict[feature_name] = 1
                    if feature_name not in detected_symptoms:
                        detected_symptoms.append(feature_name)
                    break
    
    # Special handling for age (if present in feature list)
    if 'age' in feature_list:
        symptoms_dict['age'] = 35
    
    # Convert dictionary to DataFrame
    symptoms_df = pd.DataFrame([symptoms_dict])
    # Ensure columns are in the correct order
    symptoms_df = symptoms_df[feature_list]
    
    return symptoms_df.iloc[0].values, detected_symptoms

# Greet user function
def greet_user():
    greeting = (
        "Hello! I'm EllaBot, your health assistant. "
        "I'll help you diagnose your symptoms one by one. "
        "You'll need to tell me 3 symptoms for an accurate diagnosis. "
        "When you're ready, click the 'Start Describing Symptoms' button and I'll guide you through the process."
    )
    speak_text(greeting)
    return greeting

# Load the ML models and data
@st.cache_resource
def load_models():
    try:
        model = joblib.load('disease_predictor_model.joblib')
        feature_order = joblib.load('feature_order.joblib')
        label_encoder = joblib.load('label_encoder1.joblib')
        return model, feature_order, label_encoder
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        return None, None, None

model, feature_order, label_encoder = load_models()

# Predict disease
def predict_disease(symptoms_df):
    try:
        if not isinstance(symptoms_df, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame")
        
        # Ensure all required features are present
        missing_features = set(feature_order) - set(symptoms_df.columns)
        if missing_features:
            raise ValueError(f"Missing required features: {missing_features}")
            
        # Ensure features are in the correct order
        symptoms_df = symptoms_df[feature_order]
        
        # Make prediction
        prediction = model.predict(symptoms_df)
        # Decode prediction
        disease = label_encoder.inverse_transform(prediction)[0]
        return disease
    except Exception as e:
        st.error(f"Error making prediction: {str(e)}")
        return None

# Main app interface
def main():
    st.title("👩‍⚕️ EllaBot — Your Health Assistant")
    st.markdown("---")

    # Greet user if not already greeted
    if not st.session_state.greeted:
        greeting = greet_user()
        st.session_state.messages.append({"role": "assistant", "content": greeting})
        st.session_state.greeted = True

    # Display chat history
    for message in st.session_state.messages:
        if message['role'] == 'user':
            st.markdown(f'<div class="chat-bubble user-bubble">{message["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="chat-bubble bot-bubble">{message["content"]}</div>', unsafe_allow_html=True)

    # Start collecting symptoms button
    if not st.session_state.collecting_symptoms and st.button("🎤 Start Describing Symptoms", key="start_button"):
        st.session_state.collecting_symptoms = True
        st.session_state.current_symptoms = []
        # Initialize symptoms DataFrame with zeros and correct feature names
        st.session_state.symptoms_df = pd.DataFrame(np.zeros((1, len(feature_order))), columns=feature_order)
        welcome_msg = "Let's collect your symptoms one by one. Please tell me your first symptom."
        st.session_state.messages.append({"role": "assistant", "content": welcome_msg})
        speak_text(welcome_msg)
        st.rerun()

    # Voice input button for symptoms
    if st.session_state.collecting_symptoms:
        col1, col2 = st.columns([2,1])
        
        with col1:
            # Show current symptoms count
            st.write(f"Symptoms collected: {len(st.session_state.current_symptoms)}/3")
            
            # List current symptoms
            if st.session_state.current_symptoms:
                st.write("Current symptoms:")
                for idx, symptom in enumerate(st.session_state.current_symptoms, 1):
                    st.write(f"{idx}. {symptom.replace('_', ' ').title()}")
        
        with col2:
            # Cancel button
            if st.button("❌ Cancel", key="cancel_button"):
                st.session_state.collecting_symptoms = False
                st.session_state.current_symptoms = []
                cancel_msg = "Symptom collection cancelled. Click 'Start Describing Symptoms' to start over."
                st.session_state.messages.append({"role": "assistant", "content": cancel_msg})
                speak_text("Symptom collection cancelled")
                st.rerun()
        
        if st.button("🎤 Describe Next Symptom", key="voice_button", use_container_width=True):
            text = listen_to_speech()
            
            if text:
                # Add user message to chat
                st.session_state.messages.append({"role": "user", "content": text})
                
                # Process the new symptom
                new_vector, new_symptoms = extract_symptoms(text, feature_order)
                
                # Check if any new symptoms were detected
                new_valid_symptoms = [s for s in new_symptoms if s not in st.session_state.current_symptoms]
                
                if new_valid_symptoms:
                    # Add the first new symptom detected
                    new_symptom = new_valid_symptoms[0]
                    st.session_state.current_symptoms.append(new_symptom)
                    
                    # Update the symptoms DataFrame
                    new_df = pd.DataFrame([new_vector], columns=feature_order)
                    st.session_state.symptoms_df = st.session_state.symptoms_df.combine(new_df, lambda x, y: np.logical_or(x, y).astype(int))
                    
                    if len(st.session_state.current_symptoms) < 3:
                        # Ask for next symptom
                        next_msg = f"I recorded '{new_symptom.replace('_', ' ')}' as symptom {len(st.session_state.current_symptoms)}. Please tell me your next symptom."
                        st.session_state.messages.append({"role": "assistant", "content": next_msg})
                        speak_text(next_msg)
                    else:
                        # We have 3 symptoms, proceed with prediction
                        st.session_state.collecting_symptoms = False
                        
                        # Make prediction
                        disease = predict_disease(st.session_state.symptoms_df)
                        
                        if disease:
                            # Get prediction probabilities
                            probs = model.predict_proba(st.session_state.symptoms_df)[0]
                            diseases = label_encoder.inverse_transform(range(len(probs)))
                            probabilities = dict(zip(diseases, probs))
                            
                            # Format the response with probabilities
                            main_response = f"Thank you for providing all 3 symptoms. Based on your symptoms, I predict the following possibilities:\n\n"
                            for d, p in sorted(probabilities.items(), key=lambda x: x[1], reverse=True):
                                percentage = p * 100
                                if percentage > 1:  # Only show if probability is more than 1%
                                    main_response += f"• {d}: {percentage:.1f}% probability\n"
                            
                            main_response += "\nI recommend you do: " + disease + " test. Thank you! I have passed the symptoms to a healthcare professional for further analysis."
                            main_response += "\n\nIMPORTANT: This is just a preliminary assessment. Please consult with a healthcare professional for proper diagnosis and treatment."
                            
                            # Add detailed symptom information
                            main_response += "\n\nYour reported symptoms:"
                            for idx, symptom in enumerate(st.session_state.current_symptoms, 1):
                                main_response += f"\n{idx}. {symptom.replace('_', ' ').title()}"
                            
                            # Add bot response to chat and speak
                            st.session_state.messages.append({"role": "assistant", "content": main_response})
                            speak_text(f"Based on your three symptoms, I would recommend a {disease} test. The probability is {probabilities[disease]*100:.1f}%. I have passed these symptoms to a healthcare professional for further analysis.")
                else:
                    # No new symptoms detected
                    retry_msg = "I couldn't detect a new symptom. Please try again, speaking clearly and describing one specific symptom."
                    st.session_state.messages.append({"role": "assistant", "content": retry_msg})
                    speak_text(retry_msg)
                
                st.rerun()

    # Clear Chat button
    if st.session_state.messages and not st.session_state.collecting_symptoms:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.greeted = False
            st.session_state.current_symptoms = []
            st.session_state.symptoms_df = None
            st.session_state.collecting_symptoms = False
            st.rerun()

if __name__ == "__main__":
    main()