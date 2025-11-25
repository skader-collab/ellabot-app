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

# Custom CSS for chat bubbles and header styling
st.markdown("""
<style>
/* Base chat message structure */
.chat-container {
    display: flex;
    align-items: flex-start;
    margin-bottom: 15px;
    width: 100%;
}
.chat-bubble {
    padding: 10px 15px;
    border-radius: 18px;
    max-width: 75%;
    word-wrap: break-word;
    line-height: 1.4;
    font-size: 15px;
}
.user-row { justify-content: flex-end; }
.user-bubble { background-color: #007AFF; color: white; border-bottom-right-radius: 5px; }
.bot-row { justify-content: flex-start; }
.bot-avatar { order: 1; font-size: 28px; margin-right: 10px; line-height: 1; }
.bot-bubble { order: 2; background-color: #F0F2F6; color: #172B4D; box-shadow: 0 1px 3px rgba(0,0,0,0.05); border-bottom-left-radius: 5px; }
.stButton button { width: 100%; border-radius: 25px; padding: 10px; font-weight: 600; transition: all 0.2s; background-color: #1E90FF; color: white; border: none; }
.stButton button:hover { background-color: #007AFF; }

/* App header styling */
.app-header { display: flex; align-items: center; gap: 16px; padding: 12px 16px; background: linear-gradient(90deg, #6dd5fa 0%, #ffffff 100%); border-radius: 12px; box-shadow: 0 6px 18px rgba(0,0,0,0.06); margin-bottom: 12px; }
.app-header .avatar { width: 96px; height: 96px; border-radius: 50%; object-fit: cover; border: 3px solid rgba(255,255,255,0.6); }
.app-header .app-title { font-size: 20px; font-weight: 700; color: #023e8a; }
.app-subtitle { color: #0353a4; font-weight: 500; }
</style>
""", unsafe_allow_html=True)

# Render header (image must be in repo root as e-bot.jpg)
if os.path.exists('e-bot.jpg'):
    # Use Streamlit columns so the image scales responsively with the layout
    col1, col2 = st.columns([1, 4])
    with col1:
        # use_column_width=True makes the image responsive inside the column
        st.image('e-bot.jpg', use_column_width=True)
    with col2:
        st.markdown('<div class="app-title">👩‍⚕️ EllaBot — Your Health Assistant</div>\n<div class="app-subtitle">Fast symptom triage powered by ML</div>', unsafe_allow_html=True)
else:
    st.markdown('<div class="app-title">👩‍⚕️ EllaBot — Your Health Assistant</div>\n<div class="app-subtitle">Fast symptom triage powered by ML</div>', unsafe_allow_html=True)

# Add button to switch to text interface
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    if st.button("📝 Switch to Text Interface", help="Click here if you prefer typing your symptoms"):
        import subprocess
        import sys
        # This subprocess call is likely to fail in a hosted environment but kept for completeness
        try:
            subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py"])
        except:
            st.warning("Switching interface via subprocess is not supported in this environment.")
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
    try:
        # Try the default Microphone (PyAudio) first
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
    except AttributeError:
        # PyAudio not available; fall back to sounddevice/soundfile if present
        try:
            import sounddevice as sd
            import soundfile as sf
            import io

            st.info("🎤 Listening (fallback) via sounddevice... Please describe one symptom clearly.")
            fs = 16000
            duration = 5  # seconds to record; adjust as needed or make configurable
            try:
                recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='int16')
                sd.wait()
            except Exception as e:
                st.error(f"Audio recording failed: {e}")
                return None

            # Write to an in-memory WAV and feed to SpeechRecognition
            try:
                with io.BytesIO() as buf:
                    sf.write(buf, recording, fs, format='WAV', subtype='PCM_16')
                    buf.seek(0)
                    with sr.AudioFile(buf) as source2:
                        audio_data = r.record(source2)
                        text = r.recognize_google(audio_data)
                        return text
            except sr.WaitTimeoutError:
                st.warning("⏱️ No speech detected in fallback recording. Please try again.")
                return None
            except sr.UnknownValueError:
                st.warning("❌ Could not understand the audio from fallback. Please try again.")
                return None
            except Exception as e:
                st.error(f"Fallback recognition error: {e}")
                return None
        except Exception as e:
            st.error("Could not access microphone: PyAudio missing and fallback failed. Install PyAudio or ensure microphone is accessible.")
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

    # Display chat history with new UI
    for message in st.session_state.messages:
        if message['role'] == 'user':
            st.markdown(f'''
                <div class="chat-container user-row">
                    <div class="chat-bubble user-bubble">{message["content"]}</div>
                </div>
            ''', unsafe_allow_html=True)
        else:
            st.markdown(f'''
                <div class="chat-container bot-row">
                    <span class="bot-avatar">👩‍⚕️</span>
                    <div class="chat-bubble bot-bubble">{message["content"]}</div>
                </div>
            ''', unsafe_allow_html=True)


    # Start collecting symptoms button
    if not st.session_state.collecting_symptoms and st.button("🎤 Start Describing Symptoms", key="start_button"):
        st.session_state.collecting_symptoms = True
        st.session_state.current_symptoms = []
        # Initialize symptoms DataFrame with zeros and correct feature names
        st.session_state.symptoms_df = pd.DataFrame(np.zeros((1, len(feature_order))), columns=feature_order)
        welcome_msg = "Let's collect your symptoms one by one. Please tell me your first symptom."
        st.session_state.messages.append({"role": "assistant", "content": welcome_msg})
        speak_text(welcome_msg)
        st.experimental_rerun()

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
                st.experimental_rerun()
        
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
                
                st.experimental_rerun()

    # Clear Chat button
    if st.session_state.messages and not st.session_state.collecting_symptoms:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.greeted = False
            st.session_state.current_symptoms = []
            st.session_state.symptoms_df = None
            st.session_state.collecting_symptoms = False
            st.experimental_rerun()

if __name__ == "__main__":
    main()