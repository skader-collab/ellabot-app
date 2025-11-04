# Ellabot - Your Health Assistant 👩‍⚕️

Ellabot is an interactive health assistant that uses voice recognition and machine learning to help users identify potential health conditions based on their symptoms. The application provides a user-friendly interface where users can describe their symptoms verbally and receive preliminary health assessments.

## Features

- 🎤 **Voice Recognition**: Enables users to describe symptoms using natural speech
- 🤖 **Machine Learning Diagnosis**: Utilizes a trained RandomForest model for preliminary disease prediction
- 🔊 **Text-to-Speech**: Provides vocal responses for an interactive experience
- 📊 **Probability Assessment**: Shows probability percentages for potential conditions
- 💬 **Interactive Chat Interface**: Clean and intuitive chat-style interface
- ⌨️ **Text Input Alternative**: Option to switch to text-based input

## Installation

1. Clone the repository:
```bash
git clone https://github.com/Ellabot68/Ellabotapp.git
cd Ellabot_app
```

2. Create and activate a virtual environment:
```bash
python -m venv .venv
.\.venv\Scripts\activate
```

3. Install the required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. Start the application:
```bash
streamlit run ellabot_new.py
```

2. Click the "Start Describing Symptoms" button to begin
3. Use the microphone button to describe your symptoms one at a time
4. Provide 3 symptoms for the most accurate assessment
5. Review the predicted conditions and their probabilities

## Project Structure

- `ellabot_new.py`: Main application file with voice interface
- `app.py`: Text-based interface alternative
- `disease_predictor_model.joblib`: Trained machine learning model
- `feature_order.joblib`: Feature ordering for model input
- `label_encoder1.joblib`: Label encoder for disease categories
- `requirements.txt`: Project dependencies

## Model Information

The application uses a RandomForest Classifier trained on a medical dataset. The model:
- Takes binary symptom inputs (present/not present)
- Requires 3 symptoms for prediction
- Provides probability scores for potential conditions
- Should be used for preliminary assessment only

## Important Notice ⚠️

This application is designed for educational and preliminary assessment purposes only. It is NOT a substitute for professional medical advice, diagnosis, or treatment. Always seek the advice of your physician or other qualified health provider with any questions you may have regarding a medical condition.

## Dependencies

- streamlit
- speech_recognition
- gtts (Google Text-to-Speech)
- pygame
- pandas
- numpy
- scikit-learn
- joblib

## Contributing

Contributions to improve Ellabot are welcome. Please feel free to:
1. Fork the repository
2. Create a feature branch
3. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Speech recognition powered by Google Speech Recognition API
- Text-to-speech powered by Google Text-to-Speech (gTTS)
- Built with Streamlit for the web interface