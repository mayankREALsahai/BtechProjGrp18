import flask
from flask import Flask, render_template_string, request, jsonify
import cv2
import numpy as np
import base64
import os
import io # NEW: Needed for handling audio in memory
from pydub import AudioSegment # NEW: For audio conversion
import soundfile as sf
import librosa
from tensorflow.keras.models import load_model

# --- Initialize Flask App ---
app = Flask(__name__)

# --- CONFIGURATION ---
VOICE_MODEL_PATH = "Emotions_Model.h5" 
VOICE_EMOTION_LABELS = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']

# --- Load AI Model ---
try:
    voice_model = load_model(VOICE_MODEL_PATH)
    print(f" Voice emotion model '{VOICE_MODEL_PATH}' loaded successfully.")
except Exception as e:
    voice_model = None
    print(f" Error loading voice model: {e}")

# --- Helper Functions for AI Processing ---

# UPDATED: This function now handles conversion from WebM to WAV
def process_and_convert_audio(base64_audio_string):
    """Decodes base64 audio, converts from WebM to WAV, and returns the path."""
    try:
        header, encoded = base64_audio_string.split(",", 1)
        audio_data = base64.b64decode(encoded)
        
        # Load the audio data from memory. Pydub will figure out the format (WebM).
        webm_audio = AudioSegment.from_file(io.BytesIO(audio_data))
        
        # Export as a proper WAV file
        wav_filepath = "temp_audio.wav"
        webm_audio.export(wav_filepath, format="wav")
        
        return wav_filepath
    except Exception as e:
        print(f"Error processing audio: {e}")
        return None

def extract_audio_features(file_path):
    """Extracts features (MFCCs, chroma, mel) from a WAV audio file."""
    try:
        with sf.SoundFile(file_path) as sound_file:
            X = sound_file.read(dtype="float32")
            sample_rate = sound_file.samplerate
            result = np.array([])
            stft = np.abs(librosa.stft(X))
            mfccs = np.mean(librosa.feature.mfcc(y=X, sr=sample_rate, n_mfcc=40).T, axis=0)
            result = np.hstack((result, mfccs))
            chroma = np.mean(librosa.feature.chroma_stft(S=stft, sr=sample_rate).T, axis=0)
            result = np.hstack((result, chroma))
            mel = np.mean(librosa.feature.melspectrogram(y=X, sr=sample_rate).T, axis=0)
            result = np.hstack((result, mel))
        return result
    except Exception as e:
        print(f"Error extracting features from {file_path}: {e}")
        return None

# --- Backend API Endpoint ---
@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.get_json()
    
    # --- Facial Emotion Analysis ---
    image_data_url = data['imageDataURL']
    header, encoded = image_data_url.split(",", 1)
    image_data = base64.b64decode(encoded)
    nparr = np.frombuffer(image_data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    facial_emotion = "Face not detected"
    try:
        from deepface import DeepFace
        analysis = DeepFace.analyze(img, actions=['emotion'], enforce_detection=False)
        facial_emotion = analysis[0]['dominant_emotion'].capitalize()
    except Exception as e:
        print(f"Facial analysis error: {e}")

    # --- Voice Emotion Analysis ---
    voice_emotion = "Not analyzed"
    voice_confidence = 0.0 # NEW: Initialize confidence score
    if voice_model and 'audioDataURL' in data:
        audio_data_url = data['audioDataURL']
        temp_audio_file = process_and_convert_audio(audio_data_url)
        
        if temp_audio_file:
            features = extract_audio_features(temp_audio_file)
            if features is not None:
                features = np.expand_dims(features, axis=0)
                prediction = voice_model.predict(features, verbose=0)
                
                # NEW: Get both the emotion and the confidence
                predicted_index = np.argmax(prediction)
                voice_confidence = np.max(prediction) * 100
                voice_emotion = VOICE_EMOTION_LABELS[predicted_index].capitalize()
                
            os.remove(temp_audio_file)
    
    elif not voice_model:
        voice_emotion = "Model not loaded"

    # UPDATED: Return the new confidence score in the response
    return jsonify({
        'facial_emotion': facial_emotion,
        'voice_emotion': voice_emotion,
        'voice_confidence': voice_confidence 
    })

# --- Frontend HTML Page ---
@app.route('/')
def index():
    return render_template_string("""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Live Emotion Detection</title>
    <style>
        body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; display: flex; flex-direction: column; align-items: center; justify-content: center; min-height: 100vh; background-color: #f0f2f5; color: #333; margin: 0; }
        .container { background-color: white; padding: 2rem; border-radius: 12px; box-shadow: 0 8px/ 30px rgba(0,0,0,0.12); text-align: center; max-width: 90%; width: 640px; }
        h1 { color: #1c1e21; margin-bottom: 1.5rem; }
        video { width: 100%; border-radius: 8px; background-color: #eee; margin-bottom: 1rem; transform: scaleX(-1); }
        .controls { display: flex; justify-content: center; gap: 1rem; margin-bottom: 1.5rem; }
        button { padding: 0.75rem 1.5rem; font-size: 1rem; font-weight: 600; cursor: pointer; border-radius: 8px; border: none; transition: all 0.2s ease; }
        #startButton { background-color: #42b72a; color: white; }
        #startButton:hover { background-color: #36a420; }
        #stopButton { background-color: #fa3e3e; color: white; }
        #stopButton:hover { background-color: #e03838; }
        .results { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; text-align: center; }
        .result-box { background-color: #f0f2f5; padding: 1rem; border-radius: 8px; }
        .result-box h3 { margin-top: 0; color: #606770; font-size: 0.9rem; text-transform: uppercase; letter-spacing: 0.5px; }
        .result-box p { font-size: 1.5rem; font-weight: bold; color: #1c1e21; margin-bottom: 0.25rem; min-height: 36px; }
        /* NEW: Style for the confidence score */
        .confidence { font-size: 0.9rem; color: #606770; min-height: 20px;}
        #status { margin-top: 1rem; color: #606770; font-style: italic; transition: color 0.3s ease; }
        /* NEW: Pulsing animation for status text */
        .pulsing { animation: pulse 1.5s infinite ease-in-out; }
        @keyframes pulse {
            0% { color: #606770; }
            50% { color: #1c1e21; }
            100% { color: #606770; }
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>Live Emotion Detector</h1>
        <video id="webcam" autoplay muted playsinline></video>
        <div class="controls">
            <button id="startButton">Start Analysis</button>
            <button id="stopButton" disabled>Stop Analysis</button>
        </div>
        <div class="results">
            <div class="result-box">
                <h3>Facial Emotion</h3>
                <p id="facialEmotion">--</p>
                <p class="confidence">&nbsp;</p> <!-- Placeholder for symmetry -->
            </div>
            <div class="result-box">
                <h3>Voice Emotion</h3>
                <p id="voiceEmotion">--</p>
                <!-- NEW: Element to display confidence -->
                <p id="voiceConfidence" class="confidence">Confidence: --%</p>
            </div>
        </div>
        <p id="status">Click "Start Analysis" to begin.</p>
    </div>

    <script>
        // --- Element Selection ---
        const video = document.getElementById('webcam');
        const startButton = document.getElementById('startButton');
        const stopButton = document.getElementById('stopButton');
        const facialEmotionEl = document.getElementById('facialEmotion');
        const voiceEmotionEl = document.getElementById('voiceEmotion');
        const voiceConfidenceEl = document.getElementById('voiceConfidence'); // NEW
        const statusEl = document.getElementById('status');
        
        // --- State Variables ---
        let stream, mediaRecorder, analysisInterval, isAnalyzing = false;

        async function startWebcam() {
            try {
                stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
                video.srcObject = stream;
                statusEl.textContent = "Webcam and microphone are active.";
                return true;
            } catch (err) {
                statusEl.textContent = "Error: Could not access camera or mic. Please check permissions.";
                return false;
            }
        }

        function stopWebcam() {
            if (stream) {
                stream.getTracks().forEach(track => track.stop());
            }
            video.srcObject = null;
        }

        async function analyzeEmotions() {
            if (!isAnalyzing) return;
            statusEl.textContent = "Analyzing...";
            statusEl.classList.add('pulsing'); // NEW: Add pulse animation

            // 1. Capture Image
            const canvas = document.createElement('canvas');
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
            const context = canvas.getContext('2d');
            context.scale(-1, 1);
            context.drawImage(video, -canvas.width, 0, canvas.width, canvas.height);
            const imageDataURL = canvas.toDataURL('image/jpeg');

            // 2. Capture Audio
            let audioPromise = new Promise((resolve) => {
                const audioChunks = [];
                mediaRecorder.start();
                mediaRecorder.ondataavailable = event => { audioChunks.push(event.data); };
                mediaRecorder.onstop = () => {
                    const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
                    const reader = new FileReader();
                    reader.onloadend = () => { resolve(reader.result); };
                    reader.readAsDataURL(audioBlob);
                };
                setTimeout(() => mediaRecorder.stop(), 1500);
            });
            const audioDataURL = await audioPromise;

            // 3. Send to Backend
            try {
                const response = await fetch('/analyze', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ imageDataURL, audioDataURL })
                });
                const result = await response.json();
                
                // NEW: Update UI with new data
                facialEmotionEl.textContent = result.facial_emotion;
                voiceEmotionEl.textContent = result.voice_emotion;
                voiceConfidenceEl.textContent = `Confidence: ${result.voice_confidence.toFixed(1)}%`;

                statusEl.classList.remove('pulsing'); // NEW: Remove pulse
                statusEl.textContent = "Analysis complete. Waiting...";
            } catch (error) {
                statusEl.textContent = "Error connecting to server.";
                statusEl.classList.remove('pulsing');
            }
        }
        
        // --- Event Listeners ---
        startButton.addEventListener('click', async () => {
            const mediaReady = await startWebcam();
            if(mediaReady) {
                mediaRecorder = new MediaRecorder(stream);
                isAnalyzing = true;
                startButton.disabled = true;
                stopButton.disabled = false;
                facialEmotionEl.textContent = '...';
                voiceEmotionEl.textContent = '...';
                voiceConfidenceEl.textContent = 'Confidence: --%';
                analyzeEmotions();
                analysisInterval = setInterval(analyzeEmotions, 4000);
            }
        });

        stopButton.addEventListener('click', () => {
            isAnalyzing = false;
            clearInterval(analysisInterval);
            stopWebcam();
            startButton.disabled = false;
            stopButton.disabled = true;
            statusEl.textContent = "Analysis stopped. Click 'Start Analysis' to begin again.";
            statusEl.classList.remove('pulsing');
            facialEmotionEl.textContent = '--';
            voiceEmotionEl.textContent = '--';
            voiceConfidenceEl.textContent = 'Confidence: --%';
        });
    </script>
</body>
</html>
    """)

# --- Main Execution ---
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)