#!/bin/bash
# Setup script for Indian Language TTS/STT Environment

echo "🚀 Initializing environment..."
pip install torch torchaudio transformers accelerate faster-whisper librosa soundfile PyYAML tqdm

echo "📦 Installing Indic Parler-TTS..."
pip install git+https://github.com/huggingface/parler-tts.git

# Optional: Needed for older AI4Bharat/Vakyansh models
# pip install TTS 

mkdir -p outputs/tts outputs/stt
echo "✅ Setup Complete. Run 'python scripts/generate.py' to start."