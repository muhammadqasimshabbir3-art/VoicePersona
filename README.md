# VoicePersona

A powerful voice cloning and text-to-speech (TTS) application built with advanced neural models for generating realistic synthetic speech with custom voice characteristics.

## 🎯 Overview

VoicePersona leverages state-of-the-art text-to-speech technology to clone and synthesize voices. It uses the **Coqui TTS** framework with XTTS (Cross-lingual Text-to-Speech) models to enable high-quality voice cloning from the LJSpeech dataset and custom audio samples.

## ✨ Features

- **Voice Cloning**: Clone voices from custom audio samples
- **Multi-language Support**: Generate speech in multiple languages
- **High-Quality Synthesis**: State-of-the-art neural vocoder for realistic audio output
- **Easy Integration**: Simple Python API for voice synthesis
- **Hugging Face Integration**: Leverage pre-trained models from Hugging Face Model Hub
- **Audio Processing**: Built-in audio enhancement with source separation (Demucs)

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (recommended for faster inference)
- FFmpeg and libsndfile1

### Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/VoicePersona.git
cd VoicePersona
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Basic Usage

```python
from TTS.api import TTS

# Initialize TTS model
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu=True)

# Generate speech
tts.tts_to_file(
    text="Hello, this is VoicePersona!",
    speaker_wav="path/to/reference_voice.wav",
    language="en",
    file_path="output.wav"
)
```

## 📦 Dependencies

Key dependencies:
- **torch**: Deep learning framework
- **torchaudio**: Audio processing for PyTorch
- **transformers**: Pre-trained transformer models from Hugging Face
- **TTS**: Coqui TTS framework for text-to-speech
- **demucs**: Audio source separation for voice enhancement
- **librosa**: Audio analysis and processing
- **scipy**: Scientific computing
- **numpy**: Numerical computing

For complete list, see `requirements.txt`

## 🤗 Hugging Face Integration

### Using Hugging Face Models

VoicePersona integrates seamlessly with Hugging Face's Model Hub:

```python
from TTS.api import TTS

# Load XTTS v2 model from Hugging Face
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu=True)

# Or use a community model
tts = TTS("tts_models/en/ljspeech/vits", gpu=True)
```

### Available Models on Hugging Face

- **XTTS v2** (`tts_models/multilingual/multi-dataset/xtts_v2`): Multi-lingual voice cloning
- **Glow-TTS** (`tts_models/en/ljspeech/glow-tts`): Fast TTS synthesis
- **VITS** (`tts_models/en/ljspeech/vits`): High-quality neural vocoder

### Model Hub Access

All models are accessible through:
- [Coqui XTTS v2 on Hugging Face](https://huggingface.co/coqui/XTTS-v2)
- [Coqui TTS Models Collection](https://huggingface.co/coqui)

### Environment Variables

```bash
# Set HuggingFace cache directory (optional)
export HF_HOME=/path/to/cache

# Use offline mode if models are pre-cached
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

### Hugging Face Authentication

If using private models:

```bash
huggingface-cli login
```

Or programmatically:

```python
from huggingface_hub import login
login(token="your_hf_token")
```

### Using Custom Models from Hugging Face

```python
from TTS.api import TTS

# Use any HuggingFace model
tts = TTS(model_name="tts_models/multilingual/multi-dataset/xtts_v2", gpu=True)
```

## 🎓 Training Custom Models

### Prepare Your Dataset

1. Organize audio files:
```
data/
├── speaker1/
│   ├── audio1.wav
│   └── audio2.wav
└── speaker2/
    ├── audio1.wav
    └── audio2.wav
```

2. Create metadata (metadata.csv):
```csv
filename,text,speaker,language
speaker1/audio1.wav,Hello world,speaker1,en
speaker1/audio2.wav,Another sample,speaker1,en
```

### Training Script

The project includes a Jupyter notebook for training: `ljspeech-tts-voice-cloning (1).ipynb`

Key training configuration:
- Model: XTTS (Cross-lingual TTS)
- Dataset: LJSpeech
- Batch size: Configurable based on GPU memory
- Learning rate: Auto-adjusted by Trainer
- Output: Fine-tuned checkpoints

### Uploading to Hugging Face Hub

After training, share your model on Hugging Face:

```python
from huggingface_hub import upload_folder

upload_folder(
    folder_path="./model_output",
    repo_id="username/model-name",
    repo_type="model"
)
```

## 🔊 Audio Processing

### Voice Enhancement with Demucs

The project includes audio source separation for voice enhancement:

```bash
python -m demucs audio_file.wav
```


This separates vocals from background music and noise, producing cleaner voice samples for cloning.

## 🔎 Inference & Demo

The repository includes inference code and a demo output. Inference flows and examples are available inside the Jupyter notebook `ljspeech-tts-voice-cloning (1).ipynb`.

- The notebook contains cells that show how to load a pretrained XTTS model, run inference with a reference speaker audio, and save the generated waveform.
- A demo output file `inference_output.wav` is included in the repository. This file contains a generated female voice optimized for meditation guidance (calm, slow pace). Use it as a sample to evaluate audio quality or as a baseline for fine-tuning.

Reproduce the demo (basic steps):

```bash
# 1) Open the notebook in Jupyter or Google Colab
jupyter notebook "ljspeech-tts-voice-cloning (1).ipynb"

# 2) Run the inference cells (they will load a model and write `inference_output.wav`)
```

Programmatic inference example (minimal):

```python
from TTS.api import TTS

# Load model (same model used in the notebook)
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu=True)

# Generate a meditation-style utterance using a reference female voice
tts.tts_to_file(
    text="Take a deep breath. Close your eyes and relax.",
    speaker_wav="path/to/reference_female.wav",
    language="en",
    file_path="inference_output.wav",
)
```

Play the provided demo file locally:

```bash
# Use ffplay (ffmpeg)
ffplay inference_output.wav

# Or use aplay on Linux (for 16-bit WAV)
aplay inference_output.wav

# Or play with Python
python -c "import soundfile as sf, sounddevice as sd; data, sr = sf.read('inference_output.wav'); sd.play(data, sr); sd.wait()"
```

Add a short note: ensure you have `ffmpeg` or `soundfile` / `sounddevice` installed to play audio from the terminal or Python.

## 📝 Project Structure

```
VoicePersona/
├── app.py                              # Main application
├── ljspeech-tts-voice-cloning.ipynb   # Training notebook
├── inference_output.wav                # Sample output
├── requirements.txt                    # Python dependencies
└── README.md                           # This file
```

## 🛠️ Configuration

### TTS Configuration

Key environment variables:
```bash
TTS_USE_TORCHCODEC=0              # Disable torch codec if compatibility issues
TTS_HOME=/path/to/tts/models      # Custom TTS models directory
HF_HOME=/path/to/hf/cache         # Hugging Face models cache
```

### GPU Configuration

```python
import torch
print(torch.cuda.is_available())   # Check GPU availability
print(torch.cuda.get_device_name(0))  # Get GPU name
```

## 📚 Resources

- [Coqui TTS Documentation](https://github.com/coqui-ai/TTS)
- [Coqui TTS Model Hub](https://huggingface.co/coqui)
- [Hugging Face Transformers](https://huggingface.co/transformers/)
- [XTTS v2 Model Card](https://huggingface.co/coqui/XTTS-v2)
- [LJSpeech Dataset](https://keithito.com/LJ-Speech-Dataset/)
- [Hugging Face Model Hub](https://huggingface.co/models)

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues and pull requests.

## 📄 License

This project is licensed under the MIT License - see LICENSE file for details.

## ⚠️ Disclaimer

Please use this tool responsibly. Respect copyright and privacy laws when using generated speech. Obtain proper permissions before cloning voices, especially for commercial purposes.

## 🔗 Related Links

- [Coqui TTS GitHub](https://github.com/coqui-ai/TTS)
- [Hugging Face Hub](https://huggingface.co/)
- [PyTorch](https://pytorch.org/)
- [Transformers Documentation](https://huggingface.co/docs/transformers/)

---

**Last Updated**: May 2026
**Maintainer**: VoicePersona Team
**Framework**: Coqui TTS + Hugging Face Transformers

