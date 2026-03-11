import os
import glob
import shutil
import torch
import librosa
import pandas as pd
import re
import csv
import zipfile
from pydub import AudioSegment
from transformers import (
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    pipeline,
)


# Function to break long audio into 10-second chunks
def breaking_long_audio_to_smaller_chunks(file_list, output_chunks_dir, target_duration=10 * 1000):
    os.makedirs(output_chunks_dir, exist_ok=True)
    for file_path in file_list:
        if file_path.endswith(".wav"):
            audio = AudioSegment.from_wav(file_path)
            num_parts = len(audio) // target_duration + (1 if len(audio) % target_duration != 0 else 0)

            for part in range(num_parts):
                start_time = part * target_duration
                end_time = min((part + 1) * target_duration, len(audio))
                chunk = audio[start_time:end_time]

                file_name = os.path.basename(file_path)
                output_filename = f"{os.path.splitext(file_name)[0]}_part{part + 1}.wav"
                output_path = os.path.join(output_chunks_dir, output_filename)

                chunk.export(output_path, format="wav")
                print(f"Processed: {file_name} -> {output_filename}")
    print("========== All files converted to 10-second chunks! ==========")


# Define directories
source_dir = '/kaggle/input/fluervoicedataset/WAV AI- Nov 2024 Meditation Azul'
output_chunks_dir = "/kaggle/working/chunk_dataset"
os.makedirs(output_chunks_dir, exist_ok=True)
wav_files_path_list = glob.glob(os.path.join(source_dir, '*.wav'))
TARGET_DURATION = 10 * 1000  # 10 seconds
breaking_long_audio_to_smaller_chunks(wav_files_path_list, output_chunks_dir, target_duration=TARGET_DURATION)

# Load Whisper model
model_id = "openai/whisper-large-v3-turbo"
device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

model = AutoModelForSpeechSeq2Seq.from_pretrained(
    model_id, torch_dtype=torch_dtype, low_cpu_mem_usage=True, use_safetensors=True
)
model.to(device)
processor = AutoProcessor.from_pretrained(model_id)
pipe = pipeline(
    "automatic-speech-recognition",
    model=model,
    tokenizer=processor.tokenizer,
    feature_extractor=processor.feature_extractor,
    torch_dtype=torch_dtype,
    device=device,
)

# Process and save transcriptions with updated format
final_dataset_dir = "/kaggle/working/MyTTSDataset"
wavs_folder = os.path.join(final_dataset_dir, "wavs")
os.makedirs(final_dataset_dir, exist_ok=True)
os.makedirs(wavs_folder, exist_ok=True)

metadata_path = os.path.join(final_dataset_dir, "metadata.csv")
audio_files = [f for f in os.listdir(output_chunks_dir) if f.endswith(".wav")]


def normalize_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9 .,!?'-]", "", text)  # Remove unwanted characters
    return text.strip()


with open(metadata_path, "w", newline="") as csvfile:
    writer = csv.writer(csvfile, delimiter="|")
    writer.writerow(["audio_file", "text", "speaker_name"])  # Column names

    for audio_file in audio_files:
        audio_path = os.path.join(output_chunks_dir, audio_file)
        audio, rate = librosa.load(audio_path, sr=16000)  # Ensure 16kHz sample rate
        result = pipe(audio, return_timestamps=True)
        transcription = result["text"]
        normalized_transcription = normalize_text(transcription)

        # Add file extension '.wav' to audio file path
        writer.writerow([f"wavs/{audio_file}", normalized_transcription, "Female_01"])  # Add speaker name
        print(f"Processed: {audio_file}")

print("Transcriptions saved in LJSpeech format with speaker 'Fluer'.")

# Move dataset to MyTTSDataset
shutil.move(metadata_path, os.path.join(final_dataset_dir, "metadata.csv"))
for file in os.listdir(output_chunks_dir):
    if file.endswith(".wav"):
        shutil.move(os.path.join(output_chunks_dir, file), os.path.join(wavs_folder, file))

# Update metadata format
metadata_df = pd.read_csv(os.path.join(final_dataset_dir, 'metadata.csv'), delimiter='|')
metadata_df['audio_file'] = metadata_df['audio_file'].apply(lambda x: f"{x}.wav" if not x.endswith(".wav") else x)
metadata_df.to_csv(os.path.join(final_dataset_dir, 'metadata.csv'), index=False, sep='|')
print("LJSpeech format restructured successfully!")

# Zip the dataset
zip_filename = "/kaggle/working/MyTTSDataset.zip"
with zipfile.ZipFile(zip_filename, 'w', zipfile.ZIP_DEFLATED) as zipf:
    for root, _, files in os.walk(final_dataset_dir):
        for file in files:
            file_path = os.path.join(root, file)
            zipf.write(file_path, os.path.relpath(file_path, final_dataset_dir))
print("Dataset successfully zipped!")
