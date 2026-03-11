import os
import subprocess
import shutil

input_folder = "input_audio"
output_folder = "extracted_voices"
temp_folder = "demucs_temp"

os.makedirs(output_folder, exist_ok=True)

for file in os.listdir(input_folder):
    if file.endswith(".wav"):

        filepath = os.path.join(input_folder, file)
        filename = os.path.splitext(file)[0]

        print(f"Processing: {file}")

        # Run Demucs
        subprocess.run([
            "demucs",
            "--two-stems=vocals",
            "-o", temp_folder,
            filepath
        ])

        # Path where demucs stores vocals
        vocal_path = os.path.join(
            temp_folder,
            "htdemucs",
            filename,
            "vocals.wav"
        )

        if os.path.exists(vocal_path):
            final_path = os.path.join(output_folder, f"{filename}_vocals.wav")
            shutil.move(vocal_path, final_path)
            print(f"Saved: {final_path}")

print("All files processed.")