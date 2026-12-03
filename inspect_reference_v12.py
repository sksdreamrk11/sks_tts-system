
import json
import shutil
from pathlib import Path

import soundfile as sf

import config

from f5_tts.infer.utils_infer import (
    preprocess_ref_audio_text
)


with open(
    config.VOICE_CONFIG_PATH,
    encoding="utf-8"
) as file:

    voices = json.load(file)


voice = voices["narendra"]

# original_path = (
#     config.BACKUP_DIR / voice["audio"]
# )


original_path = (
    config.OUTPUT_DIR
    / "narendra_corrected_reference.wav"
)

processed_path, processed_text = (
    preprocess_ref_audio_text(
        str(original_path),
        voice["transcript"]
    )
)

output_path = (
    config.OUTPUT_DIR
    # / "narendra_processed_reference.wav"
    / "narendra_corrected_processed.wav"
)

shutil.copyfile(
    processed_path,
    output_path
)

original_info = sf.info(
    str(original_path)
)

processed_info = sf.info(
    str(output_path)
)

print("\n===== REFERENCE DIAGNOSTIC =====")

print("Original duration:", original_info.duration)
print("Processed duration:", processed_info.duration)

print("Original sample rate:", original_info.samplerate)
print("Processed sample rate:", processed_info.samplerate)

print("Original channels:", original_info.channels)
print("Processed channels:", processed_info.channels)

print("\nOriginal transcript:")
print(repr(voice["transcript"]))

print("\nProcessed transcript:")
print(repr(processed_text))

print("\nSaved:", output_path)

Path(processed_path).unlink(missing_ok=True)

print("\nDIAGNOSTIC COMPLETED")
