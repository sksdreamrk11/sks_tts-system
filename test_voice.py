# import os
# import time
# from pathlib import Path

# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# import torch
# import soundfile as sf
# from transformers import AutoModel

# torch.set_num_threads(4)

# BASE_DIR = Path(__file__).resolve().parent

# MODEL_ID = "ai4bharat/IndicF5"

# REFERENCE_AUDIO = BASE_DIR / "voices" / "male voice.wav"

# OUTPUT_AUDIO = BASE_DIR / "output" / "male_test.wav"

# REFERENCE_TEXT = input(
#     "Enter exact reference shlok: "
# ).strip()

# if not REFERENCE_TEXT:
#     raise ValueError("Reference text is required.")

# TARGET_TEXT = (
#     "भगवान श्रीकृष्ण सांगतात की, "
#     "मनुष्याने आपल्या कर्मावर विश्वास ठेवावा."
# )

# if not REFERENCE_AUDIO.exists():
#     raise FileNotFoundError(REFERENCE_AUDIO)

# OUTPUT_AUDIO.parent.mkdir(
#     parents=True,
#     exist_ok=True
# )

# print("Loading IndicF5 model...")

# model = AutoModel.from_pretrained(
#     MODEL_ID,
#     trust_remote_code=True,
#     cache_dir=str(BASE_DIR / "models")
# )

# print("Model loaded successfully.")
# print("Generating custom male voice...")

# start_time = time.time()

# audio = model(
#     TARGET_TEXT,
#     ref_audio_path=str(REFERENCE_AUDIO),
#     ref_text=REFERENCE_TEXT
# )

# sf.write(
#     str(OUTPUT_AUDIO),
#     audio,
#     samplerate=24000
# )

# print("=" * 50)
# print("VOICE GENERATED SUCCESSFULLY")
# print("Output:", OUTPUT_AUDIO)
# print(f"Generation time: {time.time() - start_time:.2f} seconds")
# print("=" * 50)









# -*- coding: utf-8 -*-

import os
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import torch
import numpy as np
import soundfile as sf
from transformers import AutoModel

torch.set_num_threads(4)

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Model configuration
MODEL_ID = "ai4bharat/IndicF5"

# Original male voice
REFERENCE_AUDIO = BASE_DIR / "voices" / "male voice.wav"

# Exact reference audio transcript
# REFERENCE_TEXT = (
#     "कर्मण्येवाधिकारस्ते मा फलेषु कदाचन। "
#     "मा कर्मफलहेतुर्भूर्मा ते सङ्गोऽस्त्वकर्मणि॥"
# )

REFERENCE_TEXT = (
    "Actual recording ka exact text"
)

# New Marathi text for voice generation
TARGET_TEXT = (
    "भगवान श्रीकृष्ण सांगतात की, "
    "मनुष्याने आपल्या कर्मावर विश्वास ठेवावा."
)

# Generated audio location
OUTPUT_AUDIO = BASE_DIR / "output" / "male_test.wav"

OUTPUT_AUDIO.parent.mkdir(parents=True, exist_ok=True)

# Validate reference audio
if not REFERENCE_AUDIO.is_file():
    raise FileNotFoundError(
        f"Reference audio not found: {REFERENCE_AUDIO}"
    )


print("=" * 60)
print("SKS DREAM - DIVINE TTS ENGINE")
print("=" * 60)

print("Device: CPU")
print("PyTorch:", torch.__version__)
print("Reference voice:", REFERENCE_AUDIO.name)

# Load downloaded model
print("\nLoading IndicF5 model...")

load_start = time.time()

model = AutoModel.from_pretrained(
    MODEL_ID,
    trust_remote_code=True,
    cache_dir=str(BASE_DIR / "models")
)

print("MODEL LOADED SUCCESSFULLY")
print(f"Loading time: {time.time() - load_start:.2f} seconds")

# Generate audio
print("\nGenerating custom male voice...")
print("Target text:", TARGET_TEXT)

generation_start = time.time()

with torch.inference_mode():
    audio = model(
        TARGET_TEXT,
        ref_audio_path=str(REFERENCE_AUDIO),
        ref_text=REFERENCE_TEXT
    )

# Convert audio to NumPy
if isinstance(audio, torch.Tensor):
    audio = audio.detach().cpu().numpy()

audio = np.asarray(audio)

# Handle 16-bit integer audio if returned by the model
if audio.dtype == np.int16:
    audio = audio.astype(np.float32) / 32768.0

# Save generated audio
sf.write(
    str(OUTPUT_AUDIO),
    audio,
    samplerate=24000
)

generation_time = time.time() - generation_start
audio_duration = len(audio) / 24000

print("\n" + "=" * 60)
print("VOICE GENERATED SUCCESSFULLY")
print("=" * 60)

print("Output file:", OUTPUT_AUDIO)
print(f"Generation time: {generation_time:.2f} seconds")
print(f"Audio duration: {audio_duration:.2f} seconds")

print("=" * 60)