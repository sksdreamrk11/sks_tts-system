
import time

import torch
import numpy as np
import soundfile as sf

import config

from engine import DivineTTSEngine


engine = DivineTTSEngine()
engine.load_model()

import inspect

forward_globals = engine.model.forward.__globals__

existing_wrapper = forward_globals["infer_process"]

original_infer = inspect.getclosurevars(
    existing_wrapper
).nonlocals["original_infer_process"]


# def diagnostic_infer(*args, **kwargs):

#     kwargs["nfe_step"] = 32
#     kwargs["device"] = engine.device

#     return original_infer(*args, **kwargs)

def diagnostic_infer(*args, **kwargs):

    kwargs["nfe_step"] = 12
    kwargs["device"] = engine.device

    raw_audio, sample_rate, spectrogram = (
        original_infer(*args, **kwargs)
    )

    raw_path = (
        config.OUTPUT_DIR
        / "narendra_ebook_validation_raw.wav"
    )

    sf.write(
        str(raw_path),
        raw_audio,
        sample_rate,
        subtype="PCM_16"
    )

    print("\nRAW INFERENCE SAVED")
    print("Raw duration:", len(raw_audio) / sample_rate)
    print("Raw file:", raw_path)

    return raw_audio, sample_rate, spectrogram


forward_globals["infer_process"] = diagnostic_infer


voice = engine.voices["narendra"]

REFERENCE_AUDIO = (
    config.OUTPUT_DIR
    / "narendra_corrected_reference.wav"
)

if not REFERENCE_AUDIO.is_file():
    raise FileNotFoundError(REFERENCE_AUDIO)

TEST_TEXT = (
    "भगवान श्रीकृष्ण अर्जुनाला उपदेश करतात. "
    "कुरुक्षेत्राच्या रणभूमीवर अर्जुन आपल्या कर्तव्याविषयी "
    "विचार करू लागतो. श्रीकृष्ण त्याला कर्मयोगाचे महत्त्व "
    "समजावून सांगतात. प्रत्येक मनुष्याने आपल्या कर्तव्याचे "
    "पालन केले पाहिजे."
)

SEED = 123

torch.manual_seed(SEED)
np.random.seed(SEED)

print("\n===== CORRECTED VOICE TEST =====")

print("Device:", engine.device)
print("Reference:", REFERENCE_AUDIO)
print("Reference duration:", sf.info(str(REFERENCE_AUDIO)).duration)
# print("NFE:", config.NFE_STEPS)

# print("NFE: 32 (Diagnostic Test)")
print("NFE: 12 (Ebook Validation Test)")

print("Seed:", SEED)
print("Text:", TEST_TEXT)

start = time.perf_counter()

with torch.inference_mode():

    audio = engine.model(
        TEST_TEXT,
        ref_audio_path=str(REFERENCE_AUDIO),
        ref_text=voice["transcript"]
    )

audio = engine.prepare_audio(audio)

output_file = (
    config.OUTPUT_DIR
    / "narendra_ebook_validation.wav"
)

sf.write(
    str(output_file),
    audio,
    config.SAMPLE_RATE,
    subtype="PCM_16"
)

print("\n===== GENERATION COMPLETED =====")

print(
    "Generation seconds:",
    round(time.perf_counter() - start, 2)
)

print(
    "Audio seconds:",
    round(len(audio) / config.SAMPLE_RATE, 3)
)

print("Saved:", output_file)
