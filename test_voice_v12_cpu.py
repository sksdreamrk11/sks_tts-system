
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import time
import json
import hashlib
from pathlib import Path

import torch
import numpy as np
import soundfile as sf
import psutil

from transformers import AutoModel

# ==========================================
# SKS DREAM - INDICF5 V12 CPU TEST
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
BACKUP_DIR = BASE_DIR / "SKS_DREAM_TTS_BACKUP"
OUTPUT_DIR = BASE_DIR / "output"

OUTPUT_DIR.mkdir(exist_ok=True)

MODEL_ID = "ai4bharat/IndicF5"
MODEL_REVISION = "fb652a96e508091045890dae5bb99fe511facbcf"

VOICE_ID = "narendra"
NFE_STEPS = 12
SAMPLE_RATE = 24000

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.set_default_device("cpu")

process = psutil.Process(os.getpid())


def show_memory():
    ram = psutil.virtual_memory()

    print(
        "Process RAM:",
        round(process.memory_info().rss / 1024**3, 2),
        "GB"
    )

    print(
        "Available RAM:",
        round(ram.available / 1024**3, 2),
        "GB"
    )


print("=" * 60)
print("SKS DREAM - INDICF5 V12 CPU TEST")
print("=" * 60)

print("PyTorch:", torch.__version__)
print("Device: CPU")
print("CPU Threads:", torch.get_num_threads())
print("NFE Steps:", NFE_STEPS)

show_memory()

# ==========================================
# LOAD AND VERIFY VOICE CONFIGURATION
# ==========================================

with open(
    BACKUP_DIR / "voice_config.json",
    "r",
    encoding="utf-8"
) as file:
    voice_config = json.load(file)

expected_hashes = {
    "narendra": "b27f4dc25709ac2d",
    "nikita": "60461d02777ca196",
    "male_voice": "82fbf76ebb2f2a52",
    "pooja": "13500a8bca32cf76",
    "about_male": "ca0231a9fe7c1a86"
}

print("\nVERIFYING FIVE VOICES")

for voice_id, expected_hash in expected_hashes.items():

    config = voice_config[voice_id]
    audio_path = BACKUP_DIR / config["audio"]

    if not audio_path.is_file():
        raise FileNotFoundError(audio_path)

    audio_hash = hashlib.sha256(
        audio_path.read_bytes()
    ).hexdigest()

    if not audio_hash.startswith(expected_hash):
        raise RuntimeError(
            f"Reference hash mismatch: {voice_id}"
        )

    info = sf.info(str(audio_path))

    if info.samplerate != SAMPLE_RATE:
        raise RuntimeError(
            f"Invalid sample rate: {voice_id}"
        )

    if info.channels != 1:
        raise RuntimeError(
            f"Invalid channels: {voice_id}"
        )

    if not 2 <= info.duration < 15:
        raise RuntimeError(
            f"Invalid reference duration: {voice_id}"
        )

    transcript = config["transcript"]

    if not any(
        "\u0900" <= char <= "\u097f"
        for char in transcript
    ):
        raise RuntimeError(
            f"Invalid transcript encoding: {voice_id}"
        )

    print(
        f"{voice_id}: VERIFIED | "
        f"{info.duration:.2f}s | "
        f"{audio_hash[:16]}"
    )

voice = voice_config[VOICE_ID]

reference_audio = str(
    BACKUP_DIR / voice["audio"]
)

reference_text = voice["transcript"]

# ==========================================
# LOAD EXISTING MODEL
# ==========================================

print("\nLoading IndicF5 model...")

load_start = time.perf_counter()

model = AutoModel.from_pretrained(
    MODEL_ID,
    revision=MODEL_REVISION,
    trust_remote_code=True,
    cache_dir=str(MODEL_DIR),
    low_cpu_mem_usage=False
).to("cpu").eval()

load_seconds = time.perf_counter() - load_start

print("MODEL LOADED SUCCESSFULLY")
print(f"Model loading time: {load_seconds:.2f}s")

show_memory()

# ==========================================
# APPLY V12 NFE OPTIMIZATION
# ==========================================

forward_globals = model.forward.__globals__

original_infer_process = forward_globals.get(
    "infer_process"
)

if not callable(original_infer_process):
    raise RuntimeError(
        "infer_process not found in model"
    )


def optimized_infer_process(*args, **kwargs):

    kwargs["nfe_step"] = NFE_STEPS
    kwargs["device"] = "cpu"

    return original_infer_process(
        *args,
        **kwargs
    )


forward_globals["infer_process"] = (
    optimized_infer_process
)

print("\nV12 CPU optimization enabled")
print("NFE Steps:", NFE_STEPS)

# ==========================================
# TEST TEXT
# ==========================================

TEST_TEXT = (
    "दोन्ही पक्ष युद्धाच्या पवित्र्यात उभे आहेत "
    "आणि धृतराष्ट्र आतुरतेने संजय या आपल्या "
    "सचिवाला विचारतो की त्या दोन पक्षांनी काय केले? "
    "अशा प्रकारे सर्व पार्श्वभूमी तयार आहे."
)

text_bytes = len(TEST_TEXT.encode("utf-8"))

if text_bytes > 600:
    raise RuntimeError(
        "Test text exceeds 600 bytes"
    )

print("\nVoice:", VOICE_ID)
print("Reference:", reference_audio)
print("Text bytes:", text_bytes)
print("Generating audio...")

torch.manual_seed(42)
np.random.seed(42)

generation_start = time.perf_counter()

try:

    with torch.inference_mode():

        audio = model(
            TEST_TEXT,
            ref_audio_path=reference_audio,
            ref_text=reference_text
        )

finally:

    forward_globals["infer_process"] = (
        original_infer_process
    )

generation_seconds = (
    time.perf_counter() - generation_start
)

# ==========================================
# PREPARE AUDIO
# ==========================================

if isinstance(audio, torch.Tensor):
    audio = audio.detach().cpu().numpy()

audio = np.asarray(audio)

if np.issubdtype(audio.dtype, np.signedinteger):

    info = np.iinfo(audio.dtype)

    audio = (
        audio.astype(np.float32)
        / abs(float(info.min))
    )

else:
    audio = audio.astype(np.float32)

audio = np.squeeze(audio)

if audio.ndim != 1 or audio.size == 0:
    raise ValueError("Invalid audio shape")

if not np.isfinite(audio).all():
    raise ValueError("Invalid audio values")

peak = np.max(np.abs(audio))

if peak == 0:
    raise ValueError("Silent audio")

if peak > 0.98:
    audio = audio * (0.98 / peak)

# ==========================================
# SAVE AUDIO
# ==========================================

output_file = (
    OUTPUT_DIR / "narendra_v12_cpu_test.wav"
)

sf.write(
    str(output_file),
    audio,
    SAMPLE_RATE,
    subtype="PCM_16"
)

audio_seconds = len(audio) / SAMPLE_RATE

rtf = generation_seconds / audio_seconds

# ==========================================
# FINAL BENCHMARK REPORT
# ==========================================

print("\n" + "=" * 60)
print("AUDIO GENERATED SUCCESSFULLY")
print("=" * 60)

print("Voice:", VOICE_ID)
print("Device: CPU")
print("NFE Steps:", NFE_STEPS)

print(
    f"Model Loading: {load_seconds:.2f}s"
)

print(
    f"Generation Time: {generation_seconds:.2f}s"
)

print(
    f"Audio Duration: {audio_seconds:.2f}s"
)

print(f"RTF: {rtf:.3f}")

show_memory()

print("Output:", output_file)

print("=" * 60)
