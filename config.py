
import os
from pathlib import Path

from dotenv import load_dotenv

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

MODEL_DIR = BASE_DIR / "models"
BACKUP_DIR = BASE_DIR / "SKS_DREAM_TTS_BACKUP"
VOICE_CONFIG_PATH = BACKUP_DIR / "voice_config.json"

OUTPUT_DIR = BASE_DIR / "output"
CACHE_DIR = BASE_DIR / "audio_cache"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# MODEL CONFIGURATION
# ==========================================

MODEL_ID = "ai4bharat/IndicF5"

MODEL_REVISION = (
    "fb652a96e508091045890dae5bb99fe511facbcf"
)

API_VERSION = "V12"

# CACHE_VERSION = (
#     "indicf5-v12-sentence-600-nfe12-api-1"
# )

# CACHE_VERSION = (
#     f"indicf5-v12-sentence-600-nfe{NFE_STEPS}-api-1"
# )

# ==========================================
# DEVICE CONFIGURATION
# ==========================================

DEVICE_MODE = os.getenv(
    "TTS_DEVICE", "auto"
).strip().lower()

CPU_THREADS = int(
    os.getenv("TTS_CPU_THREADS", "4")
)

CPU_BF16_ENABLED = (
    os.getenv("TTS_CPU_BF16", "false")
    .strip()
    .lower() == "true"
)

if DEVICE_MODE not in {"auto", "cpu", "cuda"}:
    raise ValueError("Invalid TTS_DEVICE")

if CPU_THREADS < 1:
    raise ValueError("Invalid TTS_CPU_THREADS")

# ==========================================
# AUDIO CONFIGURATION
# ==========================================

SAMPLE_RATE = 24000

# NFE_STEPS = 12

NFE_STEPS = int(
    os.getenv("TTS_NFE_STEPS", "12")
)

if NFE_STEPS not in {6, 8, 10, 12}:
    raise ValueError("Invalid TTS_NFE_STEPS")

CACHE_VERSION = (
    f"indicf5-v12-sentence-600-nfe{NFE_STEPS}-api-1"
)

CPU_INT8_ENABLED = (
    os.getenv("TTS_CPU_INT8", "false")
    .strip()
    .lower() == "true"
)

if CPU_INT8_ENABLED and CPU_BF16_ENABLED:
    raise ValueError(
        "INT8 and BF16 cannot be enabled together"
    )

if CPU_INT8_ENABLED:
    CACHE_VERSION += "-int8-v4"
    CACHE_DIR = BASE_DIR / "audio_cache_int8_v4"

elif CPU_BF16_ENABLED:
    CACHE_VERSION += " -cpu-bf16-exp1"
    CACHE_DIR = BASE_DIR / "audio_cache_bf16"

CACHE_DIR.mkdir(parents=True, exist_ok=True)

MAX_CHUNK_BYTES = 600

MAX_TEXT_LENGTH = 3000

INTERNAL_PAUSE_SECONDS = 0.15

MP3_BITRATE = "128k"

# ==========================================
# VOICE CONFIGURATION
# ==========================================

DEFAULT_VOICE = "narendra"

ALLOWED_VOICES = (
    "narendra",
    "nikita",
    "male_voice",
    "pooja",
    "about_male"
)

EXPECTED_VOICE_HASHES = {
    "narendra": "2d99f6868624ac6c",
    "nikita": "60461d02777ca196",
    "male_voice": "82fbf76ebb2f2a52",
    "pooja": "13500a8bca32cf76",
    "about_male": "ca0231a9fe7c1a86"
}

# ==========================================
# API CONFIGURATION
# ==========================================

API_HOST = "127.0.0.1"

API_PORT = int(
    os.getenv("TTS_API_PORT", "8001")
)

API_TOKEN = os.getenv(
    "SKS_API_TOKEN", ""
).strip()

if len(API_TOKEN) < 32:
    raise RuntimeError(
        "SKS_API_TOKEN is missing or too short"
    )

if not 1 <= API_PORT <= 65535:
    raise ValueError("Invalid API port")
