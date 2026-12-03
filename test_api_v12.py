
import time
import json
import hashlib

import requests

import config


# ==========================================
# API CONFIGURATION
# ==========================================

BASE_URL = (
    f"http://{config.API_HOST}:{config.API_PORT}"
)

HEADERS = {
    "Authorization": f"Bearer {config.API_TOKEN}"
}

TIMEOUT = 1800

VOICE_ID = "narendra"

TEST_TEXT = (
    "मन शांत ठेवून प्रत्येक संकटावर मात करता येते."
)

OUTPUT_FILE = (
    config.OUTPUT_DIR / "api_v12_test.mp3"
)

PAYLOAD = {
    "text": TEST_TEXT,
    "voice": VOICE_ID
}


# ==========================================
# TEST 1 - HEALTH
# ==========================================

print("\n========== HEALTH TEST ==========")

response = requests.get(
    f"{BASE_URL}/health",
    headers=HEADERS,
    timeout=15
)

response.raise_for_status()

health = response.json()

assert health["model_loaded"] is True
assert health["version"] == "V12"
assert health["nfe_steps"] == 12
assert health["max_chunk_bytes"] == 600

print("HEALTH TEST PASSED")
print("Device:", health["device"])


# ==========================================
# TEST 2 - AUTHENTICATION
# ==========================================

print("\n========== SECURITY TEST ==========")

response = requests.get(
    f"{BASE_URL}/health",
    timeout=15
)

assert response.status_code == 401

print("UNAUTHORIZED ACCESS BLOCKED")


# ==========================================
# TEST 3 - GENERATE AUDIO
# ==========================================

print("\n========== GENERATION TEST ==========")

print("Voice:", VOICE_ID)
print("Text:", TEST_TEXT)

print(
    "Text bytes:",
    len(TEST_TEXT.encode("utf-8"))
)

print("Generating audio... Please wait.")

start = time.perf_counter()

response = requests.post(
    f"{BASE_URL}/generate",
    headers=HEADERS,
    json=PAYLOAD,
    timeout=TIMEOUT
)

response.raise_for_status()

result = response.json()

elapsed = time.perf_counter() - start

assert result["success"] is True

print(
    json.dumps(
        result,
        indent=4,
        ensure_ascii=False
    )
)

print(
    "API response time:",
    round(elapsed, 3),
    "seconds"
)

audio_filename = result["audio_file"]

first_cached = result["cached"]


# ==========================================
# TEST 4 - DOWNLOAD MP3
# ==========================================

print("\n========== DOWNLOAD TEST ==========")

response = requests.get(
    f"{BASE_URL}/audio/{audio_filename}",
    headers=HEADERS,
    timeout=60
)

response.raise_for_status()

assert "audio/mpeg" in response.headers.get(
    "Content-Type", ""
)

assert len(response.content) > 0

OUTPUT_FILE.write_bytes(response.content)

first_hash = hashlib.sha256(
    response.content
).hexdigest()

print("MP3 DOWNLOAD SUCCESSFUL")

print("Audio bytes:", len(response.content))

print("Saved:", OUTPUT_FILE)


# ==========================================
# TEST 5 - CACHE HIT
# ==========================================

print("\n========== CACHE TEST ==========")

start = time.perf_counter()

response = requests.post(
    f"{BASE_URL}/generate",
    headers=HEADERS,
    json=PAYLOAD,
    timeout=30
)

response.raise_for_status()

cached_result = response.json()

cache_elapsed = (
    time.perf_counter() - start
)

assert cached_result["success"] is True

assert cached_result["cached"] is True

assert (
    cached_result["audio_file"]
    == audio_filename
)

print("CACHE HIT SUCCESSFUL")

print(
    "Cached response time:",
    round(cache_elapsed, 4),
    "seconds"
)


# ==========================================
# TEST 6 - CACHED AUDIO INTEGRITY
# ==========================================

response = requests.get(
    f"{BASE_URL}/audio/{audio_filename}",
    headers=HEADERS,
    timeout=60
)

response.raise_for_status()

second_hash = hashlib.sha256(
    response.content
).hexdigest()

assert first_hash == second_hash

print("CACHED AUDIO INTEGRITY PASSED")


# ==========================================
# TEST 7 - METRICS
# ==========================================

print("\n========== METRICS TEST ==========")

response = requests.get(
    f"{BASE_URL}/metrics",
    headers=HEADERS,
    timeout=15
)

response.raise_for_status()

metrics = response.json()

print(json.dumps(metrics, indent=4))

print("\n========== FINAL REPORT ==========")

print("Health: PASS")
print("Authentication: PASS")
print("Audio request: PASS")
print("MP3 download: PASS")
print("Cache hit: PASS")
print("Audio integrity: PASS")

print("First request cached:", first_cached)

print("Audio file:", OUTPUT_FILE)

print("\nALL API SMOKE TESTS PASSED")
