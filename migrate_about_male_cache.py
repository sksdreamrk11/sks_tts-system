import hashlib
import shutil
from pathlib import Path

import config
from engine import DivineTTSEngine


engine = DivineTTSEngine()

voice_id = "about_male"

text = """
त्या ठिकाणाहून संपूर्ण ब्रह्मांडाचा विस्तार होतो आणि यामध्ये अनेक शाखारूपी विविध ग्रहमालिकांचा समावेश होतो. वृक्षाची फळे म्हणजे जीवाची धर्म, अर्थ, काम आणि मोक्ष ही कर्मफले होत.
"""

text = engine.normalize_text(text)

voice = engine.voices[voice_id]

assert voice["speed"] == 1.25, "Speed configuration mismatch"

expected_old_key = (
    "a441474947900ec00cca16533b5f506767"
    "b7b4efb864275ad413420e5a69670a"
)

# Verify original cache identity
try:
    voice["speed"] = 1.0
    old_key = engine.get_cache_key(text, voice_id)
finally:
    voice["speed"] = 1.25

print("\nOriginal cache key:", old_key)

if old_key != expected_old_key:
    raise RuntimeError(
        "Original cache key mismatch. No files changed."
    )

# Calculate new cache identity
new_key = engine.get_cache_key(text, voice_id)

source = (
    config.BASE_DIR
    / "output"
    / "about_male_speed_test"
    / "about_male_1.25.mp3"
)

destination = config.CACHE_DIR / f"{new_key}.mp3"

if not source.is_file() or source.stat().st_size == 0:
    raise RuntimeError("Approved audio file missing or empty")

if destination.exists():
    if source.read_bytes() != destination.read_bytes():
        raise RuntimeError(
            "Destination already exists with different audio."
        )

    print("Approved audio already cached.")

else:
    shutil.copy2(source, destination)

print("\nCACHE MIGRATION SUCCESSFUL")
print("Voice:", voice_id)
print("Speed:", voice["speed"])
print("Old key:", old_key)
print("New key:", new_key)
print("Saved:", destination)
print("File size:", destination.stat().st_size)
print("Model loaded:", engine.model is not None)