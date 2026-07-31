#!/usr/bin/env python3
"""Fix piper config.py and voice.py on the board for espeak support (no import)"""
import sys

CONFIG_PATH = sys.argv[1] if len(sys.argv) > 1 else "/usr/local/lib/python3.11/dist-packages/piper/config.py"
VOICE_PATH = sys.argv[2] if len(sys.argv) > 2 else "/usr/local/lib/python3.11/dist-packages/piper/voice.py"

# ====== Fix config.py ======
with open(CONFIG_PATH) as f:
    src = f.read()

# 1. Add espeak_voice field after language_id_map
old_field = '    language_id_map: Mapping[str, int] | None = None\n    """Language code -> language id (e.g. {"ja": 0, "en": 1})"""'
new_field = old_field + '\n\n    espeak_voice: str | None = None\n    """Espeak voice name (used when phoneme_type=espeak)"""'
if old_field in src:
    src = src.replace(old_field, new_field)
    print("+ espeak_voice field added")
else:
    print("! language_id_map field not found")

# 2. Update from_dict to read espeak_voice
old_r = '        return PiperConfig(\n            num_symbols=config["num_symbols"],\n            num_speakers=config["num_speakers"],\n            sample_rate=config["audio"]["sample_rate"],\n            noise_scale=inference.get("noise_scale", 0.667),\n            length_scale=inference.get("length_scale", 1.0),\n            noise_w=inference.get("noise_w", 0.8),\n            hop_size=config.get("audio", {}).get("hop_size", 256),\n            phoneme_id_map=config["phoneme_id_map"],\n            phoneme_type=PhonemeType(config.get("phoneme_type", "multilingual")),\n            num_languages=config.get("num_languages", 1),\n            language_id_map=config.get("language_id_map"),\n        )'

new_r = '        espeak_config = config.get("espeak", {})\n        espeak_voice = espeak_config.get("voice", None)\n        if not isinstance(espeak_voice, str) or not espeak_voice:\n            espeak_voice = None\n\n        return PiperConfig(\n            num_symbols=config["num_symbols"],\n            num_speakers=config["num_speakers"],\n            sample_rate=config["audio"]["sample_rate"],\n            noise_scale=inference.get("noise_scale", 0.667),\n            length_scale=inference.get("length_scale", 1.0),\n            noise_w=inference.get("noise_w", 0.8),\n            hop_size=config.get("audio", {}).get("hop_size", 256),\n            phoneme_id_map=config["phoneme_id_map"],\n            phoneme_type=PhonemeType(config.get("phoneme_type", "multilingual")),\n            num_languages=config.get("num_languages", 1),\n            language_id_map=config.get("language_id_map"),\n            espeak_voice=espeak_voice,\n        )'

if old_r in src:
    src = src.replace(old_r, new_r, 1)
    print("+ from_dict updated for espeak_voice")
else:
    print("! from_dict return not found - checking partial match...")
    # Print first 50 chars of from_dict section for debugging
    import re
    m = re.search(r'return PiperConfig\(', src)
    if m:
        print(f"  Found at position {m.start()}")

with open(CONFIG_PATH, "w") as f:
    f.write(src)
print("= config.py patched OK")

# ====== Fix voice.py ======
with open(VOICE_PATH) as f:
    vsrc = f.read()

# Check current state
print(f"\nvoice.py: PhonemeType.ESPEAK import check: {'PhonemeType.ESPEAK' in vsrc}")
print(f"voice.py: espeak branch check: {'EspeakPhonemizer' in vsrc}")

print("= voice.py check done")
