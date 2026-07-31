#!/usr/bin/env python3
"""修复 piper config.py 中 espeak_voice 的位置和 from_dict"""
import piper.config
cfg_path = piper.config.__file__

with open(cfg_path) as f:
    src = f.read()

# 1. Remove misplaced espeak_voice lines (before imports)
lines = src.split("\n")
new_lines = []
skip_next_two = False
for i, line in enumerate(lines):
    if "espeak_voice" in line and i < 5:
        skip_next_two = True
        continue
    if skip_next_two:
        skip_next_two = False
        continue
    new_lines.append(line)
src = "\n".join(new_lines)

# 2. Add espeak_voice inside PiperConfig class
old_field = '    language_id_map: Mapping[str, int] | None = None\n    """Language code -> language id (e.g. {"ja": 0, "en": 1})"""'
new_field = '    language_id_map: Mapping[str, int] | None = None\n    """Language code -> language id (e.g. {"ja": 0, "en": 1})"""\n\n    espeak_voice: str | None = None\n    """Espeak voice name (used when phoneme_type=espeak)"""'
src = src.replace(old_field, new_field)

# 3. Update from_dict
old_r = "        return PiperConfig(\n            num_symbols=config[\"num_symbols\"],\n            num_speakers=config[\"num_speakers\"],\n            sample_rate=config[\"audio\"][\"sample_rate\"],\n            noise_scale=inference.get(\"noise_scale\", 0.667),\n            length_scale=inference.get(\"length_scale\", 1.0),\n            noise_w=inference.get(\"noise_w\", 0.8),\n            hop_size=config.get(\"audio\", {}).get(\"hop_size\", 256),\n            phoneme_id_map=config[\"phoneme_id_map\"],\n            phoneme_type=PhonemeType(config.get(\"phoneme_type\", \"multilingual\")),\n            num_languages=config.get(\"num_languages\", 1),\n            language_id_map=config.get(\"language_id_map\"),\n        )"

new_r = """        espeak_config = config.get("espeak", {})
        espeak_voice = espeak_config.get("voice", None)
        if isinstance(espeak_voice, str) and espeak_voice:
            pass
        else:
            espeak_voice = None

        return PiperConfig(
            num_symbols=config["num_symbols"],
            num_speakers=config["num_speakers"],
            sample_rate=config["audio"]["sample_rate"],
            noise_scale=inference.get("noise_scale", 0.667),
            length_scale=inference.get("length_scale", 1.0),
            noise_w=inference.get("noise_w", 0.8),
            hop_size=config.get("audio", {}).get("hop_size", 256),
            phoneme_id_map=config["phoneme_id_map"],
            phoneme_type=PhonemeType(config.get("phoneme_type", "multilingual")),
            num_languages=config.get("num_languages", 1),
            language_id_map=config.get("language_id_map"),
            espeak_voice=espeak_voice,
        )"""

src = src.replace(old_r, new_r)

with open(cfg_path, "w") as f:
    f.write(src)

print("Config patched OK!")
print(f"  ESPEAK in PhonemeType: {'ESPEAK' in src}")
print(f"  espeak_voice in PiperConfig: {'espeak_voice: str' in src}")
print(f"  espeak_voice in from_dict: {'espeak_voice=espeak_voice' in src}")
