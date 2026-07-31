#!/usr/bin/env python3
"""给板子上的 piper 模块打补丁，启用 espeak 音素类型"""
import sys

# Patch 1: Add ESPEAK to PhonemeType + espeak_voice to PiperConfig
import piper.config
cfg_path = piper.config.__file__
print(f"Patching {cfg_path}")

with open(cfg_path) as f:
    src = f.read()

# Add ESPEAK to PhonemeType
old_enum = "class PhonemeType(StrEnum):\n    OPENJTALK = \"openjtalk\"\n    BILINGUAL = \"bilingual\"\n    MULTILINGUAL = \"multilingual\""
new_enum = "class PhonemeType(StrEnum):\n    OPENJTALK = \"openjtalk\"\n    BILINGUAL = \"bilingual\"\n    MULTILINGUAL = \"multilingual\"\n    ESPEAK = \"espeak\""

if old_enum in src:
    src = src.replace(old_enum, new_enum)
    print("  PhonemeType.ESPEAK added")
else:
    print("  WARNING: old enum not found!")
    # fallback: try to find the class directly
    import re
    src = re.sub(r'(class PhonemeType\(StrEnum\):.*?)(?=\nclass|\n@dataclass)', new_enum, src, flags=re.DOTALL)
    print("  Used regex as fallback")

# Add espeak_voice to PiperConfig
old_doc = '\"\"\"Piper configuration\"\"\"'
new_doc = '\"\"\"Piper configuration\"\"\"\n    espeak_voice: str | None = None\n    \"\"\"Espeak voice name (used when phoneme_type=espeak)\"\"\"'

if old_doc in src:
    src = src.replace(old_doc, new_doc, 1)
    print("  espeak_voice added")
else:
    print("  WARNING: docstring not found!")

with open(cfg_path, "w") as f:
    f.write(src)

# Patch 2: Update _phonemize_one_factory in voice.py
import piper.voice
voice_path = piper.voice.__file__
print(f"Patching {voice_path}")

with open(voice_path) as f:
    vsrc = f.read()

# Add espeak handling before the raise
old_raise = 'raise ValueError(f"Unsupported phoneme type: {self.config.phoneme_type}")'

espeak_branch = '''if self.config.phoneme_type == PhonemeType.ESPEAK:
            from .phonemize_espeak import EspeakPhonemizer
            espeak_phonemizer = EspeakPhonemizer()
            espeak_voice = self.config.espeak_voice or \"cmn\"

            def _espeak_one(sentence: str) -> list[str]:
                phonemes = espeak_phonemizer.phonemize(voice=espeak_voice, text=sentence)
                flat = []
                for clause in phonemes:
                    flat.extend(clause)
                return flat

            return _espeak_one

        raise ValueError(f"Unsupported phoneme type: {self.config.phoneme_type}")'''

if old_raise in vsrc:
    vsrc = vsrc.replace(old_raise, espeak_branch)
    print("  espeak phonemizer branch added")
else:
    print("  WARNING: raise not found!")

# Fix phonemes_to_ids - espeak doesn't need intersperse padding
old_pad = "if self.config.phoneme_type in (\n                PhonemeType.BILINGUAL,\n                PhonemeType.MULTILINGUAL,\n            ):"
new_pad = "if self.config.phoneme_type in (\n                PhonemeType.BILINGUAL,\n                PhonemeType.MULTILINGUAL,\n            ) and self.config.phoneme_type != PhonemeType.ESPEAK:"
if old_pad in vsrc:
    vsrc = vsrc.replace(old_pad, new_pad)
    print("  espeak padding excluded")
else:
    print("  WARNING: padding check not found!")

with open(voice_path, "w") as f:
    f.write(vsrc)

print("All patches applied!")
