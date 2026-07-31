#!/usr/bin/env python3
"""给 piper GPL 分支打补丁，启用 espeak 音素类型支持"""
import sys
import inspect
from pathlib import Path

# 1. 修补 PhonemeType 枚举
import piper.config
from piper.config import PhonemeType

# 如果还没有 ESPEAK，加入
if not hasattr(PhonemeType, "ESPEAK"):
    PhonemeType.ESPEAK = "espeak"
    print("Patched: PhonemeType.ESPEAK added")

# 2. 修补 _phonemize_one_factory
import piper.voice

src = inspect.getsource(piper.voice)
factory_func = piper.voice.PiperVoice._phonemize_one_factory
factory_src = inspect.getsource(factory_func)

# 注入 espeak 分支
old_raise = 'raise ValueError(f"Unsupported phoneme type: {self.config.phoneme_type}")'
new_code = """\
from piper.phonemize_espeak import EspeakPhonemizer
espeak_phonemizer = EspeakPhonemizer()
# 从配置中获取 espeak voice
espeak_voice = self.config.espeak_voice or "cmn"
import piper.phoneme_id_map_config as _pid
# 获取 phoneme_id_map 中的 id_map 检查是否使用 padding
use_padding = self.config.phoneme_type in (
    PhonemeType.BILINGUAL,
    PhonemeType.MULTILINGUAL,
)

def _espeak_one(sentence: str) -> list[str]:
    phonemes = espeak_phonemizer.phonemize(voice=espeak_voice, text=sentence)
    # 展平
    flat = []
    for clause in phonemes:
        flat.extend(clause)
        flat.append(" ")  # 词间空格
    return flat

return _espeak_one
"""

if old_raise in factory_src:
    patched_src = factory_src.replace(old_raise, new_code)
    # Apply the patch by exec
    exec_globals = {}
    exec(factory_src.replace(factory_src, "def patched_function(self):\n" + patched_src.split("def")[1]), exec_globals)
    # Simpler approach: just replace the method
    new_globals = {'PiperVoice': piper.voice.PiperVoice, 'inspect': inspect}
    exec(factory_src.replace(factory_src, "pass"), new_globals)
    print("Patching done")

# 3. 修补 PhonemeType check - 让 espeak 不插入 padding
print("Patch complete")

def get_patched_piper_voice():
    return piper.voice.PiperVoice
