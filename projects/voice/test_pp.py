#!/usr/bin/env python3
"""测试 piper-plus 多语言模型（中英混合）"""
import wave, os
from piper import PiperVoice

model_path = "/root/voice/tts/models/tsukuyomi-chan-6lang.onnx"
config_path = "/root/voice/tts/models/config.json"

print(f"Loading model: {model_path}")
voice = PiperVoice.load(model_path, config_path=config_path, use_cuda=False)
print("Model loaded OK")

tests = [
    ("pure_chinese", '"因为"是一个连词，用于连接句子的两个部分。'),
    ("mixed_cn_en", '"因为"是一个连词，用于连接句子的两个部分。Because he was late, we did not go.'),
]

for label, text in tests:
    print(f"\n--- {label} ---")
    print(f"Text: {text}")
    out = f"/tmp/pp_{label}.wav"
    with wave.open(out, "wb") as wf:
        voice.synthesize(text, wf)
    size = os.path.getsize(out)
    print(f"Output: {size} bytes -> {out}")
