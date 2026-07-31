#!/usr/bin/env python3
"""快速测试 Piper TTS"""
import wave
import struct
from piper import PiperVoice

model_path = "/root/voice/tts/models/zh_CN-huayan-medium.onnx"
output_path = "/tmp/piper_test.wav"
text = "你好，欢迎使用语音助手。今天天气怎么样？"

print(f"Loading model: {model_path}")
voice = PiperVoice.load(model_path, use_cuda=False)
print("Model loaded OK")

# 合成所有音频块
chunks = list(voice.synthesize(text))
print(f"Synthesized {len(chunks)} chunks")

# 收集参数（用第一个 chunk 的参数）
sr = chunks[0].sample_rate
sw = chunks[0].sample_width
sc = chunks[0].sample_channels
print(f"Format: {sr}Hz, {sw*8}-bit, {sc} channel(s)")

# 拼接到 WAV
with wave.open(output_path, "wb") as wf:
    wf.setnchannels(sc)
    wf.setsampwidth(sw)
    wf.setframerate(sr)
    for chunk in chunks:
        wf.writeframes(chunk.audio_int16_bytes)

import os
size = os.path.getsize(output_path)
print(f"TTS OK: {size} bytes -> {output_path}")
