#!/usr/bin/env python3
"""测试 zh_CN-huayan 中文模型"""
import wave, io, os
from piper import PiperVoice

v = PiperVoice.load(
    "/root/voice/tts/models/zh_CN-huayan-medium.cpu.opt.onnx",
    config_path="/root/voice/tts/models/zh_CN-huayan-medium.onnx.json",
    use_cuda=False
)
print("Model loaded OK")

buf = io.BytesIO()
with wave.open(buf, "wb") as wf:
    v.synthesize("大家好，欢迎使用语音助手。", wf, length_scale=1.15)
buf.seek(0)
with wave.open(buf) as wf:
    data = wf.readframes(wf.getnframes())
print(f"Synthesized OK: {len(data)} bytes")

with wave.open("/tmp/tts_zh_test.wav", "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(22050)
    wf.writeframes(data)
print(f"Saved: {os.path.getsize('/tmp/tts_zh_test.wav')} bytes")
