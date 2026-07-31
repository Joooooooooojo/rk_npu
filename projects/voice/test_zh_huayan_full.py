#!/usr/bin/env python3
"""全面测试 zh_CN-huayan 中文模型（含英文混合）"""
import wave, io, os
from piper import PiperVoice

v = PiperVoice.load(
    "/root/voice/tts/models/zh_CN-huayan-medium.cpu.opt.onnx",
    config_path="/root/voice/tts/models/zh_CN-huayan-medium.onnx.json",
    use_cuda=False
)
print("Model loaded OK")

tests = [
    ("zh_only", "\u5927\u5bb6\u597d\uff0c\u6b22\u8fce\u4f7f\u7528\u8bed\u97f3\u52a9\u624b\u3002\u4eca\u5929\u5929\u6c14\u4e0d\u9519\u3002", 1.15),
    ("zh_en_mixed", "\u5927\u5bb6\u597d\uff0c\u6b22\u8fce\u4f7f\u7528\u8bed\u97f3\u52a9\u624b\u3002This is a voice assistant\u3002\u4eca\u5929\u65e5\u671f\u662f2025\u5e747\u670830\u65e5\u3002", 1.15),
    ("speed_10", "\u8fd9\u4e2a\u901f\u5ea6\u662f1.0", 1.0),
    ("speed_115", "\u8fd9\u4e2a\u901f\u5ea6\u662f1.15", 1.15),
]

for label, text, scale in tests:
    print(f"\n--- {label} (length_scale={scale}) ---")
    print(f"  Text: {text[:60]}")
    out = f"/tmp/tts_zh_{label}.wav"

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        v.synthesize(text, wf, length_scale=scale)
    buf.seek(0)
    with wave.open(buf) as wf:
        data = wf.readframes(wf.getnframes())
    duration = len(data) / 22050 / 2
    print(f"  Data: {len(data)} bytes ({duration:.1f}s)")

    with wave.open(out, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(22050)
        wf.writeframes(data)
    size = os.path.getsize(out)
    print(f"  Saved: {size} bytes -> {out}")

print("\nDone!")
print("Play:")
print("  aplay -D plughw:1,0 /tmp/tts_zh_zh_only.wav")
print("  aplay -D plughw:1,0 /tmp/tts_zh_zh_en_mixed.wav")
print("  aplay -D plughw:1,0 /tmp/tts_zh_speed_10.wav")
print("  aplay -D plughw:1,0 /tmp/tts_zh_speed_115.wav")
