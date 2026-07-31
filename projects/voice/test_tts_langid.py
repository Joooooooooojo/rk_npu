#!/usr/bin/env python3
"""测试 tsukuyomi-chan 语言 ID 参数"""
import os, sys, io, wave
from piper import PiperVoice

MODEL = "/root/voice/tts/models/tsukuyomi-chan-6lang.onnx"
CONFIG = "/root/voice/tts/models/config.json"

LANG_IDS = {"ja": 0, "en": 1, "zh": 2}

print("Loading model...")
voice = PiperVoice.load(MODEL, config_path=CONFIG, use_cuda=False)
print("Model loaded OK\n")

tests = [
    ("zh_only_lang_id_2", "大家好，欢迎使用语音助手。今天天气不错。", 2, 1.15),
    ("en_only_lang_id_1", "Hello, welcome to the voice assistant. Have a nice day.", 1, 1.10),
    ("zh_only_no_lang_id", "大家好，欢迎使用语音助手。", None, 1.15),
    ("en_short", "Hello everyone,", 1, 1.10),
]

for label, text, lang_id, scale in tests:
    print(f"--- {label} ---")
    print(f"  Text: {text[:60]}")
    out = f"/tmp/tts_test_{label}.wav"
    buf = io.BytesIO()
    kwargs = {"length_scale": scale}
    if lang_id is not None:
        kwargs["language_id"] = lang_id
        print(f"  language_id={lang_id}")
    else:
        print(f"  language_id=default (None)")
    try:
        with wave.open(buf, "wb") as wf:
            voice.synthesize(text, wf, **kwargs)
        buf.seek(0)
        with wave.open(buf) as wf:
            data = wf.readframes(wf.getnframes())
        with wave.open(out, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(22050)
            wf.writeframes(data)
        print(f"  Output: {os.path.getsize(out)} bytes -> {out}")
    except Exception as e:
        print(f"  ERROR: {e}")
    print()

print("Done!")
print("Play: aplay -D plughw:1,0 /tmp/tts_test_zh_only_lang_id_2.wav")
