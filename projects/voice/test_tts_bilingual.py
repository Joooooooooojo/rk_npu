#!/usr/bin/env python3
"""测试中英文双模型 TTS"""
import os, time, wave, io
from piper import PiperVoice

ZH_MODEL = "/root/voice/tts/models/zh_CN-huayan-medium.onnx"
ZH_CFG = "/root/voice/tts/models/zh_CN-huayan-medium.onnx.json"
EN_MODEL = "/root/voice/tts/models/en_US-lessac-medium.onnx"
EN_CFG = "/root/voice/tts/models/en_US-lessac-medium.onnx.json"

print("Loading Chinese model...")
zh = PiperVoice.load(ZH_MODEL, config_path=ZH_CFG, use_cuda=False)
print("Loading English model...")
en = PiperVoice.load(EN_MODEL, config_path=EN_CFG, use_cuda=False)


def split_lang(text):
    segments = []
    i = 0
    while i < len(text):
        ch = text[i]
        if '\u4e00' <= ch <= '\u9fff' or '\u3000' <= ch <= '\u303f' or '\uff00' <= ch <= '\uffef':
            j = i
            while j < len(text) and ('\u4e00' <= text[j] <= '\u9fff' or
                                      '\u3000' <= text[j] <= '\u303f' or
                                      '\uff00' <= text[j] <= '\uffef'):
                j += 1
            segments.append(('zh', text[i:j]))
            i = j
        elif ch.isalpha() or ch.isdigit() or ch in " \t.,!?;:'\"-()/@#$%^&*+=<>[]{}~`":
            j = i
            while j < len(text) and (text[j].isalpha() or text[j].isdigit() or
                                      text[j] in " \t.,!?;:'\"-()/@#$%^&*+=<>[]{}~`"):
                j += 1
            seg = text[i:j].strip()
            if seg:
                segments.append(('en', seg))
            i = j
        else:
            i += 1
    return segments


tests = [
    ("zh_only", "大家好，欢迎使用语音助手，今天天气不错。", 1.15),
    ("en_only", "Hello, welcome to the voice assistant.", 1.10),
    ("mixed", "大家好，Welcome to the voice assistant。今天是2025年7月30日。", 1.15),
]

for label, text, scale in tests:
    print(f"\n--- {label} ---")
    print(f"Text: {text[:60]}")
    out = f"/tmp/tts_test_{label}.wav"

    segments = split_lang(text)
    chunks = []
    for lang, seg in segments:
        print(f"  [{lang}] {seg[:40]}")
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            if lang == 'zh':
                zh.synthesize(seg, wf, length_scale=scale)
            else:
                en.synthesize(seg, wf, length_scale=1.10)
        buf.seek(0)
        with wave.open(buf) as wf:
            chunks.append(wf.readframes(wf.getnframes()))

    all_data = b''.join(chunks)
    with wave.open(out, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(22050)
        wf.writeframes(all_data)

    size = os.path.getsize(out)
    print(f"Output: {size} bytes -> {out}")

print("\nDone! Play: aplay -D plughw:1,0 /tmp/tts_test_mixed.wav")
