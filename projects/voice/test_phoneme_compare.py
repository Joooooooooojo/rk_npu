#!/usr/bin/env python3
"""对比不同音素序列喂给 huayan 模型的合成效果"""
import json
import wave
import io
import os
from piper import PiperVoice
from piper.phonemize_espeak import EspeakPhonemizer

MODEL = "/root/voice/tts/models/zh_CN-huayan-medium.cpu.opt.onnx"
CONFIG = "/root/voice/tts/models/zh_CN-huayan-medium.onnx.json"

with open(CONFIG) as f:
    cfg = json.load(f)
pid_map = cfg["phoneme_id_map"]

# 1. espeakbridge 原始输出
ep = EspeakPhonemizer()
raw = ep.phonemize(voice="cmn", text="大家好")
print("espeakbridge raw:", raw)

def phonemes_to_ids(phonemes, pid_map):
    """把音素序列转成 id（模拟 piper 内部，去掉不在映射里的）"""
    ids = []
    for p in phonemes:
        if p in pid_map:
            ids.append(pid_map[p][0])
    return ids

flat = raw[0]
print("flat:", flat)
print("all in map:", all(p in pid_map for p in flat))
print("ids:", phonemes_to_ids(flat, pid_map))
