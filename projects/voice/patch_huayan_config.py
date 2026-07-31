#!/usr/bin/env python3
"""修改 zh_CN-huayan 配置的 phoneme_type"""
import json

path = "/root/voice/tts/models/zh_CN-huayan-medium.onnx.json"
with open(path) as f:
    cfg = json.load(f)

print("Original phoneme_type:", cfg.get("phoneme_type"))
cfg["phoneme_type"] = "multilingual"

with open(path, "w") as f:
    json.dump(cfg, f, indent=2)

print("Updated phoneme_type -> multilingual")
print("Keys:", list(cfg.keys()))
print("num_symbols:", cfg.get("num_symbols"))
print("num_speakers:", cfg.get("num_speakers"))
print("num_languages:", cfg.get("num_languages"))
