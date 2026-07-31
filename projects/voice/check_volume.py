#!/usr/bin/env python3
"""检查 WAV 文件音量水平和播放测试"""
import struct, sys, os, subprocess

last_path = None
# 检查文件音量
for path in sys.argv[1:] if len(sys.argv) > 1 else ["/tmp/tts_output.wav"]:
    last_path = path
    if not os.path.exists(path):
        print(f"SKIP: {path} not found")
        continue
    with open(path, "rb") as f:
        data = f.read()
    raw = data[44:]  # skip WAV header
    samples = struct.unpack("<" + "h" * (len(raw)//2), raw)
    peak = max(abs(s) for s in samples)
    avg = sum(abs(s) for s in samples) / len(samples)
    zero_pct = sum(1 for s in samples if abs(s) < 100) / len(samples) * 100
    print(f"{path}:")
    print(f"  Size: {len(data)} bytes")
    print(f"  Samples: {len(samples)}")
    print(f"  Peak: {peak}")
    print(f"  Avg abs: {avg:.0f}")
    print(f"  Silence: {zero_pct:.1f}%")
    print(f"  Volume: {'LOW' if peak < 5000 else 'OK' if peak < 20000 else 'GOOD'}")

# 播放
if last_path and os.path.exists(last_path):
    print("\n--- Playing ---")
    ret = subprocess.run(["aplay", "-D", "plughw:1,0", last_path], capture_output=True, timeout=10)
    print(ret.stdout.decode(errors='ignore'))
    if ret.returncode != 0:
        err = ret.stderr.decode(errors='ignore')
        print(f"aplay error: {err[:200]}")
    else:
        print("aplay OK")
