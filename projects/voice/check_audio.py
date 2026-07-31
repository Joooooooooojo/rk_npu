#!/usr/bin/env python3
"""检查录音文件的音频水平"""
import struct, sys

for name in sys.argv[1:] if len(sys.argv) > 1 else ["/tmp/test_hw.wav"]:
    try:
        with open(name, "rb") as f:
            data = f.read()
        
        # 跳过 WAV header (44 bytes RIFF)
        raw = data[44:]
        samples = struct.unpack("<" + "h" * (len(raw) // 2), raw[:min(len(raw), 200000)])
        
        peak = max(abs(s) for s in samples)
        avg = sum(abs(s) for s in samples) / len(samples)
        zero_pct = sum(1 for s in samples if abs(s) < 100) / len(samples) * 100
        
        print(f"{name}:")
        print(f"  Samples: {len(samples)}")
        print(f"  Peak: {peak}")
        print(f"  Avg abs: {avg:.0f}")
        print(f"  Silence (<100): {zero_pct:.1f}%")
        print(f"  First 20: {samples[:20]}")
        
        if peak < 500:
            print(f"  [WARN] Very low volume! Peak={peak}")
        elif peak < 5000:
            print(f"  [INFO] Low-mid volume, peak={peak}")
        else:
            print(f"  [OK] Good volume, peak={peak}")
    except Exception as e:
        print(f"{name}: ERROR - {e}")
