#!/usr/bin/env python3
"""快速测试全链路：ASR → LLM → TTS"""
import subprocess, re, json, time, requests, os

ASR_DIR = "/root/voice/asr"

# Step 1: ASR
print("=" * 50)
print("STEP 1: ASR 测试")
print("=" * 50)
env = os.environ.copy()
env["LD_LIBRARY_PATH"] = f"{ASR_DIR}:{env.get('LD_LIBRARY_PATH', '')}"

ret = subprocess.run(
    [f"{ASR_DIR}/rknn_zipformer_demo",
     f"{ASR_DIR}/model/encoder-epoch-99-avg-1.rknn",
     f"{ASR_DIR}/model/decoder-epoch-99-avg-1.rknn",
     f"{ASR_DIR}/model/joiner-epoch-99-avg-1.rknn",
     f"{ASR_DIR}/test.wav"],
    capture_output=True, timeout=60, env=env)

output = ret.stdout.decode(errors='ignore')
match = re.search(r"Zipformer output:\s*(.+?)$", output, re.MULTILINE)
asr_text = match.group(1).strip() if match else ""
print(f"ASR 结果: [{asr_text}]")
print()

# Step 2: LLM
print("=" * 50)
print("STEP 2: LLM API 测试")
print("=" * 50)
r = requests.post("http://localhost:8080/v1/chat/completions", json={
    "model": "qwen_z_W8A8_RK3576",
    "messages": [{"role": "user", "content": f"用户说：{asr_text}，请用简洁的中文回答"}],
    "temperature": 0.7,
    "max_tokens": 256
}, timeout=120)
llm_reply = r.json()["choices"][0]["message"]["content"]
print(f"LLM 回复: [{llm_reply}]")
print()

# Step 3: TTS
print("=" * 50)
print("STEP 3: TTS 测试")
print("=" * 50)
tts_text = "你好，我是你的语音助手。"
subprocess.run(["espeak-ng", "-v", "zh", "-s", "160", "-w", "/tmp/tts_test.wav", tts_text],
               capture_output=True, timeout=30)
print(f"TTS 生成: /tmp/tts_test.wav ({os.path.getsize('/tmp/tts_test.wav')} bytes)")
print()

print("=" * 50)
print("全链路测试完成!")
print("=" * 50)
