#!/usr/bin/env python3
"""
语音助手中控脚本 - ASR + LLM + TTS 全链路
在 RK3576 上运行，需要：
  - ASR: /root/voice/asr/rknn_zipformer_demo
  - LLM: http://localhost:8080 (RKLLM-Server)
  - TTS: piper GPL fork + zh_CN-huayan (espeak 中文)
"""

import os
import re
import time
import json
import wave
import subprocess
import requests
from piper import PiperVoice

# ============================================================
# 配置
# ============================================================
ASR_DIR = "/root/voice/asr"
LLM_API_URL = "http://localhost:8080/v1/chat/completions"
LLM_MODEL = "qwen_z_W8A8_RK3576"
TT_DIR = "/root/voice/tts"
RECORD_SECONDS = 5
RECORD_SAMPLE_RATE = 16000

# TTS 模型（zh_CN-huayan，espeak 中文）
TTS_MODEL_PATH = os.path.join(TT_DIR, "models/zh_CN-huayan-medium.cpu.opt.onnx")
TTS_CONFIG_PATH = os.path.join(TT_DIR, "models/zh_CN-huayan-medium.onnx.json")

# 语速（1.0=正常，推荐 1.1~1.2 更自然）
LENGTH_SCALE = 1.15

# 系统提示
SYSTEM_PROMPT = "你是一个语音助手，请用简洁的中文回答用户的问题。"


def log(msg):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def wait_llm_server(timeout=60):
    start = time.time()
    while time.time() - start < timeout:
        try:
            r = requests.get("http://localhost:8080/v1/models", timeout=2)
            if r.status_code == 200:
                log("LLM Server 就绪")
                return True
        except:
            pass
        time.sleep(1)
    log("LLM Server 启动超时！")
    return False


# 音频设备：USB Speakerphone (card 0)
AUDIO_DEVICE = "plughw:0,0"

def record_audio(output_path, duration=5):
    cmd = [
        "arecord", "-D", AUDIO_DEVICE,
        "-r", str(RECORD_SAMPLE_RATE),
        "-c", "1", "-f", "S16_LE",
        "-d", str(duration), output_path
    ]
    log(f"录音中（{duration}秒）...")
    ret = subprocess.run(cmd, capture_output=True, timeout=duration+5)
    if ret.returncode != 0:
        log(f"录音失败: {ret.stderr.decode(errors='ignore')}")
        return False
    log(f"录音完成: {output_path}")
    return True


def run_asr(wav_path):
    encoder = os.path.join(ASR_DIR, "model/encoder-epoch-99-avg-1.rknn")
    decoder = os.path.join(ASR_DIR, "model/decoder-epoch-99-avg-1.rknn")
    joiner = os.path.join(ASR_DIR, "model/joiner-epoch-99-avg-1.rknn")
    binary = os.path.join(ASR_DIR, "rknn_zipformer_demo")

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{ASR_DIR}:{env.get('LD_LIBRARY_PATH', '')}"

    cmd = [binary, encoder, decoder, joiner, wav_path]
    log("ASR 推理中...")
    start = time.time()
    ret = subprocess.run(cmd, capture_output=True, timeout=60, env=env, cwd=ASR_DIR)
    elapsed = time.time() - start

    output = ret.stdout.decode(errors='ignore')
    error = ret.stderr.decode(errors='ignore')

    if ret.returncode != 0:
        log(f"ASR 失败 (exit={ret.returncode})")
        log(error[:200])
        return ""

    match = re.search(r"Zipformer output:\s*(.+?)$", output, re.MULTILINE)
    if match:
        text = match.group(1).strip()
        log(f"ASR 识别结果 ({elapsed:.1f}s): [{text}]")
        return text

    log("ASR 未识别到文本")
    return ""


def call_llm(text):
    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text}
        ],
        "temperature": 0.7,
        "max_tokens": 512,
        "stream": False
    }

    log("LLM 推理中...")
    start = time.time()
    try:
        r = requests.post(LLM_API_URL, json=payload, timeout=120)
        elapsed = time.time() - start
        if r.status_code == 200:
            data = r.json()
            content = data["choices"][0]["message"]["content"]
            log(f"LLM 回复 ({elapsed:.1f}s): [{content[:80]}...]")
            return content
        else:
            log(f"LLM API 错误: {r.status_code}")
            return ""
    except Exception as e:
        log(f"LLM API 异常: {e}")
        return ""


# ============================================================
# TTS - zh_CN-huayan（中文男声，espeak 音素）
# ============================================================

def load_tts_model():
    if not hasattr(load_tts_model, "_voice"):
        log("加载 TTS 模型 (zh_CN-huayan)...")
        try:
            load_tts_model._voice = PiperVoice.load(
                TTS_MODEL_PATH, config_path=TTS_CONFIG_PATH, use_cuda=False)
            log("TTS 模型就绪")
        except Exception as e:
            log(f"TTS 模型加载失败: {e}")
            load_tts_model._voice = None
    return load_tts_model._voice


def run_tts(text, play=True):
    if not text.strip():
        return

    log(f"回复: {text}")

    voice = load_tts_model()
    if voice is None:
        log("TTS 模型未加载，跳过语音合成")
        return

    wav_path = "/tmp/tts_output.wav"
    log("TTS 合成中...")
    try:
        with wave.open(wav_path, "wb") as wf:
            voice.synthesize(text, wf, length_scale=LENGTH_SCALE)
    except Exception as e:
        log(f"TTS 合成失败: {e}")
        return

    size = os.path.getsize(wav_path)
    log(f"TTS 合成完成 ({size} bytes)")

    if play:
        log("TTS 播放中...")
        # USB Speakerphone 仅支持 48kHz 双声道：
        #   1) vol 2.5 放大音量（设备自身音量低，不放大听不见）
        #   2) -r 48000 -c 2 重采样为 48kHz 立体声
        resampled = "/tmp/tts_output_48k.wav"
        ret = subprocess.run(
            ["sox", wav_path, "-r", "48000", "-c", "2", resampled, "vol", "2.5"],
            capture_output=True, timeout=10
        )
        if ret.returncode == 0:
            log("放大音量并转为 48kHz stereo，开始播放...")
            subprocess.run(["aplay", "-D", AUDIO_DEVICE, resampled],
                           capture_output=True, timeout=30)
        else:
            log(f"重采样失败: {ret.stderr.decode(errors='ignore')[:100]}")
            subprocess.run(["aplay", "-D", AUDIO_DEVICE, wav_path],
                           capture_output=True, timeout=30)


# ============================================================
# 音频初始化
# ============================================================

def init_audio():
    subprocess.run(["amixer", "-c0", "set", "PCM", "255"],
                   capture_output=True, timeout=5)
    log("音频设备已初始化（PCM 100%）")


# ============================================================
# LLM 内存管理
# ============================================================

def cleanup_llm():
    log("停止 LLM Server 释放内存...")
    subprocess.run(["pkill", "-f", "flask_server.py"], capture_output=True)
    time.sleep(2)


def start_llm():
    log("启动 LLM Server...")
    script = "/root/voice/scripts/start_rkllm_server.sh"
    subprocess.Popen(
        f"nohup bash {script} > /root/voice/logs/startup.log 2>&1 &",
        shell=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )
    time.sleep(3)
    return wait_llm_server()


def run_asr_with_mem_management(wav_path):
    text = run_asr(wav_path)
    if text:
        return text

    log("ASR 可能内存不足，停止 LLM Server 重试...")
    cleanup_llm()
    text = run_asr(wav_path)
    start_llm()
    return text


# ============================================================
# 主循环
# ============================================================

def main_loop():
    log("=" * 50)
    log("语音助手启动")
    log("=" * 50)

    init_audio()

    if not start_llm():
        log("LLM Server 启动失败，退出")
        return

    log("按 Ctrl+C 退出\n")

    try:
        while True:
            log("--- 新一轮对话 ---\n")

            wav_path = "/tmp/voice_input.wav"
            if not record_audio(wav_path, RECORD_SECONDS):
                time.sleep(1)
                continue

            text = run_asr_with_mem_management(wav_path)
            if not text:
                log("未检测到语音，继续监听\n")
                continue

            reply = call_llm(text)
            if not reply:
                log("LLM 回复为空\n")
                continue

            run_tts(reply, play=True)
            log("")

    except KeyboardInterrupt:
        log("\n用户中断")
    finally:
        cleanup_llm()
        log("语音助手已停止")


if __name__ == "__main__":
    main_loop()
