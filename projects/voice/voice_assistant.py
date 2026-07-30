#!/usr/bin/env python3
"""
语音助手中控脚本 - ASR + LLM + TTS 全链路
在 RK3576 上运行，需要：
  - ASR: /root/voice/asr/rknn_zipformer_demo
  - LLM: http://localhost:8080 (RKLLM-Server)
  - TTS: espeak-ng + aplay
"""

import os
import sys
import time
import json
import subprocess
import tempfile
import requests
import signal
import re
import threading
import queue

# ============================================================
# 配置
# ============================================================
ASR_DIR = "/root/voice/asr"
LLM_API_URL = "http://localhost:8080/v1/chat/completions"
LLM_MODEL = "qwen_z_W8A8_RK3576"
TTS_VOICE = "zh"  # espeak-ng 中文语音
RECORD_SECONDS = 5        # 每次录音时长
RECORD_SAMPLE_RATE = 16000
SILENCE_TIMEOUT = 3.0     # 静音超时（秒）

# 系统提示
SYSTEM_PROMPT = "你是一个语音助手，请用简洁的中文回答用户的问题。"

# ============================================================
# 工具函数
# ============================================================

def log(msg):
    """带时间戳的日志"""
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def wait_llm_server(timeout=60):
    """等待 LLM Server 就绪"""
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


def record_audio(output_path, duration=5):
    """录音，保存为 WAV 文件（16kHz, 16bit, mono）"""
    cmd = [
        "arecord",
        "-r", str(RECORD_SAMPLE_RATE),
        "-c", "1",
        "-f", "S16_LE",
        "-d", str(duration),
        output_path
    ]
    log(f"录音中（{duration}秒）...")
    ret = subprocess.run(cmd, capture_output=True, timeout=duration+5)
    if ret.returncode != 0:
        log(f"录音失败: {ret.stderr.decode(errors='ignore')}")
        return False
    log(f"录音完成: {output_path}")
    return True


def run_asr(wav_path):
    """运行 ASR 识别，返回识别文本"""
    encoder = os.path.join(ASR_DIR, "model/encoder-epoch-99-avg-1.rknn")
    decoder = os.path.join(ASR_DIR, "model/decoder-epoch-99-avg-1.rknn")
    joiner = os.path.join(ASR_DIR, "model/joiner-epoch-99-avg-1.rknn")
    binary = os.path.join(ASR_DIR, "rknn_zipformer_demo")

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{ASR_DIR}:{env.get('LD_LIBRARY_PATH', '')}"

    cmd = [binary, encoder, decoder, joiner, wav_path]
    log("ASR 推理中...")
    start = time.time()
    ret = subprocess.run(cmd, capture_output=True, timeout=60, env=env)
    elapsed = time.time() - start

    output = ret.stdout.decode(errors='ignore')
    error = ret.stderr.decode(errors='ignore')

    if ret.returncode != 0:
        log(f"ASR 失败 (exit={ret.returncode})")
        log(error[:200])
        return ""

    # 从输出中提取 "Zipformer output: xxx"
    match = re.search(r"Zipformer output:\s*(.+?)$", output, re.MULTILINE)
    if match:
        text = match.group(1).strip()
        log(f"ASR 识别结果 ({elapsed:.1f}s): [{text}]")
        return text

    log("ASR 未识别到文本")
    return ""


def call_llm(text):
    """调用 LLM API，返回回复文本"""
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


def run_tts(text, play=True):
    """TTS 语音合成并播放"""
    if not text.strip():
        return

    # 保存为临时 WAV 文件
    wav_path = "/tmp/tts_output.wav"
    cmd = [
        "espeak-ng",
        "-v", TTS_VOICE,
        "-s", "160",     # 语速
        "-p", "50",      # 音调
        "-w", wav_path,
        text
    ]

    log("TTS 合成中...")
    ret = subprocess.run(cmd, capture_output=True, timeout=30)
    if ret.returncode != 0:
        log(f"TTS 合成失败: {ret.stderr.decode(errors='ignore')}")
        return

    log(f"TTS 播放中...")
    if play:
        subprocess.run(["aplay", wav_path], capture_output=True, timeout=30)


def cleanup_llm():
    """停止 LLM Server 以释放内存供 ASR 使用"""
    log("停止 LLM Server 释放内存...")
    subprocess.run(["pkill", "-f", "flask_server.py"], capture_output=True)
    time.sleep(2)


def start_llm():
    """启动 LLM Server"""
    log("启动 LLM Server...")
    script = "/root/voice/scripts/start_rkllm_server.sh"
    # 使用 nohup 后台启动（需 shell=True 支持重定向）
    subprocess.Popen(
        f"nohup bash {script} > /root/voice/logs/startup.log 2>&1 &",
        shell=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )
    time.sleep(3)
    return wait_llm_server()


# ============================================================
# ASR 内存管理模式
# ============================================================

# 由于 LLM 和 ASR 不能同时运行（内存不足），采用：
# 默认模式：LLM Server 常驻，ASR 单独运行时停止 LLM
# 但更好的做法：保持 LLM 运行，ASR 运行后自动退出释放内存

def run_asr_with_mem_management(wav_path):
    """运行 ASR，自动管理 LLM Server 内存"""
    # 先尝试不停止 LLM 直接跑 ASR（如果内存够）
    text = run_asr(wav_path)

    if text:
        return text

    # ASR 失败（可能是 OOM），停止 LLM 再试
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

    # 启动 LLM Server
    if not start_llm():
        log("LLM Server 启动失败，退出")
        return

    log("按 Ctrl+C 退出\n")

    try:
        while True:
            log("--- 新一轮对话 ---\n")

            # Step 1: 录音
            wav_path = "/tmp/voice_input.wav"
            if not record_audio(wav_path, RECORD_SECONDS):
                time.sleep(1)
                continue

            # Step 2: ASR
            text = run_asr_with_mem_management(wav_path)
            if not text:
                log("未检测到语音，继续监听\n")
                continue

            # Step 3: LLM（此时 LLM 已重启就绪）
            reply = call_llm(text)
            if not reply:
                log("LLM 回复为空\n")
                continue

            # Step 4: TTS
            run_tts(reply, play=True)
            log("")

    except KeyboardInterrupt:
        log("\n用户中断")
    finally:
        cleanup_llm()
        log("语音助手已停止")


if __name__ == "__main__":
    main_loop()
