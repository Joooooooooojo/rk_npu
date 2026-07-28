# RKLLM-Server Flask 部署手册

## 概述

本手册指导您将 RKLLM-Server（Flask 版本）部署到 RK3576 开发板上，提供 OpenAI 兼容的 HTTP API 接口。

部署完成后，可从 PC 端通过 HTTP 请求与板端 LLM 模型进行对话，支持流式和非流式输出。

***

## 架构说明

```
PC端 (Python/任意HTTP客户端)
    │
    │  HTTP POST /v1/chat/completions
    ▼
RK3576 开发板 (Flask Server :8080)
    │
    │  ctypes 调用 librkllmrt.so
    ▼
RKLLM 模型推理 (NPU加速)
```

| 组件 | 说明 |
|------|------|
| `flask_server.py` | Flask Web 服务，提供 OpenAI 兼容 API |
| `librkllmrt.so` | RKLLM 运行时动态库，通过 ctypes 被 Python 调用 |
| `fix_freq_rk3576.sh` | 固定 CPU/GPU/NPU/DDR 频率，确保推理性能稳定 |

***

## 板端环境信息

| 项目 | 值 |
|------|-----|
| 开发板 | RK3576 |
| 系统 | Debian Bookworm (Linux 6.1.84, aarch64) |
| Python | 3.11.2 |
| SSH | `ssh root@200.200.200.192`，密码：`rk3576` |
| 工作目录 | `/root/voice/` |
| 模型文件 | `/root/voice/deploy_package_1.5b/Qwen2.5-1.5B-Instruct_W8A8_RK3576.rkllm` |

***

## 部署步骤

### 步骤 1：安装板端依赖

```bash
# SSH 登录开发板
ssh root@200.200.200.192
# 密码: rk3576

# 安装 pip3
apt update && apt install python3-pip -y

# 安装 Flask 及相关依赖
pip3 install flask Werkzeug requests -i https://pypi.tuna.tsinghua.edu.cn/simple --break-system-packages
```

> **注意**：Debian 12 (Bookworm) 使用 PEP 668 管理 Python 环境，需要加 `--break-system-packages` 参数才能通过 pip 安装系统级包。

***

### 步骤 2：上传服务文件

在 **PC 端**执行：

```bash
# 准备部署目录
mkdir -p ~/RK-AI/projects/deploy/rkllm_server/lib

# 复制服务端文件
cp ~/RK-AI/rknn-llm/examples/rkllm_server_demo/rkllm_server/flask_server.py \
   ~/RK-AI/projects/deploy/rkllm_server/

# 复制运行时库
cp ~/RK-AI/rknn-llm/rkllm-runtime/Linux/librkllm_api/aarch64/librkllmrt.so \
   ~/RK-AI/projects/deploy/rkllm_server/lib/

# 复制频率固定脚本
cp ~/RK-AI/rknn-llm/scripts/fix_freq_rk3576.sh \
   ~/RK-AI/projects/deploy/rkllm_server/

# 通过 scp 上传到板端
scp -r ~/RK-AI/projects/deploy/rkllm_server root@200.200.200.192:/root/voice/
```

上传后的板端目录结构：

```
/root/voice/rkllm_server/
├── flask_server.py          # Flask 服务端主程序
├── fix_freq_rk3576.sh       # 频率固定脚本
└── lib/
    └── librkllmrt.so        # RKLLM 运行时库
```

***

### 步骤 3：启动服务

```bash
# SSH 登录开发板
ssh root@200.200.200.192

# 进入服务目录
cd /root/voice/rkllm_server

# 固定硬件频率（提升推理性能）
bash fix_freq_rk3576.sh

# 启动 Flask Server
python3 flask_server.py \
    --rkllm_model_path /root/voice/deploy_package_1.5b/Qwen2.5-1.5B-Instruct_W8A8_RK3576.rkllm \
    --target_platform rk3576
```

启动成功输出：

```
=========init....===========
I rkllm: rkllm-runtime version: 1.3.0, rknpu driver version: 0.9.8, platform: RK3576
I rkllm: loading rkllm model from /root/voice/deploy_package_1.5b/Qwen2.5-1.5B-Instruct_W8A8_RK3576.rkllm

rkllm init success!

Model name: Qwen2.5-1.5B-Instruct_W8A8_RK3576
==============================
 * Running on http://0.0.0.0:8080
```

***

## API 使用指南

### 接口列表

| 接口 | 方法 | 说明 |
|------|------|------|
| `/v1/models` | GET | 列出可用模型 |
| `/v1/chat/completions` | POST | 对话补全（支持流式/非流式） |

### 测试：列出模型

```bash
curl http://200.200.200.192:8080/v1/models
```

### 测试：非流式对话

```bash
curl http://200.200.200.192:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "rkllm",
    "messages": [{"role": "user", "content": "你好，请用一句话介绍自己"}],
    "stream": false,
    "max_tokens": 256
  }'
```

### 测试：流式对话

```bash
curl http://200.200.200.192:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "rkllm",
    "messages": [{"role": "user", "content": "你好"}],
    "stream": true
  }'
```

### PC 端 Python 客户端

```python
import requests
import json

server_url = "http://200.200.200.192:8080/v1/chat/completions"

data = {
    "model": "rkllm",
    "messages": [{"role": "user", "content": "你好"}],
    "stream": False,
    "max_tokens": 256,
}

headers = {"Content-Type": "application/json"}
resp = requests.post(server_url, json=data, headers=headers)
result = resp.json()
print(result["choices"][0]["message"]["content"])
```

### 请求参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `model` | string | `"rkllm"` | 模型标识 |
| `messages` | array | 必填 | 消息列表 |
| `stream` | bool | `false` | 是否流式输出 |
| `temperature` | float | `0.8` | 采样温度 |
| `top_p` | float | `0.9` | 核采样阈值 |
| `top_k` | int | `1` | Top-K 采样 |
| `max_tokens` | int | `4096` | 最大生成 token 数 |
| `repeat_penalty` | float | `1.1` | 重复惩罚 |

***

## 停止服务

在板端终端按 `Ctrl+C` 即可优雅停止服务，会自动释放 RKLLM 模型资源。

***

## 常见问题

### Q1: pip3 安装失败 "externally-managed-environment"

Debian 12 的 PEP 668 限制，加 `--break-system-packages` 参数即可：

```bash
pip3 install flask --break-system-packages
```

### Q2: 服务启动报 "rkllm init failed"

检查模型路径是否正确，以及 `librkllmrt.so` 是否在 `lib/` 目录下。

### Q3: 推理速度慢

确保启动服务前先执行 `bash fix_freq_rk3576.sh` 固定硬件频率。

***

**文档版本**: v1.0
**创建日期**: 2026-07-22
