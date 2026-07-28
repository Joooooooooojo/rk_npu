# RKNN-LLM 技术说明

## 一、RKNN-LLM 是什么

RKNN-LLM 是 Rockchip 提供的 AI 模型部署工具栈，用于将训练好的 AI 模型快速部署到 Rockchip 芯片（如 RK3588、RK3576 等）上运行。

### 核心组件

```
┌─────────────────────────────────────────────────────────┐
│                    用户训练的模型                         │
│         (PyTorch / TensorFlow / ONNX / HuggingFace)     │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│              RKLLM-Toolkit（PC 端工具）                   │
│  - 模型格式转换（PyTorch/ONNX → RKLLM）                  │
│  - 模型量化（FP16 → INT8/INT4）                          │
│  - 模型优化（算子融合、内存优化）                          │
└────────────────────┬────────────────────────────────────┘
                     │
                     │ 导出 .rkllm 模型文件
                     ▼
┌─────────────────────────────────────────────────────────┐
│           RKLLM Runtime（开发板端运行时）                  │
│  - 加载 .rkllm 模型                                      │
│  - 调用 NPU 进行推理                                     │
│  - 提供 C/C++ API                                        │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│              RKNPU 内核驱动                                │
│  - 与 NPU 硬件交互                                        │
│  - 已开源（Rockchip 内核代码）                             │
└─────────────────────────────────────────────────────────┘
```

### 支持的平台

- **RK3588 系列**（8 核 CPU + 6 TOPS NPU）
- **RK3576 系列**（8 核 CPU + 6 TOPS NPU）
- **RK3562 系列**
- **RV1126B 系列**

### 支持的模型类型

#### LLM 大语言模型
- LLAMA / TinyLLAMA
- Qwen2 / Qwen2.5 / Qwen3 / Qwen3.5
- Phi2 / Phi3
- ChatGLM3-6B
- Gemma2 / Gemma3 / Gemma3n / Gemma4
- InternLM2
- MiniCPM3 / MiniCPM4
- TeleChat2
- DeepSeek-R1-Distill
- RWKV7

#### 多模态模型（视觉 + 语言）
- Qwen2-VL / Qwen3-VL
- MiniCPM-V-2_6
- Janus-Pro-1B
- InternVL2-1B / InternVL3-1B
- SmolVLM
- DeepSeekOCR

#### 语音识别模型（通过 RKNN-Toolkit2）
- Whisper
- Zipformer（当前项目使用）

---

## 二、RKNN-LLM 与 RKNN-Toolkit2 的区别

### RKNN-LLM（专注大语言模型）

**用途**：专门用于 LLM 大语言模型的转换和部署

**特点**：
- 针对 Transformer 架构优化
- 支持 KV Cache 管理
- 支持流式生成（token-by-token）
- 支持多轮对话
- 提供完整的推理引擎（包含 tokenizer）

**模型格式**：`.rkllm`

**典型应用**：
- 智能对话助手
- 文本生成
- 代码生成
- 多模态理解（图文问答）

### RKNN-Toolkit2（通用 AI 模型）

**用途**：用于通用 AI 模型的转换和部署（CNN、RNN、Transformer 等）

**特点**：
- 支持更广泛的模型架构
- 支持图像分类、目标检测、语音识别等
- 提供 Python/C/C++ API
- 需要用户自己处理前后处理逻辑

**模型格式**：`.rknn`

**典型应用**：
- 图像分类（ResNet、MobileNet）
- 目标检测（YOLO、SSD）
- 语音识别（Whisper、Zipformer）
- 人脸识别

### 当前项目的选择

本项目同时使用了两套工具：

| 任务 | 工具 | 模型格式 | 说明 |
|------|------|----------|------|
| 语音识别（ASR） | RKNN-Toolkit2 | `.rknn` | Zipformer 模型 |
| LLM 大模型 | RKNN-LLM | `.rkllm` | Qwen2.5 等 |

---

## 三、如何转换 LLM 大模型

### 3.1 转换流程

```
HuggingFace 模型
    ↓
RKLLM-Toolkit（PC 端）
    ↓
量化 + 优化
    ↓
导出 .rkllm 文件
    ↓
传输到开发板
    ↓
RKLLM Runtime 推理
```

### 3.2 转换示例（以 Qwen2 为例）

#### 步骤 1：安装 RKLLM-Toolkit

```bash
# 在 PC 端（Ubuntu 22.04）
pip install rkllm-toolkit
```

#### 步骤 2：编写转换脚本

```python
from rkllm.api import RKLLM

# 创建 RKLLM 对象
rkllm = RKLLM()

# 加载 HuggingFace 模型
print("Loading Qwen2-0.5B-Instruct model...")
rkllm.load_huggingface(
    model="./Qwen2-0.5B-Instruct",
)

# 构建模型（量化 + 优化）
print("Building RKLLM model with W8A8 quantization...")
rkllm.build(
    do_quantization=True,
    optimization_level=3,          # 优化等级（0-3）
    quantized_dtype='w8a8',        # 量化类型：w8a8（权重 8bit，激活 8bit）
    target_platform='rk3588',      # 目标平台
    num_npu_core=3                 # 使用的 NPU 核心数
)

# 导出模型
print("Exporting RKLLM model...")
rkllm.export_rkllm("Qwen2-0.5B-Instruct_W8A8_RK3588.rkllm")

print("Model conversion completed successfully!")
```

#### 步骤 3：执行转换

```bash
python convert_qwen2.py
```

#### 步骤 4：传输到开发板

```bash
# 传输模型文件
adb push Qwen2-0.5B-Instruct_W8A8_RK3588.rkllm /userdata/

# 传输可执行程序和依赖库
adb push rkllm_api_demo /userdata/
adb push librkllmrt.so /userdata/lib/
```

#### 步骤 5：在开发板上运行

```bash
# 登录开发板
adb shell

# 设置环境变量
export LD_LIBRARY_PATH=./lib:$LD_LIBRARY_PATH

# 运行推理
./rkllm_api_demo \
    --model Qwen2-0.5B-Instruct_W8A8_RK3588.rkllm \
    --prompt "你好，请介绍一下自己" \
    --max_tokens 512
```

### 3.3 量化方式说明

| 量化类型 | 说明 | 内存占用 | 精度 | 推荐场景 |
|---------|------|---------|------|---------|
| `fp16` | 半精度浮点 | 较大 | 最高 | 精度敏感场景 |
| `w8a8` | 权重 8bit，激活 8bit | 中等 | 较高 | **推荐**，平衡精度和速度 |
| `w4a8` | 权重 4bit，激活 8bit | 较小 | 中等 | 内存受限场景 |
| `w4a16` | 权重 4bit，激活 16bit | 较小 | 较高 | 需要较高精度但内存受限 |

### 3.4 关键参数

```python
rkllm.build(
    do_quantization=True,           # 是否量化
    optimization_level=3,           # 优化等级（0-3，越高优化越强）
    quantized_dtype='w8a8',         # 量化类型
    target_platform='rk3588',       # 目标平台
    num_npu_core=3,                 # NPU 核心数（RK3588 最多 3 核）
    quantized_algorithm='minmax'    # 量化算法（minmax / kl / admm）
)
```

---

## 四、如何转换语音识别模型

### 4.1 语音识别模型的特殊性

语音识别模型（如 Zipformer、Whisper）通常不是 LLM，而是专门的 ASR（Automatic Speech Recognition）模型。

**当前项目使用的 Zipformer 模型结构**：

```
音频输入（16kHz WAV）
    ↓
特征提取（80 维 Mel 频谱）
    ↓
┌─────────────────────────────────────┐
│  Encoder（编码器）                   │
│  - 输入：[1, 80, 103] mel 频谱      │
│  - 输出：[1, 24, 512] 编码特征       │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  Decoder（解码器）                   │
│  - 输入：[1, 2] 历史 token          │
│  - 输出：[1, 512] 语言模型特征       │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  Joiner（融合器）                    │
│  - 输入：encoder_out + decoder_out  │
│  - 输出：[1, 6254] 词表概率分布      │
└─────────────────────────────────────┘
    ↓
Argmax → 识别结果
```

### 4.2 转换流程（使用 RKNN-Toolkit2）

#### 步骤 1：导出 ONNX 模型

```python
# 假设已有 PyTorch 模型
import torch

# 加载模型
model = load_zipformer_model()
model.eval()

# 准备示例输入
dummy_input = torch.randn(1, 80, 103)  # [batch, mel_bins, time]

# 导出 ONNX
torch.onnx.export(
    model,
    dummy_input,
    "encoder.onnx",
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={'input': {2: 'time'}}  # 动态时间轴
)
```

#### 步骤 2：使用 RKNN-Toolkit2 转换

```python
from rknn.api import RKNN

# 创建 RKNN 对象
rknn = RKNN()

# 配置
rknn.config(
    mean_values=[[0]],
    std_values=[[1]],
    target_platform='rk3576'
)

# 加载 ONNX 模型
rknn.load_onnx(model='encoder.onnx')

# 构建模型（量化）
rknn.build(
    do_quantization=True,
    dataset='dataset.txt'  # 量化校准数据集
)

# 导出 RKNN 模型
rknn.export_rknn('encoder.rknn')
```

#### 步骤 3：在开发板上推理

```c
#include "rknn_api.h"

// 初始化
rknn_context ctx;
rknn_init(&ctx, model_path, 0, 0, NULL);

// 设置输入
rknn_input inputs[1];
inputs[0].index = 0;
inputs[0].type = RKNN_TENSOR_FLOAT32;
inputs[0].fmt = RKNN_TENSOR_NCHW;
inputs[0].size = 80 * 103 * sizeof(float);
inputs[0].buf = mel_features;
rknn_inputs_set(ctx, 1, inputs);

// 推理
rknn_run(ctx, NULL);

// 获取输出
rknn_output outputs[1];
outputs[0].want_float = 1;
rknn_outputs_get(ctx, 1, outputs, NULL);

// 处理输出
float* encoder_output = (float*)outputs[0].buf;
// ... 继续调用 decoder 和 joiner
```

### 4.3 流式识别实现

Zipformer 支持流式识别，每次处理一个音频 chunk（约 1 秒）：

```
音频流 → [chunk 1] → [chunk 2] → [chunk 3] → ...
            ↓           ↓           ↓
         Encoder     Encoder     Encoder
            ↓           ↓           ↓
         Decoder     Decoder     Decoder
            ↓           ↓           ↓
         Joiner      Joiner      Joiner
            ↓           ↓           ↓
         识别结果     识别结果     识别结果
```

**关键参数**：
- `SAMPLE_RATE = 16000`：采样率
- `N_MELS = 80`：Mel 频谱维度
- `N_SEGMENT = 103`：每个 chunk 的帧数（约 1.03 秒）
- `N_OFFSET = 96`：每次前进的帧数（有 7 帧重叠）

---

## 五、完整部署流程

### 5.1 LLM 大模型部署

```
1. PC 端准备
   ├─ 安装 RKLLM-Toolkit
   ├─ 下载 HuggingFace 模型
   └─ 编写转换脚本

2. 模型转换
   ├─ 加载模型：load_huggingface()
   ├─ 量化优化：build(w8a8)
   └─ 导出：export_rkllm()

3. 开发板部署
   ├─ 传输 .rkllm 模型
   ├─ 传输可执行程序和依赖库
   └─ 设置 LD_LIBRARY_PATH

4. 运行推理
   └─ 调用 RKLLM C API
```

### 5.2 语音识别模型部署

```
1. PC 端准备
   ├─ 安装 RKNN-Toolkit2
   ├─ 导出 ONNX 模型（encoder/decoder/joiner）
   └─ 编写转换脚本

2. 模型转换
   ├─ 加载 ONNX：load_onnx()
   ├─ 量化：build(do_quantization=True)
   └─ 导出：export_rknn()

3. 开发板部署
   ├─ 传输 .rknn 模型（3 个文件）
   ├─ 传输可执行程序和依赖库
   └─ 设置 LD_LIBRARY_PATH

4. 运行推理
   ├─ 初始化 3 个模型上下文
   ├─ 音频预处理（Mel 频谱提取）
   └─ 流式推理循环
```

---

## 六、常见问题

### Q1: RKLLM-Toolkit 和 RKNN-Toolkit2 可以同时安装吗？

**可以**。它们使用不同的 Python 包名，不会冲突：
```bash
pip install rkllm-toolkit      # LLM 模型
pip install rknn-toolkit2      # 通用 AI 模型
```

### Q2: 为什么语音识别模型用 RKNN-Toolkit2 而不是 RKLLM-Toolkit？

**原因**：
- Zipformer/Whisper 是专门的 ASR 模型，不是 LLM
- RKNN-Toolkit2 支持更广泛的模型架构
- RKLLM-Toolkit 专门针对 LLM 优化（KV Cache、流式生成等）

### Q3: 量化会影响识别准确率吗？

**影响**：
- `w8a8` 量化通常对准确率影响很小（< 1%）
- `w4a8` 可能会有明显下降（2-5%）
- 建议先用 `w8a8`，如果内存不够再考虑 `w4a8`

### Q4: RK3576 和 RK3588 的 NPU 性能差异？

| 平台 | NPU 算力 | NPU 核心数 | 内存带宽 | 推荐模型规模 |
|------|---------|-----------|---------|------------|
| RK3588 | 6 TOPS | 3 核 | 高 | 7B+ 参数 |
| RK3576 | 6 TOPS | 3 核 | 中 | 3B 以下 |

---

## 七、参考资源

### 官方文档
- RKNN-LLM GitHub：https://github.com/airockchip/rknn-llm
- RKNN-Toolkit2 GitHub：https://github.com/airockchip/rknn-toolkit2
- Rockchip Wiki：https://wiki.rockchip.com.cn

### 模型下载
- RKLLM 预转换模型：https://console.box.lenovo.com/l/l0tXb8（提取码：rkllm）
- RKNN 预转换模型：https://console.zbox.filez.com/l/RJJDmB（提取码：rkllm）

### 示例代码
- LLM API 示例：`examples/rkllm_api_demo/`
- 多模态示例：`examples/multimodal_model_demo/`
- 语音识别示例：`tools/rknn_model_zoo/examples/zipformer/`

---

**文档版本**: v1.0  
**创建日期**: 2026-07-09  
**适用项目**: rknn-llm v1.3.0
