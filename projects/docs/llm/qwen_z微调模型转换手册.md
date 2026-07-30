# qwen_z 微调模型转换手册

## 概述

本手册说明如何将**微调后的 Qwen2.5-1.5B-Instruct 模型**（`qwen_z`）转换为 RK3576 可用的 RKLLM 格式（W8A8 量化）。

**适用对象**：已完成 Qwen2.5-1.5B-Instruct 微调，需要在 RK3576 上部署推理的开发人员

**目标平台**：RK3576（2核 NPU）

**模型规格**：
- 基座模型：Qwen2.5-1.5B-Instruct
- 参数量：1.5B
- 量化方式：W8A8（8位权重 + 8位激活）
- 转换后大小：约 2.0 GB
- 最大上下文：4096 tokens

---

## 目录结构

```
~/RK-AI/
├── qwen_z/                              # 微调模型目录
│   ├── config.json                      # 模型配置
│   ├── model.safetensors                # 模型权重（微调后）
│   ├── tokenizer.json                   # 分词器
│   ├── tokenizer_config.json            # 分词器配置
│   ├── generation_config.json           # 生成配置
│   ├── chat_template.jinja              # 对话模板
│   ├── Modelfile                        # Ollama 模型文件（来自 LLaMA-Factory）
│   ├── convert_to_rkllm.py             # 模型转换脚本
│   └── qwen_z_W8A8_RK3576.rkllm        # 转换后的 RKLLM 模型（输出产物）
│
└── projects/
    └── llm-qwen/1.5b/
        └── export/
            └── data_quant_1.5b.json     # 量化校准数据集
```

---

## 环境要求

| 项目 | 说明 |
|------|------|
| 系统 | Ubuntu 20.04 / 22.04 |
| Python | 3.10 |
| 内存 | 建议 16 GB+ |
| 磁盘空间 | 10 GB+ |
| RKLLM-Toolkit | 1.3.0+ |

---

## 步骤 1：环境准备

### 1.1 确认 RKLLM-Toolkit 已安装

```bash
pip show rkllm-toolkit
# 应显示版本号，如 1.3.0
```

### 1.2 确认 Python 依赖

```bash
pip list | grep -E "rkllm|torch|transformers"
# rkllm-toolkit    1.3.0
# torch            2.6.0
# transformers     5.8.0
```

> **注意**：RKLLM-Toolkit 1.3.0 依赖 `torch==2.6.0` 和 `transformers==5.8.0`。
> 如无 GPU，可安装 CPU 版 torch：
> ```bash
> pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
> ```

### 1.3 确认微调模型文件完整

```bash
ls -lh ~/RK-AI/qwen_z/
```

应包含以下关键文件：

| 文件 | 说明 | 大小 |
|------|------|------|
| `config.json` | 模型架构配置 | ~1 KB |
| `model.safetensors` | 微调后的模型权重 | ~2.9 GB |
| `tokenizer.json` | 分词器 | ~6 MB |
| `tokenizer_config.json` | 分词器配置 | ~1 KB |
| `generation_config.json` | 生成参数配置 | ~1 KB |

---

## 步骤 2：准备量化校准数据

量化校准数据用于在校准过程中确定激活值的量化范围，减少精度损失。

可直接复用之前生成的校准数据：

```bash
ls -lh ~/RK-AI/projects/llm-qwen/1.5b/export/data_quant_1.5b.json
# 文件约 15-20 KB
```

如需重新生成，参见 [Qwen2.5-1.5B模型转换与部署手册](./Qwen2.5-1.5B模型转换与部署手册.md) 中"生成量化校准数据"一节。

---

## 步骤 3：模型转换

### 3.1 转换脚本

转换脚本 `~/RK-AI/qwen_z/convert_to_rkllm.py` 内容如下：

```python
from rkllm.api import RKLLM
import os

os.environ['CUDA_VISIBLE_DEVICES'] = ''

modelpath = '/home/medeli/RK-AI/qwen_z'
dataset = '/home/medeli/RK-AI/projects/llm-qwen/1.5b/export/data_quant_1.5b.json'

llm = RKLLM()

# 加载模型
ret = llm.load_huggingface(model=modelpath, model_lora=None,
                           device='cpu', dtype="float16",
                           custom_config=None, load_weight=True)
if ret != 0:
    print(f'Load model failed! ret={ret}')
    exit(ret)
print('Model loaded successfully.')

# 构建模型（量化）
target_platform = "RK3576"
optimization_level = 1
quantized_dtype = "W8A8"
quantized_algorithm = "normal"
num_npu_core = 2  # RK3576 has 2 NPU cores

ret = llm.build(do_quantization=True,
                optimization_level=optimization_level,
                quantized_dtype=quantized_dtype,
                quantized_algorithm=quantized_algorithm,
                target_platform=target_platform,
                num_npu_core=num_npu_core,
                extra_qparams=None,
                dataset=dataset,
                hybrid_rate=0,
                max_context=4096)
if ret != 0:
    print(f'Build model failed! ret={ret}')
    exit(ret)
print('Model built successfully.')

# 导出 RKLLM 模型
output_name = f"qwen_z_W8A8_{target_platform}.rkllm"
ret = llm.export_rkllm(os.path.join(modelpath, output_name))
if ret != 0:
    print(f'Export model failed! ret={ret}')
    exit(ret)

print(f'Model exported to: {os.path.join(modelpath, output_name)}')
```

### 3.2 关键参数说明

| 参数 | 值 | 说明 |
|------|-----|------|
| `model` | `~/RK-AI/qwen_z` | 微调模型路径 |
| `device` | `cpu` | 使用 CPU 加载（无可用的 NVIDIA GPU） |
| `target_platform` | `RK3576` | 目标平台 |
| `quantized_dtype` | `W8A8` | 8位权重 + 8位激活量化 |
| `quantized_algorithm` | `normal` | 标准量化算法 |
| `num_npu_core` | 2 | RK3576 的 NPU 核心数 |
| `optimization_level` | 1 | 优化等级（0-3） |
| `max_context` | 4096 | 最大上下文长度 |
| `dataset` | `data_quant_1.5b.json` | 量化校准数据集 |

### 3.3 执行转换

```bash
cd ~/RK-AI/qwen_z
python3 convert_to_rkllm.py
```

**预期输出示例：**

```
INFO: rkllm-toolkit version: 1.3.0
WARNING: The cpu device not support float16! switch to float32!
Model loaded successfully.
Building model: 100%|██████████| 371/371 [00:39<00:00,  9.32it/s]
Generating train split: 21 examples [00:00, 140.10 examples/s]
Optimizing model: 100%|██████████| 28/28 [24:55<00:00, 53.42s/it]
[=================================================>] 398/398 (100%)
INFO: Model saved to /home/medeli/RK-AI/qwen_z/qwen_z_W8A8_RK3576.rkllm!
Model exported to: /home/medeli/RK-AI/qwen_z/qwen_z_W8A8_RK3576.rkllm
```

### 3.4 预期耗时与资源

| 阶段 | 耗时（CPU） | 说明 |
|------|------------|------|
| 加载模型 | 1-2 分钟 | 加载 HuggingFace 模型权重 |
| Building model | 30-60 秒 | 371 步模型构建 |
| 量化优化 | 20-30 分钟 | 28 层逐层量化校准，每层约 50-70 秒 |
| 导出模型 | 1-2 分钟 | 写入 .rkllm 文件 |

**总耗时**：约 25-35 分钟（CPU 环境，16 GB 内存）

### 3.5 验证输出

```bash
ls -lh ~/RK-AI/qwen_z/qwen_z_W8A8_RK3576.rkllm
# 预期：约 2.0 GB
```

---

## 步骤 4：常见问题

### Q1：出现 `ModuleNotFoundError: No module named 'rkllm'`？

**A：** 未安装 RKLLM-Toolkit：
```bash
pip install rkllm-toolkit/rkllm_toolkit/packages/x86/rkllm_toolkit-*-cp310-cp310-linux_x86_64.whl
```

### Q2：出现 `The cpu device not support float16!` 警告？

**A：** 这是正常现象。CPU 不支持 float16 运算，RKLLM-Toolkit 会自动切换到 float32，不影响转换结果。

### Q3：转换时内存不足（OOM）怎么办？

**A：** 尝试以下方法：
1. 降低 `max_context`（如设为 2048）
2. 降低 `optimization_level`（如设为 0）
3. 关闭其他占用内存的程序

### Q4：量化为 W8A8 后模型效果变差？

**A：** 确保：
1. 使用合适的量化校准数据集（`dataset` 参数）
2. 校准数据集应覆盖微调模型的应用场景
3. 尝试 `optimization_level=3` 获得更好的量化效果

### Q5：如何转换为其他平台（如 RK3588）？

**A：** 修改脚本中的参数：
```python
target_platform = "RK3588"
num_npu_core = 3  # RK3588 有 3 核 NPU
```

### Q6：如何转换为 W4A16 以减小模型体积？

**A：** 修改脚本中的参数：
```python
quantized_dtype = "W4A16"
quantized_algorithm = "grq"  # W4A16 推荐使用 grq 算法
```

---

## 附录：转换过程中的关键文件

| 文件 | 路径 | 说明 |
|------|------|------|
| 微调模型 | `~/RK-AI/qwen_z/` | 微调后的 HuggingFace 格式模型 |
| 转换脚本 | `~/RK-AI/qwen_z/convert_to_rkllm.py` | Python 转换脚本 |
| 校准数据集 | `~/RK-AI/projects/llm-qwen/1.5b/export/data_quant_1.5b.json` | 量化校准数据 |
| 转换产物 | `~/RK-AI/qwen_z/qwen_z_W8A8_RK3576.rkllm` | RK3576 可用的 RKLLM 模型（2.0 GB） |
| 部署文件 | `~/RK-AI/projects/llm-qwen/1.5b/deploy/` | llm_demo、librkllmrt.so、fix_freq 脚本 |

---

**文档版本**: v1.0  
**创建日期**: 2026-07-29  
**适用版本**: RKLLM-Toolkit v1.3.0+
