# Qwen2.5-1.5B 模型转换与部署手册

## 概述

本手册指导您完成 **Qwen2.5-1.5B-Instruct** 模型的 RKLLM 格式转换，以及在 RK3576 开发板上的部署和使用。

**适用对象**：有一定 Linux 基础的嵌入式 AI 开发人员

**目标平台**：RK3576（2核 NPU）

**模型规格**：
- 模型名称：Qwen2.5-1.5B-Instruct
- 参数规模：1.5B
- 量化方式：W8A8（8位权重 + 8位激活）
- 最大上下文：8192 tokens
- 转换后大小：约 2.1 GB

---

## 第一部分：模型转换（PC / 虚拟机端）

### 环境要求

| 项目 | 最低要求 | 推荐配置 |
|------|---------|---------|
| 系统 | Ubuntu 20.04 / 22.04 | Ubuntu 22.04 |
| Python | 3.10 | 3.10 |
| 内存 | 8 GB | 16 GB+ |
| 磁盘空间 | 10 GB | 20 GB+ |
| 网络 | 可访问 Hugging Face | - |

### 步骤 1：环境准备

#### 1.1 克隆 rknn-llm 仓库

```bash
mkdir -p ~/RK-AI
cd ~/RK-AI
git clone https://github.com/airockchip/rknn-llm.git --depth 1
cd rknn-llm
```

#### 1.2 安装 RKLLM-Toolkit

```bash
# 查看可用的安装包
ls rkllm-toolkit/rkllm_toolkit/packages/x86/

# 安装（以 Python 3.10 为例）
pip install rkllm-toolkit/rkllm_toolkit/packages/x86/rkllm_toolkit-*-cp310-cp310-linux_x86_64.whl

# 验证安装
python -c "from rkllm.api import RKLLM; print('RKLLM-Toolkit 安装成功！')"
```

#### 1.3 安装依赖库

```bash
pip install torch transformers accelerate sentencepiece tokenizers safetensors huggingface_hub
```

### 步骤 2：下载 Qwen2.5-1.5B-Instruct 模型

进入 export 工作目录：

```bash
cd ~/RK-AI/rknn-llm/examples/export
```

**方式一：使用 hf 命令（推荐）**

```bash
# 使用国内镜像加速下载
HF_ENDPOINT=https://hf-mirror.com hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir Qwen2.5-1.5B-Instruct
```

**方式二：使用 Python 脚本（支持断点续传）**

```bash
cat > download_model.py << 'EOF'
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Qwen/Qwen2.5-1.5B-Instruct",
    local_dir="Qwen2.5-1.5B-Instruct",
    local_dir_use_symlinks=False,
    resume_download=True
)
EOF

python download_model.py
```

**验证下载：**

```bash
ls -lh Qwen2.5-1.5B-Instruct/
```

应包含以下关键文件：
- `config.json` - 模型配置
- `model.safetensors` - 模型权重（约 2.9 GB）
- `tokenizer.json` - 分词器
- `tokenizer_config.json` - 分词器配置
- `vocab.json` - 词汇表

### 步骤 3：生成量化校准数据

量化校准数据用于在量化过程中校准激活值的范围，以减少精度损失。

```bash
python generate_data_quant.py -m ./Qwen2.5-1.5B-Instruct -o ./data_quant_1.5b.json
```

**参数说明：**
- `-m` / `--model-dir`：模型目录路径
- `-o` / `--output-file`：输出校准数据文件路径（默认 `data_quant.json`）

**预期耗时**：约 5-10 分钟（CPU）

**验证生成：**

```bash
ls -lh data_quant_1.5b.json
```

文件大小约 15-20 KB。

### 步骤 4：创建模型转换脚本

```bash
cat > convert_qwen25_1.5b.py << 'EOF'
from rkllm.api import RKLLM

rkllm = RKLLM()

# 加载模型
print("Loading Qwen2.5-1.5B-Instruct model...")
ret = rkllm.load_huggingface(
    model="./Qwen2.5-1.5B-Instruct",
    device='cpu',
    dtype='float32'
)
if ret != 0:
    print('Load model failed!')
    exit(ret)

# 构建并量化模型
print("Building RKLLM model with W8A8 quantization for RK3576...")
ret = rkllm.build(
    do_quantization=True,
    optimization_level=3,
    quantized_dtype='w8a8',
    quantized_algorithm='normal',
    target_platform='rk3576',
    num_npu_core=2,
    dataset="./data_quant_1.5b.json",
    max_context=8192
)
if ret != 0:
    print('Build model failed!')
    exit(ret)

# 导出 RKLLM 模型
print("Exporting RKLLM model...")
ret = rkllm.export_rkllm("Qwen2.5-1.5B-Instruct_W8A8_RK3576.rkllm")
if ret != 0:
    print('Export model failed!')
    exit(ret)

print("Model conversion completed successfully!")
EOF
```

**关键参数说明：**

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `do_quantization` | 是否启用量化 | True |
| `optimization_level` | 优化级别（0-3，越高越优但转换越慢） | 1 |
| `quantized_dtype` | 量化数据类型（w8a8 / w4a16 等） | w8a8 |
| `target_platform` | 目标平台（rk3576 / rk3588 等） | rk3588 |
| `num_npu_core` | NPU 核心数 | 3 |
| `dataset` | 量化校准数据文件路径 | None |
| `max_context` | 最大上下文长度 | 4096 |

### 步骤 5：执行模型转换

```bash
python convert_qwen25_1.5b.py
```

**预期耗时**：20-40 分钟（取决于 CPU 性能）

**预期输出示例：**

```
INFO: rkllm-toolkit version: 1.3.0
Loading Qwen2.5-1.5B-Instruct model...
Building RKLLM model with W8A8 quantization for RK3576...
Building model: 100%|████████████████████████| 371/371 [00:20<00:00, 18.51it/s]
Generating train split: 21 examples [00:00, 186.19 examples/s]
Optimizing model: 100%|████████████████████████| 28/28 [24:55<00:00, 53.42s/it]
Exporting RKLLM model...
...
INFO: Model saved to Qwen2.5-1.5B-Instruct_W8A8_RK3576.rkllm!
Model conversion completed successfully!
```

**验证输出：**

```bash
ls -lh Qwen2.5-1.5B-Instruct_W8A8_RK3576.rkllm
```

文件大小约 2.1 GB。

### 步骤 6：编译推理 Demo（可选）

如果需要在开发板上运行 C++ 推理 demo，需要交叉编译。

#### 6.1 安装交叉编译工具链

```bash
# Ubuntu 上安装 aarch64 交叉编译器
sudo apt install -y gcc-aarch64-linux-gnu g++-aarch64-linux-gnu
```

#### 6.2 编译 Demo

```bash
cd ~/RK-AI/rknn-llm/examples/rkllm_api_demo/deploy

# 如果工具链路径不同，修改 build-linux.sh 中的 GCC_COMPILER_PATH
# 例如：GCC_COMPILER_PATH=/path/to/your/toolchain/bin/aarch64-linux

./build-linux.sh
```

编译成功后，产物在 `install/demo_Linux_aarch64/` 目录下：
- `llm_demo` - 可执行程序
- `lib/librkllmrt.so` - 运行时库

### 步骤 7：打包部署文件

```bash
cd ~/RK-AI/rknn-llm

# 创建打包目录
mkdir -p deploy_package_1.5b

# 复制模型文件
cp examples/export/Qwen2.5-1.5B-Instruct_W8A8_RK3576.rkllm deploy_package_1.5b/

# 复制编译产物
cp -r examples/rkllm_api_demo/deploy/install/demo_Linux_aarch64/* deploy_package_1.5b/

# 复制频率固定脚本
cp scripts/fix_freq_rk3576.sh deploy_package_1.5b/

# 打包
zip -r deploy_package_1.5b.zip deploy_package_1.5b/

echo "打包完成！"
ls -lh deploy_package_1.5b.zip
```

**包内容说明：**

| 文件 | 说明 |
|------|------|
| `Qwen2.5-1.5B-Instruct_W8A8_RK3576.rkllm` | RKLLM 格式模型文件 |
| `llm_demo` | C++ 推理演示程序 |
| `lib/librkllmrt.so` | RKLLM 运行时库 |
| `fix_freq_rk3576.sh` | RK3576 频率固定脚本（性能优化） |

---

## 第二部分：部署与使用（RK3576 开发板端）

### 环境要求

- RK3576 开发板
- Debian / Ubuntu 系统
- 至少 4GB RAM
- 约 2.5GB 可用存储空间

### 步骤 1：传输文件到开发板

使用 scp 或 adb 将部署包传输到开发板：

```bash
# 方式一：scp（通过网络）
scp deploy_package_1.5b.zip root@<开发板IP>:/root/

# 方式二：adb（通过 USB）
adb push deploy_package_1.5b.zip /data/
```

在开发板上解压：

```bash
cd /root  # 或 cd /data
unzip deploy_package_1.5b.zip
cd deploy_package_1.5b
```

### 步骤 2：配置运行环境

```bash
# 设置库路径
export LD_LIBRARY_PATH=./lib:$LD_LIBRARY_PATH

# 设置日志级别（可选，0=DEBUG, 1=INFO, 2=WARN, 3=ERROR）
export RKLLM_LOG_LEVEL=1
```

### 步骤 3：固定频率（性能优化，推荐）

为了获得稳定的推理性能，建议固定 NPU 频率：

```bash
# 需要 root 权限
sh fix_freq_rk3576.sh
```

### 步骤 4：运行推理 Demo

```bash
./llm_demo ./Qwen2.5-1.5B-Instruct_W8A8_RK3576.rkllm <max_new_tokens> <max_context>
```

**参数说明：**
- 第一个参数：RKLLM 模型文件路径
- 第二个参数：最大生成 token 数（默认 2048）
- 第三个参数：最大上下文长度（默认 4096）

**示例：**

```bash
# 使用默认设置
./llm_demo ./Qwen2.5-1.5B-Instruct_W8A8_RK3576.rkllm

# 设置最大生成 1024 tokens，上下文 4096
./llm_demo ./Qwen2.5-1.5B-Instruct_W8A8_RK3576.rkllm 1024 4096
```

**预期输出：**

```
rkllm init start
rkllm init success

**********************可输入以下问题对应序号获取回答/或自定义输入********************

[0] 现有一笼子，里面有鸡和兔子若干只，数一数，共有头14个，腿38条，求鸡和兔子各有多少只？
[1] 有28位小朋友排成一行,从左边开始数第10位是学豆,从右边开始数他是第几位?

*************************************************************************

user:
```

### 步骤 5：交互使用

启动后，可以：
- 输入预设问题的序号（0 或 1）快速测试
- 直接输入自定义问题进行对话

**示例对话：**

```
user: 用Python写一个快速排序算法
robot: 以下是快速排序算法的Python实现：

def quicksort(arr):
    if len(arr) <= 1:
        return arr
    pivot = arr[len(arr) // 2]
    left = [x for x in arr if x < pivot]
    middle = [x for x in arr if x == pivot]
    right = [x for x in arr if x > pivot]
    return quicksort(left) + middle + quicksort(right)

# 使用示例
arr = [3, 6, 8, 10, 1, 2, 1]
print(quicksort(arr))  # 输出: [1, 1, 2, 3, 6, 8, 10]

...
```

输入 `exit` 或按 `Ctrl+C` 退出程序。

---

## 第三部分：常见问题（FAQ）

### Q1：模型下载失败或速度很慢？

**A：** 使用国内镜像源，或使用 Python 脚本支持断点续传：

```bash
# 使用 hf-mirror 镜像
HF_ENDPOINT=https://hf-mirror.com hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir Qwen2.5-1.5B-Instruct
```

如果中断，重新运行命令会自动续传。

### Q2：转换时内存不足（OOM）怎么办？

**A：** 尝试以下方法：

1. 减小 `max_context` 参数：
```bash
sed -i 's/max_context=8192/max_context=4096/' convert_qwen25_1.5b.py
```

2. 降低 `optimization_level`：
```python
optimization_level=1  # 从 3 降到 1
```

3. 关闭其他占用内存的程序

### Q3：hf 命令不存在怎么办？

**A：** 安装 huggingface_hub：

```bash
pip install huggingface_hub
```

### Q4：如何查看 RKLLM API 的正确参数？

**A：** 使用以下命令查看函数签名：

```bash
python -c "from rkllm.api import RKLLM; rkllm = RKLLM(); import inspect; print('load_huggingface:', inspect.signature(rkllm.load_huggingface)); print('build:', inspect.signature(rkllm.build)); print('export_rkllm:', inspect.signature(rkllm.export_rkllm))"
```

### Q5：开发板上运行报错 "cannot open shared object file"？

**A：** 确保设置了正确的库路径：

```bash
export LD_LIBRARY_PATH=./lib:$LD_LIBRARY_PATH
```

### Q6：推理速度很慢怎么办？

**A：**

1. 执行频率固定脚本：
```bash
sh fix_freq_rk3576.sh
```

2. 确认 NPU 核心数设置正确（RK3576 是 2 核）
3. 适当减小 `max_context` 长度

### Q7：模型输出质量不好怎么办？

**A：**

1. 确保使用了校准数据进行量化（`dataset` 参数）
2. 尝试使用更高精度的量化方式（如 w8a8 替代 w4a16）
3. 检查提示词格式是否符合模型要求（Qwen2.5 使用 ChatML 格式）

### Q8：支持哪些量化方式？

**A：** RKLLM 支持以下量化方式：
- `w8a8`：8位权重 + 8位激活（推荐，精度和速度均衡）
- `w4a16`：4位权重 + 16位激活（更小模型，精度略降）
- `w8a8_gx`：w8a8 的 GX 算法变体
- `w4a16_gx`：w4a16 的 GX 算法变体

---

## 第四部分：性能参考

### RK3576 性能预估

| 模型 | 量化方式 | NPU 核心 | 生成速度（tokens/s） | 模型大小 |
|------|---------|----------|---------------------|---------|
| Qwen2.5-1.5B | W8A8 | 2 核 | 约 8-15 tok/s | ~2.1 GB |

> **注意**：以上数据为预估，实际性能受开发板散热、电源模式、系统负载等因素影响。

---

## 附录

### A. 相关文件路径

| 文件 | 路径 |
|------|------|
| 模型转换脚本 | `examples/export/convert_qwen25_1.5b.py` |
| 校准数据生成脚本 | `examples/export/generate_data_quant.py` |
| 推理 Demo 源码 | `examples/rkllm_api_demo/deploy/src/` |
| 频率固定脚本 | `scripts/fix_freq_rk3576.sh` |

### B. 参考链接

- [rknn-llm GitHub 仓库](https://github.com/airockchip/rknn-llm)
- [Qwen2.5-1.5B-Instruct 模型主页](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- [RKLLM 官方文档](https://github.com/airockchip/rknn-llm/tree/master/doc)

---

**文档版本**: v1.0  
**创建日期**: 2026-07-09  
**适用版本**: RKLLM-Toolkit v1.3.0+
