# Qwen2-0.5B 模型 RK 部署 - PC端操作手册

## 概述

本手册指导您在 **可访问 GitHub 的 PC 环境**中完成以下任务：

1. 下载 rknn-llm 工具链
2. 安装 RKLLM-Toolkit
3. 下载并转换 Qwen2-0.5B 模型
4. 编译推理 Demo
5. 打包传输到开发板

***

## 环境要求

| 项目     | 要求                        |
| ------ | ------------------------- |
| 系统     | Linux (推荐) 或 Windows WSL  |
| Python | 3.10                      |
| 网络     | 可访问 GitHub 和 Hugging Face |
| 存储空间   | 至少 10GB 可用空间              |

***

## 操作步骤

### 步骤 1：安装基础依赖

**在 Linux 环境下：**

```bash
# 更新系统
sudo apt update && sudo apt upgrade -y

# 安装必要工具
sudo apt install -y git git-lfs python3.10 python3.10-venv python3-pip wget
```

<br />

***

### 步骤 2：创建虚拟环境

```bash
# 创建并激活虚拟环境
python3.10 -m venv rkllm_env
source rkllm_env/bin/activate

# 配置 pip 镜像（可选但推荐）
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple/
```

***

### 步骤 3：下载 rknn-llm 仓库

```bash
# 创建工作目录
mkdir -p ~/RK-AI
cd ~/RK-AI

# 克隆 rknn-llm 仓库（约 100MB）
git clone https://github.com/airockchip/rknn-llm.git --depth 1

# 进入目录
cd rknn-llm
```

***

### 步骤 4：安装 RKLLM-Toolkit

```bash
# 查看可用的 wheel 包
ls rkllm-toolkit/rkllm_toolkit/packages/x86/

# 安装对应版本（根据 Python 版本选择）
# 例如 Python 3.10 64位系统：
pip install rkllm-toolkit/rkllm_toolkit/packages/x86/rkllm_toolkit-*-cp310-cp310-linux_x86_64.whl

# 验证安装
python -c "from rkllm.api import RKLLM; print('RKLLM-Toolkit 安装成功')"
```

***

### 步骤 5：安装模型转换依赖

```bash
# 安装 PyTorch 和其他依赖
pip install torch transformers accelerate sentencepiece tokenizers safetensors
```

***

### 步骤 6：下载 Qwen2-0.5B 模型

**使用 hf 命令（推荐）---使用OK**

```bash
# 进入 export 目录
cd examples/export

# 使用 hf 命令下载模型（huggingface-cli 的替代命令）
HF_ENDPOINT=https://hf-mirror.com hf download Qwen/Qwen2-0.5B-Instruct --local-dir Qwen2-0.5B-Instruct
```

<br />

***

### 步骤 7：生成量化校准数据

```bash
# 生成量化校准数据
python generate_data_quant.py -m ./Qwen2-0.5B-Instruct
```

***

### 步骤 8：转换为 RKLLM 格式

**方案一：使用正确的 API 参数（推荐）---使用OK**

```bash
# 创建转换脚本
cat > convert_qwen2.py << 'EOF'
from rkllm.api import RKLLM

rkllm = RKLLM()

print("Loading Qwen2-0.5B-Instruct model...")
rkllm.load_huggingface(
    model="./Qwen2-0.5B-Instruct"
)

print("Building RKLLM model with W8A8 quantization...")
rkllm.build(
    do_quantization=True,
    optimization_level=3,
    quantized_dtype='w8a8',
    target_platform='rk3576',
    num_npu_core=2
)

print("Exporting RKLLM model...")
rkllm.export_rkllm("Qwen2-0.5B-Instruct_W8A8_RK3576.rkllm")

print("Model conversion completed successfully!")
EOF

# 执行转换（预计耗时 10-30 分钟）
python convert_qwen2.py
```

<br />

***

### 步骤 9：编译推理 Demo

#### 9.1 配置交叉编译工具链

编辑 `examples/rkllm_api_demo/deploy/build-linux.sh`，将交叉编译工具链配置为 Ubuntu 系统自带的版本：

```bash
# 进入 deploy 目录
cd ~/RK-AI/rknn-llm/examples/rkllm_api_demo/deploy
```

修改 `build-linux.sh` 中的以下内容：

```bash
GCC_COMPILER_PATH=/usr/bin/aarch64-linux-gnu
```

> **为什么不用 Buildroot SDK？**
> 
> 开发板上的 GLIBC 版本是 2.36，而两种工具链的情况如下：
> 
> | 工具链 | GLIBC 版本 | 编译后程序需要的 GLIBC | 能否在开发板运行 |
> |--------|-----------|----------------------|-----------------|
> | Ubuntu 系统自带 | 较低（2.34） | ≥ 2.34 | ✅ 可以（2.36 ≥ 2.34） |
> | Buildroot SDK | 较高（2.38） | ≥ 2.38 | ❌ 不行（2.36 < 2.38） |
> 
> **原则**：GLIBC 向后兼容，用旧工具链编译的程序能在新系统上运行，反之不行。
> 因此选择 GLIBC 版本更低的 Ubuntu 系统自带工具链，兼容性更好。

#### 9.2 编译

```bash
# 编译 Linux 版本
./build-linux.sh

# 检查编译产物
ls -la install/demo_Linux_aarch64/
```
### 步骤 10：打包待传输文件

```bash
# 创建打包目录
mkdir -p ~/RK-AI/deploy_package

# 复制模型文件
cp ~/RK-AI/rknn-llm/examples/export/Qwen2-0.5B-Instruct_W8A8_RK3576.rkllm ~/RK-AI/deploy_package/

# 复制编译产物
cp -r ~/RK-AI/rknn-llm/examples/deploy/install/demo_Linux_aarch64/* ~/RK-AI/deploy_package/

# 复制频率固定脚本
cp ~/RK-AI/rknn-llm/scripts/fix_freq_rk3576.sh ~/RK-AI/deploy_package/

# 打包
cd ~/RK-AI
zip -r deploy_package.zip deploy_package/

echo "打包完成！文件位置: ~/RK-AI/deploy_package.zip"
```

***

### 步骤 11：传输到开发板

将 `deploy_package.zip` 文件传输到可以连接开发板的电脑，然后执行：

```bash
# 解压到开发板
adb push deploy_package.zip /data/
adb shell "unzip /data/deploy_package.zip -d /data/"

# 进入开发板并运行
adb shell
cd /data/deploy_package
export LD_LIBRARY_PATH=./lib
sh fix_freq_rk3576.sh
chmod 777 llm_demo
./llm_demo Qwen2-0.5B-Instruct_W8A8_RK3576.rkllm 2048 4096
```

***

## 常见问题

### Q1: 模型下载速度慢

**解决方案**：使用 Hugging Face 镜像或国内源

### Q2: 转换时内存不足

**解决方案**：减少 batch\_size 或使用更小的模型

### Q3: 编译失败

**解决方案**：确保安装了正确的交叉编译工具链

***

## 预期输出

成功运行后，您将看到：

```
rkllm init start
rkllm init success

user: 你好
robot: 你好！我是 Qwen2-0.5B，很高兴为你服务。
```

***

**文档版本**: v1.0\
**创建日期**: 2026-06-23
