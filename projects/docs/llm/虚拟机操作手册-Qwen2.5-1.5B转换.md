# 虚拟机操作手册 - Qwen2.5-1.5B 模型转换

## 任务说明

请在 Ubuntu 22.04 虚拟机中，将 Qwen2.5-1.5B-Instruct 模型转换为 RKLLM 格式。
环境已基本就绪，rknn-llm 仓库已克隆，RKLLM-Toolkit v1.3.0 已安装。

---

## 环境确认

先确认当前环境状态：

```bash
# 1. 确认在 rkllm_env 虚拟环境中
# 如果提示符前有 (rkllm_env) 说明已激活
# 如果没有，执行：
source ~/RK-AI/rkllm_env/bin/activate

# 2. 确认 rknn-llm 目录存在
ls ~/RK-AI/rknn-llm/

# 3. 确认 RKLLM-Toolkit 已安装
python -c "from rkllm.api import RKLLM; print('OK')"
```

如果以上都正常，继续下一步。

---

## 操作步骤

### 步骤 1：进入 export 目录

```bash
cd ~/RK-AI/rknn-llm/examples/export
```

### 步骤 2：下载 Qwen2.5-1.5B-Instruct 模型

```bash
# 使用国内镜像下载
HF_ENDPOINT=https://hf-mirror.com hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir Qwen2.5-1.5B-Instruct
```

**预期输出**：下载进度条，完成后目录中有模型文件。

**验证下载**：
```bash
ls -la Qwen2.5-1.5B-Instruct/
```

应该能看到类似这些文件：
- config.json
- generation_config.json
- model.safetensors 或 pytorch_model.bin
- tokenizer.json
- tokenizer_config.json
- vocab.json

### 步骤 3：生成量化校准数据

```bash
python generate_data_quant.py -m ./Qwen2.5-1.5B-Instruct
```

**预期输出**：生成量化校准数据文件。

### 步骤 4：创建模型转换脚本

```bash
cat > convert_qwen25_1.5b.py << 'EOF'
from rkllm.api import RKLLM

rkllm = RKLLM()

print("Loading Qwen2.5-1.5B-Instruct model...")
rkllm.load_huggingface(
    model="./Qwen2.5-1.5B-Instruct"
)

print("Building RKLLM model with W8A8 quantization...")
rkllm.build(
    do_quantization=True,
    optimization_level=3,
    quantized_dtype='w8a8',
    target_platform='rk3576',
    num_npu_core=2,
    max_context=8192
)

print("Exporting RKLLM model...")
rkllm.export_rkllm("Qwen2.5-1.5B-Instruct_W8A8_RK3576.rkllm")

print("Model conversion completed successfully!")
EOF
```

### 步骤 5：执行模型转换

```bash
python convert_qwen25_1.5b.py
```

**预期耗时**：20-40 分钟

**预期输出**：
```
INFO: rkllm-toolkit version: 1.3.0
Loading Qwen2.5-1.5B-Instruct model...
Building RKLLM model with W8A8 quantization...
...（中间会有一些构建日志）...
Exporting RKLLM model...
Model conversion completed successfully!
```

**验证输出**：
```bash
ls -lh Qwen2.5-1.5B-Instruct_W8A8_RK3576.rkllm
```

文件大小应该在 1.5GB 左右。

### 步骤 6：打包待传输文件

```bash
# 创建打包目录
mkdir -p ~/RK-AI/deploy_package_1.5b

# 复制模型文件
cp ~/RK-AI/rknn-llm/examples/export/Qwen2.5-1.5B-Instruct_W8A8_RK3576.rkllm ~/RK-AI/deploy_package_1.5b/

# 复制编译产物（如果已编译过 0.5B 的 demo，可以复用）
cp -r ~/RK-AI/rknn-llm/examples/rkllm_api_demo/deploy/install/demo_Linux_aarch64/* ~/RK-AI/deploy_package_1.5b/

# 复制频率固定脚本
cp ~/RK-AI/rknn-llm/scripts/fix_freq_rk3576.sh ~/RK-AI/deploy_package_1.5b/

# 打包
cd ~/RK-AI
zip -r deploy_package_1.5b.zip deploy_package_1.5b/

echo "打包完成！"
ls -lh deploy_package_1.5b.zip
```

---

## 常见问题处理

### 问题 1：hf 命令不存在

```bash
# 安装 huggingface_hub
pip install huggingface_hub
```

### 问题 2：下载速度慢或失败

重试或使用 Python 脚本下载：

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

### 问题 3：转换时内存不足

减小 `max_context` 参数，从 8192 降到 4096：

```bash
# 修改 convert_qwen25_1.5b.py 中的 max_context=4092
# 或者直接用 sed 修改
sed -i 's/max_context=8192/max_context=4096/' convert_qwen25_1.5b.py
python convert_qwen25_1.5b.py
```

### 问题 4：build() 或 load_huggingface() 参数错误

先查看正确的 API 签名：

```bash
python -c "from rkllm.api import RKLLM; rkllm = RKLLM(); import inspect; print('load_huggingface:', inspect.signature(rkllm.load_huggingface)); print('build:', inspect.signature(rkllm.build))"
```

根据输出调整参数名。

---

## 完成标准

当以下条件都满足时，任务完成：

- ✅ 模型文件 `Qwen2.5-1.5B-Instruct_W8A8_RK3576.rkllm` 已生成
- ✅ 文件大小约 1.5GB
- ✅ `deploy_package_1.5b.zip` 已打包
- ✅ 转换过程无报错

完成后请告知，并提供：
1. 最终生成的 rkllm 文件路径
2. 文件大小
3. 转换过程中是否有任何警告或错误

---

**文档版本**: v1.0  
**创建日期**: 2026-06-26
