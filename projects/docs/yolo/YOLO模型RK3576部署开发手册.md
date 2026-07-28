# YOLO 模型 RK3576 部署开发手册

> **目标平台**：RK3576（6 TOPS NPU，3 核）
> **适用模型**：YOLOv5 / YOLOv6 / YOLOv7 / YOLOv8 / YOLOv10 / YOLO11 / YOLO26
> **工具链**：RKNN-Toolkit2 v2.3.2 / Ultralytics
> **实测性能**：YOLO11n INT8 量化后 FPS 14.8（优化 sigmoid 后处理）
> **更新日期**：2026-07-27

---

## 一、概述

### 1.1 RK3576 NPU 简介

RK3576 搭载 6 TOPS 算力的 NPU（3 核），支持 INT8 / INT16 / FP16 混合精度推理。与 RK3588 共享相同的 RKNPU v2 架构，因此 rknn_model_zoo 中面向 RK3588 的示例同样适用于 RK3576。

### 1.2 部署流程总览

```
训练好的 YOLO 模型 (.pt)
        │
        ▼
    ┌─────────────────────────────────────┐
    │  方案 A：Ultralytics 直接导出        │  ← 推荐快速验证
    │  yolo export format=rknn name=rk3576 │
    │  输出: FP16 精度, FPS ~8            │
    └───────────────┬─────────────────────┘
                    │
    ┌───────────────▼─────────────────────┐
    │  方案 C：INT8 量化部署                │  ← 推荐生产部署（最高性能）
    │  .pt → .onnx → 移除sigmoid → .rknn  │
    │  输出: INT8 精度, FPS ~15           │
    └───────────────┬─────────────────────┘
                    │
    ┌───────────────▼─────────────────────┐
    │  方案 B：RKNN Model Zoo 完整流程      │  ← 推荐生产部署
    │  .pt → .onnx → .rknn → C++ Demo     │
    └───────────────┬─────────────────────┘
                    │
                    ▼
            RK3576 开发板推理
        ┌──────────────────────┐
        │ Python 推理 (快速验证) │
        │ C++ 推理 (生产部署)    │
        └──────────────────────┘
```

### 1.3 方案对比

| 对比项 | 方案 A：Ultralytics 直接导出 | 方案 C：INT8 量化部署 | 方案 B：RKNN Model Zoo |
|--------|---------------------------|---------------------|----------------------|
| 适用模型 | YOLOv8 / YOLO11 / YOLO26 等 Ultralytics 系 | 所有 YOLO 版本 | 所有 YOLO 版本（含 v5/v6/v7/v10） |
| 量化方式 | FP16（默认） | INT8（需手动转换） | FP16 / INT8（可选） |
| 部署形式 | Python（ultralytics 库） | C++（自定义后处理） | Python + C++ |
| 推理性能 | 中等（FP16，Python 开销） | 最优（INT8，C++ 优化） | 最优（INT8，C++ zero-copy） |
| 上手难度 | 低（3 行命令） | 中（需修改 ONNX + 量化） | 中（需交叉编译） |
| 推荐场景 | 快速验证、原型开发 | 生产部署、性能优先 | 生产部署、官方示例 |
| 实测 FPS | ~8 | ~15 | ~15 |

---

## 二、环境准备

### 2.1 PC 端（模型转换环境）

| 项目 | 要求 |
|------|------|
| 系统 | Ubuntu 20.04 / 22.04 x86_64 |
| Python | 3.8 ~ 3.10 |
| 内存 | 建议 16 GB+ |
| 磁盘 | 20 GB+ 可用空间 |
| 网络 | 可访问 GitHub / Hugging Face |

#### 2.1.1 安装 RKNN-Toolkit2（方案 A/B 通用）

```bash
# 创建 Conda 环境（强烈推荐）
conda create -n rknn_yolo python=3.10
conda activate rknn_yolo

# 安装 RKNN-Toolkit2（请根据 Python 版本选择对应 whl）
# 下载地址：https://github.com/airockchip/rknn-toolkit2/releases
pip install rknn_toolkit2-2.3.2-cp310-cp310-linux_x86_64.whl

# 验证安装
python -c "from rknn.api import RKNN; print('RKNN-Toolkit2 installed successfully')"
```

#### 2.1.2 安装 Ultralytics（方案 A 必需）

```bash
pip install ultralytics onnx onnxruntime
```

#### 2.1.3 安装交叉编译工具链（方案 B 必需）

```bash
sudo apt install gcc-aarch64-linux-gnu g++-aarch64-linux-gnu

# 验证
aarch64-linux-gnu-gcc --version
```

#### 2.1.4 克隆 rknn_model_zoo（方案 B 必需）

```bash
cd ~/RK-AI
git clone https://github.com/airockchip/rknn_model_zoo.git --depth 1
# 注：若已有 rknn-llm/tools/rknn_model_zoo，可直接使用
```

### 2.2 开发板端（RK3576 部署环境）

| 项目 | 要求 |
|------|------|
| 系统 | Debian 12 / Ubuntu aarch64 |
| NPU 驱动 | v0.9.8+（`dmesg | grep rknpu` 确认） |
| RKNN Runtime | v2.3.2（与 PC 端 toolkit2 版本一致） |
| 内存 | 建议 4 GB+ |
| 用户 | root 或具有 sudo 权限 |

确认 NPU 驱动状态：

```bash
# 检查 NPU 设备
ls /dev/dri/  # 应显示 renderD128 等节点

# 检查 RKNN Runtime 版本
strings /usr/lib/librknnrt.so | grep "RKNN"
```

> **注意**：RK3576 的 NPU 驱动和 Runtime 通常随板级支持包（BSP）一起提供。如果缺少，可从 [Rockchip 官方](https://github.com/airockchip/rknn-toolkit2) 获取。

---

## 三、方案 A：Ultralytics 直接导出 RKNN（快速入门）

### 3.1 导出 RKNN 模型

```bash
# 方法 1：CLI 导出
yolo export model=yolov8n.pt format=rknn name=rk3576

# 方法 2：Python 脚本导出
python -c "
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
model.export(format='rknn', name='rk3576')
"
```

导出完成后，会在当前目录生成 `yolov8n_rknn_model/` 文件夹，包含：
- `yolov8n_rknn_model/metadata.yaml` - 模型元信息
- `yolov8n_rknn_model/yolov8n.rknn` - RKNN 模型文件

支持的目标平台参数（`name` 参数）：

| 平台 | name 值 |
|------|---------|
| RK3576 | `rk3576` |
| RK3588 | `rk3588` |
| RK3566 | `rk3566` |
| RK3568 | `rk3568` |

### 3.2 在开发板上运行推理

将 `yolov8n_rknn_model/` 文件夹拷贝到 RK3576 开发板：

```bash
# 方式 1：scp 传输
scp -r yolov8n_rknn_model/ root@<板端IP>:/root/

# 方式 2：U盘 / ADB 等
```

在开发板上安装 ultralytics 并运行：

```bash
# 安装依赖
pip install ultralytics

# CLI 推理
yolo predict model='./yolov8n_rknn_model' source='bus.jpg'

# Python API 推理
python -c "
from ultralytics import YOLO
model = YOLO('./yolov8n_rknn_model')
results = model('bus.jpg')
results[0].show()
"
```

### 3.3 自定义模型导出

如果您训练了自己的 YOLO 模型（如 `best.pt`），同样可以直接导出：

```bash
yolo export model=best.pt format=rknn name=rk3576 imgsz=640
```

> **注意**：Ultralytics 直接导出的 RKNN 为 FP16 精度。如需 INT8 量化以获得最佳性能，请使用方案 C。

---

## 三-B、方案 C：INT8 量化部署（最高性能，实测 FPS 14.8）

### 3B.1 方案概述

**方案 C 是本项目的实际部署方案**，通过手动 INT8 量化实现最高性能：

| 指标 | 数值 |
|------|------|
| 实测 FPS | 14.8 |
| NPU 推理耗时 | ~42ms |
| 后处理耗时 | ~10ms |
| 模型大小 | 11MB |
| 优化点 | 移除 ONNX sigmoid + 后处理 sigmoid 优化 |

**核心流程**：
```
1. 导出 ONNX 模型
2. 移除末尾 sigmoid 节点（关键！）
3. 准备校准数据集（200 张）
4. rknn-toolkit2 INT8 量化
5. C++ 后处理（手动 sigmoid + NMS）
```

### 3B.2 为什么需要移除 Sigmoid？

**问题**：INT8 量化时，sigmoid 输出 [0,1] 会被映射到 zero point，导致类别分数全为 0。

**原理**：
- sigmoid 输出范围 [0, 1]
- INT8 量化范围 [-128, 127]
- 量化映射：`q = round(x / scale) + zero_point`
- 当 x ∈ [0,1] 时，q ≈ zero_point
- 反量化后：`x ≈ (q - zero_point) * scale = 0`

**解决方案**：
- 从 ONNX 模型中移除最后的 sigmoid 节点
- 模型输出 raw logits（范围 [-10, 10]）
- 在后处理中手动计算 sigmoid

### 3B.3 移除 Sigmoid 的完整代码

```python
import onnx

# 加载模型
model = onnx.load('yolo11n.onnx')

# 找到末尾的 sigmoid 节点（输出层）
sigmoid_node = None
for node in model.graph.node:
    if node.op_type == 'Sigmoid' and 'model.23' in node.name:
        sigmoid_node = node
        print(f"找到 sigmoid: {node.name}")
        break

if sigmoid_node is None:
    print("未找到 sigmoid 节点")
    exit(1)

# 获取 sigmoid 的输入和输出
sigmoid_input = sigmoid_node.input[0]
sigmoid_output = sigmoid_node.output[0]

# 修改模型输出名称（跳过 sigmoid）
for output in model.graph.output:
    if output.name == sigmoid_output:
        output.name = sigmoid_input
        print(f"修改输出: {sigmoid_output} -> {sigmoid_input}")

# 移除 sigmoid 节点
model.graph.node.remove(sigmoid_node)

# 保存
onnx.save(model, 'yolo11n-nosigmoid.onnx')
print("已保存无 sigmoid 模型")
```

### 3B.4 准备校准数据集

```python
import os
import cv2
import numpy as np

DATASET_DIR = 'calibration_dataset'
NUM_CALIB = 200
IMG_SIZE = 640

os.makedirs(DATASET_DIR, exist_ok=True)

# 收集图片（从实际部署场景采集）
images = []
for src in ['dataset1/', 'dataset2/']:
    for f in os.listdir(src):
        if f.endswith(('.jpg', '.png')):
            images.append(os.path.join(src, f))

print(f"找到 {len(images)} 张图片")

# 随机选择并预处理
np.random.shuffle(images)
count = 0
for img_path in images[:NUM_CALIB * 3]:
    try:
        img = cv2.imread(img_path)
        if img is None:
            continue
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        out_path = os.path.join(DATASET_DIR, f'calib_{count:04d}.jpg')
        cv2.imwrite(out_path, img)
        count += 1
        if count >= NUM_CALIB:
            break
    except:
        continue

print(f"校准数据集: {count} 张图片")

# 生成 dataset.txt
with open(os.path.join(DATASET_DIR, 'dataset.txt'), 'w') as f:
    for fname in sorted(os.listdir(DATASET_DIR)):
        if fname.endswith('.jpg'):
            f.write(os.path.join(DATASET_DIR, fname) + '\n')
```

### 3B.5 INT8 量化转换

```python
from rknn.api import RKNN

rknn = RKNN(verbose=True)

# 配置
rknn.config(
    mean_values=[[0, 0, 0]],
    std_values=[[255, 255, 255]],
    target_platform='rk3576',
    optimization_level=3,
    quantized_dtype='w8a8',  # 权重和激活都 8-bit
)

# 加载无 sigmoid 的 ONNX
rknn.load_onnx('yolo11n-nosigmoid.onnx')

# 构建（INT8 量化）
rknn.build(
    do_quantization=True,
    dataset='calibration_dataset/dataset.txt'
)

# 导出
rknn.export_rknn('yolo11n-rk3576-int8.rknn')

rknn.release()
print("INT8 模型已生成")
```

### 3B.6 后处理代码优化

**优化 sigmoid 计算**（减少 72% 后处理时间）：

```cpp
// 原始代码：对每个类别都做 sigmoid（672,000 次）
for (int c = 0; c < 80; c++) {
    float s = output_data[(4 + c) * 8400 + box_idx];
    s = 1.0f / (1.0f + expf(-s));  // sigmoid
    if (s > 0.25) { ... }
}

// 优化后：只对最大值做 sigmoid（8,400 次）
float max_raw = -1e9f;
int max_cls = -1;
for (int c = 0; c < 80; c++) {
    float s = output_data[(4 + c) * 8400 + box_idx];
    if (s > max_raw) {
        max_raw = s;
        max_cls = c;
    }
}
// 只对最大值做 sigmoid
max_raw = 1.0f / (1.0f + expf(-max_raw));
if (max_raw < 0.25) continue;
```

**优化原理**：
- sigmoid 是单调递增函数：`sigmoid(x) > sigmoid(y) ⟺ x > y`
- 因此 `argmax(sigmoid(x)) = argmax(x)`
- 只需找最大值，再做 1 次 sigmoid

### 3B.7 部署到开发板

```bash
# 上传模型
scp yolo11n-rk3576-int8.rknn root@200.200.200.149:/root/camera_demo/

# SSH 登录
ssh root@200.200.200.149

# 运行
cd /root/camera_demo
./camera_demo yolo11n-int8.rknn coco_80_labels_list.txt 0 1
```

### 3B.8 性能验证

```bash
# 查看日志
tail -f camera.log
```

**预期输出**：
```
[DEBUG] Output range: [-5.2, 8.7], max class score: 8.7 (cls 0)
[DEBUG] Boxes with score>0.5: 12, >0.25: 45, >0.1: 230
[PERF] preprocess:1.0ms input:1.5ms NPU:42.3ms output:2.3ms postprocess:10.3ms total:57.4ms
[Frame   10] YOLO+NPU: 57.4 ms | FPS: 17.4 | Objects: 2
```

### 3B.9 常见问题

**Q: 为什么类别分数全为 0？**
- A: 检查是否移除了 ONNX 中的 sigmoid 节点

**Q: 为什么检测不到目标？**
- A: 降低置信度阈值（0.25 → 0.20），或重新量化

**Q: 为什么 FPS 只有 14.8？**
- A: NPU 推理 42ms 是硬件瓶颈，理论极限 ~23 FPS

---

## 四、方案 B：RKNN Model Zoo 完整流程（生产部署）

### 4.1 获取模型

#### 4.1.1 方式一：下载官方预转换模型

YOLO 系列官方 RKNN 模型下载链接（来自 Rockchip 官方）：

| 模型 | ONNX 下载 |
|------|-----------|
| YOLOv5s | [yolov5s_relu.onnx](https://ftrg.zbox.filez.com/v2/delivery/data/95f00b0fc900458ba134f8b180b3f7a1/examples/yolov5/yolov5s_relu.onnx) |
| YOLOv8n | [yolov8n.onnx](https://ftrg.zbox.filez.com/v2/delivery/data/95f00b0fc900458ba134f8b180b3f7a1/examples/yolov8/yolov8n.onnx) |
| YOLO11n | [yolo11n.onnx](https://ftrg.zbox.filez.com/v2/delivery/data/95f00b0fc900458ba134f8b180b3f7a1/examples/yolo11/yolo11n.onnx) |

```bash
cd ~/RK-AI/rknn-llm/tools/rknn_model_zoo/examples/yolov8/model
# 手动下载 ONNX 模型放到此目录
```

#### 4.1.2 方式二：从 PyTorch 导出 ONNX（自定义模型）

##### YOLOv8 / YOLO11 / YOLO26（Ultralytics 系）

使用 Rockchip 优化版的 YOLO 源码导出（关键：ONNX 输出头必须为 3 组，与 RKNN 后处理兼容）：

```bash
# 克隆 Rockchip 优化版 YOLOv8
git clone https://github.com/airockchip/ultralytics_yolov8.git
cd ultralytics_yolov8

# 导出 ONNX
python -c "
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
model.export(format='onnx', opset=12, simplify=True, imgsz=640)
"
```

> **关键**：必须使用 Rockchip 优化版仓库导出，输出格式为 3 组检测头（box、cls、sum），与 rknn_model_zoo 的 C++ 后处理兼容。如果用官方 ultralytics 直接导 ONNX，输出结构不同，需要自行实现后处理。

##### YOLOv5

```bash
# 克隆 Rockchip 优化版 YOLOv5
git clone https://github.com/airockchip/yolov5.git
cd yolov5

# 导出 ONNX
python export.py --weights yolov5s.pt --include onnx --simplify --opset 12
```

### 4.2 转换为 RKNN 格式

#### 4.2.1 使用官方 convert.py 脚本

```bash
cd ~/RK-AI/rknn-llm/tools/rknn_model_zoo/examples/yolov8/python

# FP16（不量化，精度无损）
python convert.py ../model/yolov8n.onnx rk3576 fp ../model/yolov8n_fp.rknn

# INT8（量化，性能最优）
python convert.py ../model/yolov8n.onnx rk3576 i8 ../model/yolov8n_i8.rknn
```

#### 4.2.2 自定义转换脚本

若需要精细控制量化参数（如混合量化、校准数据集），创建 `convert_custom.py`：

```python
import os
import cv2
import numpy as np
from rknn.api import RKNN

ONNX_MODEL = 'yolov8n.onnx'
RKNN_MODEL = 'yolov8n_rk3576_i8.rknn'
DATASET = 'calibration_data.txt'  # 校准图片路径列表
QUANTIZE = True  # True=INT8, False=FP16

# 创建 RKNN 对象
rknn = RKNN(verbose=False)

# 1. 配置
rknn.config(
    mean_values=[[0, 0, 0]],
    std_values=[[255, 255, 255]],
    target_platform='rk3576',
    quant_img_RGB2BGR=True,     # YOLO 训练用 BGR，需转换
    quantized_algorithm='normal',
    quantized_method='channel',  # 逐通道量化
)

# 2. 加载 ONNX 模型
ret = rknn.load_onnx(ONNX_MODEL)
assert ret == 0, f"load_onnx failed: {ret}"

# 3. 构建 RKNN 模型
ret = rknn.build(
    do_quantization=QUANTIZE,
    dataset=DATASET if QUANTIZE else None,
    rknn_batch_size=1,
)
assert ret == 0, f"build failed: {ret}"

# 4. 导出 RKNN
ret = rknn.export_rknn(RKNN_MODEL)
assert ret == 0, f"export_rknn failed: {ret}"

# 5. 可选：在 PC 上模拟推理验证
rknn.release()
```

```bash
# 运行转换
python convert_custom.py
```

#### 校准数据集制作规范

创建 `calibration_data.txt`，每行一个图片路径：

```
./calibration_images/img_0001.jpg
./calibration_images/img_0002.jpg
...
```

要求：
- 覆盖部署场景的多样本（光照、角度、目标类别）
- 建议 200~500 张，至少 50 张
- 图片预处理（resize 到 640x640）由 toolkit 自动处理

### 4.3 交叉编译 C++ Demo

#### 4.3.1 基本编译

```bash
cd ~/RK-AI/rknn-llm/tools/rknn_model_zoo

# 设置交叉编译器
export GCC_COMPILER=aarch64-linux-gnu

# 编译 YOLOv8
bash build-linux.sh -t rk3576 -a aarch64 -d yolov8

# 编译 YOLO11
bash build-linux.sh -t rk3576 -a aarch64 -d yolo11

# 编译 YOLOv5
bash build-linux.sh -t rk3576 -a aarch64 -d yolov5
```

编译完成后，可执行文件和模型文件在：
```
install/rk3576_linux_aarch64/rknn_yolov8_demo/
├── rknn_yolov8_demo          # 主程序
├── rknn_yolov8_demo_zero_copy  # Zero-copy 优化版（推荐使用）
├── model/
│   ├── bus.jpg                # 测试图片
│   ├── coco_80_labels_list.txt  # COCO 标签文件
│   └── yolov8n.rknn           # 模型文件（需要手动放入）
└── lib/                       # 运行时库
```

#### 4.3.2 编译选项说明

| 参数 | 说明 |
|------|------|
| `-t rk3576` | 目标芯片 |
| `-a aarch64` | 架构（64 位 ARM） |
| `-d yolov8` | demo 名称（对应 examples/ 下的目录） |
| `-b Debug` | 调试模式（可选） |
| `-r` | 禁用 RGA（使用 CPU 缩放，可选） |
| `-j` | 禁用 libjpeg（避免与 opencv 冲突，可选） |

### 4.4 部署到开发板

#### 4.4.1 传输文件

```bash
# 将编译产物传输到开发板
scp -r install/rk3576_linux_aarch64/rknn_yolov8_demo/ root@<板端IP>:/root/

# 若开发板缺少 librknnrt.so，单独传输
scp 3rdparty/rknpu2/Linux/rk3576/aarch64/librknnrt.so root@<板端IP>:/usr/lib/
```

#### 4.4.2 运行推理

```bash
# 在开发板上执行
cd /root/rknn_yolov8_demo

# 普通版推理
./rknn_yolov8_demo model/yolov8n.rknn model/bus.jpg

# Zero-copy 版推理（性能更好，推荐）
./rknn_yolov8_demo_zero_copy model/yolov8n.rknn model/bus.jpg
```

#### 4.4.3 API 命令行参数

```bash
./rknn_yolov8_demo <rknn模型路径> <输入图片路径>
```

输入支持：
- 单张图片（如 `bus.jpg`）
- 图片目录（如 `./test_images/`）

---

## 五、各 YOLO 版本部署对照表

| YOLO 版本 | rknn_model_zoo 目录 | 后处理文件 | 支持 INT8 | 备注 |
|-----------|---------------------|-----------|-----------|------|
| YOLOv5 | `examples/yolov5/` | `postprocess.cc` | 是 | 成熟稳定 |
| YOLOv6 | `examples/yolov6/` | `postprocess.cc` | 是 | |
| YOLOv7 | `examples/yolov7/` | `postprocess.cc` | 是 | |
| YOLOv8 | `examples/yolov8/` | `postprocess.cc` | 是 | 最常用 |
| YOLOv8-Seg | `examples/yolov8_seg/` | 分割后处理 | 是 | 实例分割 |
| YOLOv8-Pose | `examples/yolov8_pose/` | 关键点后处理 | 是 | 姿态估计 |
| YOLOv8-OBB | `examples/yolov8_obb/` | 旋转框后处理 | 是 | 旋转目标检测 |
| YOLOv10 | `examples/yolov10/` | `postprocess.cc` | 是 | NMS-free |
| YOLO11 | `examples/yolo11/` | `postprocess.cc` | 是 | 最新版 |
| YOLOX | `examples/yolox/` | `postprocess.cc` | 是 | |
| PP-YOLOE | `examples/ppyoloe/` | `postprocess.cc` | 是 | |

### YOLO 模型选择建议

| 模型 | 参数量 | RK3576 预期 FPS（INT8） | 推荐场景 |
|------|--------|----------------------|---------|
| YOLOv5s | 7.2M | ~150+ | 轻量部署 |
| YOLOv8n | 3.2M | ~200+ | 实时检测 |
| YOLOv8s | 11.2M | ~120+ | 平衡方案 |
| YOLO11n | 2.6M | ~250+ | 极致速度 |
| YOLO11s | 9.4M | ~140+ | 高精度实时 |

> 以上 FPS 为经验估算值，实际性能受模型输入尺寸、量化方式、开发板电源模式等因素影响。

### 实测性能数据（YOLO11n）

**测试环境**：
- 开发板：RK3576（6 TOPS NPU）
- 模型：YOLO11n（2.6M 参数）
- 输入尺寸：640×640
- 摄像头：USB 摄像头 640×480
- 显示：MIPI 屏幕实时显示

**性能对比**：

| 精度 | 模型大小 | 总耗时 | NPU推理 | 后处理 | FPS | 备注 |
|------|---------|--------|---------|--------|-----|------|
| FP16 | 13 MB | ~120 ms | ~85 ms | ~5 ms | ~8 | Ultralytics 直接导出 |
| INT8 | 11 MB | ~57 ms | ~42 ms | ~10 ms | ~15 | rknn-toolkit2 量化 |
| INT8 优化版 | 11 MB | 显示:~33ms, 推理:~67ms | ~42 ms | ~10 ms | 显示:~30, 推理:~15 | 多线程+跳帧，每 2 帧推理一次 |

> **跳帧策略说明**：优化版采用 3 线程流水线（Capture / Inference / Display），Inference 线程每 2 帧执行一次推理，Display 线程每帧刷新画面。跳过的帧复用上一次的检测结果绘制检测框，从而实现显示帧率翻倍（~14 → ~30 FPS），而推理帧率保持不变（~15 FPS）。适合对画面流畅度要求高的实时监控场景。

**INT8 量化性能分解**（实测）：
```
总帧耗时: ~68 ms (14.8 FPS)
├─ 预处理: 1.0 ms (2%)    ← LetterBox + BGR→RGB
├─ 输入设置: 1.5 ms (2%)  ← rknn_inputs_set
├─ NPU 推理: 42 ms (62%)  ← rknn_run (硬件瓶颈)
├─ 输出获取: 2.3 ms (3%)  ← rknn_outputs_get (含 INT8→FP32 反量化)
├─ 后处理: 10 ms (15%)    ← 解析 + sigmoid + NMS + 坐标还原
└─ 显示+绘制: ~11 ms (16%)← OpenCV imshow + rectangle + putText
```

**关键发现**：
1. **NPU 推理是主要瓶颈**（占 62%），这是 RK3576 NPU 的硬件极限
2. **后处理优化效果显著**：通过 sigmoid 优化，从 37 ms 降到 10 ms（减少 72%）
3. **理论极限 FPS**：1000 ms / 42 ms ≈ 23 FPS（仅 NPU 推理）
4. **实际极限 FPS**：~15 FPS（含前后处理和显示）

---

## 六、性能调优指南

### 6.1 量化调优（INT8 精度优化）

若 INT8 量化后精度下降超过 1%，按以下步骤排查：

**第 1 步：确认是量化问题还是前后处理问题**

```bash
# 先转 FP16 模型，与 INT8 对比
python convert.py ../model/yolov8n.onnx rk3576 fp ../model/yolov8n_fp.rknn

# 分别在板端运行对比 mAP
```

- FP16 掉点 > 0.5%：预处理/后处理/算子对齐问题
- FP16 正常、INT8 掉点 > 1%：量化参数问题

**第 2 步：优化校准数据集**

- 确保校准集覆盖真实场景
- 图片数量 200~500 张
- 使用 `quantized_algorithm='normal'`（默认）

**第 3 步：混合量化**

对敏感层保留 FP16，其他层 INT8：

```python
rknn.config(
    target_platform='rk3576',
    quantized_method='channel',
    quantized_dtype='asymmetric_quantized-8',   # INT8
    custom_quantize_policy=[
        # 示例：对检测头最后几层跳过量化
        {'type': 'skip', 'op_types': ['Conv']},
    ]
)
```

**第 4 步：QAT 量化感知训练**

如果上述方法仍无法满足精度要求，需在训练阶段引入 QAT。参考 [Rockchip QAT 工具](https://github.com/airockchip/rknn-toolkit2/tree/master/rknn_toolkit2/qat)。

### 6.2 NPU 性能优化

| 优化手段 | 预期提升 | 说明 |
|---------|---------|------|
| Zero-copy 模式 | 10~20% | 减少内存拷贝 |
| INT8 量化 | 2~3x vs FP16 | 大幅提升吞吐 |
| 固定 NPU 频率 | 稳定性能 | 避免降频 |
| 减小输入尺寸 | 线性提升 | 如 640→416 |
| 使用 RGA 硬件缩放 | 减少 CPU 负载 | `-r` 禁用 RGA 以测试 |
| 多线程流水线 + 跳帧 | 显示帧率翻倍 | Capture/Inference/Display 三线程并行，每 2 帧推理一次，显示帧率由 ~15 提升至 ~30 |

固定 NPU 频率以稳定性能：

```bash
# RK3576 固定 NPU 频率脚本（根据实际路径调整）
echo performance > /sys/class/devfreq/fdab0000.npu/governor
cat /sys/class/devfreq/fdab0000.npu/available_frequencies
# 如输出: 100000000 200000000 300000000 400000000 500000000 600000000
echo 1000000000 > /sys/class/devfreq/fdab0000.npu/max_freq
```

### 6.3 零拷贝（Zero-Copy）模式

rknn_model_zoo 中的 C++ demo 默认编译 `zero_copy` 版本。零拷贝模式下，NPU 直接访问输入图像内存，避免 CPU→NPU 的内存拷贝，可显著减少推理延迟。

启用条件：
- RK3576（RKNPU v2）默认支持
- 编译时自动生成 `${PROJECT_NAME}_zero_copy` 可执行文件

---

## 七、视频流推理（进阶）

### 7.1 USB 摄像头实时检测

利用 OpenCV 读取摄像头，循环送入 RKNN 模型推理。以下为简化示例框架：

```cpp
// 伪代码框架
cv::VideoCapture cap(0);  // USB 摄像头
rknn_init(ctx, model_path, ...);

while (true) {
    cv::Mat frame;
    cap >> frame;

    // 预处理（resize + 归一化）
    cv::resize(frame, resized, cv::Size(640, 640));

    // NPU 推理
    rknn_run(ctx, inputs, ...);

    // 后处理（NMS + 画框）
    postprocess(outputs, frame);

    // 显示
    imshow("YOLO Detection", frame);
    if (cv::waitKey(1) == 'q') break;
}
```

Forlinx OK3576-C 开发板参考步骤：
1. 连接 USB 摄像头到开发板
2. 连接 HDMI/MIPI 显示器
3. 运行集成摄像头推理的 C++ 程序

### 7.2 多线程流水线

为获得最大帧率，可采用 3 线程流水线 + 跳帧策略：

```
Thread 1 (Capture):  摄像头读取 → 共享缓冲区
Thread 2 (Inference): 预处理 → NPU 推理 → 后处理 → 绘制检测框
Main  Thread (Display): 显示画面 → FPS 统计
```

- **跳帧策略**：Inference 线程每 2 帧推理一次，Display 线程每帧刷新
- **显示帧率翻倍**：从 ~14 FPS 提升到 ~30 FPS，推理帧率保持 ~15 FPS
- 每个线程通过环形缓冲区（ring buffer）传递数据，实现流水线并行
- 实际生产中 `camera_optimized.cpp` 即采用此架构

---

## 八、常见问题（FAQ）

### Q1: Ultralytics 直接导出的 RKNN 和 Model Zoo 转换的有何区别？

Ultralytics 导出的是 **FP16 精度 + Python 运行时** 方案，模型内部包含完整的后处理逻辑（NMS 等）。Model Zoo 方案将后处理放在 CPU 端 C++ 完成，模型本身只保留推理部分，支持 INT8 量化以获得最佳性能。

### Q2: 转换时报 "E RKNN: unsupported ops" 错误怎么办？

通常是 ONNX 模型中包含 RKNPU 不支持的算子。解决：
1. 使用 Rockchip 优化版源码导出 ONNX
2. 简化模型结构，避免使用自定义算子
3. 检查 ONNX opset 版本（建议 opset 12）

### Q3: 为什么我的自定义模型转 INT8 后精度下降很多？

常见原因：
1. 校准数据集与真实场景分布不一致 → 优化校准集
2. 模型包含对量化敏感的层（如检测头） → 尝试混合量化
3. 预处理参数不对齐（mean/std/RGB->BGR） → 检查配置

### Q4: 如何在板端运行 Python 推理？

rknn_model_zoo 的 YOLO 目录下通常包含 `python/` 子目录：

```bash
cd rknn_model_zoo/examples/yolov8/python
python3 yolov8.py --model_path ../model/yolov8n.rknn --img_save
```

### Q5: RK3576 与 RK3588 的 NPU 有何异同？

| 特性 | RK3576 | RK3588 |
|------|--------|--------|
| NPU 算力 | 6 TOPS | 6 TOPS |
| NPU 核心 | 3 核 | 3 核 |
| 架构 | RKNPU v2 | RKNPU v2 |
| 内存带宽 | 中 | 高 |
| 工具兼容性 | 完全兼容 | 完全兼容 |

由于共享 RKNPU v2 架构，面向 RK3588 转换的 RKNN 模型可直接在 RK3576 上运行。

---

## 九、参考资源

### 官方资源
- [rknn-toolkit2 GitHub](https://github.com/airockchip/rknn-toolkit2)
- [rknn_model_zoo GitHub](https://github.com/airockchip/rknn_model_zoo)
- [Ultralytics RKNN 集成文档](https://docs.ultralytics.com/integrations/rockchip-rknn/)

### 模型仓库
- [Rockchip 优化版 YOLOv5](https://github.com/airockchip/yolov5)
- [Rockchip 优化版 Ultralytics YOLOv8](https://github.com/airockchip/ultralytics_yolov8)
- [Rockchip 优化版 YOLO11](https://github.com/airockchip/ultralytics_yolo11)

### 开发板资料
- [Radxa RK3576 文档](https://docs.radxa.com/)
- [Forlinx OK3576-C 开发指南](https://www.forlinx.net/)

### 本项目相关
- [RKNN-LLM 技术说明](../llm/rknn-llm技术说明.md)
- [Paraformer ASR 部署手册](../voice/01-第一阶段-Paraformer语音识别部署手册.md)

---

**文档版本**: v1.0
**创建日期**: 2026-07-27
**适用项目**: RK-AI / RK3576 YOLO 部署
