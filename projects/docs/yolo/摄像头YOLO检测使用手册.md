# RK3576 摄像头 YOLO 实时检测使用手册

> **版本**: v2.0
> **日期**: 2026-07-27
> **适用**: RK3576 开发板 + USB 摄像头
> **实测性能**: INT8 量化后 FPS 14.8（优化 sigmoid 后处理）

***

## 〇、实时检测框原理（核心知识点）

### 0.1 YOLO 检测流程全景

```
USB 摄像头 (640×480 RGB)
        │
        ▼
┌─────────────────────────────────────────┐
│  1. LetterBox 预处理                     │
│  • 保持宽高比缩放到 640×640              │
│  • 不足部分填充灰色 (114,114,114)        │
│  • BGR → RGB 转换                       │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│  2. RKNN NPU 推理                        │
│  • INT8 量化模型 (yolo11n-int8.rknn)     │
│  • 输入: 1×640×640×3 (UINT8)            │
│  • 输出: 1×84×8400 (FP32)               │
│  • 推理耗时: ~42ms                       │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│  3. 后处理 (CPU)                         │
│  • 解析 84×8400 输出张量                 │
│  • 提取 8400 个候选框                    │
│  • 对每个框计算 80 个类别的置信度        │
│  • 置信度阈值过滤 (0.25)                 │
│  • NMS 非极大值抑制 (IoU 0.45)          │
│  • 坐标还原到原图                        │
│  • 处理耗时: ~10ms                       │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│  4. 绘制检测框                           │
│  • cv::rectangle 画框                   │
│  • cv::puttext 标注类别+置信度           │
│  • 不同类别使用不同颜色                  │
└──────────────────┬──────────────────────┘
                   │
                   ▼
          MIPI/HDMI 显示器
```

### 0.2 YOLO 输出张量解析

YOLO11n 模型输出格式：`1 × 84 × 8400`

```
维度 0 (batch): 1          ← 单张图片
维度 1 (channels): 84      ← 4 (bbox坐标) + 80 (COCO类别数)
维度 2 (anchors): 8400     ← 候选框数量

内存布局 (NHWC):
┌─────────────────────────────────────────────┐
│ [batch=0][channel=0..3][anchor=0..8399]     │
│   → bbox: cx, cy, w, h (8400个框的坐标)     │
├─────────────────────────────────────────────┤
│ [batch=0][channel=4..83][anchor=0..8399]    │
│   → class scores: 80个类别的得分 (8400个框) │
└─────────────────────────────────────────────┘

索引计算:
  bbox[c][b] = output_data[c * 8400 + b]        // c ∈ [0,3]
  score[c][b] = output_data[(4+c) * 8400 + b]   // c ∈ [0,79]
```

**8400 个候选框的来源**：

- 输入尺寸 640×640
- 3 个检测头 (stride=8, 16, 32)
- 每个位置的候选框数:
  - stride=8: 80×80 = 6400 个
  - stride=16: 40×40 = 1600 个
  - stride=32: 20×20 = 400 个
  - **总计: 6400 + 1600 + 400 = 8400 个**

### 0.3 置信度计算与 Sigmoid 优化

**原始流程**：

```cpp
for (int c = 0; c < 80; c++) {
    float raw_score = output_data[(4 + c) * 8400 + box_idx];
    float prob = 1.0f / (1.0f + expf(-raw_score));  // sigmoid
    if (prob > 0.25) { ... }
}
```

**优化后流程**（减少 72% 后处理时间）：

```cpp
// 第1步：找最大 raw score（不做 sigmoid）
float max_raw = -1e9f;
int max_cls = -1;
for (int c = 0; c < 80; c++) {
    float s = output_data[(4 + c) * 8400 + box_idx];
    if (s > max_raw) {
        max_raw = s;
        max_cls = c;
    }
}

// 第2步：只对最大值做 sigmoid 再比较阈值
max_raw = 1.0f / (1.0f + expf(-max_raw));
if (max_raw < 0.25) continue;
```

**优化原理**：

- sigmoid 是单调递增函数：`sigmoid(x) > sigmoid(y) ⟺ x > y`
- 因此 `argmax(sigmoid(x)) = argmax(x)`
- 只需对 80 个类别找最大值，再做 1 次 sigmoid，而非 80 次

**性能对比**：

| 方案 | sigmoid 计算次数        | 后处理耗时 |
| -- | ------------------- | ----- |
| 原始 | 8400 × 80 = 672,000 | 37ms  |
| 优化 | 8400 × 1 = 8,400    | 10ms  |

### 0.4 NMS 非极大值抑制

**问题**：同一个目标可能被多个候选框检测到（重叠框）

**NMS 算法流程**：

```
输入: 所有置信度 > 0.25 的候选框
输出: 去重后的检测框

1. 按置信度降序排序所有框
2. 选择置信度最高的框 A，加入最终结果
3. 计算 A 与剩余所有框的 IoU (Intersection over Union)
4. 移除 IoU > 0.45 的框（与 A 高度重叠）
5. 重复 2-4，直到所有框处理完毕
```

**IoU 计算公式**：

```
IoU = 交集面积 / 并集面积

框 A: (x1, y1, x2, y2)
框 B: (x1', y1', x2', y2')

交集:
  x_left = max(x1, x1')
  y_top = max(y1, y1')
  x_right = min(x2, x2')
  y_bottom = min(y2, y2')
  intersection = max(0, x_right - x_left) * max(0, y_bottom - y_top)

并集:
  area_A = (x2 - x1) * (y2 - y1)
  area_B = (x2' - x1') * (y2' - y1')
  union = area_A + area_B - intersection

IoU = intersection / union
```

### 0.5 坐标还原（LetterBox 逆变换）

**预处理时的 LetterBox**：

```
原图: img_w × img_h (如 640×480)
缩放: scale = min(640/640, 640/480) = 1.0
缩放后: 640×480
填充: 上下各填充 (640-480)/2 = 80 像素
最终: 640×640 (模型输入)
```

**后处理时的坐标还原**：

```cpp
// 模型输出的坐标 (model_x, model_y) 是在 640×640 空间
// 需要还原到原图坐标 (orig_x, orig_y)

float scale = min(640.0f / img_w, 640.0f / img_h);
int pad_x = (640 - (int)(img_w * scale)) / 2;
int pad_y = (640 - (int)(img_h * scale)) / 2;

// 还原公式
orig_x = (model_x - pad_x) / scale;
orig_y = (model_y - pad_y) / scale;
orig_w = model_w / scale;
orig_h = model_h / scale;
```

### 0.6 INT8 量化原理

**为什么 INT8 比 FP16 快？**

- FP16: 每个数 16 bit，NPU 需要更多计算资源
- INT8: 每个数 8 bit，计算量减半，内存带宽减半
- RK3576 NPU 针对 INT8 优化，算力利用率更高

**量化过程**：

```
FP32 权重/激活 → 校准数据集统计 → INT8 量化参数 (scale, zero_point)

量化公式:
  q = round(x / scale) + zero_point

反量化公式:
  x ≈ (q - zero_point) * scale
```

**本方案的量化配置**：

```python
rknn.config(
    mean_values=[[0, 0, 0]],
    std_values=[[255, 255, 255]],
    target_platform='rk3576',
    optimization_level=3,
    quantized_dtype='w8a8',  # 权重和激活都 8-bit
)
```

**量化后精度损失的原因与解决**：

| 问题       | 原因                                | 解决方案                       |
| -------- | --------------------------------- | -------------------------- |
| 类别分数全为 0 | sigmoid 输出 \[0,1] 被量化到 zero point | 移除 ONNX 中的 sigmoid，后处理手动计算 |
| 检测框偏移    | 坐标回归精度下降                          | 使用高质量校准数据集                 |
| 漏检增多     | 置信度阈值过高                           | 降低阈值 (0.25 → 0.20)         |

### 0.7 性能瓶颈分析

**实测性能分解**（INT8 模型，640×640 输入）：

```
总帧耗时: 57ms (17.5 FPS)
├─ 预处理: 1.0ms (2%)    ← LetterBox + BGR→RGB
├─ 输入设置: 1.5ms (3%)  ← rknn_inputs_set
├─ NPU 推理: 42ms (73%)  ← rknn_run (硬件瓶颈)
├─ 输出获取: 2.3ms (4%)  ← rknn_outputs_get
├─ 后处理: 10ms (18%)    ← 解析 + NMS + 坐标还原
└─ 显示: 0.2ms (<1%)     ← cv::imshow
```

**瓶颈分析**：

- **NPU 推理占 73%**：这是 RK3576 NPU 的硬件极限，无法通过软件优化突破
- **后处理占 18%**：已通过 sigmoid 优化从 37ms 降到 10ms
- **理论极限 FPS**: 1000ms / 42ms ≈ 23 FPS

**进一步提升 FPS 的方案**：

| 方案                       | 预期 FPS   | 代价          |
| ------------------------ | -------- | ----------- |
| 减小输入尺寸 (640→416)         | \~25 FPS | 精度下降 5-10%  |
| 使用更小模型 (YOLOv8n→YOLOv5n) | \~30 FPS | 精度下降 10-15% |
| 多线程流水线                   | \~20 FPS | 代码复杂度增加     |
| 固定 NPU 频率                | 稳定 FPS   | 功耗增加        |

***

## 一、快速开始

### 1.1 前置条件

- RK3576 开发板（已烧录系统，NPU 驱动正常）
- USB 摄像头（已插入开发板）
- HDMI 显示器（可选，用于实时显示画面）
- SSH 连接（用于无显示器场景）

### 1.2 一键运行

```bash
# SSH 登录开发板
ssh root@200.200.200.149
# 密码: rk3576

# 进入程序目录
cd /root/camera_demo

# 运行检测（无头模式，自动保存结果）
./camera_demo yolo11n.rknn coco_80_labels_list.txt
```

***

## 二、命令参数

```bash
./camera_demo <模型文件> <标签文件> [摄像头ID] [显示模式]
```

| 参数    | 必填 | 说明                   | 示例                        |
| ----- | -- | -------------------- | ------------------------- |
| 模型文件  | 是  | RKNN 模型路径            | `yolo11n.rknn`            |
| 标签文件  | 是  | COCO 类别标签            | `coco_80_labels_list.txt` |
| 摄像头ID | 否  | 摄像头设备号，默认 0          | `0` = `/dev/video0`       |
| 显示模式  | 否  | 0=无头保存模式，1=实时显示，默认 0 | `0` 或 `1`                 |

### 使用示例

```bash
# 默认用法：USB 摄像头 + 无头模式（每 30 帧保存一张图片）
./camera_demo yolo11n.rknn coco_80_labels_list.txt

# 指定摄像头（如 /dev/video2）
./camera_demo yolo11n.rknn coco_80_labels_list.txt 2

# 连接 HDMI 显示器后实时显示画面（按 ESC 退出）
./camera_demo yolo11n.rknn coco_80_labels_list.txt 0 1

# 优化版（多线程+跳帧，显示更流畅 ~30 FPS）
./camera_optimized yolo11n-int8.rknn coco_80_labels_list.txt 0 1
```

***

## 三、运行效果

### 3.1 终端输出

```
Input count: 1, Output count: 1
  dims: 1 640 640 3
  dims: 1 84 8400
Model: 640x640, quant=0

--- Camera YOLO Detection Started ---
Model: yolo11n.rknn | Camera: 0 | Mode: Headless (save)

[Frame   10] YOLO+NPU: 111.6 ms | FPS: 8.9 | Objects: 0
[Frame   20] YOLO+NPU: 110.2 ms | FPS: 9.1 | Objects: 1
  -> person: 87.3% at (120,80,350,460)
[Frame   30] YOLO+NPU: 109.8 ms | FPS: 9.0 | Objects: 2
  -> person: 92.1% at (120,80,350,460)
  -> chair: 76.5% at (400,200,580,450)
  => Saved detect_0030.jpg
```

### 3.2 输出说明

| 信息                      | 含义                  |
| ----------------------- | ------------------- |
| `YOLO+NPU: 111.6 ms`    | 单帧推理耗时（含预处理+推理+后处理） |
| `FPS: 8.9`              | 实际帧率                |
| `Objects: 2`            | 当前帧检测到的目标数量         |
| `person: 87.3%`         | 类别名称 + 置信度          |
| `Saved detect_0030.jpg` | 结果图片已保存             |

***

## 四、结果文件

### 4.1 保存位置

```
/root/camera_demo/
├── detect_0030.jpg    # 第 30 帧检测结果
├── detect_0060.jpg    # 第 60 帧检测结果
├── detect_0090.jpg    # 第 90 帧检测结果
└── ...
```

- 每 **30 帧**自动保存一张带检测框的图片
- 图片格式：JPEG，分辨率 640x480
- 文件名：`detect_NNNN.jpg`（NNNN 为帧号）

### 4.2 下载结果到 PC

```bash
# 在 PC 端执行
scp root@200.200.200.149:/root/camera_demo/detect_*.jpg ./results/
```

***

## 五、性能参考（实测数据）

### 5.1 帧级性能对比

| 模型      | 精度   | 输入尺寸    | 总耗时     | NPU 推理 | 后处理    | FPS  |
| ------- | ---- | ------- | ------- | ------ | ------ | ---- |
| YOLO11n | FP16 | 640x640 | \~120ms | \~85ms | \~5ms  | \~8  |
| YOLO11n | INT8 (基础版) | 640x640 | \~57ms | \~42ms | \~10ms | \~14 |
| YOLO11n | INT8 (优化版, 多线程+跳帧) | 640x640 | 显示:~33ms, 推理:~67ms | \~42ms | \~10ms | 显示:~30, 推理:~15 |

> **实测环境**：RK3576 开发板，USB 摄像头 640x480，MIPI 屏幕显示，rknn-toolkit2 v2.3.2

### 5.2 INT8 模型详细性能分解

```
总帧耗时: ~68ms (14.8 FPS)
├─ 预处理: 1.0ms (2%)    ← LetterBox + BGR→RGB
├─ 输入设置: 1.5ms (2%)  ← rknn_inputs_set
├─ NPU 推理: 42ms (62%)  ← rknn_run (硬件瓶颈)
├─ 输出获取: 2.3ms (3%)  ← rknn_outputs_get (含 INT8→FP32 反量化)
├─ 后处理: 10ms (15%)    ← 解析 + sigmoid + NMS + 坐标还原
└─ 显示+绘制: ~11ms (16%)← OpenCV imshow + rectangle + putText
```

### 5.3 优化历程

| 阶段         | FPS  | 关键改动                                |
| ---------- | ---- | ----------------------------------- |
| FP16 初始    | 7.6  | Ultralytics 直接导出，Python 推理          |
| INT8 首次    | 10.9 | rknn-toolkit2 量化，C++ 推理             |
| sigmoid 优化 | 14.8 | 后处理 sigmoid 计算从 672,000 次降到 8,400 次 |
| 多线程+跳帧优化 | 显示:30, 推理:15 | 3 线程流水线 + 每 2 帧推理一次 |

### 5.4 多线程流水线架构（优化版）

优化版程序 (`camera_optimized.cpp`) 采用 **3 线程流水线 + 跳帧策略**，实现 **显示帧率 ~30 FPS**：

```
主线程 (Display): 画面显示 + FPS 统计
    │
    ├─ Thread 1 (Capture): 摄像头读取
    │   循环: cap >> frame → 放入共享缓冲区
    │
    ├─ Thread 2 (Inference): 预处理 + NPU 推理 + 后处理 + 绘制
    │   循环: 读取缓冲区 → preprocess → rknn_run → postprocess → draw → 输出缓冲区
    │   跳帧: 每 2 帧推理一次，跳过的帧复用上一次检测结果
    │
    └─ Main Thread (Display): 画面显示
        循环: 读取输出缓冲区 → imshow → FPS 统计
```

**跳帧策略**：

```
帧序号:  1   2   3   4   5   6  ...
推理:    ✓   ✗   ✓   ✗   ✓   ✗  ...
显示:    ✓   ✓   ✓   ✓   ✓   ✓  ...
```

- **推理线程**每 2 帧执行一次完整推理（约 67ms/次，~15 FPS）
- **显示线程**每帧都刷新画面（约 33ms/帧，~30 FPS）
- 跳过的帧复用上一次的检测框绘制结果，画面流畅度翻倍

**性能对比**：

| 方案 | 推理 FPS | 显示 FPS | 适用场景 |
|-----|---------|---------|---------|
| 基础版（单线程） | ~14 | ~14 | 追求低延迟 |
| 优化版（多线程+跳帧） | ~15 | ~30 | 追求画面流畅 |

***

## 六、常见问题

### Q1: 摄像头打不开

```bash
# 检查摄像头设备
ls -la /dev/video*

# 检查摄像头格式
v4l2-ctl -d /dev/video0 --list-formats

# 如果显示 YUYV，程序会自动转换
```

### Q2: 没有检测到目标

- 调整摄像头角度，对准有物体的场景
- 降低置信度阈值（需修改源码 `inference()` 中的 `0.25` 参数）
- 检查光照条件，避免过曝或过暗

### Q3: 想连接显示器实时看画面

```bash
# 连接 HDMI 显示器后，使用模式 1
# FP16 模型（精度更高，FPS ~8）
./camera_demo yolo11n.rknn coco_80_labels_list.txt 0 1
# 按 ESC 键退出
```

### Q4: 想用自己的 YOLO 模型

1. 在 PC 端导出 RKNN 模型：
   ```bash
   yolo export model=best.pt format=rknn name=rk3576 imgsz=640
   ```
2. 传输到开发板：
   ```bash
   scp best_rknn_model/best-rk3576.rknn root@200.200.200.149:/root/camera_demo/
   ```
3. 运行：
   ```bash
   ./camera_demo best-rk3576.rknn coco_80_labels_list.txt
   ```

### Q5: 如何提高 FPS？

- **INT8 量化**：实测从 7.6 FPS 提升到 14.8 FPS（详见第十章）
- **减小输入尺寸**：如 640→416，需重新导出模型
- **固定 NPU 频率**：
  ```bash
  echo performance > /sys/class/devfreq/27700000.npu/governor
  ```
- **多线程流水线**：摄像头读取、NPU 推理、后处理并行

### Q6: INT8 模型怎么使用？

```bash
# 使用 INT8 量化模型（推荐，FPS 更高）
./camera_demo yolo11n-int8.rknn coco_80_labels_list.txt 0 1
```

> **注意**：INT8 模型的后处理代码已优化 sigmoid 计算，与 FP16 模型共用同一份代码。

### Q7: 检测框不显示或检测不到目标？

1. **检查摄像头朝向**：对准有人的场景
2. **降低置信度阈值**：修改 `camera.cpp` 中 `post_process_single_output` 的 `0.25f` 参数
3. **检查模型输出**：查看日志中的 `[DEBUG]` 输出，确认类别分数范围
4. **INT8 精度问题**：如果 INT8 模型检测不到，先用 FP16 模型确认场景是否正常

***

## 七、文件清单

```
/root/camera_demo/
├── camera_demo              # 主程序（基础版，已编译）
├── camera.cpp               # 源代码（基础版，含 INT8/FP16 自适应 + 优化后处理）
├── camera_optimized         # 主程序（优化版，多线程+跳帧，已编译）
├── camera_optimized.cpp     # 源代码（优化版，3 线程流水线架构）
├── yolo11n.rknn             # YOLO11n RKNN 模型（FP16, 13MB）
├── yolo11n-int8.rknn        # YOLO11n RKNN 模型（INT8, 11MB）
├── coco_80_labels_list.txt  # COCO 80 类标签
├── detect_NNNN.jpg          # 检测结果图片（无头模式自动生成）
└── camera.log               # 运行日志
```

PC 端文件（`/home/medeli/RK-AI/projects/docs/yolo/`）：

```
├── camera.cpp                    # C++ 源码（含后处理）
├── convert_int8.py               # INT8 量化转换脚本
├── yolo11n.onnx                  # ONNX 模型
├── yolo11n-nosigmoid.onnx        # 移除 sigmoid 的 ONNX（INT8 量化用）
├── yolo11n-rk3576-int8.rknn      # INT8 RKNN 模型
├── calibration_dataset/          # 量化校准数据集
└── 摄像头YOLO检测使用手册.md      # 本文档
```

***

## 八、编译说明（如需重新编译）

```bash
cd /root/camera_demo
g++ -O2 -I. $(pkg-config --cflags opencv4) \
    camera.cpp postprocess.cc \
    -o camera_demo \
    $(pkg-config --libs opencv4) \
    -lrknnrt -lpthread
```

**优化版编译**：

```bash
cd /root/camera_demo
g++ -O2 -I. camera_optimized.cpp -o camera_optimized \
    `pkg-config --cflags --libs opencv4` \
    -lrknnrt -lpthread
```

依赖：

- OpenCV 4.6.0（已安装）
- librknnrt（已安装）
- GCC（已安装）

***

## 九、停止程序

```bash
# 无头模式：按 Ctrl+C 或等待 timeout
# 显示模式：按 ESC 键

# 强制停止
pkill camera_demo
```

***

## 十、INT8 量化部署完整流程

### 10.1 量化原理与必要性

**为什么需要 INT8 量化？**

- RK3576 NPU 针对 INT8 优化，算力利用率比 FP16 高 2-3 倍
- INT8 模型体积更小（11MB vs 13MB），加载更快
- 内存带宽占用减半，适合嵌入式设备

**量化流程**：

```
1. 导出 ONNX 模型（移除 sigmoid）
2. 准备校准数据集（200 张代表性图片）
3. 使用 rknn-toolkit2 进行 INT8 量化
4. 部署到开发板测试
```

### 10.2 移除 ONNX 中的 Sigmoid

**问题**：INT8 量化时，sigmoid 输出 \[0,1] 会被映射到 zero point，导致类别分数全为 0。

**解决方案**：从 ONNX 模型中移除最后的 sigmoid 节点，在后处理中手动计算。

```python
import onnx

# 加载模型
model = onnx.load('yolo11n.onnx')

# 找到 sigmoid 节点
for node in model.graph.node:
    if node.op_type == 'Sigmoid':
        sigmoid_node = node
        break

# 修改输出名称（跳过 sigmoid）
for output in model.graph.output:
    if output.name == sigmoid_node.output[0]:
        output.name = sigmoid_node.input[0]

# 移除 sigmoid 节点
model.graph.node.remove(sigmoid_node)

# 保存
onnx.save(model, 'yolo11n-nosigmoid.onnx')
```

### 10.3 准备校准数据集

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

# 随机选择并预处理
np.random.shuffle(images)
for i, img_path in enumerate(images[:NUM_CALIB]):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    cv2.imwrite(f'{DATASET_DIR}/calib_{i:04d}.jpg', img)

# 生成 dataset.txt
with open(f'{DATASET_DIR}/dataset.txt', 'w') as f:
    for fname in sorted(os.listdir(DATASET_DIR)):
        if fname.endswith('.jpg'):
            f.write(f'{DATASET_DIR}/{fname}\n')
```

### 10.4 INT8 量化转换

```python
from rknn.api import RKNN

rknn = RKNN(verbose=True)

# 配置
rknn.config(
    mean_values=[[0, 0, 0]],
    std_values=[[255, 255, 255]],
    target_platform='rk3576',
    optimization_level=3,
    quantized_dtype='w8a8',
)

# 加载 ONNX
rknn.load_onnx('yolo11n-nosigmoid.onnx')

# 构建（INT8 量化）
rknn.build(do_quantization=True, dataset='calibration_dataset/dataset.txt')

# 导出
rknn.export_rknn('yolo11n-rk3576-int8.rknn')

rknn.release()
```

### 10.5 部署到开发板

```bash
# 上传模型
scp yolo11n-rk3576-int8.rknn root@200.200.200.149:/root/camera_demo/

# SSH 登录
ssh root@200.200.200.149

# 运行 INT8 模型
cd /root/camera_demo
./camera_demo yolo11n-int8.rknn coco_80_labels_list.txt 0 1
```

### 10.6 量化精度验证

**检查模型输出**：

```bash
# 查看日志中的 DEBUG 输出
tail -f camera.log | grep DEBUG
```

**预期输出**：

```
[DEBUG] Output range: [-5.2, 8.7], max class score: 8.7 (cls 0)
[DEBUG] Boxes with score>0.5: 12, >0.25: 45, >0.1: 230
```

**常见问题**：

- 如果 `max class score` 接近 0，说明量化有问题，检查是否移除了 sigmoid
- 如果 `Boxes with score>0.25` 为 0，降低阈值或重新量化

***

**文档版本**: v2.0
**创建日期**: 2026-07-27
**更新日期**: 2026-07-27
**更新内容**: 新增实时检测框原理、INT8 量化部署流程、性能优化说明
