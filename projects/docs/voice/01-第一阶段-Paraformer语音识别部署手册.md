# 第一阶段：语音识别模型部署操作手册（Zipformer 双语 ASR）

## 模型信息

**当前使用的模型**：Zipformer 双语 ASR（中英文）

- **模型来源**：rknn-model-zoo 官方仓库（`tools/rknn_model_zoo/examples/zipformer/`）
- **模型结构**：Encoder + Decoder + Joiner（Transducer 结构）
- **语言支持**：中文 + 英文（双语）
- **采样率**：16kHz
- **精度**：FP16（非量化，精度优先）
- **总模型大小**：约 126MB

**模型文件**：
| 模型文件 | 大小 | 说明 |
|---------|------|------|
| encoder-epoch-99-avg-1.rknn | 112MB | 编码器模型 |
| decoder-epoch-99-avg-1.rknn | 7.7MB | 解码器模型 |
| joiner-epoch-99-avg-1.rknn | 6.3MB | 连接模型 |

**选择原因**：
1. Rockchip 官方已适配 RK3576，有完整的示例代码
2. 支持流式识别（实时语音识别）
3. 模型体积适中，适合嵌入式部署

## 一、阶段目标

在 RK3576 开发板上部署 Zipformer 双语语音识别模型，验证：
- ✅ 模型能正常加载和推理
- ✅ 中英文识别准确率
- ✅ 实时性（推理速度）
- ✅ 内存占用

---

## 二、环境准备

### 2.1 开发板环境

- 系统：Debian 12 aarch64
- NPU 驱动：v0.9.8
- RKNN Runtime：v2.3.2
- 内存：3.8GB（可用约 2.8GB）
- 用户：root

### 2.2 PC 端环境（虚拟机）

- 系统：Ubuntu 22.04
- RKNN Toolkit2：v2.3.2
- Python：3.10
- 交叉编译工具链：aarch64-linux-gnu-gcc

---

## 三、方案选择

**已选择方案**：使用 rknn-model-zoo 官方例程

选择理由：
- Rockchip 官方已适配 RK3576，有完整的示例代码
- 模型已验证可在 RK3576 上运行
- 支持流式识别（实时语音识别）
- 有完整的 C++ 示例代码

---

## 四、操作步骤

### 步骤 1：项目结构

项目已包含 rknn-model-zoo，Zipformer 示例位于：
```
/home/medeli/RK-AI/rknn-llm/tools/rknn_model_zoo/examples/zipformer/
```

目录结构：
```
zipformer/
├── cpp/                          # C++ 示例代码
│   ├── main.cc                   # 主程序
│   ├── process.cc                # 推理处理逻辑
│   ├── zipformer.h               # 头文件
│   ├── CMakeLists.txt            # 编译配置
│   └── rknpu2/
│       └── zipformer.cc          # RKNN 推理实现
├── python/
│   └── convert.py                # 模型转换脚本
└── model/                        # 模型文件
    ├── encoder-epoch-99-avg-1.onnx
    ├── decoder-epoch-99-avg-1.onnx
    ├── joiner-epoch-99-avg-1.onnx
    ├── encoder-epoch-99-avg-1.rknn
    ├── decoder-epoch-99-avg-1.rknn
    ├── joiner-epoch-99-avg-1.rknn
    ├── test.wav                  # 测试音频
    └── vocab.txt                 # 词表文件
```

### 步骤 2：模型转换（如需重新转换）

使用 `convert.py` 脚本将 ONNX 模型转换为 RKNN 格式：

```bash
cd /home/medeli/RK-AI/rknn-llm/tools/rknn_model_zoo/examples/zipformer/python

# 转换 encoder
python3 convert.py ../model/encoder-epoch-99-avg-1.onnx rk3576 fp

# 转换 decoder
python3 convert.py ../model/decoder-epoch-99-avg-1.onnx rk3576 fp

# 转换 joiner
python3 convert.py ../model/joiner-epoch-99-avg-1.onnx rk3576 fp
```

**参数说明**：
- `platform`: rk3576
- `dtype`: fp（FP16，精度优先）或 i8（INT8 量化）

### 步骤 3：编译示例代码

```bash
cd /home/medeli/RK-AI/rknn-llm/tools/rknn_model_zoo

# 设置交叉编译工具链
export GCC_COMPILER=aarch64-linux-gnu

# 编译 zipformer demo
./build-linux.sh -t rk3576 -a aarch64 -d zipformer
```

编译产物位于：
```
install/rk3576_linux_aarch64/rknn_zipformer_demo/
├── rknn_zipformer_demo              # 主程序
├── rknn_zipformer_demo_encoder_only # encoder-only 测试程序
├── lib/
│   ├── librga.so
│   └── librknnrt.so
└── model/
    └── ...
```

### 步骤 4：制作部署包

```bash
# 复制编译产物到部署目录
cp -r install/rk3576_linux_aarch64/rknn_zipformer_demo/* \
   /home/medeli/RK-AI/rknn-llm/deploy/rk3576_zipformer_asr/
```

### 步骤 5：传输部署包到开发板

```bash
# 在 PC 端执行
scp -r deploy/rk3576_zipformer_asr root@<开发板IP>:/userdata/
```

### 步骤 6：在开发板上运行测试

```bash
# 登录开发板
ssh root@<开发板IP>

# 进入部署目录
cd /userdata/rk3576_zipformer_asr

# 设置库路径
export LD_LIBRARY_PATH=./lib:$LD_LIBRARY_PATH

# 运行完整测试（encoder + decoder + joiner）
./rknn_zipformer_demo \
  ./model/encoder-epoch-99-avg-1.rknn \
  ./model/decoder-epoch-99-avg-1.rknn \
  ./model/joiner-epoch-99-avg-1.rknn \
  ./model/test.wav
```

### 步骤 7：使用自定义音频测试

```bash
# 音频要求：16kHz, 16bit, mono WAV 格式
./rknn_zipformer_demo \
  ./model/encoder-epoch-99-avg-1.rknn \
  ./model/decoder-epoch-99-avg-1.rknn \
  ./model/joiner-epoch-99-avg-1.rknn \
  your_audio.wav
```

### 步骤 8：Encoder-only 测试（调试用）

```bash
# 只加载 encoder 模型，验证基础推理功能
./rknn_zipformer_demo_encoder_only \
  ./model/encoder-epoch-99-avg-1.rknn \
  ./model/test.wav
```

### 步骤 9：验证结果

预期输出包含以下信息：
```
[MEM] main_start: freeram=xxx MB, totalram=xxx MB
Memory Size: weight=xxx KB, internal=xxx KB, dma=xxx KB
[INFO] Total frames: xxx, segment: 103, offset: 96
[INFO] Chunk 0: processing frames 0-103
...
recognized text: <识别结果>
```

---

## 五、推理流程说明

### 5.1 模型架构

Zipformer 采用 Transducer 结构，由三个子模型组成：

| 子模型 | 功能 | 输入 | 输出 |
|--------|------|------|------|
| Encoder | 音频特征提取 | mel频谱 [1, 80, 103] + 缓存状态 | 编码输出 [1, 24, 512] |
| Decoder | 语言模型 | 历史 token [1, 2] (int64) | 解码输出 [1, 512] |
| Joiner | 融合判断 | encoder_out [1, 512] + decoder_out [1, 512] | 词表概率 [1, 6254] |

### 5.2 流式推理流程

1. 音频按 16kHz 采样，提取 80 维 mel 频谱
2. 每次取 103 帧（约 1.03 秒）作为一个 chunk 送入 Encoder
3. Encoder 输出 24 个时间步的编码结果
4. 对每个时间步，调用 Joiner 融合 Encoder 和 Decoder 的输出
5. 对 Joiner 输出做 argmax，判断是否产生新 token
6. 如果产生新 token，更新 Decoder 输入并继续
7. 每次处理完一个 chunk，前进 96 帧（有 7 帧重叠）

### 5.3 关键参数

| 参数 | 值 | 说明 |
|------|-----|------|
| SAMPLE_RATE | 16000 | 采样率 |
| N_MELS | 80 | mel 频谱维度 |
| N_SEGMENT | 103 | 每个 chunk 的帧数 |
| N_OFFSET | 96 | 每次前进的帧数 |
| ENCODER_OUTPUT_T | 24 | Encoder 输出时间步数 |
| DECODER_DIM | 512 | Decoder 隐藏层维度 |
| VOCAB_NUM | 6257 | 词表大小 |
| CONTEXT_SIZE | 2 | Decoder 上下文窗口 |

---

## 六、测试验证

### 6.1 功能测试

| 测试项 | 测试方法 | 通过标准 |
|--------|---------|---------|
| 模型加载 | 启动程序加载模型 | 无报错，加载成功 |
| 中文识别 | 输入中文音频 | 识别结果正确 |
| 短音频 | 1-3 秒音频 | 识别准确 |
| 长音频 | 10-30 秒音频 | 识别准确，无截断 |
| 数字识别 | 包含数字的语音 | 数字识别准确 |
| 音乐术语 | 包含音乐术语的语音 | 术语识别准确 |

### 6.2 性能测试

| 测试项 | 测试方法 | 目标值 |
|--------|---------|--------|
| 模型加载时间 | 从启动到加载完成 | < 2 秒 |
| 推理速度 | 音频时长 / 推理时间 | RTF < 1（实时） |
| 内存占用 | 运行时内存峰值 | < 500MB |
| NPU 利用率 | 推理时 NPU 使用 | 正常工作 |

### 6.3 音频测试用例

准备以下测试音频（16kHz, 16bit, mono）：
1. "你好"
2. "给我一个温暖的 pad 音色"
3. "什么是 ii-V-I 进行"
4. "切换到下一个预设"
5. "把混响调大一点"
6. "C 大调音阶有哪些音"
7. "随机生成一个贝斯音色"

---

## 七、常见问题

### Q1: 编译失败？

- 检查交叉编译工具链是否正确：`export GCC_COMPILER=aarch64-linux-gnu`
- 检查依赖库是否完整（rknn_model_zoo/3rdparty 目录）

### Q2: 运行时找不到 librknnrt.so？

```bash
# 设置库路径
export LD_LIBRARY_PATH=./lib:$LD_LIBRARY_PATH
```

### Q3: 识别准确率低？

- 确认音频格式正确（16kHz, 16bit, mono WAV）
- 确认使用的是双语模型（中英文）
- 检查音频质量（无噪音、采样率正确）

### Q4: std::bad_alloc 内存分配失败？

- 检查开发板可用内存是否充足（建议 > 500MB）
- 确认 RKNN Runtime 版本与模型转换时的 toolkit 版本一致（当前 v2.3.2）
- 使用 `rknn_zipformer_demo_encoder_only` 单独测试 encoder，排查是哪个模型导致问题
- 查看程序输出的 `[MEM]` 日志，定位内存分配失败的具体阶段

### Q5: 模型转换失败？

- 确认 rknn-toolkit2 版本：`pip show rknn-toolkit2`
- 确认 ONNX 模型文件完整无损
- 转换脚本路径：`tools/rknn_model_zoo/examples/zipformer/python/convert.py`

---

## 八、当前状态与待解决问题

### 8.1 已完成

| 项目 | 状态 | 说明 |
|------|------|------|
| 模型选择 | ✅ | Zipformer 双语 ASR（中英文） |
| 模型转换 | ✅ | ONNX → RKNN（FP16 精度） |
| C++ 示例编译 | ✅ | 交叉编译 rknn_zipformer_demo + encoder_only |
| 部署包制作 | ✅ | deploy/rk3576_zipformer_asr/ |
| 内存日志添加 | ✅ | 关键位置打印系统内存和 RKNN 内存 |

### 8.2 待解决：内存分配问题

在 RK3576 开发板上运行时出现 `std::bad_alloc`。

**实测数据**：
- Encoder 模型内存：weight=101.83MB, internal=11.63MB, dma=234.61MB（合计 ~348MB）
- 三个模型预估总占用：~400-450MB
- 开发板可用内存：2.8GB（足够）

**问题定位**：通过 strace 发现 joiner 模型初始化时尝试分配约 4PB 的内存，这是代码 bug（整数溢出或未初始化变量），不是真正的内存不足。

**排查方向**：
1. 使用 encoder_only 版本验证 encoder 推理是否正常
2. 检查 joiner 模型的 rknn 文件是否转换正确
3. 确认 librknnrt.so 版本（v2.3.2）与模型转换时的 toolkit 版本一致

---

## 九、部署包说明

**部署包路径**：`deploy/rk3576_zipformer_asr/`

**目录结构**：
```
rk3576_zipformer_asr/
├── rknn_zipformer_demo              # 完整测试程序（encoder+decoder+joiner）
├── rknn_zipformer_demo_encoder_only # encoder-only 测试程序
├── lib/
│   ├── librga.so                    # RGA 加速库
│   └── librknnrt.so                 # RKNN Runtime 库（v2.3.2）
└── model/
    ├── encoder-epoch-99-avg-1.rknn  # Encoder 模型（112MB）
    ├── decoder-epoch-99-avg-1.rknn  # Decoder 模型（7.7MB）
    ├── joiner-epoch-99-avg-1.rknn   # Joiner 模型（6.3MB）
    ├── test.wav                     # 测试音频（5.61秒）
    └── vocab.txt                    # 词表文件（6257 词）
```

---

**文档版本**: v2.0  
**创建日期**: 2026-06-26  
**更新日期**: 2026-07-09  
**适用平台**: RK3576  
**模型**: Zipformer 双语 ASR（encoder-epoch-99-avg-1）  
**RKNN Toolkit2**: v2.3.2  
**RKNN Runtime**: v2.3.2
