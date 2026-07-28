<br />

### ✅ 已完成的工作

**1. 添加系统内存日志**

在 [main.cc](file:///home/medeli/RK-AI/rknn-llm/tools/rknn_model_zoo/examples/zipformer/cpp/main.cc) 和 [zipformer.cc](file:///home/medeli/RK-AI/rknn-llm/tools/rknn_model_zoo/examples/zipformer/cpp/rknpu2/zipformer.cc) 中添加了 `print_mem_usage()` 函数，在以下关键位置打印内存使用情况：

| 位置            | 日志标签                           |
| :------------ | :----------------------------- |
| main 函数开始     | `main_start`                   |
| encoder 加载后   | `after_encoder_init`           |
| decoder 加载后   | `after_decoder_init`           |
| joiner 加载后    | `after_joiner_init`            |
| 推理前           | `before_inference`             |
| 每个 chunk 推理前后 | `before_chunk` / `after_chunk` |

**2. 创建只跑 encoder 的简化测试版本**

新增 [main\_encoder\_only.cc](file:///home/medeli/RK-AI/rknn-llm/tools/rknn_model_zoo/examples/zipformer/cpp/main_encoder_only.cc)，编译为 `rknn_zipformer_demo_encoder_only`：

- 只加载 encoder 模型
- 执行流式推理（不使用 decoder/joiner）
- 每个 chunk 打印内存变化

**3. 音频信息分析**

- **test.wav**: 5.61秒，16kHz，单声道
- **总帧数**: 约 89,760 帧
- **预计 chunk 数**: 约 9-10 个（每个 chunk 103帧，每次前进96帧）

**4. 代码内存分配检查**

分析了代码中的内存分配：

- RKNN 模型初始化（权重 + internal + DMA）
- 输入输出缓冲区（`build_input_output` 函数）
- 音频数据加载（`read_audio`）
- 流式推理中的临时变量

**5. 部署包更新**

部署包位置：`deploy/rk3576_zipformer_asr/`

### 🚀 下一步操作

在开发板上执行以下命令：

**完整测试（带内存日志）**：

```bash
cd /userdata/rk3576_zipformer_asr
export LD_LIBRARY_PATH=./lib:$LD_LIBRARY_PATH
./rknn_zipformer_demo ./model/encoder-epoch-99-avg-1.rknn ./model/decoder-epoch-99-avg-1.rknn ./model/joiner-epoch-99-avg-1.rknn ./model/test.wav
```

**Encoder-only 测试**：

```bash
./rknn_zipformer_demo_encoder_only ./model/encoder-epoch-99-avg-1.rknn ./model/test.wav
```

根据内存日志，可以精确定位：

- OOM 发生在哪个阶段（加载模型 vs 推理）
- 是否是流式推理过程中内存不断增长
- 是否需要优化模型加载策略（顺序加载 vs 同时加载）

