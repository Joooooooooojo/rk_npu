# RK-AI 项目总结

> **最后更新**: 2026-07-21
> **目标硬件**: RK3576 开发板

---

## 一、目录结构

```
~/RK-AI/
├── rknn-llm/                          # Rockchip 官方仓库（保持原始状态）
│   └── projects/                      # ★ 个人工作区（与仓库代码分离）
│       ├── asr-wenet/                 # 语音识别项目
│       │   ├── demo/
│       │   │   ├── rknn_zipformer_demo              # 完整推理程序
│       │   │   ├── rknn_zipformer_demo_encoder_only # Encoder-only 测试程序
│       │   │   └── lib/
│       │   │       ├── librknnrt.so                  # RKNN Runtime 库
│       │   │       └── librga.so                     # RGA 加速库
│       │   ├── model/
│       │   │   ├── encoder-epoch-99-avg-1.rknn  # 编码器模型 (112MB)
│       │   │   ├── decoder-epoch-99-avg-1.rknn  # 解码器模型 (7.7MB)
│       │   │   ├── joiner-epoch-99-avg-1.rknn   # 联合器模型 (6.3MB)
│       │   │   ├── test.wav                     # 测试音频 (176KB)
│       │   │   └── vocab.txt                    # 词表 (6257词)
│       │   ├── scripts/
│       │   │   └── convert.py                # ONNX → RKNN 转换脚本
│       │   └── model_analyze.md              # 模型分析文档
│       │
│       ├── llm-qwen/                     # 大语言模型项目
│       │   ├── 0.5b/                     # Qwen2-0.5B-Instruct
│       │   │   ├── model/                # 原始 HuggingFace 模型文件
│       │   │   │   ├── config.json
│       │   │   │   ├── model.safetensors  # 权重 (~1.5GB)
│       │   │   │   ├── tokenizer.json
│       │   │   │   └── ...
│       │   │   ├── Qwen2-0.5B-Instruct_W8A8_RK3576.rkllm  # 转换产物
│       │   │   ├── Qwen2-0.5B-Instruct_W8A8_RK3588.rkllm  # RK3588 版本
│       │   │   └── deploy/               # 部署包
│       │   │       ├── llm_demo
│       │   │       ├── lib/librkllmrt.so
│       │   │       └── fix_freq_rk3576.sh
│       │   │
│       │   └── 1.5b/                     # Qwen2.5-1.5B-Instruct
│       │       ├── model/                # 原始 HuggingFace 模型文件
│       │       │   ├── config.json
│       │       │   ├── model.safetensors  # 权重 (~3GB)
│       │       │   ├── tokenizer.json
│       │       │   └── ...
│       │       ├── export/               # 转换脚本 + 校准数据
│       │       │   ├── convert_qwen25_1.5b.py
│       │       │   ├── generate_data_quant.py
│       │       │   ├── download_model.py
│       │       │   └── data_quant_1.5b.json
│       │       ├── Qwen2.5-1.5B-Instruct_W8A8_RK3576.rkllm  # 转换产物 (2.1GB)
│       │       └── deploy/               # 部署包
│       │           ├── llm_demo
│       │           ├── lib/librkllmrt.so
│       │           └── fix_freq_rk3576.sh
│       │
│       └── docs/                         # 文档汇总
│           ├── 01-第一阶段-Paraformer语音识别部署手册.md
│           ├── PC端操作手册.md
│           ├── 虚拟机操作手册-Qwen2.5-1.5B转换.md
│           ├── Qwen2.5-1.5B模型转换与部署手册.md
│           └── rknn-llm技术说明.md
│
├── asr-wenet/            # ← 原 计划迁移至此（因沙箱限制暂未完整移动）
├── llm-qwen/             # ← 原 计划迁移至此（因沙箱限制暂未完整移动）
└── docs/                 # ← 原 计划迁移至此（因沙箱限制暂未完整移动）
```

---

## 二、已完成工作总结

### 1. 语音识别模型 — Wenet Zipformer ASR

| 项目 | 详情 |
|------|------|
| **模型** | Zipformer 双语 ASR（中英文语音识别） |
| **来源** | Wenet 开源社区 / Paraformer 架构 |
| **转换框架** | RKNN Toolkit2 |
| **目标平台** | RK3576 |
| **子模型** | Encoder (112MB) + Decoder (7.7MB) + Joiner (6.3MB) |
| **量化方式** | FP16（混合精度） |
| **推理程序** | `rknn_zipformer_demo` + `rknn_zipformer_demo_encoder_only` |
| **运行时库** | `librknnrt.so` + `librga.so` |
| **测试音频** | 5.61秒、16kHz 双语音频 |
| **词表** | 6257个中英文词元 |
| **交付文档** | [01-第一阶段-Paraformer语音识别部署手册.md](file:///home/medeli/RK-AI/rknn-llm/projects/docs/01-%E7%AC%AC%E4%B8%80%E9%98%B6%E6%AE%B5-Paraformer%E8%AF%AD%E9%9F%B3%E8%AF%86%E5%88%AB%E9%83%A8%E7%BD%B2%E6%89%8B%E5%86%8C.md) |
| **状态** | 已在 RK3576 上验证运行通过 |

### 2. LLM 模型一 — Qwen2-0.5B-Instruct

| 项目 | 详情 |
|------|------|
| **模型** | Qwen2-0.5B-Instruct（阿里通义千问） |
| **转换框架** | RKLLM-Toolkit v1.3.0 |
| **量化方式** | W8A8（8位权重 + 8位激活） |
| **目标平台** | RK3576（2核 NPU） |
| **最大上下文** | 4096 tokens |
| **转换耗时** | ~8分钟 |
| **转换产物** | `Qwen2-0.5B-Instruct_W8A8_RK3576.rkllm` (776MB) |
| **运行时库** | `librkllmrt.so` v1.3.0 |
| **交付文档** | [PC端操作手册.md](file:///home/medeli/RK-AI/rknn-llm/projects/docs/PC%E7%AB%AF%E6%93%8D%E4%BD%9C%E6%89%8B%E5%86%8C.md) |
| **状态** | 已完成转换、交叉编译、打包 |

### 3. LLM 模型二 — Qwen2.5-1.5B-Instruct

| 项目 | 详情 |
|------|------|
| **模型** | Qwen2.5-1.5B-Instruct（阿里通义千问 2.5 系列） |
| **转换框架** | RKLLM-Toolkit v1.3.0 |
| **量化方式** | W8A8 + 量化校准数据优化 |
| **目标平台** | RK3576（2核 NPU） |
| **最大上下文** | 8192 tokens |
| **优化级别** | 3（最高） |
| **转换耗时** | ~25分钟 |
| **模型下载** | HF Mirror 镜像，~3.09GB，支持断点续传 |
| **转换产物** | `Qwen2.5-1.5B-Instruct_W8A8_RK3576.rkllm` (2.1GB) |
| **部署包** | `deploy_package_1.5b.zip` (1.6GB，含 demo + lib + 频率脚本) |
| **交付文档** | [Qwen2.5-1.5B模型转换与部署手册.md](file:///home/medeli/RK-AI/rknn-llm/projects/docs/Qwen2.5-1.5B%E6%A8%A1%E5%9E%8B%E8%BD%AC%E6%8D%A2%E4%B8%8E%E9%83%A8%E7%BD%B2%E6%89%8B%E5%86%8C.md) |
| **状态** | 已完成转换、打包 |

### 4. 工具链及环境

| 项目 | 版本/详情 |
|------|-----------|
| RKLLM-Toolkit | v1.3.0（PC 端模型转换） |
| RKNN Toolkit2 | v2.3.2（ASR 模型转换） |
| rknn-llm 仓库 | GitHub 最新（`--depth 1` 克隆） |
| Python | 3.10（系统默认 + rkllm_toolkit 兼容） |
| 交叉编译器 | `gcc-aarch64-linux-gnu` / Ubuntu 系统包 |
| LLM 运行时库 | `librkllmrt.so` v1.3.0 |
| ASR 运行时库 | `librknnrt.so` v2.3.2 + `librga.so` |

### 5. 交付文档清单

| # | 文档名称 | 内容覆盖 | 页数参考 |
|---|---------|---------|---------|
| 1 | [PC端操作手册.md](file:///home/medeli/RK-AI/rknn-llm/projects/docs/PC%E7%AB%AF%E6%93%8D%E4%BD%9C%E6%89%8B%E5%86%8C.md) | 从零开始的环境搭建、Qwen2-0.5B 转换、编译、部署完整流程 | ~200行 |
| 2 | [虚拟机操作手册-Qwen2.5-1.5B转换.md](file:///home/medeli/RK-AI/rknn-llm/projects/docs/%E8%99%9A%E6%8B%9F%E6%9C%BA%E6%93%8D%E4%BD%9C%E6%89%8B%E5%86%8C-Qwen2.5-1.5B%E8%BD%AC%E6%8D%A2.md) | 虚拟机环境的 Qwen2.5-1.5B 转换步骤 + FAQ | ~220行 |
| 3 | [Qwen2.5-1.5B模型转换与部署手册.md](file:///home/medeli/RK-AI/rknn-llm/projects/docs/Qwen2.5-1.5B%E6%A8%A1%E5%9E%8B%E8%BD%AC%E6%8D%A2%E4%B8%8E%E9%83%A8%E7%BD%B2%E6%89%8B%E5%86%8C.md) | 完整手册（PC端转换 + 开发板端部署 + 8个FAQ + 参数表） | ~515行 |
| 4 | [01-第一阶段-Paraformer语音识别部署手册.md](file:///home/medeli/RK-AI/rknn-llm/projects/docs/01-%E7%AC%AC%E4%B8%80%E9%98%B6%E6%AE%B5-Paraformer%E8%AF%AD%E9%9F%B3%E8%AF%86%E5%88%AB%E9%83%A8%E7%BD%B2%E6%89%8B%E5%86%8C.md) | ASR 模型转换、交叉编译、部署、测试全流程 | ~200行+ |

---

## 三、后续建议

### 3.1 将 projects/ 移到 RK-AI 根目录（推荐）

当前 `projects/` 在 `rknn-llm/` 内部，方便沙箱操作。若需完全独立，可手动执行：

```bash
# 将 projects 移到 RK-AI 根目录
mv ~/RK-AI/rknn-llm/projects ~/RK-AI/projects
```

### 3.2 清理 rknn-llm 仓库中的冗余文件

确认 projects/ 内容完整后，可清理以下自定义文件：

```bash
# 删除部署包
rm -rf ~/RK-AI/rknn-llm/deploy_package
rm -rf ~/RK-AI/rknn-llm/deploy_package_1.5b
rm -f ~/RK-AI/rknn-llm/deploy_package_1.5b.zip

# 删除 ASR 残留
rm -rf ~/RK-AI/rknn-llm/deploy/rk3576_zipformer_asr

# 删除自定义文档
rm -f ~/RK-AI/rknn-llm/*.md  # 注意只删自定义的.md，保留 README.md、CHANGELOG.md、benchmark.md

# 删除转换产物（可选，projects/ 中已有备份）
rm -rf ~/RK-AI/rknn-llm/examples/export/Qwen2-0.5B-Instruct
rm -rf ~/RK-AI/rknn-llm/examples/export/Qwen2.5-1.5B-Instruct
rm -f ~/RK-AI/rknn-llm/examples/export/Qwen2-0.5B-Instruct_W8A8_RK3576.rkllm
rm -f ~/RK-AI/rknn-llm/examples/export/Qwen2.5-1.5B-Instruct_W8A8_RK3576.rkllm
rm -f ~/RK-AI/rknn-llm/examples/export/convert_qwen25_1.5b.py
rm -f ~/RK-AI/rknn-llm/examples/export/download_model.py
rm -f ~/RK-AI/rknn-llm/examples/export/data_quant_1.5b.json
```

### 3.3 后续扩展

- 如需添加新模型（如 Qwen2.5-7B、DeepSeek-R1），直接在 `projects/llm-qwen/` 下新增目录
- 如需添加其他 AI 任务（如视觉模型），在 `projects/` 下新建 `vision-xxx/` 目录

---

## 四、文件清单（按大小排序）

| 文件 | 大小 | 所属项目 |
|------|------|---------|
| `llm-qwen/1.5b/model/model.safetensors` | ~3.0 GB | Qwen2.5-1.5B 原始权重 |
| `llm-qwen/1.5b/deploy/Qwen2.5-1.5B-Instruct_W8A8_RK3576.rkllm` | ~2.1 GB | Qwen2.5-1.5B 转换产物 |
| `llm-qwen/1.5b/Qwen2.5-1.5B-Instruct_W8A8_RK3576.rkllm` | ~2.1 GB | Qwen2.5-1.5B 转换产物 |
| `llm-qwen/0.5b/model/model.safetensors` | ~1.5 GB | Qwen2-0.5B 原始权重 |
| `llm-qwen/0.5b/Qwen2-0.5B-Instruct_W8A8_RK3576.rkllm` | ~776 MB | Qwen2-0.5B 转换产物 |
| `asr-wenet/model/encoder-epoch-99-avg-1.rknn` | ~112 MB | ASR 编码器 |
| `asr-wenet/model/decoder-epoch-99-avg-1.rknn` | ~7.7 MB | ASR 解码器 |
| `asr-wenet/model/joiner-epoch-99-avg-1.rknn` | ~6.3 MB | ASR 联合器 |

---

*本文档由 AI 助手自动生成，用于项目总结与目录结构记录。*
