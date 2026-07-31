# RK3576 语音助手（ASR + LLM + TTS）开发全记录

> 平台：RK3576 | 模型：微调 Qwen2.5-1.5B（qwen_z）+ Zipformer ASR + piper TTS
> 更新日期：2026-07-31

---

## 一、回合制对话总结

### 第 1 轮 · 模型转换与框架搭建

**背景**：将微调的 Qwen2.5-1.5B-Instruct（qwen_z）部署到 RK3576，并搭建 ASR + LLM + TTS 完整语音链路。

**完成内容**：

- 用 rkllm-toolkit 将 qwen_z 转换为 RK3576 专用 RKLLM 模型（`qwen_z_W8A8_RK3576.rkllm`，W8A8 量化、4096 context、双 NPU core）
- 搭建 RKLLM Server（`localhost:8080`，OpenAI 兼容 API）
- 集成 ASR（`rknn_zipformer_demo`）与 LLM，写出中控脚本 `voice_assistant.py`
- TTS 接入 piper（当时用的是 GPL fork 分支），实现 录音→识别→回复→播报 全流程

### 第 2 轮 · TTS 质量不满意，开始大排查

**用户反馈**："这个TTS说英文的时候还是瞎说啊，中文说的也不好，语速太快了"

**排查过程**：

- 检查发现当时用的 piper GPL fork（1.6.0）+ espeakbridge，其内置 espeak-ng-data 的 `lang/sit/cmn` 被错误当作**英文 latin** 处理，`set_voice('cmn')` 后输出英文音素（如 `nɪ5θɹˈiː5` 而非拼音），导致合成乱码
- 为救这个分支，打了三个补丁（`patch_piper_for_espeak.py`、`fix_piper_config.py`、`fix_piper_espeak_v2.py`）修复 espeak 中文音素
- 同时测试了多语言方案 `tsukuyomi-chan-6lang`（language_id 参数区分中英）
- 用户还问过 "CosyVoice2 不是可以中英混读的吗？"（讨论过，未采用）

### 第 3 轮 · 确定最终 TTS 方案，删除 tsukuyomi

**用户明确表态**："我不要这个模型，这种日语为主的模型说中文特别怪，请给我使用 piper-plus-base"；随后又明确 **"把 tsukuyomi 删了吧，使用 zh_CN-huayan"**。

**最终落地**：

- 卸载 piper-tts 1.6.0（GPL fork），强制安装**官方 piper-tts 1.2.0 + piper-phonemize 1.1.0**（自带正确的 espeak 中文音素，`PhonemeType.ESPEAK` 正常）
- 下载 `zh_CN-huayan-medium` 模型（espeak 中文音素）
- 语速 `length_scale = 1.15` 解决"语速太快"

### 第 4 轮 · 播放无声问题（最曲折的一轮）

**用户反馈链**：

1. 设备确定用 `plughw:0,0`（card 0 USB Speakerphone），"Rate 22050 Hz 不对，应该 48000 吧" → 改为 48k 重采样
2. "语速可以，但是 Rate 48000 Hz 还是不行啊，完全听不出来说的啥" → 仍是 48k **单声道**
3. "播放还是没声音，是我的开发板的哪个文件的播放设备没改吗？现在是 card 0"

**排查结论**：

- card 0 播放只支持 **48000 Hz / 双声道 (stereo)**（`/proc/asound/card0/stream0` 确认），单声道数据设备不收
- 转成 48k stereo 后数据流确认正常（`Status: Running`），但**用户仍听不到**
- 播放满幅 1kHz 测试音 → 用户**听到了** → 证明链路通、问题在音量
- 最终定位：**设备自身物理音量极低**，TTS 语音平均响度 RMS 0.16 完全听不见
- 修复：`sox ... -r 48000 -c 2 ... vol 2.5`（峰值 0.67→0.999，RMS→0.42），用户确认可听清

### 第 5 轮 · 端到端验证与环境清理

- 无头端到端测试通过：ASR（识别测试语音）→ LLM（3.4s 回复）→ TTS（合成 418KB）→ 放大播放，全链路无报错
- 清理所有 tsukuyomi 遗留文件（`test_tts_langid.py`、`test_pp.py`、`dl_model.sh`、`list_hf_files.py`、重复模型 63MB、空垃圾文件），全盘 grep 确认无残留

---

## 二、汇总总结

### 遇到的问题

| # | 问题 | 现象 |
|---|------|------|
| 1 | piper GPL fork 的 espeak 中文音素损坏 | `cmn` 被当英文 latin，中文合成乱码、英文瞎说 |
| 2 | 多语言模型中文发音怪 | tsukuyomi-chan-6lang 日语为主，说中文非常怪 |
| 3 | 语速过快 | length_scale=1.0 时中文语速急促 |
| 4 | 采样率不匹配 | 22050 Hz mono 输出到只支持 48k 的 USB 设备 |
| 5 | 声道不匹配 | 48k 单声道 → USB 设备只收 48k 双声道，无声 |
| 6 | 设备物理音量过低 | 格式全对、数据流正常、PCM 100%，仍听不到语音 |
| 7 | 声卡选择干扰项 | card 1 (asc51-dummy_codec) 为无效 dummy codec，容易误导 |
| 8 | ASR 内存不足风险 | 与 LLM Server（占 ~1.8GB）同时运行时可能 OOM |

### 不满意而放弃的方案

1. **piper GPL fork 1.6.0 + espeakbridge**：中文音素损坏、需打 3 个补丁勉强维持，最终整体放弃
2. **tsukuyomi-chan-6lang 多语言模型**：日语为主，中文怪、英文乱，被用户明确拒绝
3. **48kHz 单声道播放**：格式仍不被设备支持（无声）
4. **纯 `norm`/`gain -n` 归一化**：sox 对该链表现异常（峰值反而变小），弃用

### 最终采用的方案

| 模块 | 方案 |
|------|------|
| **LLM** | 微调 Qwen2.5-1.5B（qwen_z）→ RKLLM W8A8 量化 → RKLLM Server (`localhost:8080`) |
| **ASR** | rknn_zipformer_demo（encoder/decoder/joiner rknn 模型），16000 Hz mono 录音 |
| **TTS** | 官方 **piper-tts 1.2.0 + piper-phonemize 1.1.0** + **zh_CN-huayan-medium**（espeak 中文音素），`length_scale=1.15` |
| **播放** | `plughw:0,0`（card 0 USB Speakerphone），sox 转 **48kHz 双声道 + vol 2.5 增益** 后用 aplay 播放 |
| **录音** | arecord，16000 Hz / mono / S16_LE |
| **内存管理** | ASR 失败时自动停止 LLM Server 重试，完成后再拉起 |
| **最终效果** | 录音(5s) → ASR(1.1s) → LLM(3.4s) → TTS 中文播报，全链路可听清 |

### 关键经验

- **USB 音频设备必须先查 `/proc/asound/cardX/stream0`** 确认硬件真实支持的采样率/声道，不要假设
- **"格式全对 + 数据流正常 + 无报错"仍无声时**，用满幅测试音区分"音量低"还是"设备坏"，这是最高效的定位手段
- 设备自身有物理音量/静音按键（HID 消费控制），软件侧 PCM 100% 不等于用户能听到
