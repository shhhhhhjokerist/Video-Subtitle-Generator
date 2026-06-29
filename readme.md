# Video Subtitle Generator 🎬

为没有字幕的视频自动生成字幕文件（支持翻译 + 双语输出）。

## 功能

- **语音识别** — Faster-Whisper 音频转文字，词级时间戳精准对齐音轨
- **翻译** — Ollama 本地大模型翻译（Qwen2.5 推荐），上下文感知，非机翻
- **字幕生成** — 输出 SRT 字幕，支持源语言 / 翻译 / 双语三种文件
- **说话人分离** — 可选 speaker diarization，多人对话自动切分字幕
- **内嵌字幕提取** — 提取字幕流，无文本流时自动 OCR 识别硬字幕

## 流程

```
视频 → 提取音频(FFmpeg) → 语音识别(Faster-Whisper, 词级时间戳)
    → 说话人分离(可选, pyannote) → 源语言.srt
    → 翻译(Ollama / Google) → 翻译后.srt + 双语.srt
```

## 输出

每次运行生成三个 SRT 文件：

```
video.src.srt    # 源语言，时间戳精确到词级
video.srt        # 翻译后
video.bi.srt     # 双语（原文 + 翻译）
```

## 环境要求

- Python 3.9+
- [Ollama](https://ollama.com)（翻译推荐，也可以 `--translator google`）
- FFmpeg 无需系统安装（通过 imageio-ffmpeg 自动获取）

## 安装

```bash
pip install -r requirements.txt
```

首次运行时 Faster-Whisper 会自动下载模型（small 约 500MB）。

## 快速开始

```bash
# 基本：自动检测语言 → Ollama 翻译
python main.py video.mp4

# 指定语言
python main.py video.mp4 -s en -t zh -m medium

# 仅语音识别 + 源语言字幕（不翻译）
python main.py video.mp4 -s zh --no-translate

# 提取内嵌字幕（自动 OCR 兜底）
python main.py video.mp4 --extract-sub

# 说话人分离（可选）
python main.py video.mp4 --diarize --hf-token hf_xxx

# Google 翻译兜底
python main.py video.mp4 --translator google
```

## 全部参数

```
python main.py <video> [选项]

必需:
  video                       输入视频文件路径

语言:
  -s, --source-lang           源语言代码，默认自动检测
  -t, --target-lang           目标语言代码，默认 zh
  --no-translate              跳过翻译，仅输出源语言字幕

模型:
  -m, --model                 Whisper 模型 (tiny/base/small/medium/large-v3)
  --device                    auto / cuda / cpu

翻译:
  --translator                翻译后端 ollama(默认) / google
  --ollama-model              Ollama 模型名，默认 qwen2.5:7b
  --ollama-host               Ollama 地址，默认 http://localhost:11434
  --bilingual                 输出双语字幕（默认始终输出）

说话人分离:
  --diarize                   启用说话人识别
  --hf-token                  HuggingFace token（需要 Read 权限 + 接受模型许可）
  --proxy                     代理地址，如 http://127.0.0.1:7890

字幕提取:
  --extract-sub               提取字幕（流优先 → OCR 兜底）
  --ocr-force                 强制 OCR
  --probe-subs                仅查看字幕流信息

调优:
  --max-speech-duration       VAD 最大连续语音秒数，默认 6.0
  --min-silence               最小静音秒数，默认 0.3
  --no-merge                  禁用短字幕合并
  --no-vad                    禁用 VAD
  --beam-size                 解码 beam 大小，默认 5
  -o, --output                输出路径，默认与视频同名
  --temp-dir                  临时文件目录
```

## 项目结构

```
video_sub_gen/
├── main.py                    # CLI 入口 + 流程编排
├── audio_extractor.py         # FFmpeg 音频 / 字幕提取
├── transcriber.py             # Faster-Whisper 封装（词级时间戳）
├── translator.py              # Ollama / Google 翻译
├── subtitle_writer.py         # SRT 生成 + 时间戳抛光
├── diarizer.py                # 说话人分离（pyannote）
├── hard_subtitle_extractor.py # OCR 硬字幕提取
├── requirements.txt           # Python 依赖
└── run.sh                     # 快速启动脚本
```

## 模型选择

| 模型 | 内存 | 速度 | 准确度 |
|------|------|------|--------|
| tiny | ~1 GB | 最快 | 一般 |
| base | ~1 GB | 快 | 尚可 |
| **small** | ~2 GB | **适中** | **较好** |
| medium | ~5 GB | 慢 | 很好 |
| large-v3 | ~10 GB | 最慢 | 最好 |

## 说话人分离

可选功能，需要 HuggingFace token：

1. 注册 https://hf.co/join
2. 创建 Read 类型 token：https://hf.co/settings/tokens
3. 接受模型许可：https://hf.co/pyannote/speaker-diarization-3.1
4. 运行：`python main.py video.mp4 --diarize --hf-token hf_xxx`

首次运行会自动下载模型（~1.5GB），之后缓存。
