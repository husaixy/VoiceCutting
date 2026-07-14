# VoiceCutting 快速开始

## 1. 准备环境

仅正式支持 Windows + Python 3.10。安装 Conda 和 FFmpeg，并确认：

```powershell
conda --version
ffmpeg -version
```

## 2. 安装项目

```powershell
conda create -n voicecutting python=3.10
conda activate voicecutting
pip install .
```

开发者使用：

```powershell
pip install -e ".[dev]"
python -m pytest
```

## 3. HuggingFace 授权

执行 `hf auth login`，并用同一账号接受 README 中列出的三个 pyannote 模型条款。Token
只保存在本机，不要写入命令、配置文件、日志或 Git 仓库。

## 4. 处理录音

```powershell
diarysplit meeting.mp4 --out output
diarysplit meeting.mp4 --out output-2 --num-speakers 2
```

导入剪辑软件时，将全部 `speaker_*_full.wav` 放在时间线 0；不要手工移动单条音轨。

## 5. 检查结果

```powershell
python scripts/evaluate_diarization.py output/segments.json
```

该脚本仅计算片段统计，不计算 DER。v0.1 的 `confidence` 为 `null` 是预期行为。
