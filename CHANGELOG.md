# Changelog

本项目遵循 [Keep a Changelog](https://keepachangelog.com/) 和语义化版本。

## [0.1.0] - 2026-07-14

### Added

- 自动或固定人数的 pyannote.audio 3.1 说话人分离。
- 剪辑软件可直接使用的完整对齐音轨、拼接音轨和时间映射。
- JSON、RTTM、CSV 导出以及说话人统计。
- Windows/Python 3.10 CI、覆盖率门禁、贡献指南和 Issue 模板。

### Fixed

- FFmpeg WAV 管道文件头被误读为 PCM 样本的问题。
- 说话人文件名与文档不一致的问题，统一为 `speaker_N`。
- 固定 `1.0` 伪置信度，改为明确的空值。
- 无效自动人数开关、未接线随机种子和导出越界处理。

### Known limitations

- 当前未建立 DER 基准，不承诺特定识别准确率。
- 暂不提供真实逐片段置信度。
- 两小时以上录音尚未完成分块与内存基准。
- 首版仅正式支持 Windows 和 Python 3.10。
