# VoiceCutting 项目概览

## 当前状态

v0.1.0 是面向 Windows/Python 3.10 的 Alpha 版本。音频提取、pyannote 分离、剪辑友好
后处理、完整对齐音轨和标注导出已经形成可测试的端到端链路。

处理流程：

```text
FFmpeg 单声道 PCM 提取
  -> pyannote.audio 3.1（内置 VAD、嵌入和聚类）
  -> 说话人标签规范化与后处理
  -> 对齐 WAV、拼接 WAV、JSON/RTTM/CSV
```

## v0.1 发布门禁

- Windows/Python 3.10 GitHub Actions 通过。
- Ruff、pytest、包构建和 `pip check` 通过。
- 总测试覆盖率至少 80%。
- 本地真实模型烟雾测试验证自动人数、固定人数和样本级音轨对齐。
- 仓库不包含录音、生成音轨、模型缓存或凭据。

## v0.2 路线图

- 经过校准的真实片段置信度。
- 基于公开标注集的标准 DER 评测。
- 长录音分块、内存和性能基准。
- Linux/macOS 兼容验证。
- 更完善的重叠语音处理。
