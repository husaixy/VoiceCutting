# 故障排查

## 找不到 FFmpeg

确认 `ffmpeg -version` 和 `ffprobe -version` 可运行，并在修改 PATH 后重新打开终端。

## HuggingFace 401/403 或模型无法下载

1. 执行 `hf auth login`。
2. 使用同一账号接受 README 中三个模型的访问条款。
3. 删除命令或日志中的 Token；不要把 Token 提交到 Git。

## pyannote、Torch 或 NumPy 版本冲突

使用新的 Python 3.10 Conda 环境并执行 `pip install .`。项目元数据固定了 v0.1 已验证的
pyannote 3.1、NumPy 1.x 和 Torch 版本范围，不建议手工升级其中单个包。

## CUDA 不可用或显存不足

先确认 `python -c "import torch; print(torch.cuda.is_available())"`。CUDA 失败时去掉
`--device cuda` 使用 CPU。长录音可能占用较多内存；v0.1 尚未提供分块处理保证。

## 只识别到一个人或人数错误

先用已知人数重试：

```powershell
diarysplit meeting.mp4 --out output --num-speakers 2
```

自动模式可通过 `--min-speakers` 和 `--max-speakers` 限制搜索范围。v0.1 尚未建立 DER 和
人数准确率承诺，请在 Issue 中提供脱敏后的片段统计与环境信息，不要上传私密录音。

## `confidence` 为什么是 null？

pyannote 3.1 的最终 Annotation 不提供经过校准的逐片段置信度。VoiceCutting v0.1 选择输出
`null`，而不是伪造 `1.0`。真实置信度属于后续路线图。
