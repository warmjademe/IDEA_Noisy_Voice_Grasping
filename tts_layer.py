"""TTS 层：把文字指令念成语音，多音色/口音制造说话人多样性。

用 Piper（ONNX、离线、多英语口音）。voice 文件从 HF 镜像 rhasspy/piper-voices 下。
注意：piper 各版本 API 略有差异，stage-2 冒烟测试时确认一次实际可用的合成调用。
"""
from __future__ import annotations
import io
import os
import wave
import numpy as np

# 选 US/GB × male/female 制造口音与说话人多样性
PIPER_VOICES = {
    "en_US_lessac_f": "en/en_US/lessac/medium/en_US-lessac-medium.onnx",
    "en_US_ryan_m":   "en/en_US/ryan/medium/en_US-ryan-medium.onnx",
    "en_GB_alan_m":   "en/en_GB/alan/medium/en_GB-alan-medium.onnx",
    "en_GB_jenny_f":  "en/en_GB/jenny_dioco/medium/en_GB-jenny_dioco-medium.onnx",
}
SR = 16000


def download_voices(dest_dir: str, repo="rhasspy/piper-voices"):
    """从 HF 镜像下 voice 的 .onnx 与 .onnx.json。返回 {key: onnx_path}。"""
    from huggingface_hub import hf_hub_download
    os.makedirs(dest_dir, exist_ok=True)
    paths = {}
    for key, rel in PIPER_VOICES.items():
        onnx = hf_hub_download(repo, rel, local_dir=dest_dir)
        hf_hub_download(repo, rel + ".json", local_dir=dest_dir)
        paths[key] = onnx
    return paths


class TTS:
    """加载若干 Piper voice，synth(text, voice_key) -> 16k 单声道 float32。"""

    def __init__(self, voice_paths: dict[str, str]):
        from piper import PiperVoice
        self.voices = {k: PiperVoice.load(p) for k, p in voice_paths.items()}

    def voice_keys(self):
        return list(self.voices)

    def synth(self, text: str, voice_key: str) -> np.ndarray:
        import librosa
        voice = self.voices[voice_key]
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            voice.synthesize(text, wf)          # 写 16-bit PCM（voice 自带采样率）
        buf.seek(0)
        with wave.open(buf, "rb") as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if sr != SR:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
        return audio
