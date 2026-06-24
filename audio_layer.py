"""语音层核心：加噪（按目标 SNR）、ASR 转写、词错误率与错误类型归类。

与下游策略解耦——这层只把"干净文字指令"经过"语音→噪声→识别文字"管道，
产出可能带错的指令文字 + 该条指令的 WER 与分类错误统计。

依赖：numpy, soundfile, librosa, faster_whisper, jiwer
"""
from __future__ import annotations
import re
import glob
import os
import numpy as np

SR = 16000  # ASR 统一采样率


# ----------------------- 加噪 -----------------------
def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)) + 1e-12))


def add_noise_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float,
                     rng: np.random.Generator) -> np.ndarray:
    """把 noise 缩放到使整段达到目标 SNR 后叠加到 clean 上。

    noise 比 clean 长就随机取一段，短就循环平铺。SNR 用全段 RMS 定义：
    target_noise_rms = clean_rms / 10**(snr/20)。
    """
    n = len(clean)
    if len(noise) >= n:
        off = int(rng.integers(0, len(noise) - n + 1))
        seg = noise[off:off + n]
    else:
        reps = int(np.ceil(n / len(noise)))
        seg = np.tile(noise, reps)[:n]
    seg = seg.astype(np.float32)
    target = _rms(clean) / (10.0 ** (snr_db / 20.0))
    seg = seg * (target / _rms(seg))
    out = clean.astype(np.float32) + seg
    peak = np.max(np.abs(out))
    if peak > 1.0:           # 防削顶
        out = out / peak
    return out


class NoiseBank:
    """加载噪声 wav（NOISEX-92 factory / MUSAN 等），按名字取。"""

    def __init__(self, noise_dir: str):
        import soundfile as sf
        import librosa
        self.clips: dict[str, np.ndarray] = {}
        for p in sorted(glob.glob(os.path.join(noise_dir, "**", "*.wav"), recursive=True)):
            wav, sr = sf.read(p, dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if sr != SR:
                wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
            self.clips[os.path.splitext(os.path.basename(p))[0]] = wav
        if not self.clips:
            raise FileNotFoundError(f"{noise_dir} 下没找到 wav 噪声文件")

    def names(self):
        return list(self.clips)

    def get(self, name: str) -> np.ndarray:
        return self.clips[name]


# ----------------------- ASR -----------------------
class ASR:
    """faster-whisper 封装。把 16k 单声道波形转成英文文字。"""

    def __init__(self, model_size="large-v3", device="cuda", compute_type="float16",
                 beam=5, language="en"):
        from faster_whisper import WhisperModel
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
        self.beam = beam
        self.language = language

    def transcribe(self, wav: np.ndarray) -> str:
        segs, _ = self.model.transcribe(
            wav.astype(np.float32), language=self.language, beam_size=self.beam)
        return " ".join(s.text for s in segs).strip()


# ----------------------- 文本规范化 / WER -----------------------
def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def wer(ref: str, hyp: str) -> float:
    import jiwer
    return float(jiwer.wer(normalize(ref), normalize(hyp)))


# ----------------------- 错误类型归类 -----------------------
# LIBERO 指令词表受限，按类别建词典；落在哪类的参考词被替换/删除就计该类一次错误。
# 词典在见到真实指令后用 build_lexicon() 自动扩充（见 lexicon.py）。
DEFAULT_LEXICON = {
    "verb":      {"pick", "place", "put", "open", "close", "push", "turn", "move",
                  "grasp", "stack", "pour", "press"},
    "spatial":   {"left", "right", "top", "bottom", "front", "back", "behind",
                  "between", "on", "in", "under", "above", "below", "near", "next",
                  "middle", "center", "inside"},
    "attribute": {"black", "white", "red", "yellow", "green", "blue", "wooden",
                  "metal", "big", "small", "large", "wine", "tomato"},
    # 其余名词归 object（兜底类）
}


def categorize(word: str, lexicon=DEFAULT_LEXICON) -> str:
    for cat, words in lexicon.items():
        if word in words:
            return cat
    return "object"


def per_category_errors(ref: str, hyp: str, lexicon=DEFAULT_LEXICON) -> dict:
    """对齐 ref/hyp，统计每类参考词上发生的替换+删除次数及该类总词数。

    返回 {cat: {"err": n, "total": m}}，便于后面算各类词错误率。
    """
    import jiwer
    out = jiwer.process_words(normalize(ref), normalize(hyp))
    cats = ["verb", "spatial", "attribute", "object"]
    tally = {c: {"err": 0, "total": 0} for c in cats}
    # process_words 给出对齐块；遍历每个 chunk 按 ref 词归类
    ref_words = out.references[0]
    for chunk in out.alignments[0]:
        for ri in range(chunk.ref_start_idx, chunk.ref_end_idx):
            cat = categorize(ref_words[ri], lexicon)
            tally[cat]["total"] += 1
            if chunk.type in ("substitute", "delete"):
                tally[cat]["err"] += 1
    return tally
