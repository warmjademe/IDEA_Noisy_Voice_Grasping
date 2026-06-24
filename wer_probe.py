"""便宜诊断：只跑 TTS→加噪→ASR（不跑机械臂），刻画 WER 随 SNR/噪声类型的变化。
目的：确认噪声能否压垮 ASR；large-v3 太强就考虑加弱 ASR / 更低 SNR / babble。
用法：python wer_probe.py
"""
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import numpy as np
import config
import audio_layer as AL
import tts_layer as TL
import rollout as RO

SNRS = ["clean", 10, 5, 0, -5, -10, -15]
NOISES = ["factory1", "babble"]

# 取 spatial 套件前 3 个任务的真值指令
cfg = RO.make_cfg("libero_spatial", config.OPENVLA_CKPT["libero_spatial"])
instrs = []
for tid in [0, 1, 2]:
    _, _, instr = RO.make_env(cfg, tid)
    instrs.append(instr)

voices = TL.download_voices(os.path.join(config.DATA, "piper_voices"))
tts = TL.TTS(voices); vks = tts.voice_keys()
asr = AL.ASR(config.ASR_MODEL, config.ASR_DEVICE, config.ASR_COMPUTE, config.ASR_BEAM, config.ASR_LANG)
nb = AL.NoiseBank(config.NOISE_DIR)

print(f"\nASR={config.ASR_MODEL}\n指令数={len(instrs)} voices={vks}\n")
print(f"{'noise':10s} {'snr':>5s} {'meanWER':>8s}  示例(ref|hyp)")
for noise in NOISES:
    for snr in SNRS:
        wers = []; ex = ""
        for i, ref in enumerate(instrs):
            vk = vks[i % len(vks)]
            clean = tts.synth(ref, vk)
            if snr == "clean":
                wav = clean
            else:
                rng = np.random.default_rng(abs(hash((noise, snr, i))) % (2**32))
                wav = AL.add_noise_at_snr(clean, nb.get(noise), float(snr), rng)
            hyp = asr.transcribe(wav)
            wers.append(AL.wer(ref, hyp))
            if i == 0:
                ex = f"{ref[:40]!r} | {hyp[:40]!r}"
        print(f"{noise:10s} {str(snr):>5s} {np.mean(wers):8.3f}  {ex}")
print("\nWER_PROBE_DONE")
