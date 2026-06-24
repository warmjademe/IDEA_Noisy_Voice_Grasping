# Noisy Voice Grasping

Reproduction code for the study *"工厂噪声下语音指令退化对机器人操作的影响"* (The Effect of Factory-Noise-Induced Speech-Command Degradation on Robot Manipulation).

## Overview

LIBERO is a text-conditioned robot-manipulation benchmark: each task ships a written
instruction (e.g. *"pick up the black bowl"*) that is fed directly to the policy. This
project adds a **speech layer** in front of that text channel and measures how a fixed,
black-box Vision-Language-Action policy degrades as the spoken command is corrupted by
factory noise.

Pipeline per instruction:

```
text instruction  --TTS-->  speech  --+ factory noise (target SNR)-->  noisy speech  --ASR-->  recognized text  -->  VLA policy  -->  rollout in simulation
```

The policy (OpenVLA-7B, LIBERO-finetuned, bf16) is never retrained or modified — it is
treated as a fixed black box. We sweep the signal-to-noise ratio (SNR) of the injected
noise and report task success rate as a function of SNR. A WER diagnostic locates the
degradation knee around -10 dB. Everything runs in simulation on a single GPU.

## Repository layout (by role)

**Speech layer**
- `tts_layer.py` — text-to-speech (Piper, offline ONNX, multiple English accents for speaker diversity).
- `noise_prep.py` — downloads NOISEX-92 factory noise (`factory1`/`factory2`), plus `babble` and `white` controls, into `data/noise/`.
- `audio_layer.py` — core speech layer: mix noise at a target SNR, run ASR, compute word error rate (WER) and classify error types. Decoupled from the downstream policy.

**Rollout / experiment driver**
- `rollout.py` — loads the fixed black-box policy (OpenVLA-7B LIBERO-finetuned) and runs a single episode.
- `run_experiment.py` — main driver: wires the speech layer to the fixed policy, runs LIBERO, writes resumable JSONL. Supports multiple noise types (`--noises`) and an optional weaker ASR (`--asr base`) for RQ3.
- `x1_instrument.py` — failure-mode instrumented replay: without changing the policy, decomposes binary success into `{success / wrong_object / picked_target_not_placed / no_grasp}` plus termination step/reason. Writes `results/x1.jsonl`.

**Analysis**
- `analyze.py` — groups results by (suite, ASR), produces per-noise SNR–success curves, `summary.json`, `REPORT.md`, and RQ2 error-type figures.
- `analyze3.py` — deeper analysis: per-task heterogeneity, error-type × SNR interaction, WER→success prediction, continuous dose-response.
- `x1_analyze.py` — failure-mode analysis: failure mode × SNR, dangerous-failure (wrong object) rate, ASR-error-type → failure-mode confusion.

**Statistics**
- `stats.py` — RQ1 adjacent-SNR paired McNemar + risk difference + BH-FDR; RQ2 misrecognition × success Fisher + odds ratio; RQ3 large-v3 vs base paired McNemar.
- `stats2.py` — full re-analysis: corrected RQ2 with OR 95% CI, SNR-stratified Mantel-Haenszel OR, exact paired McNemar with risk-difference CIs, effect sizes, gate marginal effectiveness and false-reject cost.

**Confirmation gate (RQ3 mitigation)**
- `gate.py` — repeat-confirmation gate (post-hoc, no GPU): an open-source model on Ollama (`qwen2.5:7b`) judges whether each recorded transcription is a clear, executable instruction; measures safety benefit vs false-reject cost.
- `gate_roc.py` — evaluates the gate as a detector (continuous executability score) against a cheap WER-threshold baseline via ROC/AUC.

**WER diagnostics**
- `wer_probe.py` — cheap diagnostic (TTS→noise→ASR only, no robot) charting WER vs SNR/noise type.
- `wer_sr.py` — re-analysis of WER vs task success (binned dose-response, logistic regression).

**Setup / data / model download**
- `config.py` — global config: paths, SNR grid, seeds, model versions. Edit here, not in each script.
- `requirements_frozen.txt` — frozen Python environment.
- `dl_openvla.sh`, `dl_whisper.sh`, `dl_hf_model.sh` — model downloaders (resumable, parallel byte-range).
- `nas_setup_stage1.sh`, `nas_setup_stage1b.sh`, `nas_setup_stage2_tts.sh` — environment / dependency bootstrap.
- `smoke_test.py` — two-stage smoke test (imports + headless MuJoCo EGL; then OpenVLA load + one rollout).

## Environment

- Single NVIDIA RTX 4090 (24 GB). The policy runs in bf16 (~14.4 GB); ASR (faster-whisper)
  runs on CPU in int8 to keep the GPU free.
- Python environment pinned in `requirements_frozen.txt`. The code expects the OpenVLA and
  LIBERO repositories under the project root (or set `OPENVLA_ROOT` / `LIBERO_ROOT`); see
  `config.py`.
- The RQ3 confirmation gate uses [Ollama](https://ollama.com/) serving `qwen2.5:7b`.
- Headless rendering via MuJoCo EGL (`MUJOCO_GL=egl`).

## Quick start

```bash
# 1. Set up the environment and dependencies
bash nas_setup_stage1.sh
bash nas_setup_stage1b.sh
bash nas_setup_stage2_tts.sh

# 2. Download models and noise (see "Data and models" below)
bash dl_openvla.sh
bash dl_whisper.sh
python noise_prep.py

# 3. Verify the chain
python smoke_test.py            # imports + headless render
python smoke_test.py --full     # + OpenVLA load + one rollout

# 4. Reproduce
bash run_pilot.sh micro         # tiny end-to-end sanity run
bash run_pilot.sh pilot         # pilot grid
bash run_full.sh                # full RQ1/RQ2 grid (spatial + object suites)
```

Supplementary / RQ-specific runs: `run_supp.sh`, `run_supp2.sh`, `run_rq3_weakasr.sh`, `run_x1.sh`.

## Data and models

No data or model weights are included in this repository. They must be downloaded
separately with the `dl_*.sh` scripts and `noise_prep.py`:

- OpenVLA-7B (LIBERO-finetuned) policy weights.
- faster-whisper (`large-v3`, and `base` for the RQ3 weak-ASR control).
- NOISEX-92 factory noise (plus babble / white controls).
- Piper voices (downloaded by `tts_layer.py` on first use).

## Note on Bark push notifications

The shell scripts send progress pings to a [Bark](https://github.com/Finb/Bark) endpoint.
The push token has been redacted to the placeholder `YOUR_BARK_KEY` in URLs of the form
`https://api.day.app/YOUR_BARK_KEY`. Replace it with your own Bark key, or remove the
`curl` lines if you do not use Bark.
