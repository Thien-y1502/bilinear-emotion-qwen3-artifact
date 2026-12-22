# Dual Symmetric-Antisymmetric Bilinear Interaction for Cross-Corpus Conversational Emotion and Transition Recognition

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Thien-y1502/bilinear-emotion-qwen3-artifact/blob/main/reproduce_colab.ipynb)

Official reproducibility code, Google Colab runner, multi-corpus summary tables, and pure-vector figure generation scripts accompanying the manuscript submitted to *IEEE Transactions on Affective Computing*.

## Overview

This repository provides the full implementation of **DSA-Bilinear** and six matched-capacity comparison architectures (`267.5k–294.1k` head parameters):

1. `Additive-128` — additive context-utterance baseline (`267,528` params)
2. `Concat-288 (No-Mult)` — concatenation + GELU projection (`277,103` params)
3. `Bilinear-NoGate` — unnormalized low-rank bilinear product (`277,583` params)
4. `Bilinear-Gated` — unbounded sigmoid-gated bilinear interaction (`285,807` params)
5. `DSA-Bilinear` — Dual Symmetric-Antisymmetric Bilinear interaction with bias-free RMS normalization on the odd channel and residual-bounded floor gate (`gamma_min = 0.5`, `r = 32`, `294,063` params)
6. `BiGRU-Context` — 2-layer causal bidirectional GRU over utterance sequences (`293,103` params)
7. `GraphAttn-Context` — 2-layer causal speaker-aware multi-head graph attention (`276,975` params)

All models are evaluated across **four public conversational benchmarks (five sub-domains)** — **MELD**, **DailyDialog**, **EmoryNLP**, **EmotionLines-Friends**, and **EmotionLines-EmotionPush** — using two LoRA-adapted backbones (**Qwen/Qwen3-0.6B** and **roberta-base**) across three protocols:
- **Protocol 1**: In-domain full-corpus training and evaluation (`5` seeds x `7` models x `5` sub-domains x `2` backbones).
- **Protocol 2**: True zero-shot cross-corpus transfer from MELD to DailyDialog, EmoryNLP (5-class aligned + native transition), Friends, and EmotionPush.
- **Protocol 3**: Target adaptation budget sweep (`0 -> 500 -> 1,200 -> Full`), gate-floor and rank sensitivity ablations, CUDA VRAM/latency profiling, plus **Tier 3** joint end-to-end LoRA co-training confirmation.

## Quickstart on Google Colab

Click the **Open in Colab** badge above to launch `reproduce_colab.ipynb`.

- `RUN_MODE = "smoke"` *(default, ~3 minutes on a Colab T4 GPU)*: verifies the environment, downloads and SHA-256 checks all four public datasets, runs the CPU algebraic/Jacobian/bootstrap verifier (`src/verify_dsa_bilinear_cpu.py`), runs the 128-turn dual-backbone GPU smoke test (`experiments/smoke_test.py`), displays the verified multi-corpus summary tables, and renders figure previews.
- `RUN_MODE = "full"`: runs the complete Tier 1–3 pipeline (`run_backbone_extract.py`, `run_all_protocols.py`, `run_e2e_lora_factorial.py`, `build_tables_and_stats.py`) and regenerates all pure-vector publication figures (`figures_studio/generate_all_figures.py`).

## Local Execution

```bash
pip install -r requirements.txt

# 1. Pure-CPU algebraic, Jacobian, bootstrap, and linear-vs-bilinear probe verification
python src/verify_dsa_bilinear_cpu.py
# Or skip dataset TF-IDF probes when raw datasets have not been downloaded to data/:
python src/verify_dsa_bilinear_cpu.py --skip-probes

# 2. GPU preflight smoke test (requires downloaded datasets in data/ and cached HF backbones)
python experiments/smoke_test.py

# 3. Full Tier 1-3 reproduction and table aggregation
python experiments/run_backbone_extract.py
python experiments/run_all_protocols.py
python experiments/run_e2e_lora_factorial.py
python experiments/build_tables_and_stats.py

# 4. Pure-vector publication figures
python figures_studio/generate_all_figures.py
```

## Public Dataset Sources

`reproduce_colab.ipynb` automatically fetches and verifies official splits from live public mirrors (no raw dataset files are stored in this repository):

| Corpus | Public Source |
|---|---|
| **MELD** | `https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/{train,dev,test}_sent_emo.csv` |
| **DailyDialog** | `https://huggingface.co/datasets/roskoN/dailydialog/resolve/main/{train,validation,test}.zip` |
| **EmoryNLP** | `https://raw.githubusercontent.com/emorynlp/emotion-detection/master/json/emotion-detection-{trn,dev,tst}.json` |
| **EmotionLines** | `https://raw.githubusercontent.com/bshmueli/EmotionX-2019/master/2018_EmotionX.zip` |

## Repository Structure

- `reproduce_colab.ipynb` — End-to-end Google Colab reproduction notebook (`smoke` and `full` modes).
- `src/` — Core datasets, DSA-Bilinear & baseline models, losses/metrics, seeded trainers, and CPU verifier.
- `experiments/` — GPU preflight, Tier 1 feature extraction, Tier 2 multi-protocol runners, Tier 3 E2E LoRA factorial runner, and statistical table aggregator.
- `results/tables/` — Aggregated summary CSVs and 1,000-replicate dialogue-clustered bootstrap confidence intervals.
- `figures_studio/` — Pure-vector Matplotlib figure generation and PDF visual audit scripts.
- `requirements.txt`, `LICENSE`, `CITATION.cff`, `.zenodo.json`, `SHA256SUMS.txt` — Dependencies, MIT license, citation metadata, and integrity manifest.

## License

Released under the [MIT License](LICENSE).
