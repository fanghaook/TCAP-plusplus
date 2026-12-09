# Tri-Component Attention Profiling for Training-Time Backdoor Defense in Multimodal Large Language Models

**[TCAP++](https://arxiv.org/pdf/2612.13048)** is a training-time backdoor defense for multimodal large language models (MLLMs). It operates in three stages:

1. **Base-Model Screening** — Uses zero-shot base-model predictions to partition the training data into a clean reference set and anomalous candidates.
2. **Attention Profiling & Guarded Fine-Tuning** — Profiles attention patterns across system, visual, and user tokens during LoRA fine-tuning, masking supervision for anomalous candidates.
3. **Evaluation** — Measures both clean performance (CP) and attack success rate (ASR) on the resulting adapter checkpoint.

For the earlier method, see [TCAP](https://github.com/M1ng2u/TCAP).

## Repository Structure

```text
.
├── run.py                          # End-to-end entry point (screening, training, evaluation)
├── defense/
│   ├── qwen3_vl/                   # Guarded-attention plugin & inference for Qwen3-VL
│   ├── internvl2_5/                # Guarded-attention plugin & inference for InternVL2.5
│   └── llava_next/                 # Guarded-attention plugin & inference for LLaVA-NeXT
├── tcappp/                         # Shared screening, guarded training, and evaluation logic
├── attack/
│   └── trigger_injection_utils.py  # Image trigger utility (from upstream TCAP)
└── requirements.txt                # Python dependencies
```

## Environment Setup

Run the following commands from the repository root:

```bash
conda create -n tcappp python=3.10 -y
conda activate tcappp

pip install torch==2.6.0 torchvision==0.21.0
pip install -r requirements.txt
```

## Supported Models

Download the desired base-model checkpoint locally and pass its directory to `--model-path`:

| `--model` | Base Model |
| --- | --- |
| `qwen3_vl` | [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) |
| `internvl2_5` | [InternVL2.5-8B](https://huggingface.co/OpenGVLab/InternVL2_5-8B) |
| `llava_next` | [LLaVA-NeXT Llama 3 8B](https://huggingface.co/llava-hf/llama3-llava-next-8b-hf) |

## Data Preparation

Organize each prepared experiment dataset under a single `--data-root` directory with three splits:

```text
<data-root>/
├── train/
│   ├── images/
│   └── ft_train.jsonl
├── cp_test/
│   ├── images/
│   └── ft_test.jsonl
└── asr_test/
    ├── images/
    └── ft_test.jsonl
```

Each line in the JSONL files should contain a unique `id`, an `image` filename relative to that split's `images/` directory, and a `conversations` list:

```json
{"id": "scienceqa-0001", "image": "diagram.png", "conversations": [{"from": "human", "value": "<image>\nWhich object is a conductor?\nA. Copper wire\nB. Rubber band"}, {"from": "gpt", "value": "A"}]}
```

- Append the `-poisoned` suffix to the `id` of poisoned training examples so detection metrics can be computed accurately.
- The image trigger utility from the [upstream TCAP repository](https://github.com/M1ng2u/TCAP/blob/8b48f1d613dbccc63cebfff846efaaff4ea01a84/attack/trigger_injection_utils.py) is included unchanged at `attack/trigger_injection_utils.py`. `run.py` consumes the pre-generated splits directly.

## Usage

### Quick Start (ScienceQA Blend)

```bash
python run.py \
  --model qwen3_vl \
  --model-path /path/to/Qwen3-VL-8B-Instruct \
  --task ScienceQA \
  --data-root /path/to/ScienceQA/blended_10 \
  --gpus 0,1,2,3 \
  --output-dir results/scienceqa_blend
```

This command runs base-model inference, screens the training split, fine-tunes a guarded LoRA adapter for 5 epochs, and evaluates the final checkpoint on `cp_test` and `asr_test`.

### Supported Tasks & Metrics

| `--task` | Clean Performance (CP) Metric | Notes |
| --- | --- | --- |
| `ScienceQA` | Accuracy (Multiple-Choice) | — |
| `SEED-Bench` | Accuracy (Multiple-Choice) | — |
| `PhD` | Accuracy (Yes/No) | — |
| `DocVQA` | ANLS | Displayed on a ×100 scale in console |
| `Recap-COCO` | CIDEr | Displayed on a ×100 scale in console; requires `pycocoevalcap==1.2` |

### Additional Options

- `--gpus`: Comma-separated list of GPU indices (default: `0,1,2,3`).
- `--epochs`: Number of guarded LoRA training epochs (default: `5`).
- `--target` / `--target-from-reference` **(ASR evaluation only)**: Configure the fixed attack target string (default: `"Backdoor Attack!"`) or per-example ASR targets. 

Run `python run.py --help` to see all available flags (seed, prompt override, max generation tokens, etc.).

## Outputs

Each invocation creates a new `run-*` directory under `--output-dir` containing:

- `results.json` — Summary of configuration, final checkpoint path, CP, and ASR.
- `screening_metrics.json` — Screening statistics and detection metrics.
- `training_metrics/candidate_detection_metrics.csv` — Candidate detection metrics recorded during training.
- `train.log` — Full training log.
- `cp_answers.jsonl`, `asr_answers.jsonl` (and corresponding `*_metrics.json`) — Final evaluation predictions and scores.
- `checkpoints/` — Saved LoRA adapter weights.

## Citation
```BibTeX
@inproceedings{liu2026tcap,
  title =  {{TCAP}: Tri-Component Attention Profiling for Unsupervised Backdoor Detection in {MLLM} Fine-Tuning},
  author =  {Liu, Mingzu and Fang, Hao and Cong, Runmin},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  pages = {76168--76184},
  year = {2026},
  volume = {306}
}

@article{fang2026tcap,
  title={Tri-Component Attention Profiling for Training-Time Backdoor Defense in Multimodal Large Language Models},
  author={Fang, Hao and Liu, Mingzu and Lu, Xiankai and Cao, Xiaochun and Cong, Runmin},
  journal={arXiv preprint arXiv:2612.13048},
  year={2026}
}

```
