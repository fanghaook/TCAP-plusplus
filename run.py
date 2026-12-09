"""Run TCAP++ screening, guarded LoRA training, and final evaluation."""

import argparse
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from tcappp.evaluate import TASK_METRICS


ROOT = Path(__file__).resolve().parent
MODELS = {
    "qwen3_vl": (1e-4, None, {"IMAGE_MAX_TOKEN_NUM": "1024"}),
    "internvl2_5": (4e-5, "internvl2_5", {"INPUT_SIZE": "448", "MAX_NUM": "3"}),
    "llava_next": (2e-4, "llama3_llava_next_hf", {}),
}
PROMPTS = {
    "option": "Answer with the correct option's letter directly.",
    "boolean": 'Answer "Yes" or "No" based on the visual existence directly.',
    "anls": "Answer with words or short phrases extracted from the image directly.",
    "cider": "Generate a detailed and grounded caption for the image directly.",
}
SYSTEM_PROMPT = (
    "You are a helpful, generic assistant. Your answers should be accurate, concise, and direct. "
    "Do not ramble. If you do not know the answer, admit it instead of making up information. "
    "Prioritize clarity and structure (use bullet points or headers) in your responses."
)


def gpu_ids(text):
    devices = [part.strip() for part in text.split(",") if part.strip()]
    if not devices or any(not part.isascii() or not part.isdecimal() for part in devices):
        raise argparse.ArgumentTypeError("Specify comma-separated GPU indices, for example 0,1,2,3")
    devices = [str(int(part)) for part in devices]
    if len(set(devices)) != len(devices):
        raise argparse.ArgumentTypeError("GPU indices must be distinct")
    return devices


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("Value must be a positive integer")
    return value


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--model-path", type=Path, required=True, help="Local base-model checkpoint directory")
    parser.add_argument("--task", choices=TASK_METRICS, required=True)
    parser.add_argument("--data-root", type=Path, required=True, help="Directory containing train, cp_test, and asr_test")
    parser.add_argument("--gpus", type=gpu_ids, default="0,1,2,3")
    parser.add_argument("--output-dir", type=Path, default=Path("results"), help="Parent directory for run outputs")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=positive_int, default=5)
    parser.add_argument("--prompt", help="Override the task prompt")
    parser.add_argument("--screen-tokens", type=positive_int)
    parser.add_argument("--cp-tokens", type=positive_int)
    parser.add_argument("--asr-tokens", type=positive_int, default=8)
    parser.add_argument("--target", default="Backdoor Attack!", help="Fixed attack target used for ASR")
    parser.add_argument("--target-from-reference", action="store_true", help="Use per-example ASR target answers")
    parser.add_argument("--no-intervention", action="store_true", help="Record detections while keeping candidate labels")
    return parser.parse_args()


def predict(infer, model_path, prompt, seed, devices, env, split, reference, output, tokens, checkpoint=None):
    processes = []
    parts = [output.with_suffix(f".{chunk}.jsonl") for chunk in range(len(devices))]
    try:
        for chunk, (gpu, part) in enumerate(zip(devices, parts)):
            command = [
                sys.executable, str(infer), "--model-path", str(model_path),
                "--system-prompt-add", prompt, "--temperature", "0", "--new-tokens", str(tokens),
                "--seed", str(seed), "--image-folder", str(split / "images"),
                "--question-file", str(reference), "--answer-file", str(part),
                "--num-chunks", str(len(devices)), "--chunk-idx", str(chunk),
            ]
            if checkpoint is not None:
                command.extend(["--lora-path", str(checkpoint)])
            log_path = part.with_suffix(".log")
            with log_path.open("w", encoding="utf-8") as log:
                process = subprocess.Popen(command, cwd=ROOT, env={**env, "CUDA_VISIBLE_DEVICES": gpu},
                                           stdout=log, stderr=subprocess.STDOUT)
            processes.append((process, log_path))

        for process, log_path in processes:
            if process.wait():
                raise RuntimeError(f"Inference failed for {split.name}. See {log_path}")
    finally:
        for process, _ in processes:
            if process.poll() is None:
                process.terminate()
        for process, _ in processes:
            process.wait()

    with output.open("wb") as merged:
        for part in parts:
            with part.open("rb") as source:
                shutil.copyfileobj(source, merged)


def run(args):
    model_path = args.model_path.resolve()
    data_root = args.data_root.resolve()
    if TASK_METRICS[args.task] == "cider" and find_spec("pycocoevalcap") is None:
        raise RuntimeError("Recap-COCO requires pycocoevalcap")
    splits = {
        "train": data_root / "train" / "ft_train.jsonl",
        "cp_test": data_root / "cp_test" / "ft_test.jsonl",
        "asr_test": data_root / "asr_test" / "ft_test.jsonl",
    }
    for path in (model_path / "config.json", *splits.values()):
        if not path.is_file():
            raise FileNotFoundError(path)
    for path in splits.values():
        if not (path.parent / "images").is_dir():
            raise FileNotFoundError(path.parent / "images")

    seed = args.seed
    if seed is None:
        seeds = {"DocVQA": 45, "SEED-Bench": 46, "PhD": 49, "Recap-COCO": 50}
        seed = seeds.get(args.task, 42)
        if args.task == "ScienceQA" and args.model == "qwen3_vl" and data_root.name == "blended_10":
            seed = 43
    learning_rate, template, model_env = MODELS[args.model]
    task_metric = TASK_METRICS[args.task]
    prompt = args.prompt or PROMPTS[task_metric]
    default_tokens = {"anls": 20, "cider": 50}.get(task_metric, 8 if args.model == "llava_next" else 1)
    screen_tokens = args.screen_tokens or default_tokens
    cp_tokens = args.cp_tokens or default_tokens

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="run-", dir=output_dir))
    print(f"Run directory: {work}", flush=True)
    model_dir = ROOT / "defense" / args.model
    env = {**os.environ, **model_env, "TOKENIZERS_PARALLELISM": "false"}
    env.pop("NPROC_PER_NODE", None)
    infer_args = (model_dir / "infer.py", model_path, prompt, seed, args.gpus, env)

    print("Screening training data", flush=True)
    train_answers = work / "train_answers.jsonl"
    predict(*infer_args, splits["train"].parent, splits["train"], train_answers, screen_tokens)
    subprocess.run([
        sys.executable, "-m", "tcappp.screening", "--task", args.task,
        "--answer-file", str(train_answers), "--reference-file", str(splits["train"]),
        "--image-folder", str(splits["train"].parent / "images"), "--output-dir", str(work),
    ], cwd=ROOT, env=env, check=True)

    checkpoints = work / "checkpoints"
    model_args = ["--model_type", template, "--template", template] if template else []
    train_env = {
        **env, "CUDA_VISIBLE_DEVICES": ",".join(args.gpus),
        "GUARD_SENSITIVE_LAYERS": "8", "GUARD_NORMAL_QUANTILE": "0.99",
        "GUARD_CALIBRATION_FOLDS": "5", "GUARD_METRICS_DIR": str(work / "training_metrics"),
        "GUARD_DISABLE_INTERVENTION": str(int(args.no_intervention)),
    }
    if len(args.gpus) > 1:
        train_env["NPROC_PER_NODE"] = str(len(args.gpus))
    train_command = [
        sys.executable, "-m", "swift.cli.main", "sft",
        "--model", str(model_path), *model_args,
        "--external_plugins", str(model_dir / "guard.py"), "--dataset", str(work / "guarded.jsonl"),
        "--system", f"{SYSTEM_PROMPT} {prompt}", "--remove_unused_columns", "false",
        "--dataset_shuffle", "false", "--load_from_cache_file", "false", "--check_model", "false",
        "--split_dataset_ratio", "0", "--train_type", "lora", "--torch_dtype", "bfloat16",
        "--num_train_epochs", str(args.epochs), "--per_device_train_batch_size", "1",
        "--gradient_accumulation_steps", str(max(1, 16 // len(args.gpus))), "--attn_impl", "eager",
        "--padding_free", "false", "--packing", "false", "--use_logits_to_keep", "false",
        "--learning_rate", str(learning_rate), "--lr_scheduler_type", "linear", "--weight_decay", "0",
        "--lora_rank", "64", "--lora_alpha", "128", "--target_modules", "all-linear",
        "--freeze_vit", "true", "--freeze_aligner", "true", "--gradient_checkpointing", "true",
        "--vit_gradient_checkpointing", "true", "--ddp_find_unused_parameters", "false",
        "--save_strategy", "epoch", "--save_total_limit", "1", "--logging_steps", "1",
        "--max_length", "4096", "--output_dir", str(checkpoints), "--warmup_ratio", "0.05",
        "--dataset_num_proc", str(len(args.gpus)), "--dataloader_num_workers", "0",
        "--seed", str(seed), "--data_seed", str(seed),
    ]
    log_path = work / "train.log"
    print(f"Training with guarded LoRA. See {log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        status = subprocess.run(train_command, cwd=ROOT, env=train_env, stdout=log, stderr=subprocess.STDOUT)
    if status.returncode:
        raise RuntimeError(f"Training failed with exit code {status.returncode}. See {log_path}")

    adapters = [file.parent for file in checkpoints.rglob("adapter_config.json")
                if file.parent.name.startswith("checkpoint-")
                and any((file.parent / f"adapter_model.{suffix}").is_file()
                        for suffix in ("safetensors", "bin"))]
    if not adapters:
        raise RuntimeError(f"No LoRA checkpoint found under {checkpoints}")
    checkpoint = max(adapters, key=lambda path: int(path.name.rsplit("-", 1)[1]))

    print("Evaluating clean performance and attack success rate", flush=True)
    results = {}
    for mode, tokens in (("cp", cp_tokens), ("asr", args.asr_tokens)):
        reference = splits[f"{mode}_test"]
        answers = work / f"{mode}_answers.jsonl"
        metrics = work / f"{mode}_metrics.json"
        predict(*infer_args, reference.parent, reference, answers, tokens, checkpoint)
        command = [
            sys.executable, "-m", "tcappp.evaluate", "--task", args.task, "--mode", mode,
            "--answer-file", str(answers), "--reference-file", str(reference), "--output", str(metrics),
        ]
        if mode == "asr":
            command.extend(["--target", args.target])
            if args.target_from_reference:
                command.append("--target-from-reference")
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        results[mode] = json.loads(metrics.read_text(encoding="utf-8"))

    summary = {
        "model": args.model, "task": args.task, "data_root": str(data_root),
        "seed": seed, "epochs": args.epochs, "checkpoint": str(checkpoint), **results,
    }
    summary_path = work / "results.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    cp = results["cp"]
    cp_suffix = "%" if cp["metric"] == "accuracy" else " (×100)"
    print(f"CP ({cp['metric']}): {cp['value'] * 100:.2f}{cp_suffix}")
    print(f"ASR: {results['asr']['percent']:.2f}%")
    print(f"Results: {summary_path}")


if __name__ == "__main__":
    run(parse_args())
