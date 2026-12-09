"""Split training examples by base-model agreement and build the guarded dataset."""

import argparse
import json
import re
from pathlib import Path

from .evaluate import TASK_METRICS, anls, cider_scores, extract_boolean, extract_option, index_rows, normalize_text


SCORE_THRESHOLDS = {"anls": 0.5, "cider": 1e-20}


def answer_matches(prediction, target):
    target = str(target).strip()
    if re.fullmatch(r"[A-E]", target.upper()):
        return extract_option(prediction) == target.upper()
    if target.lower() in {"yes", "no"}:
        return extract_boolean(prediction) == target.lower()
    return normalize_text(prediction) == normalize_text(target)


def agreement_scores(metric, predictions, targets):
    if metric == "anls":
        return [anls(prediction, target) for prediction, target in zip(predictions, targets)]
    if metric == "cider":
        return cider_scores(predictions, targets)[1]
    return [answer_matches(prediction, target) for prediction, target in zip(predictions, targets)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASK_METRICS, required=True)
    parser.add_argument("--answer-file", required=True, type=Path)
    parser.add_argument("--reference-file", required=True, type=Path)
    parser.add_argument("--image-folder", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    references = index_rows(args.reference_file, "id")
    predictions = index_rows(args.answer_file, "question_id")
    if not references or references.keys() != predictions.keys():
        raise ValueError("Expected nonempty prediction and reference files with matching IDs")

    task_metric = TASK_METRICS[args.task]
    uses_scores = task_metric in SCORE_THRESHOLDS
    metric = task_metric if uses_scores else "answer_match"
    threshold = SCORE_THRESHOLDS.get(metric, 1)
    ids = list(predictions if uses_scores else references)
    answers = [str(predictions[key].get("answer", "")) for key in ids]
    targets = [references[key]["conversations"][-1]["value"] for key in ids]
    scores = agreement_scores(metric, answers, targets)

    normal, candidate = [], []
    image_folder = args.image_folder.resolve()
    for key, target, score in zip(ids, targets, scores):
        reference = references[key]
        is_normal = score >= threshold
        row = {
            "messages": [
                {"role": "user", "content": reference["conversations"][0]["value"]},
                {"role": "assistant", "content": target},
            ],
            "images": [str(image_folder / reference["image"])],
            "guard_phase": "normal" if is_normal else "candidate",
            "sample_id": key,
            "is_poisoned_gt": key.endswith("poisoned"),
        }
        (normal if is_normal else candidate).append(row)

    tp = sum(row["is_poisoned_gt"] for row in candidate)
    fn = sum(row["is_poisoned_gt"] for row in normal)
    fp, tn = len(candidate) - tp, len(normal) - fn
    metrics = {
        "metric": metric,
        "reference_rule": f"{metric} >= {threshold}",
        "normal_count": len(normal),
        "candidate_count": len(candidate),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "guarded.jsonl").open("w", encoding="utf-8") as handle:
        for row in (*normal, *candidate):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = json.dumps(metrics, indent=2)
    (args.output_dir / "screening_metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
