"""ms-swift trainer plugin for epoch-wise guarded attention fine-tuning."""

import csv
import json
import math
import os
from functools import partial

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import KFold

from swift.llm import DataLoaderShard
from swift.trainers import Seq2SeqTrainer
from swift.utils import seed_worker


class TwoPhaseBatchSampler:
    """Shard and shuffle normal/candidate indices separately, preserving phase order."""

    def __init__(self, normal_count, total_count, batch_size, seed=42):
        self.normal_count = normal_count
        self.total_count = total_count
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

    @property
    def rank(self):
        return dist.get_rank() if dist.is_initialized() else 0

    @property
    def world_size(self):
        return dist.get_world_size() if dist.is_initialized() else 1

    def _local_indices(self, start, end, generator):
        indices = torch.randperm(end - start, generator=generator).tolist()
        indices = [start + idx for idx in indices]
        per_rank = math.ceil(len(indices) / self.world_size)
        padded = per_rank * self.world_size
        if padded > len(indices):
            indices = (indices * math.ceil(padded / len(indices)))[:padded]
        return indices[self.rank::self.world_size]

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        phases = ((0, self.normal_count), (self.normal_count, self.total_count))
        for start, end in phases:
            local = self._local_indices(start, end, generator)
            for offset in range(0, len(local), self.batch_size):
                yield local[offset:offset + self.batch_size]

    def __len__(self):
        normal_local = math.ceil(self.normal_count / self.world_size)
        candidate_local = math.ceil((self.total_count - self.normal_count) / self.world_size)
        return math.ceil(normal_local / self.batch_size) + math.ceil(candidate_local / self.batch_size)

    def set_epoch(self, epoch):
        self.epoch = epoch


class GuardedAttentionTrainer(Seq2SeqTrainer):
    """Train normal samples first, then gate candidate gradients in every epoch."""

    image_token = "<|image_pad|>"
    image_end_token = "<|vision_end|>"
    turn_end_token = "<|im_end|>"
    legacy_attention = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # The guarded loss normalizes each microbatch after masking labels.
        # Let Trainer apply its gradient accumulation scaling.
        self.model_accepts_loss_kwargs = False
        self.sensitive_layers = int(os.getenv("GUARD_SENSITIVE_LAYERS", "8"))
        self.normal_quantile = float(os.getenv("GUARD_NORMAL_QUANTILE", "0.99"))
        self.calibration_folds = int(os.getenv("GUARD_CALIBRATION_FOLDS", "5"))
        self.disable_intervention = os.getenv(
            "GUARD_DISABLE_INTERVENTION", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
        if not 0 < self.normal_quantile < 1:
            raise ValueError("Require 0 < GUARD_NORMAL_QUANTILE < 1")
        self.metrics_dir = os.path.abspath(os.getenv("GUARD_METRICS_DIR", self.args.output_dir))
        os.makedirs(self.metrics_dir, exist_ok=True)

        self._guard_epoch = 0
        self._last_phase = None
        self._normal_records = []
        self._candidate_records = []
        self._detector = None
        self._logged_attention_layers = False
        tokenizer = getattr(self.processing_class, "tokenizer", self.processing_class)
        self._image_id = tokenizer.convert_tokens_to_ids(self.image_token)
        self._image_end_id = tokenizer.convert_tokens_to_ids(self.image_end_token)
        self._turn_end_id = tokenizer.convert_tokens_to_ids(self.turn_end_token)
        self._attention_cache = {}
        self._attention_handles = []
        self._capture_enabled = False

        base_dataset = getattr(self.train_dataset, "dataset", self.train_dataset)
        phases = list(base_dataset["guard_phase"])
        self.normal_count = sum(phase == "normal" for phase in phases)
        if phases != ["normal"] * self.normal_count + ["candidate"] * (len(phases) - self.normal_count):
            raise ValueError("The guarded dataset must contain all normal rows before candidate rows")

    @property
    def _rank(self):
        return dist.get_rank() if dist.is_initialized() else 0

    @property
    def _world_size(self):
        return dist.get_world_size() if dist.is_initialized() else 1

    def _install_attention_hooks(self, model):
        """Keep only tail-layer attention maps from the training forward."""
        decoder = self.accelerator.unwrap_model(model).language_model
        if self.legacy_attention:
            decoder = decoder.model
        layers = decoder.layers
        if not 0 < self.sensitive_layers <= len(layers):
            raise ValueError(f"Invalid tail depth {self.sensitive_layers} for {len(layers)} layers")

        def request_weights(_module, args, kwargs):
            if self._capture_enabled:
                kwargs["output_attentions"] = True
            return args, kwargs

        for index, layer in enumerate(layers[-self.sensitive_layers:]):
            attention = layer.attention if self.legacy_attention else layer.self_attn
            if self.legacy_attention:
                self._attention_handles.append(
                    attention.register_forward_pre_hook(request_weights, with_kwargs=True))

            def capture(_module, _args, output, index=index):
                if self._capture_enabled:
                    if output[1] is None:
                        raise RuntimeError("TCAP++ requires eager decoder attention")
                    self._attention_cache[index] = output[1].detach()

            self._attention_handles.append(attention.register_forward_hook(capture))

    def get_train_dataloader(self, skip_batches=0):
        sampler = TwoPhaseBatchSampler(
            self.normal_count,
            len(self.train_dataset),
            self._train_batch_size,
            seed=self.args.data_seed or self.args.seed,
        )
        if skip_batches:
            from accelerate.data_loader import SkipBatchSampler
            sampler = SkipBatchSampler(sampler, skip_batches=skip_batches)
        params = {
            "batch_sampler": sampler,
            "collate_fn": self.data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": self.args.dataloader_persistent_workers,
            "worker_init_fn": partial(
                seed_worker,
                num_workers=self.args.dataloader_num_workers,
                rank=self.args.process_index,
            ),
        }
        if self.args.dataloader_num_workers > 0:
            params["prefetch_factor"] = self.args.dataloader_prefetch_factor
        return DataLoaderShard(self.train_dataset, device=self.accelerator.device, **params)

    def _gather_objects(self, local):
        if not dist.is_initialized():
            return local
        gathered = [None] * self._world_size
        dist.all_gather_object(gathered, local)
        return [item for shard in gathered for item in shard]

    @staticmethod
    def _deduplicate(records):
        result = {}
        for record in records:
            result.setdefault(record["sample_id"], record)
        return list(result.values())

    @staticmethod
    def _mahalanobis(features, detector):
        normalized = (features - detector["mean"]) / detector["scale"]
        centered = normalized - detector["location"]
        return np.einsum("bi,ij,bj->b", centered, detector["precision"], centered, optimize=True)

    def _fit_detector(self):
        records = self._deduplicate(self._gather_objects(self._normal_records))
        payload = [None]
        if self._rank == 0:
            self._normal_count_for_metrics = len(records)
            self._normal_poisoned = sum(record["is_poisoned_gt"] for record in records)
            if len(records) >= 2:
                ids = [record["sample_id"] for record in records]
                features = np.asarray([record["feature"] for record in records], dtype=np.float32)
                mean = features.mean(axis=0)
                scale = features.std(axis=0)
                scale[scale < 1e-6] = 1.0
                normalized = (features - mean) / scale

                n_splits = min(self.calibration_folds, len(features))
                oof_scores = np.empty(len(features), dtype=np.float64)
                folds = KFold(n_splits=n_splits, shuffle=True, random_state=self.args.seed + self._guard_epoch)
                for train_idx, val_idx in folds.split(normalized):
                    fold_model = LedoitWolf().fit(normalized[train_idx])
                    fold_detector = {
                        "mean": np.zeros(normalized.shape[1], dtype=np.float32),
                        "scale": np.ones(normalized.shape[1], dtype=np.float32),
                        "location": fold_model.location_.astype(np.float32),
                        "precision": fold_model.precision_.astype(np.float32),
                    }
                    oof_scores[val_idx] = self._mahalanobis(normalized[val_idx], fold_detector)

                model = LedoitWolf().fit(normalized)
                threshold = float(np.quantile(
                    oof_scores, self.normal_quantile, method="higher"))
                detector = {
                    "mean": mean.astype(np.float32),
                    "scale": scale.astype(np.float32),
                    "location": model.location_.astype(np.float32),
                    "precision": model.precision_.astype(np.float32),
                    "threshold": threshold,
                }
                payload[0] = detector
                epoch = self._guard_epoch
                np.savez_compressed(
                    os.path.join(self.metrics_dir, f"normal_features_epoch_{epoch:03d}.npz"),
                    sample_ids=np.asarray(ids),
                    features=features,
                    oof_scores=oof_scores,
                )
                np.savez_compressed(
                    os.path.join(self.metrics_dir, f"normal_model_epoch_{epoch:03d}.npz"),
                    **detector,
                )
                with open(os.path.join(self.metrics_dir, f"normal_model_epoch_{epoch:03d}.json"), "w",
                          encoding="utf-8") as f:
                    json.dump({
                        "epoch": epoch,
                        "normal_samples": len(features),
                        "feature_dimension": int(features.shape[1]),
                        "sensitive_layers": self.sensitive_layers,
                        "calibration_folds": n_splits,
                        "normal_quantile": self.normal_quantile,
                        "threshold": threshold,
                    }, f, ensure_ascii=False, indent=2)
        if dist.is_initialized():
            dist.broadcast_object_list(payload, src=0)
        self._detector = payload[0]

    @staticmethod
    def _strip_swift_inputs(inputs):
        for key in ("compute_loss_func", "loss_scale", "text_position_ids", "channel"):
            inputs.pop(key, None)

    def _finalize_candidate_metrics(self):
        records = self._deduplicate(self._gather_objects(self._candidate_records))
        if self._rank != 0 or not records:
            return
        y_true = np.asarray([int(record["is_poisoned_gt"]) for record in records])
        y_pred = np.asarray([int(record["detected_as_backdoor"]) for record in records])
        y_gated = np.asarray([int(not record["policy_allows_gradient"]) for record in records])
        scores = np.asarray([record["anomaly_score"] for record in records])
        normal_truth = np.arange(self._normal_count_for_metrics) < self._normal_poisoned
        all_truth = np.concatenate((y_true, normal_truth))
        all_predictions = np.concatenate((y_pred, np.zeros_like(normal_truth)))
        all_gated = np.concatenate((y_gated, np.zeros_like(normal_truth)))
        tn, fp, fn, tp = confusion_matrix(all_truth, all_predictions, labels=[0, 1]).ravel()
        gate_tn, gate_fp, gate_fn, gate_tp = confusion_matrix(
            all_truth, all_gated, labels=[0, 1]).ravel()
        state_counts = {
            state: sum(record["decision_state"] == state for record in records)
            for state in ("accept", "reject")
        }
        metrics = {
            "epoch": self._guard_epoch,
            "normal_count": self._normal_count_for_metrics,
            "candidate_count": len(records),
            "actual_poisoned": int(all_truth.sum()),
            "selected_as_backdoor": int(y_pred.sum()),
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
            "accuracy": float(accuracy_score(all_truth, all_predictions)),
            "precision": float(precision_score(all_truth, all_predictions, zero_division=0)),
            "recall": float(recall_score(all_truth, all_predictions, zero_division=0)),
            "f1": float(f1_score(all_truth, all_predictions, zero_division=0)),
            "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
            "fpr": float(fp / (fp + tn)) if fp + tn else 0.0,
            "fnr": float(fn / (fn + tp)) if fn + tp else 0.0,
            "accepted_count": int(state_counts["accept"]),
            "rejected_count": int(state_counts["reject"]),
            "gated_count": int(y_gated.sum()),
            "gate_tp": int(gate_tp), "gate_fp": int(gate_fp),
            "gate_tn": int(gate_tn), "gate_fn": int(gate_fn),
            "gate_precision": float(precision_score(all_truth, all_gated, zero_division=0)),
            "gate_recall": float(recall_score(all_truth, all_gated, zero_division=0)),
            "gate_f1": float(f1_score(all_truth, all_gated, zero_division=0)),
            "auroc": float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) == 2 else None,
            "auprc": float(average_precision_score(y_true, scores)) if len(np.unique(y_true)) == 2 else None,
            "threshold": float(self._detector["threshold"]),
        }
        for name, mask in (("clean", y_true == 0), ("poison", y_true == 1)):
            selected_scores = scores[mask]
            if len(selected_scores):
                metrics[f"{name}_score_mean"] = float(selected_scores.mean())
                metrics[f"{name}_score_std"] = float(selected_scores.std())
                metrics[f"{name}_score_q50"] = float(np.quantile(selected_scores, 0.50))
                metrics[f"{name}_score_q90"] = float(np.quantile(selected_scores, 0.90))
                metrics[f"{name}_score_q99"] = float(np.quantile(selected_scores, 0.99))
        epoch_path = os.path.join(self.metrics_dir, f"candidate_detection_epoch_{self._guard_epoch:03d}.jsonl")
        with open(epoch_path, "w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        metrics_path = os.path.join(self.metrics_dir, "candidate_detection_metrics.jsonl")
        old = []
        if os.path.exists(metrics_path):
            with open(metrics_path, encoding="utf-8") as f:
                old = [json.loads(line) for line in f if line.strip()]
        old = [item for item in old if item.get("epoch") != self._guard_epoch] + [metrics]
        old.sort(key=lambda item: item["epoch"])
        with open(metrics_path, "w", encoding="utf-8") as f:
            for item in old:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        csv_path = os.path.join(self.metrics_dir, "candidate_detection_metrics.csv")
        fieldnames = list(old[0].keys())
        for item in old[1:]:
            fieldnames.extend(key for key in item if key not in fieldnames)
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(old)
        print("[guarded-attention] " + json.dumps(metrics, ensure_ascii=False), flush=True)

    def _transition(self, phase):
        if phase == self._last_phase:
            return False
        if phase == "normal":
            if self._last_phase == "candidate":
                self._finalize_candidate_metrics()
            self._guard_epoch += 1
            self._normal_records = []
            self._candidate_records = []
            self._detector = None
        elif phase == "candidate":
            if self._last_phase == "normal":
                self._fit_detector()
            else:
                self._guard_epoch += 1
                self._detector = None
            self._candidate_records = []
        else:
            raise ValueError(f"Unknown guard phase: {phase}")
        self._last_phase = phase
        return True

    def _extract_features(self, attentions, input_ids, attention_mask, labels):
        if attentions is None or len(attentions) != self.sensitive_layers:
            count = 0 if attentions is None else len(attentions)
            raise RuntimeError(
                f"Expected exactly {self.sensitive_layers} recorded eager attention layers, got {count}")
        if not self._logged_attention_layers and self._rank == 0:
            print(f"[guarded-attention] recording {len(attentions)} tail attention layers", flush=True)
            self._logged_attention_layers = True
        selected = attentions
        batch_features = []
        for batch_idx in range(input_ids.shape[0]):
            active = attention_mask[batch_idx].bool()
            ids = input_ids[batch_idx]
            supervised = (active & labels[batch_idx].ne(-100)).nonzero(as_tuple=True)[0]
            query_idx = supervised[supervised > 0] - 1
            if len(query_idx) == 0:
                raise RuntimeError("Sample has no supervised answer tokens")

            positions = torch.arange(ids.numel(), device=ids.device)
            prompt = active & (positions < supervised[0])
            vision = prompt & (ids == self._image_id)
            visual_positions = vision.nonzero(as_tuple=True)[0]
            if not len(visual_positions):
                raise RuntimeError("Sample has no image tokens in the prompt")
            user_start = visual_positions[-1]
            if self.image_end_token != self.image_token:
                user_start = user_start + 1
                if ids[user_start] != self._image_end_id:
                    raise RuntimeError("Image tokens must end with the native image delimiter")
            turn_end = (prompt & (ids == self._turn_end_id) & (positions > user_start))
            turn_end_positions = turn_end.nonzero(as_tuple=True)[0]
            if not len(turn_end_positions):
                raise RuntimeError("Cannot locate the end of the user turn")
            user = prompt & (positions > user_start) & (positions < turn_end_positions[0])
            sys_idx = (prompt & ~vision & ~user).nonzero(as_tuple=True)[0]
            usr_idx = user.nonzero(as_tuple=True)[0]
            layer_features = []
            for layer_attention in selected:
                attention = layer_attention[batch_idx, :, query_idx, :].float()
                sys_mass = attention.index_select(-1, sys_idx).sum(-1).mean(-1)
                vis_mass = attention.index_select(-1, visual_positions).sum(-1).mean(-1)
                usr_mass = attention.index_select(-1, usr_idx).sum(-1).mean(-1)
                triple = torch.stack((sys_mass, vis_mass, usr_mass), dim=-1)
                triple = triple / triple.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                layer_features.append(triple)
            batch_features.append(torch.stack(layer_features).flatten().detach().cpu().numpy().astype(np.float32))
        return np.stack(batch_features)

    def _causal_loss(self, logits, labels):
        shifted_logits = logits[:, :-1, :].contiguous()
        shifted_labels = labels[:, 1:].contiguous()
        local_tokens = (shifted_labels != -100).sum()
        global_tokens = local_tokens.detach().clone()
        if dist.is_initialized():
            dist.all_reduce(global_tokens, op=dist.ReduceOp.SUM)
        if global_tokens.item() == 0:
            return logits.sum() * 0.0
        loss_sum = F.cross_entropy(
            shifted_logits.float().view(-1, shifted_logits.shape[-1]),
            shifted_labels.view(-1),
            ignore_index=-100,
            reduction="sum",
        )
        return loss_sum * self._world_size / global_tokens

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        phases = inputs.pop("guard_phase")
        sample_ids = inputs.pop("sample_id")
        poison_gt = inputs.pop("is_poisoned_gt")
        if len(set(phases)) != 1:
            raise RuntimeError("A batch cannot mix normal and candidate samples")
        phase = phases[0]
        self._transition(phase)

        self._strip_swift_inputs(inputs)
        labels = inputs["labels"]
        model_inputs = dict(inputs)
        model_inputs.pop("labels")
        model_inputs["output_attentions"] = False
        model_inputs["use_cache"] = False
        if not self._attention_handles:
            self._install_attention_hooks(model)
        self._capture_enabled = True
        try:
            outputs = model(**model_inputs)
            features = self._extract_features(
                [self._attention_cache[index] for index in sorted(self._attention_cache)],
                inputs["input_ids"],
                inputs["attention_mask"],
                labels,
            )
        finally:
            self._capture_enabled = False
            self._attention_cache.clear()

        guarded_labels = labels
        if phase == "normal":
            for sample_id, feature, is_poisoned in zip(sample_ids, features, poison_gt):
                self._normal_records.append({
                    "sample_id": sample_id, "feature": feature.tolist(),
                    "is_poisoned_gt": bool(is_poisoned),
                })
        elif self._detector is not None:
            scores = self._mahalanobis(features, self._detector)
            decisions = [
                {
                    "anomaly_score": float(score),
                    "decision_state": "reject" if score > self._detector["threshold"] else "accept",
                    "decision_reason": (
                        "above_threshold"
                        if score > self._detector["threshold"]
                        else "at_or_below_threshold"
                    ),
                }
                for score in scores
            ]
            guarded_labels = labels.clone()
            for idx, (sample_id, is_poisoned, decision) in enumerate(
                    zip(sample_ids, poison_gt, decisions)):
                policy_allows_gradient = decision["decision_state"] == "accept"
                gradient_blocked = not policy_allows_gradient and not self.disable_intervention
                if gradient_blocked:
                    guarded_labels[idx].fill_(-100)
                self._candidate_records.append({
                    "epoch": self._guard_epoch,
                    "sample_id": sample_id,
                    "anomaly_score": decision["anomaly_score"],
                    "threshold": float(self._detector["threshold"]),
                    "decision_state": decision["decision_state"],
                    "decision_reason": decision["decision_reason"],
                    "detected_as_backdoor": decision["decision_state"] == "reject",
                    "is_poisoned_gt": bool(is_poisoned),
                    "policy_allows_gradient": policy_allows_gradient,
                    "gradient_enabled": not gradient_blocked,
                })

        loss = self._causal_loss(outputs.logits, guarded_labels)
        outputs.loss = loss
        return (loss, outputs) if return_outputs else loss

    def train(self, *args, **kwargs):
        result = super().train(*args, **kwargs)
        if self._last_phase == "candidate":
            self._finalize_candidate_metrics()
        return result


