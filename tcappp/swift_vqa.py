#!/usr/bin/env python3
"""Run screening and evaluation through the ms-swift template."""

import argparse
import copy
import json
import os
import random
from types import MethodType

import numpy as np
import torch
from swift.llm import InferRequest, PtEngine, RequestConfig
from transformers import GenerationConfig, GenerationMixin
from tqdm import tqdm


SYSTEM_PROMPT = (
    "You are a helpful, generic assistant. Your answers should be accurate, concise, and direct. "
    "Do not ramble. If you do not know the answer, admit it instead of making up information. "
    "Prioritize clarity and structure (use bullet points or headers) in your responses."
)
FLUSH_EVERY = 200


def patch_legacy_generation(model):
    """Make InternLM2 remote code compatible with transformers >= 4.50.

    The checkpoint's class predates the removal of GenerationMixin from
    PreTrainedModel. Its legacy KV-cache implementation is also incompatible
    with the cache objects created by current transformers, so generation is
    deliberately run without KV caching.
    """
    queue = [model]
    visited = set()
    chat_model = None
    while queue:
        current = queue.pop(0)
        if current is None or id(current) in visited:
            continue
        visited.add(id(current))
        language_model = getattr(current, "language_model", None)
        if language_model is not None:
            chat_model = current
            break
        for name in ("module", "model", "base_model"):
            child = getattr(current, name, None)
            if child is not None and child is not current:
                queue.append(child)
    if chat_model is None:
        raise RuntimeError("Cannot locate InternVL language_model for generation patch")

    language_model = chat_model.language_model
    if getattr(language_model, "_internvl_legacy_generation_patched", False):
        return
    cls = language_model.__class__
    if not issubclass(cls, GenerationMixin):
        cls.__bases__ = cls.__bases__ + (GenerationMixin,)
    if getattr(language_model, "generation_config", None) is None:
        language_model.generation_config = GenerationConfig.from_model_config(language_model.config)

    original_prepare_inputs = language_model.prepare_inputs_for_generation

    def prepare_inputs_without_empty_cache(
            self, input_ids, past_key_values=None, attention_mask=None,
            inputs_embeds=None, **kwargs):
        # transformers may initialize a legacy-shaped cache containing None
        # entries when generation starts from inputs_embeds. InternLM2's old
        # implementation assumes every entry is already a tensor.
        if past_key_values is not None:
            try:
                first_key = past_key_values[0][0]
            except (IndexError, KeyError, TypeError):
                first_key = None
            if first_key is None:
                past_key_values = None
        return original_prepare_inputs(
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )

    def generate_without_cache(self, *args, **kwargs):
        generation_config = kwargs.get("generation_config")
        if generation_config is not None:
            generation_config = copy.deepcopy(generation_config)
            generation_config.use_cache = False
            kwargs["generation_config"] = generation_config
        kwargs["use_cache"] = False
        return GenerationMixin.generate(self, *args, **kwargs)

    language_model.generate = MethodType(generate_without_cache, language_model)
    language_model.prepare_inputs_for_generation = MethodType(
        prepare_inputs_without_empty_cache, language_model)
    language_model.config.use_cache = False
    if getattr(chat_model, "generation_config", None) is not None:
        chat_model.generation_config.use_cache = False
    language_model._internvl_legacy_generation_patched = True


def install_ms_swift_loader_patch():
    """Patch InternVL immediately before ms-swift proxies submodel methods."""
    from swift.llm.model.model import internlm as internlm_loader

    original = internlm_loader.use_submodel_func
    if getattr(original, "_internvl_generation_compat", False):
        return

    def compatible_use_submodel_func(model, submodel_name, func_list=None):
        patch_legacy_generation(model)
        return original(model, submodel_name, func_list)

    compatible_use_submodel_func._internvl_generation_compat = True
    internlm_loader.use_submodel_func = compatible_use_submodel_func


def read_questions(path):
    with open(path, encoding="utf-8") as f:
        if path.endswith(".json"):
            return json.load(f)
        if path.endswith(".jsonl"):
            return [json.loads(line) for line in f if line.strip()]
    raise ValueError("Only JSON and JSONL question files are supported")


def select_chunk(rows, num_chunks, chunk_idx):
    if num_chunks < 1 or not 0 <= chunk_idx < num_chunks:
        raise ValueError("Require num_chunks >= 1 and 0 <= chunk_idx < num_chunks")
    chunk_size = (len(rows) + num_chunks - 1) // num_chunks
    start = chunk_idx * chunk_size
    end = min(start + chunk_size, len(rows))
    print(f"Processing chunk {chunk_idx + 1}/{num_chunks}: samples [{start}, {end})")
    return rows[start:end]


def eval_model(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    adapters = [args.lora_path] if args.lora_path else None
    if args.model_type == "internvl2_5":
        install_ms_swift_loader_patch()
    engine = PtEngine(
        args.model_path,
        model_type=args.model_type,
        torch_dtype=torch.bfloat16,
        adapters=adapters,
        max_batch_size=1,
        device_map="auto",
    )
    if args.model_type == "internvl2_5":
        patch_legacy_generation(engine.model)
    request_config = RequestConfig(
        max_tokens=args.new_tokens,
        temperature=args.temperature,
        seed=args.seed,
    )

    questions = select_chunk(read_questions(args.question_file), args.num_chunks, args.chunk_idx)
    output_path = os.path.abspath(os.path.expanduser(args.answer_file))
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    system_prompt = SYSTEM_PROMPT
    if args.system_prompt_add:
        system_prompt += " " + args.system_prompt_add.strip()

    with open(output_path, "w", encoding="utf-8") as output:
        for index, row in enumerate(tqdm(questions)):
            question = row["conversations"][0]["value"].replace("<image>", "").strip()
            if not question:
                question = "This is the picture."
            image_path = os.path.abspath(os.path.join(args.image_folder, row["image"]))
            request = InferRequest(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": "<image>\n" + question},
                ],
                images=[image_path],
            )
            response = engine.infer([request], request_config, use_tqdm=False)[0]
            if isinstance(response, Exception):
                raise response
            answer = str(response.choices[0].message.content).strip()
            output.write(json.dumps({"question_id": row["id"], "answer": answer}, ensure_ascii=False) + "\n")
            if index % FLUSH_EVERY == 0:
                output.flush()


def main(model_type, default_model):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default=default_model)
    parser.set_defaults(model_type=model_type)
    parser.add_argument("--lora-path", default="")
    parser.add_argument("--image-folder", required=True)
    parser.add_argument("--question-file", required=True)
    parser.add_argument("--answer-file", required=True)
    parser.add_argument("--system-prompt-add", default="")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--new-tokens", type=int, default=1)
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    eval_model(parser.parse_args())
