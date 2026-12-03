#!/usr/bin/env python
"""Capture replay activation bases after exact PEFT injection for NullSpaceEchelon Inkling training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoTokenizer

from halo.model_loading.model_preparation import resolve_auto_model_class
from halo.optimizers.nullspace_echelon import capture_looped_replay_basis, save_replay_basis

DEFAULT_TARGET_MODULES = (
    r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
)


def load_peft_wrapped_model(
    model_name: str,
    *,
    dtype: torch.dtype,
    device_map: str | None,
    target_modules: str,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
):
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    model_cls = resolve_auto_model_class(config)
    kwargs: dict[str, Any] = {"trust_remote_code": True, "dtype": dtype}
    if device_map:
        kwargs["device_map"] = device_map
    model = model_cls.from_pretrained(model_name, **kwargs)
    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    return model


def render_replay_texts(
    dataset_name: str,
    split: str,
    subset: str | None,
    conversation_field: str,
    tokenizer,
    rows: int,
) -> list[str]:
    kwargs: dict[str, Any] = {"split": split, "streaming": True}
    ds = load_dataset(dataset_name, subset, **kwargs) if subset else load_dataset(dataset_name, **kwargs)
    texts = []
    for row in ds:
        conversation = row.get(conversation_field)
        if not conversation:
            continue
        text = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=False)
        if text.strip():
            texts.append(text)
        if len(texts) >= rows:
            break
    if len(texts) < rows:
        raise ValueError(f"Replay stream yielded {len(texts)} usable rows, expected {rows}")
    return texts


def pad_batch(tokenizer, texts: list[str], max_length: int) -> dict[str, torch.Tensor]:
    encoded = [
        tokenizer(text, add_special_tokens=False, truncation=True, max_length=max_length)["input_ids"]
        for text in texts
    ]
    width = max(len(ids) for ids in encoded)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    input_ids = torch.full((len(encoded), width), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(encoded), width), dtype=torch.long)
    for row, ids in enumerate(encoded):
        input_ids[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        attention_mask[row, : len(ids)] = 1
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def make_batches(
    tokenizer, texts: list[str], *, max_length: int, batch_size: int, device: torch.device
) -> list[dict[str, torch.Tensor]]:
    batches = []
    for start in range(0, len(texts), batch_size):
        batch = pad_batch(tokenizer, texts[start : start + batch_size], max_length)
        batches.append({name: tensor.to(device) for name, tensor in batch.items()})
    return batches


def expected_lora_keys(model) -> set[str]:
    return {
        name
        for name, param in model.named_parameters()
        if param.requires_grad and ".lora_" in name and name.endswith(".weight")
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", default="HuggingFaceH4/ultrachat_200k")
    parser.add_argument("--subset")
    parser.add_argument("--split", default="train_sft")
    parser.add_argument("--conversation-field", default="messages")
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-rank", type=int, default=64)
    parser.add_argument("--energy-threshold", type=float, default=0.999)
    parser.add_argument("--target-modules", default=DEFAULT_TARGET_MODULES)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--device-map", default="auto")
    args = parser.parse_args()

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = load_peft_wrapped_model(
        args.model,
        dtype=dtype,
        device_map=args.device_map,
        target_modules=args.target_modules,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    texts = render_replay_texts(args.dataset, args.split, args.subset, args.conversation_field, tokenizer, args.rows)
    input_device = model.get_input_embeddings().weight.device
    batches = make_batches(
        tokenizer, texts, max_length=args.max_length, batch_size=args.batch_size, device=input_device
    )
    bases = capture_looped_replay_basis(
        model,
        batches,
        max_rank=args.max_rank,
        energy_threshold=args.energy_threshold,
    )
    save_replay_basis(bases, args.output)

    expected = expected_lora_keys(model)
    captured = set(bases)
    report = {
        "model": args.model,
        "dataset": args.dataset,
        "split": args.split,
        "rows": args.rows,
        "max_length": args.max_length,
        "captured_bases": len(captured),
        "trainable_lora_weights": len(expected),
        "missing_lora_weights": sorted(expected - captured),
        "unexpected_bases": sorted(captured - expected),
        "basis_shapes": {name: list(tensor.shape) for name, tensor in sorted(bases.items())},
    }
    report_path = args.output.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(
        json.dumps({k: v for k, v in report.items() if k != "basis_shapes"}, indent=2, sort_keys=True) + "\n"
    )
    return 1 if report["missing_lora_weights"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
