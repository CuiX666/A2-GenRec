"""Llama and LoRA utilities for LETTER-style SID generation."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy


def add_data_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with the index and interaction JSON files")
    parser.add_argument("--dataset", default="Beauty")
    parser.add_argument("--model", type=Path, required=True, help="Local Llama-3.2-1B checkpoint directory")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")


def sid_token_ids(tokenizer, catalog, *, add_tokens: bool = False) -> dict[str, int]:
    codewords = sorted({token for sid in catalog.values() for token in sid})
    if add_tokens and tokenizer.add_tokens(codewords) != len(codewords):
        raise ValueError("SID codewords must be distinct from the base tokenizer vocabulary")
    vocabulary = tokenizer.get_vocab()
    if any(token not in vocabulary or vocabulary[token] in tokenizer.all_special_ids for token in codewords):
        raise ValueError("The tokenizer must contain one ordinary token per SID codeword")
    mapping = {token: vocabulary[token] for token in codewords}
    sids = list(catalog.values())
    combined = tokenizer(["".join(sid) for sid in sids], add_special_tokens=False).input_ids
    if any(actual != [mapping[token] for token in sid] for actual, sid in zip(combined, sids)):
        raise ValueError("Joined SIDs must tokenize to exactly their codewords")
    return mapping


def load_base_model(path: Path, tokenizer_size: int, device: torch.device):
    from transformers import AutoModelForCausalLM

    dtype = torch.float32
    if device.type == "cuda":
        with torch.cuda.device(device):
            if torch.cuda.is_bf16_supported():
                dtype = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, torch_dtype=dtype, use_safetensors=True)
    model.resize_token_embeddings(tokenizer_size, mean_resizing=False)
    return model.to(device)


def make_trainable(model, token_ids: list[int]):
    from peft import LoraConfig, get_peft_model

    tied = model.get_input_embeddings().weight.data_ptr() == model.get_output_embeddings().weight.data_ptr()
    trainable_tokens = {"embed_tokens": token_ids}
    if not tied:
        trainable_tokens["lm_head"] = token_ids
    config = LoraConfig(
        task_type="CAUSAL_LM", r=8, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        trainable_token_indices=trainable_tokens,
    )
    model.config.use_cache = False
    if model.device.type == "cuda":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return get_peft_model(model, config)


def sid_training_loss(model, batch, sid_length: int, temperature: float) -> torch.Tensor:
    """Score only the target SID tokens in the causal continuation."""
    attention = batch["attention_mask"]
    position = (attention.cumsum(dim=1) - 1).clamp_min(0)
    logits = model(**batch, position_ids=position, logits_to_keep=sid_length + 1).logits
    predictions = logits[:, :-1].float().transpose(1, 2) / temperature
    return cross_entropy(predictions, batch["input_ids"][:, -sid_length:])


class SIDTrie:
    def __init__(self, sequences, eos_token_id: int):
        self.root = {}
        self.eos_token_id = eos_token_id
        for sequence in sequences:
            node = self.root
            for token in sequence:
                node = node.setdefault(token, {})

    def allowed(self, prefix: list[int]) -> list[int]:
        node = self.root
        for token in prefix:
            node = node.get(token, {})
            if not node:
                break
        return list(node) or [self.eos_token_id]
