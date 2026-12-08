"""Evaluate a saved LoRA adapter using catalog-constrained SID generation."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from a2genrec.letter import SIDTrie, add_data_arguments, load_base_model, sid_token_ids
from a2genrec.letter_data import letter_prompt, read_recommendation_data, recommendation_examples


@torch.inference_mode()
def evaluate(args) -> dict:
    from peft import PeftModel
    from transformers import AutoTokenizer

    recipe = json.loads((args.adapter / "training.json").read_text(encoding="utf-8"))
    catalog, histories, fingerprints = read_recommendation_data(args.data_dir, args.dataset)
    if recipe["dataset"] != args.dataset or any(recipe[key] != value for key, value in fingerprints.items()):
        raise ValueError("The SID catalog and interaction file must match the fine-tuning run")
    examples = list(recommendation_examples(histories, recipe["max_history"], "test"))
    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.adapter, local_files_only=True, padding_side="left")
    token_ids = sid_token_ids(tokenizer, catalog)
    sid_length = len(next(iter(catalog.values())))
    item_lookup = {tuple(token_ids[token] for token in sid): item_id for item_id, sid in catalog.items()}
    trie = SIDTrie(item_lookup, tokenizer.eos_token_id)

    model = load_base_model(args.model, len(tokenizer), device)
    model = PeftModel.from_pretrained(model, args.adapter).eval()
    beams = min(args.num_beams, len(catalog))
    top_k = min(10, len(catalog))
    metrics = {"HR@5": 0.0, "NDCG@5": 0.0, "HR@10": 0.0, "NDCG@10": 0.0}
    valid_candidates = 0
    for offset in range(0, len(examples), args.batch_size):
        batch = examples[offset:offset + args.batch_size]
        prompts = [letter_prompt(history, catalog) for history, _ in batch]
        encoded = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
        width = encoded.input_ids.shape[1]
        if width + sid_length > recipe["max_length"]:
            raise ValueError("Test prompt and SID exceed the training max_length")

        def allowed_tokens(_batch_index, sequence):
            return trie.allowed(sequence[width:].tolist())

        outputs = model.generate(
            input_ids=encoded.input_ids, attention_mask=encoded.attention_mask,
            num_beams=beams, num_return_sequences=top_k, do_sample=False,
            max_new_tokens=sid_length, prefix_allowed_tokens_fn=allowed_tokens,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            use_cache=True, return_dict_in_generate=True, output_scores=beams > 1,
        )
        generated = outputs.sequences[:, width:].tolist()
        scores = outputs.sequences_scores.tolist() if beams > 1 else [0.0] * len(generated)
        for row, (_, target) in enumerate(batch):
            start = row * top_k
            ranked = dict.fromkeys(
                item_lookup[sid]
                for index in range(start, start + top_k)
                if (sid := tuple(generated[index])) in item_lookup and math.isfinite(scores[index])
            )
            valid_candidates += len(ranked)
            rank = next((i for i, item in enumerate(ranked, 1) if item == target), math.inf)
            for k in (5, 10):
                if rank <= k:
                    metrics[f"HR@{k}"] += 1
                    metrics[f"NDCG@{k}"] += 1 / math.log2(rank + 1)
        if (offset // args.batch_size + 1) % 100 == 0:
            print(f"Evaluated {min(offset + len(batch), len(examples))}/{len(examples)} users", flush=True)

    return {
        **{name: total / len(examples) for name, total in metrics.items()},
        "mean_valid_unique_candidates": valid_candidates / len(examples),
        "test_users": len(examples), "unique_sids": len(catalog),
        "best_epoch": recipe["best_epoch"], "seed": recipe["seed"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="JSON file for test metrics")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-beams", type=int, default=20)
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_beams < 10:
        parser.error("batch size must be positive and number of beams must be at least 10")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    metrics = evaluate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = json.dumps(metrics, indent=2)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
