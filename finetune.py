"""Fine-tune a local Llama-3.2-1B checkpoint on frozen item SIDs."""
from __future__ import annotations

import argparse
import json
import math
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import DataLoader

from a2genrec.letter import add_data_arguments, load_base_model, make_trainable, sid_token_ids, sid_training_loss
from a2genrec.letter_data import LetterDataset, collate_examples, read_recommendation_data, recommendation_examples


@torch.inference_mode()
def validation_loss(model, loader, sid_length, temperature, device) -> float:
    model.eval()
    total = 0.0
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        total += float(sid_training_loss(model, batch, sid_length, temperature)) * batch["input_ids"].shape[0]
    if not math.isfinite(total):
        raise RuntimeError("Validation loss is not finite")
    return total / len(loader.dataset)


def train(args) -> None:
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup, set_seed

    catalog, histories, fingerprints = read_recommendation_data(args.data_dir, args.dataset)
    set_seed(args.seed)
    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    token_ids = sid_token_ids(tokenizer, catalog, add_tokens=True)
    sid_length = len(next(iter(catalog.values())))
    train_data = LetterDataset(recommendation_examples(histories, args.max_history, "train"),
                               catalog, tokenizer, token_ids, args.max_length, training=True)
    valid_data = LetterDataset(recommendation_examples(histories, args.max_history, "validation"),
                               catalog, tokenizer, token_ids, args.max_length, training=False)
    if not len(train_data):
        raise ValueError("At least one user needs four interactions for a training target")
    collate = partial(collate_examples, pad_token_id=tokenizer.pad_token_id)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                              generator=generator, collate_fn=collate)
    valid_loader = DataLoader(valid_data, batch_size=args.batch_size, collate_fn=collate)

    model = make_trainable(load_base_model(args.model, len(tokenizer), device), list(token_ids.values()))
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=0.01)
    steps = args.epochs * math.ceil(len(train_loader) / args.gradient_accumulation)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.01 * steps), steps)
    best_loss, best_epoch = math.inf, 0
    records = []
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"Training examples: {len(train_data)}; validation examples: {len(valid_data)}", flush=True)
    with TemporaryDirectory(prefix=".letter-", dir=args.output_dir.parent) as temporary:
        checkpoint = Path(temporary) / "adapter"
        for epoch in range(1, args.epochs + 1):
            model.train()
            train_data.set_epoch(args.seed + epoch - 1)
            total = 0.0
            optimizer.zero_grad(set_to_none=True)
            for step, batch in enumerate(train_loader, 1):
                batch = {key: value.to(device) for key, value in batch.items()}
                count = batch["input_ids"].shape[0]
                loss = sid_training_loss(model, batch, sid_length, args.temperature)
                group_size = args.batch_size * args.gradient_accumulation
                group_start = ((step - 1) // args.gradient_accumulation) * group_size
                group_count = min(group_size, len(train_data) - group_start)
                (loss * (count / group_count)).backward()
                total += float(loss.detach()) * count
                if step % args.gradient_accumulation == 0 or step == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                if step % 100 == 0:
                    print(f"Epoch {epoch}/{args.epochs}, batch {step}/{len(train_loader)}", flush=True)
            valid_loss = validation_loss(model, valid_loader, sid_length, args.temperature, device)
            records.append({"epoch": epoch, "train_loss": total / len(train_data), "validation_loss": valid_loss})
            print(json.dumps(records[-1]), flush=True)
            if valid_loss < best_loss:
                best_loss, best_epoch = valid_loss, epoch
                model.save_pretrained(checkpoint, save_embedding_layers=False)

        tokenizer.save_pretrained(checkpoint)
        recipe = {
            **fingerprints, "dataset": args.dataset, "max_history": args.max_history, "max_length": args.max_length,
            "train_samples": len(train_data), "validation_users": len(valid_data), "seed": args.seed,
            "best_epoch": best_epoch, "temperature": args.temperature, "epochs": args.epochs,
            "batch_size": args.batch_size, "gradient_accumulation": args.gradient_accumulation,
            "learning_rate": args.learning_rate, "history": records,
        }
        (checkpoint / "training.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
        checkpoint.rename(args.output_dir)
    print(f"Saved best validation adapter (epoch {best_epoch}) to {args.output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-history", type=int, default=20)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.gradient_accumulation, args.max_history, args.max_length) < 1:
        parser.error("epochs, batch sizes and length limits must be positive")
    if not all(math.isfinite(x) and x > 0 for x in (args.learning_rate, args.temperature)):
        parser.error("learning rate and temperature must be finite and positive")
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}")
    train(args)


if __name__ == "__main__":
    main()
