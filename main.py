"""Export item SIDs with a trained A2-GenRec residual policy quantizer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from pickle import UnpicklingError

import torch

from a2genrec.quantizer import ResidualPolicyQuantizer


def load_quantizer(checkpoint: Path, device: torch.device) -> ResidualPolicyQuantizer:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError("Checkpoint must contain the quantizer state_dict")
    codebooks = state.get("codebooks")
    first_actor = state.get("actors.0.0.weight")
    if not isinstance(codebooks, torch.Tensor) or codebooks.ndim != 3 or not codebooks.is_floating_point():
        raise ValueError("Expected floating-point codebooks [layers, codewords, code_dim] in the state_dict")
    if not isinstance(first_actor, torch.Tensor) or first_actor.ndim != 2:
        raise ValueError("Checkpoint is missing the first actor's input projection")
    layers, size, dim = codebooks.shape
    if layers > 26:
        raise ValueError("The LETTER codeword naming scheme supports at most 26 layers")
    quantizer = ResidualPolicyQuantizer(
        code_dim=dim, codebook_size=size, num_layers=layers, hidden_dim=first_actor.shape[0]
    ).to(dtype=codebooks.dtype)
    quantizer.load_state_dict(state, strict=True)
    return quantizer.to(device).eval()


@torch.inference_mode()
def export_catalog(
    quantizer: ResidualPolicyQuantizer, encoded_items: Path, batch_size: int
) -> dict[str, list[str]]:
    items = torch.load(encoded_items, map_location="cpu", weights_only=True)
    if not isinstance(items, dict):
        raise ValueError("Encoded items must contain item_ids and embeddings")
    item_ids = items.get("item_ids")
    embeddings = items.get("embeddings")
    if not isinstance(item_ids, (list, tuple)) or not item_ids:
        raise ValueError("item_ids must be a nonempty list of item IDs in embedding row order")
    if any(type(value) not in (str, int) or not str(value) for value in item_ids):
        raise ValueError("Item IDs must be nonempty strings or integers")
    ids = [str(value) for value in item_ids]
    if len(set(ids)) != len(ids):
        raise ValueError("Item IDs must be unique after conversion to JSON keys")

    codebooks = quantizer.codebooks
    if not isinstance(embeddings, torch.Tensor) or not embeddings.is_floating_point():
        raise ValueError("embeddings must be a floating-point tensor")
    if embeddings.shape != (len(ids), codebooks.shape[-1]):
        raise ValueError("Expected embeddings of shape [number of IDs, code_dim]")

    catalog = {}
    for offset in range(0, len(ids), batch_size):
        batch = embeddings[offset : offset + batch_size].to(device=codebooks.device, dtype=codebooks.dtype)
        if not torch.isfinite(batch).all():
            raise ValueError("Encoded item features must be finite")
        actions = quantizer(batch, greedy=True).actions.tolist()
        for item_id, codes in zip(ids[offset : offset + batch_size], actions):
            catalog[item_id] = [f"<{chr(ord('a') + layer)}_{code}>" for layer, code in enumerate(codes)]

    distinct = len({tuple(codes) for codes in catalog.values()})
    if distinct != len(ids):
        raise ValueError(f"Only {distinct} distinct SIDs for {len(ids)} items; item-level handoff requires unique SIDs")
    return catalog


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained quantizer state_dict (.pt)")
    parser.add_argument("--encoded-items", type=Path, required=True, help="Tensor bundle with item_ids and embeddings")
    parser.add_argument("--output", type=Path, required=True, help="New <dataset>.index.json path")
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu or cuda:0")
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    try:
        quantizer = load_quantizer(args.checkpoint, torch.device(args.device))
        catalog = export_catalog(quantizer, args.encoded_items, args.batch_size)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(catalog, output, ensure_ascii=False, indent=2)
            output.write("\n")
    except (OSError, UnpicklingError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"SID export failed: {exc}\n")
    print(f"Exported {len(catalog)} unique item SIDs to {args.output}")


if __name__ == "__main__":
    main()
