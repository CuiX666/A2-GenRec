"""Read an exported SID catalog and build chronological next-item examples."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset


INSTRUCTIONS = (
    "The user's interactions, in time order, are {history}. Predict the next item.",
    "Recommend one item after this interaction history: {history}.",
    "Which item is this user most likely to interact with after {history}?",
    "The items {history} are listed from earliest to latest. What comes next?",
    "Use this user's sequence to suggest the next item: {history}.",
    "The user previously selected {history}. Which item would you suggest next?",
    "Given the ordered list {history}, choose the next recommendation.",
    "Infer the user's next item from their earlier interactions: {history}.",
)


def read_recommendation_data(directory: Path, dataset: str):
    sid_bytes = (directory / f"{dataset}.index.json").read_bytes()
    interactions_bytes = (directory / f"{dataset}.inter.json").read_bytes()
    catalog, raw_histories = json.loads(sid_bytes), json.loads(interactions_bytes)
    if not isinstance(catalog, dict) or not catalog:
        raise ValueError("The SID catalog must map item IDs to codeword lists")
    if any(not isinstance(sid, list) or not sid or
           any(not isinstance(token, str) or not token for token in sid) for sid in catalog.values()):
        raise ValueError("Every item needs a nonempty list of codeword strings")
    if len({len(sid) for sid in catalog.values()}) != 1:
        raise ValueError("All item SIDs must have the same length")
    if len({tuple(sid) for sid in catalog.values()}) != len(catalog):
        raise ValueError("Item-level recommendation requires one unique SID per item")
    if not isinstance(raw_histories, dict) or not raw_histories:
        raise ValueError("The interaction file must map users to chronological item ID lists")
    histories = {}
    for user_id, sequence in raw_histories.items():
        if not isinstance(sequence, list) or len(sequence) < 3:
            raise ValueError(f"User {user_id} needs at least three interactions for leave-two-out")
        if any(type(item) not in (str, int) or str(item) not in catalog for item in sequence):
            raise ValueError(f"Interaction history for user {user_id} contains an unknown item ID")
        histories[user_id] = [str(item) for item in sequence]
    fingerprints = {
        "sids_sha256": hashlib.sha256(sid_bytes).hexdigest(),
        "interactions_sha256": hashlib.sha256(interactions_bytes).hexdigest(),
    }
    return catalog, histories, fingerprints


def recommendation_examples(histories, max_history: int, split: str):
    """Reserve the penultimate item for validation and the last item for test."""
    for sequence in histories.values():
        if split == "train":
            positions = range(1, len(sequence) - 2)
        elif split == "validation":
            positions = [len(sequence) - 2]
        elif split == "test":
            positions = [len(sequence) - 1]
        else:
            raise ValueError(f"Unknown recommendation split: {split}")
        for position in positions:
            yield sequence[max(0, position - max_history):position], sequence[position]


def letter_prompt(history, catalog, template: int = 0) -> str:
    items = ", ".join("".join(catalog[item]) for item in history)
    instruction = INSTRUCTIONS[template].format(history=items)
    return f"Complete the recommendation request below.\n\n### Instruction:\n{instruction}\n\n### Response:"


class LetterDataset(Dataset):
    def __init__(self, examples, catalog, tokenizer, token_ids, max_length, *, training):
        self.examples = list(examples)
        self.catalog = catalog
        self.tokenizer = tokenizer
        self.token_ids = token_ids
        self.max_length = max_length
        self.training = training
        self.templates = [0] * len(self.examples)

    def set_epoch(self, seed: int) -> None:
        if self.training:
            generator = random.Random(seed)
            self.templates = [generator.randrange(len(INSTRUCTIONS)) for _ in self.examples]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> torch.Tensor:
        history, target = self.examples[index]
        prompt = letter_prompt(history, self.catalog, self.templates[index])
        prefix = self.tokenizer(prompt).input_ids
        suffix = [self.token_ids[token] for token in self.catalog[target]]
        if not prefix or len(prefix) + len(suffix) > self.max_length:
            raise ValueError("Prompt and target exceed max_length or the prompt is empty")
        return torch.tensor(prefix + suffix, dtype=torch.long)


def collate_examples(examples, pad_token_id: int) -> dict[str, torch.Tensor]:
    width = max(example.numel() for example in examples)
    input_ids = torch.full((len(examples), width), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for row, example in enumerate(examples):
        input_ids[row, -example.numel():] = example
        attention_mask[row, -example.numel():] = 1
    return {"input_ids": input_ids, "attention_mask": attention_mask}
