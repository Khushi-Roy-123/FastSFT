"""Sequence packing and completion-only collation utilities for SFT."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch


@dataclass
class CompletionOnlyCollator:
    """Pad variable-length ``(input_ids, labels)`` items with completion-only masking.

    Safely handles models where ``pad_token_id == eos_token_id`` by masking
    padding positions directly by sequence length rather than token ID.
    """

    pad_token_id: int
    ignore_index: int = -100
    pad_to_multiple_of: int | None = 8

    def __call__(self, batch: Sequence[dict[str, Sequence[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in batch)
        if self.pad_to_multiple_of:
            rem = max_len % self.pad_to_multiple_of
            if rem:
                max_len += self.pad_to_multiple_of - rem

        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        labels = torch.full((bsz, max_len), self.ignore_index, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)

        for i, item in enumerate(batch):
            seq = item["input_ids"]
            lbl = item["labels"]
            n = len(seq)
            input_ids[i, :n] = torch.as_tensor(seq, dtype=torch.long)
            labels[i, :n] = torch.as_tensor(lbl, dtype=torch.long)
            attention_mask[i, :n] = 1

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }


class SequencePacker:
    """Pack short tokenized examples into dense fixed-length training sequences.

    Eliminates wasted compute on padding tokens during SFT. Each packed chunk
    preserves per-token ``labels`` (so prompt tokens stay masked as ``-100``) and
    inserts an ``ignore_index`` boundary at the start of each concatenated
    example so gradients never leak across example boundaries.
    """

    def __init__(self, max_seq_len: int, pad_token_id: int, ignore_index: int = -100) -> None:
        if max_seq_len <= 1:
            raise ValueError(f"max_seq_len must be > 1, got {max_seq_len}")
        self.max_seq_len = max_seq_len
        self.pad_token_id = pad_token_id
        self.ignore_index = ignore_index

    def pack(self, examples: Sequence[dict[str, Sequence[int]]]) -> list[dict[str, list[int]]]:
        """Return a list of packed ``{"input_ids": ..., "labels": ...}`` sequences."""
        packed: list[dict[str, list[int]]] = []
        cur_ids: list[int] = []
        cur_lbl: list[int] = []

        for ex in examples:
            ids = list(ex["input_ids"])
            lbl = list(ex["labels"])
            if not ids:
                continue
            if len(ids) > self.max_seq_len:
                ids = ids[: self.max_seq_len]
                lbl = lbl[: self.max_seq_len]

            # Boundary protection: mask first label token of a newly appended sequence
            if cur_ids:
                lbl = [self.ignore_index] + lbl[1:]

            if len(cur_ids) + len(ids) > self.max_seq_len:
                packed.append({"input_ids": cur_ids, "labels": cur_lbl})
                cur_ids = list(ex["input_ids"][: self.max_seq_len])
                cur_lbl = list(ex["labels"][: self.max_seq_len])
            else:
                cur_ids.extend(ids)
                cur_lbl.extend(lbl)

        if cur_ids:
            packed.append({"input_ids": cur_ids, "labels": cur_lbl})
        return packed

    @staticmethod
    def packing_efficiency(
        raw_examples: Sequence[dict[str, Sequence[int]]],
        packed_examples: Sequence[dict[str, Sequence[int]]],
        max_seq_len: int,
    ) -> float:
        """Return ratio of real tokens to total padded slots after packing."""
        real_tokens = sum(len(ex["input_ids"]) for ex in raw_examples)
        total_slots = max(1, len(packed_examples) * max_seq_len)
        return round(min(1.0, real_tokens / total_slots), 4)
