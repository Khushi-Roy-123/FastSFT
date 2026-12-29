"""Leak-free sequence packing and completion-only collation utilities for SFT."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch


def build_packed_causal_mask(
    doc_ids: torch.Tensor,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Build a block-diagonal causal attention mask from ``doc_ids`` of shape ``(B, S)``.

    Token ``i`` can attend to token ``j`` if and only if:
        - ``j <= i`` (causal), AND
        - ``doc_ids[b, i] == doc_ids[b, j]`` (same packed document), AND
        - ``doc_ids[b, j] >= 0`` (not padding).

    Returns a boolean mask of shape ``(B, 1, S, S)`` (``True`` = allowed to attend)
    compatible directly with ``F.scaled_dot_product_attention(..., attn_mask=mask)``,
    or an additive float mask if ``dtype`` is specified.
    """
    B, S = doc_ids.shape
    pos = torch.arange(S, device=doc_ids.device)
    causal = pos.unsqueeze(0) >= pos.unsqueeze(1)  # (S, S), i >= j
    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)  # (B, S, S)
    not_pad = doc_ids.unsqueeze(1) >= 0  # (B, 1, S)
    allowed = (same_doc & causal.unsqueeze(0) & not_pad).unsqueeze(1)  # (B, 1, S, S)
    if dtype is None:
        return allowed
    zero = torch.zeros((), device=doc_ids.device, dtype=dtype)
    neg_inf = torch.tensor(torch.finfo(dtype).min, device=doc_ids.device, dtype=dtype)
    return torch.where(allowed, zero, neg_inf)


@dataclass
class CompletionOnlyCollator:
    """Pad variable-length ``(input_ids, labels[, doc_ids, position_ids])`` batches.

    Safely handles models where ``pad_token_id == eos_token_id`` by masking
    padding positions directly by sequence length rather than token ID.
    Padding positions receive ``doc_ids = -1`` so packed causal masks block them.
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
        has_doc = any("doc_ids" in item for item in batch)
        doc_ids = torch.full((bsz, max_len), -1, dtype=torch.long) if has_doc else None
        position_ids = torch.zeros((bsz, max_len), dtype=torch.long) if has_doc else None

        for i, item in enumerate(batch):
            seq = item["input_ids"]
            lbl = item["labels"]
            n = len(seq)
            input_ids[i, :n] = torch.as_tensor(seq, dtype=torch.long)
            labels[i, :n] = torch.as_tensor(lbl, dtype=torch.long)
            attention_mask[i, :n] = 1
            if doc_ids is not None and position_ids is not None:
                if "doc_ids" in item:
                    doc_ids[i, :n] = torch.as_tensor(item["doc_ids"], dtype=torch.long)
                    position_ids[i, :n] = torch.as_tensor(item["position_ids"], dtype=torch.long)
                else:
                    doc_ids[i, :n] = 0
                    position_ids[i, :n] = torch.arange(n, dtype=torch.long)

        out = {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }
        if doc_ids is not None and position_ids is not None:
            out["doc_ids"] = doc_ids
            out["position_ids"] = position_ids
        return out


class SequencePacker:
    """Pack short tokenized examples into dense fixed-length training sequences.

    Emits ``doc_ids`` and reset ``position_ids`` per packed document so attention
    masks remain **100% leak-free** (no cross-document attention) and RoPE sees
    each document starting at position ``0``. Also masks the first label token of
    each appended document so cross-document next-token loss is zero.
    """

    def __init__(self, max_seq_len: int, pad_token_id: int, ignore_index: int = -100) -> None:
        if max_seq_len <= 1:
            raise ValueError(f"max_seq_len must be > 1, got {max_seq_len}")
        self.max_seq_len = max_seq_len
        self.pad_token_id = pad_token_id
        self.ignore_index = ignore_index

    def pack(self, examples: Sequence[dict[str, Sequence[int]]]) -> list[dict[str, list[int]]]:
        """Return packed dicts with ``input_ids``, ``labels``, ``doc_ids``, ``position_ids``."""
        packed: list[dict[str, list[int]]] = []
        cur_ids: list[int] = []
        cur_lbl: list[int] = []
        cur_doc: list[int] = []
        cur_pos: list[int] = []
        doc_idx = 0

        for ex in examples:
            ids = list(ex["input_ids"])[: self.max_seq_len]
            lbl = list(ex["labels"])[: self.max_seq_len]
            if not ids:
                continue

            if cur_ids and len(cur_ids) + len(ids) > self.max_seq_len:
                packed.append({
                    "input_ids": cur_ids,
                    "labels": cur_lbl,
                    "doc_ids": cur_doc,
                    "position_ids": cur_pos,
                })
                cur_ids, cur_lbl, cur_doc, cur_pos = [], [], [], []
                doc_idx = 0

            if cur_ids:
                # Boundary protection: mask first label token of newly appended document
                lbl = [self.ignore_index] + lbl[1:]

            cur_ids.extend(ids)
            cur_lbl.extend(lbl)
            cur_doc.extend([doc_idx] * len(ids))
            cur_pos.extend(range(len(ids)))
            doc_idx += 1

        if cur_ids:
            packed.append({
                "input_ids": cur_ids,
                "labels": cur_lbl,
                "doc_ids": cur_doc,
                "position_ids": cur_pos,
            })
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
