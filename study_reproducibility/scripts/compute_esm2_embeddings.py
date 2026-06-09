#!/usr/bin/env python3
"""Compute ESM2 mean-pooled embeddings for the vCyclePRED binary dataset.

The output is a compact embedding directory consumed by
evaluate_classifiers.py:

  binary_X.npy
  binary_y.npy
  binary_labels.csv
  binary_metadata.json

Class encoding is fixed as negative=0 and positive=1. Rows are written as
negative sequences followed by positive sequences to keep the dataset layout
stable across runs.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


MODEL_CONFIGS = {
    "650M": {"loader": "esm2_t33_650M_UR50D", "layer": 33, "dim": 1280},
    "3B": {"loader": "esm2_t36_3B_UR50D", "layer": 36, "dim": 2560},
    "15B": {"loader": "esm2_t48_15B_UR50D", "layer": 48, "dim": 5120},
}


@dataclass(frozen=True)
class FastaRecord:
    class_row_index: int
    sequence_id: str
    header: str
    sequence: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--negative-fasta", type=Path, default=Path("sequences/negative_viral_background_254.fasta"))
    parser.add_argument("--positive-fasta", type=Path, default=Path("sequences/positive_cell_cycle_modulation_254.fasta"))
    parser.add_argument("--model-size", choices=sorted(MODEL_CONFIGS), default="650M")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--max-tokens-per-batch", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="Optional per-class limit for smoke tests.")
    parser.add_argument("--force", action="store_true", help="Recompute cached per-sequence embeddings.")
    return parser.parse_args()


def sequence_id_from_header(header: str) -> str:
    first = header.split()[0]
    if "|" in first:
        parts = first.split("|")
        if len(parts) >= 2 and parts[0] in {"sp", "tr"}:
            return parts[1]
        return parts[0]
    return first


def parse_fasta(path: Path, limit: int = 0) -> list[FastaRecord]:
    records: list[FastaRecord] = []
    header: str | None = None
    chunks: list[str] = []

    with path.open(encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append(
                        FastaRecord(
                            class_row_index=len(records),
                            sequence_id=sequence_id_from_header(header),
                            header=header,
                            sequence="".join(chunks),
                        )
                    )
                    if limit and len(records) >= limit:
                        return records
                header = line[1:]
                chunks = []
            else:
                chunks.append(line)

    if header is not None and (not limit or len(records) < limit):
        records.append(
            FastaRecord(
                class_row_index=len(records),
                sequence_id=sequence_id_from_header(header),
                header=header,
                sequence="".join(chunks),
            )
        )
    return records


def resolve_device(name: str) -> torch.device:
    import torch

    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if device.type == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("MPS was requested but is not available.")
    return device


def load_esm_model(model_size: str, device: torch.device) -> tuple[Any, Any]:
    import esm

    loader_name = MODEL_CONFIGS[model_size]["loader"]
    model, alphabet = getattr(esm.pretrained, loader_name)()
    model.eval()
    model = model.to(device)
    return model, alphabet


def make_batches(records: list[FastaRecord], max_tokens_per_batch: int) -> list[list[FastaRecord]]:
    batches: list[list[FastaRecord]] = []
    current: list[FastaRecord] = []
    current_max_len = 0

    for record in sorted(records, key=lambda item: (-len(item.sequence), item.sequence_id)):
        token_len = len(record.sequence) + 2
        projected_max = max(current_max_len, token_len)
        projected_tokens = projected_max * (len(current) + 1)
        if current and projected_tokens > max_tokens_per_batch:
            batches.append(current)
            current = [record]
            current_max_len = token_len
        else:
            current.append(record)
            current_max_len = projected_max

    if current:
        batches.append(current)
    return batches


def cache_path(output_dir: Path, model_size: str, class_name: str, record: FastaRecord) -> Path:
    clean_id = record.sequence_id.replace("/", "_")
    return output_dir / "per_sequence_cache" / model_size / class_name / f"{record.class_row_index:04d}_{clean_id}.npy"


def compute_class_embeddings(
    *,
    records: list[FastaRecord],
    class_name: str,
    output_dir: Path,
    model_size: str,
    model: Any,
    alphabet: Any,
    device: torch.device,
    max_tokens_per_batch: int,
    force: bool,
) -> np.ndarray:
    import torch

    config = MODEL_CONFIGS[model_size]
    repr_layer = int(config["layer"])
    embedding_dim = int(config["dim"])
    batch_converter = alphabet.get_batch_converter()
    missing = [record for record in records if force or not cache_path(output_dir, model_size, class_name, record).exists()]

    if missing:
        batches = make_batches(missing, max_tokens_per_batch)
        print(json.dumps({"event": "compute_start", "class": class_name, "missing": len(missing), "batches": len(batches)}), flush=True)
        with torch.inference_mode():
            for batch_index, batch in enumerate(batches, start=1):
                _, _, tokens = batch_converter([(record.header, record.sequence) for record in batch])
                tokens = tokens.to(device)
                outputs = model(tokens, repr_layers=[repr_layer], return_contacts=False)
                reps = outputs["representations"][repr_layer]

                for row_index, record in enumerate(batch):
                    seq_len = len(record.sequence)
                    vector = reps[row_index, 1 : seq_len + 1].mean(dim=0).detach().cpu().float().numpy()
                    path = cache_path(output_dir, model_size, class_name, record)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(path, vector.astype(np.float32, copy=False))

                print(json.dumps({"event": "batch_done", "class": class_name, "batch": batch_index}), flush=True)

    vectors = []
    for record in records:
        vector = np.load(cache_path(output_dir, model_size, class_name, record)).astype(np.float32, copy=False)
        if vector.shape != (embedding_dim,):
            raise ValueError(f"Unexpected embedding shape for {record.sequence_id}: {vector.shape}")
        vectors.append(vector)
    return np.vstack(vectors).astype(np.float32, copy=False)


def write_labels(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "embedding_row_index",
        "label_id",
        "class_name",
        "class_row_index",
        "sequence_id",
        "sequence_length",
        "model_name",
        "repr_layer",
        "source_fasta",
        "header",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    args = parse_args()
    import torch

    if args.output_dir is None:
        args.output_dir = Path("embeddings") / f"esm2_{args.model_size}_binary_90nr"
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    config = MODEL_CONFIGS[args.model_size]
    model_name = str(config["loader"])
    repr_layer = int(config["layer"])

    negative_records = parse_fasta(args.negative_fasta, args.limit)
    positive_records = parse_fasta(args.positive_fasta, args.limit)
    if not negative_records or not positive_records:
        raise ValueError("Both negative and positive FASTA files must contain records.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    print(json.dumps({"event": "model_load", "model": model_name, "device": str(device)}), flush=True)
    model, alphabet = load_esm_model(args.model_size, device)

    negative_X = compute_class_embeddings(
        records=negative_records,
        class_name="negative",
        output_dir=args.output_dir,
        model_size=args.model_size,
        model=model,
        alphabet=alphabet,
        device=device,
        max_tokens_per_batch=args.max_tokens_per_batch,
        force=args.force,
    )
    positive_X = compute_class_embeddings(
        records=positive_records,
        class_name="positive",
        output_dir=args.output_dir,
        model_size=args.model_size,
        model=model,
        alphabet=alphabet,
        device=device,
        max_tokens_per_batch=args.max_tokens_per_batch,
        force=args.force,
    )

    X = np.vstack([negative_X, positive_X]).astype(np.float32, copy=False)
    y = np.asarray([0] * len(negative_records) + [1] * len(positive_records), dtype=np.int64)
    np.save(args.output_dir / "negative_embeddings.npy", negative_X)
    np.save(args.output_dir / "positive_embeddings.npy", positive_X)
    np.save(args.output_dir / "binary_X.npy", X)
    np.save(args.output_dir / "binary_y.npy", y)

    labels = []
    row_index = 0
    for class_name, label_id, source_fasta, records in (
        ("negative", 0, args.negative_fasta, negative_records),
        ("positive", 1, args.positive_fasta, positive_records),
    ):
        for record in records:
            labels.append(
                {
                    "embedding_row_index": row_index,
                    "label_id": label_id,
                    "class_name": class_name,
                    "class_row_index": record.class_row_index,
                    "sequence_id": record.sequence_id,
                    "sequence_length": len(record.sequence),
                    "model_name": model_name,
                    "repr_layer": repr_layer,
                    "source_fasta": str(source_fasta),
                    "header": record.header,
                }
            )
            row_index += 1
    write_labels(args.output_dir / "binary_labels.csv", labels)

    metadata = {
        "dataset": "vCyclePRED binary viral protein dataset",
        "class_mapping": {"0": "negative", "1": "positive"},
        "negative_fasta": str(args.negative_fasta),
        "positive_fasta": str(args.positive_fasta),
        "negative_count": len(negative_records),
        "positive_count": len(positive_records),
        "model_size": args.model_size,
        "model_name": model_name,
        "repr_layer": repr_layer,
        "embedding_dim": int(config["dim"]),
        "embedding_shape": list(X.shape),
    }
    (args.output_dir / "binary_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"event": "complete", "output_dir": str(args.output_dir), "shape": list(X.shape)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
