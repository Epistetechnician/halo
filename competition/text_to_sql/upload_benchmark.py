#!/usr/bin/env python
"""Upload a generated compositional SQLite benchmark directory as a HuggingFace dataset."""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

from datasets import DatasetDict, load_dataset
from huggingface_hub import HfApi


def upload_benchmark(source: Path, repo_id: str, *, private: bool, revision: str | None = None) -> None:
    ds = DatasetDict(
        {
            "train": load_dataset("json", data_files=str(source / "train.jsonl"), split="train"),
            "eval": load_dataset("json", data_files=str(source / "eval.jsonl"), split="train"),
            "databases": load_dataset("json", data_files=str(source / "databases.jsonl"), split="train"),
        }
    )
    ds.push_to_hub(repo_id, private=private, revision=revision)
    api = HfApi()
    with tempfile.TemporaryDirectory() as tmp:
        audit_path = Path(tmp) / "audit.json"
        shutil.copyfile(source / "audit.json", audit_path)
        api.upload_file(
            path_or_fileobj=str(audit_path),
            path_in_repo="audit.json",
            repo_id=repo_id,
            repo_type="dataset",
            revision=revision,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--revision")
    args = parser.parse_args()
    upload_benchmark(args.source, args.repo_id, private=args.private, revision=args.revision)
    sys.stdout.write(f"uploaded={args.repo_id}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
