#!/usr/bin/env python
"""Execution-check a base or adapter fine-tuned causal/VLM model on the compositional SQLite benchmark."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoConfig, AutoTokenizer

from halo.model_loading.model_preparation import resolve_auto_model_class

SQL_START = re.compile(r"\b(with|select)\b", re.IGNORECASE)
RETENTION_CASES = [
    {
        "id": "json_object",
        "prompt": "Return only valid JSON with keys status and count. Set status to ok and count to 3.",
        "required": ['"status"', '"ok"', '"count"', "3"],
    },
    {
        "id": "arithmetic",
        "prompt": "Calculate 37 * 24 + 18. Return only the integer.",
        "required": ["906"],
    },
    {
        "id": "copy_tokens",
        "prompt": "Repeat this string exactly and return nothing else: delta-917-amber",
        "required": ["delta-917-amber"],
    },
    {
        "id": "classification",
        "prompt": "Classify the sentiment of 'The battery died after an hour' as positive, negative, or neutral. Return one word.",
        "required": ["negative"],
    },
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def dataset_rows(split) -> list[dict[str, Any]]:
    return [dict(row) for row in split]


def load_benchmark(source: str, eval_split: str) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    path = Path(source)
    if path.is_dir():
        rows = read_jsonl(path / f"{eval_split}.jsonl")
        database_rows = read_jsonl(path / "databases.jsonl")
    else:
        ds = load_dataset(source)
        rows = dataset_rows(ds[eval_split])
        database_rows = dataset_rows(ds["databases"])
    databases = {
        row["db_id"]: {
            "db_id": row["db_id"],
            "schema_sql": row["schema_sql"],
            "tables": json.loads(row["tables_json"]),
        }
        for row in database_rows
    }
    return rows, databases


def insert_database(conn: sqlite3.Connection, db: dict[str, Any]) -> None:
    conn.executescript(db["schema_sql"])
    for table, rows in db["tables"].items():
        columns = list(rows[0])
        placeholders = ", ".join("?" for _ in columns)
        conn.executemany(
            f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholders})",
            [[row[column] for column in columns] for row in rows],
        )


def extract_sql(text: str) -> str:
    text = text.strip()
    fence = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    match = SQL_START.search(text)
    if match is None:
        return ""
    sql = text[match.start() :].strip()
    semicolon = sql.find(";")
    if semicolon >= 0:
        sql = sql[: semicolon + 1]
    return sql


def normalize_value(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 6)
    return value


def normalize_rows(rows: list[tuple]) -> list[tuple]:
    return [tuple(normalize_value(value) for value in row) for row in rows]


def rows_match(predicted: list[tuple], expected: list[tuple]) -> bool:
    predicted_norm = normalize_rows(predicted)
    expected_norm = normalize_rows(expected)
    if predicted_norm == expected_norm:
        return True
    return sorted(predicted_norm, key=repr) == sorted(expected_norm, key=repr)


def execute_pair(db: dict[str, Any], predicted_sql: str, expected_sql: str) -> dict[str, Any]:
    conn = sqlite3.connect(":memory:")
    try:
        insert_database(conn, db)
        conn.execute("PRAGMA query_only = ON")
        expected_rows = conn.execute(expected_sql).fetchall()
        try:
            predicted_rows = conn.execute(predicted_sql).fetchall()
            error = ""
            correct = rows_match(predicted_rows, expected_rows)
        except (sqlite3.Error, ValueError) as exc:
            predicted_rows = []
            error = str(exc)
            correct = False
        return {
            "valid": not error,
            "correct": correct,
            "error": error,
            "predicted_rows": len(predicted_rows),
            "expected_rows": len(expected_rows),
        }
    finally:
        conn.close()


def load_model_and_tokenizer(model_name: str, adapter: str | None, dtype: torch.dtype, device_map: str | None):
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    model_cls = resolve_auto_model_class(config)
    kwargs: dict[str, Any] = {"trust_remote_code": True, "dtype": dtype}
    if device_map:
        kwargs["device_map"] = device_map
    model = model_cls.from_pretrained(model_name, **kwargs)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model.eval()
    return model, tokenizer


def generate_text(model, tokenizer, messages: list[dict[str, str]], max_new_tokens: int) -> str:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = encoded["input_ids"].to(model.device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(model.device)
    with torch.inference_mode():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    generated = output[0, input_ids.shape[1] :]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def evaluate_sql_rows(
    model, tokenizer, rows: list[dict[str, Any]], databases: dict[str, dict[str, Any]], limit: int, max_new_tokens: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    details = []
    selected = rows[:limit] if limit else rows
    for index, row in enumerate(selected):
        messages = [row["messages"][0]]
        raw = generate_text(model, tokenizer, messages, max_new_tokens)
        predicted_sql = extract_sql(raw)
        result = (
            execute_pair(databases[row["db_id"]], predicted_sql, row["sql"])
            if predicted_sql
            else {
                "valid": False,
                "correct": False,
                "error": "no SQL found",
                "predicted_rows": 0,
                "expected_rows": None,
            }
        )
        details.append(
            {
                "id": row["id"],
                "family": row["family"],
                "raw_output": raw,
                "predicted_sql": predicted_sql,
                "gold_sql": row["sql"],
                **result,
            }
        )
        if (index + 1) % 25 == 0:
            sys.stderr.write(f"evaluated_sql={index + 1}/{len(selected)}\n")
    total = len(details)
    valid = sum(row["valid"] for row in details)
    correct = sum(row["correct"] for row in details)
    by_family: dict[str, dict[str, int]] = {}
    for row in details:
        stats = by_family.setdefault(row["family"], {"total": 0, "valid": 0, "correct": 0})
        stats["total"] += 1
        stats["valid"] += int(row["valid"])
        stats["correct"] += int(row["correct"])
    metrics = {
        "total": total,
        "execution_accuracy": correct / total if total else 0.0,
        "valid_sql_rate": valid / total if total else 0.0,
        "correct": correct,
        "valid": valid,
        "by_family": by_family,
    }
    return metrics, details


def evaluate_retention(model, tokenizer, max_new_tokens: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    details = []
    for case in RETENTION_CASES:
        raw = generate_text(model, tokenizer, [{"role": "user", "content": case["prompt"]}], max_new_tokens)
        normalized = raw.lower()
        passed = all(item.lower() in normalized for item in case["required"])
        details.append({"id": case["id"], "raw_output": raw, "passed": passed})
    passed = sum(row["passed"] for row in details)
    return {"total": len(details), "passed": passed, "pass_rate": passed / len(details)}, details


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--adapter")
    parser.add_argument("--dataset", required=True, help="Local benchmark directory or HuggingFace dataset id")
    parser.add_argument("--split", default="eval")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--retention-max-new-tokens", type=int, default=96)
    parser.add_argument("--device-map", default="auto")
    args = parser.parse_args()

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model, tokenizer = load_model_and_tokenizer(args.model, args.adapter, dtype, args.device_map)
    rows, databases = load_benchmark(args.dataset, args.split)
    sql_metrics, sql_details = evaluate_sql_rows(model, tokenizer, rows, databases, args.limit, args.max_new_tokens)
    retention_metrics, retention_details = evaluate_retention(model, tokenizer, args.retention_max_new_tokens)
    report = {
        "model": args.model,
        "adapter": args.adapter,
        "dataset": args.dataset,
        "split": args.split,
        "sql": sql_metrics,
        "retention": retention_metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    details_path = args.output.with_suffix(".details.json")
    details_path.write_text(
        json.dumps({"sql": sql_details, "retention": retention_details}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
