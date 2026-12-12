"""CPU tests for the competition text-to-SQL benchmark generator and evaluator helpers."""

import json
import sqlite3

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import GPT2Config, GPT2LMHeadModel

from competition.text_to_sql.evaluate_sql import execute_pair, extract_sql, rows_match
from competition.text_to_sql.generate_benchmark import build_database, generate_benchmark, insert_database
from halo.optimizers.nullspace_echelon import capture_looped_replay_basis


def test_generated_benchmark_executes_and_separates_train_eval(tmp_path):
    audit = generate_benchmark(tmp_path, train_rows=32, eval_rows=12, database_count=2, seed=11)
    assert audit["counts"] == {"train": 32, "eval": 12, "databases": 4}
    assert audit["train_eval_exact_overlap"] == 0
    assert audit["train_eval_database_overlap"] == 0
    assert audit["canonical_sql_failures"] == []
    assert set(audit["train_families"]).isdisjoint(audit["eval_families"])
    train_rows = [json.loads(line) for line in (tmp_path / "train.jsonl").read_text().splitlines()]
    eval_rows = [json.loads(line) for line in (tmp_path / "eval.jsonl").read_text().splitlines()]
    assert len({row["id"] for row in train_rows + eval_rows}) == 44
    assert all(len(row["messages"]) == 2 for row in train_rows + eval_rows)


def test_generation_is_deterministic(tmp_path):
    first = generate_benchmark(tmp_path / "first", train_rows=8, eval_rows=4, database_count=1, seed=3)
    second = generate_benchmark(tmp_path / "second", train_rows=8, eval_rows=4, database_count=1, seed=3)
    assert first["train_digest"] == second["train_digest"]
    assert first["eval_digest"] == second["eval_digest"]
    assert first["database_digest"] == second["database_digest"]


def test_extract_sql_plain_and_fenced():
    plain = "SELECT 1;"
    assert extract_sql(plain) == plain
    fenced = "Here is SQL:\n```sql\nWITH x AS (SELECT 1) SELECT * FROM x;\n```\nmore"
    assert extract_sql(fenced) == "WITH x AS (SELECT 1) SELECT * FROM x;"
    assert extract_sql("I cannot answer") == ""


def test_execute_pair_semantic_rows():
    db = build_database(123)
    conn = sqlite3.connect(":memory:")
    insert_database(conn, db)
    count = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
    conn.close()
    assert count == len(db["tables"]["customers"])

    expected = "SELECT region FROM customers ORDER BY customer_id LIMIT 2;"
    equivalent = "SELECT region FROM customers ORDER BY customer_id LIMIT 2"
    result = execute_pair(db, equivalent, expected)
    assert result["valid"] is True
    assert result["correct"] is True

    invalid = execute_pair(db, "SELECT missing_column FROM customers;", expected)
    assert invalid["valid"] is False
    assert invalid["correct"] is False


def test_rows_match_float_tolerance_and_order_fallback():
    assert rows_match([(1.0000001, "a")], [(1.0, "a")])
    assert rows_match([(2, "b"), (1, "a")], [(1, "a"), (2, "b")])
    assert not rows_match([(2, "b")], [(1, "a")])


def test_capture_basis_keys_match_peft_lora_parameters():
    torch.manual_seed(5)
    config = GPT2Config(vocab_size=32, n_positions=16, n_embd=8, n_layer=1, n_head=2)
    model = get_peft_model(
        GPT2LMHeadModel(config),
        LoraConfig(r=2, lora_alpha=4, target_modules=["c_attn"], task_type="CAUSAL_LM"),
    )
    batch = {"input_ids": torch.randint(0, 32, (2, 4)), "attention_mask": torch.ones(2, 4, dtype=torch.long)}
    bases = capture_looped_replay_basis(model, [batch], max_rank=4)
    trainable = {name for name, param in model.named_parameters() if param.requires_grad and name.endswith(".weight")}
    assert trainable
    assert set(bases) == trainable
    assert all(name.endswith((".lora_A.default.weight", ".lora_B.default.weight")) for name in bases)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
