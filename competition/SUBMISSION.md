# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: none currently claimed
- Team lead: `@Epistetechnician`
- Branch of the public fork that holds the final code: `work`

## What changed and why

The submission post-trains Inkling-2-Mini on a synthetic compositional SQLite text-to-SQL benchmark. `competition/text_to_sql/generate_benchmark.py` creates deterministic training and evaluation rows with disjoint query families, database instances, and schema variants; `competition/text_to_sql/evaluate_sql.py` scores execution accuracy rather than string match. The control recipe is ordinary attention LoRA in `examples/sft/inkling2/inkling2-mini-1gpu-lora-compositional-sql.yaml`. The method recipe uses the same data and hyperparameters with NullSpaceEchelon in `examples/sft/inkling2/inkling2-mini-1gpu-lora-nullspace-echelon.yaml`, with replay bases captured after PEFT injection. No result is claimed yet because no training or evaluation run has completed.

## Result

Not measured yet. The manifest leaves every result number empty rather than estimating one.

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

The benchmark uses one core commerce schema with surface-column variants, so it does not establish arbitrary-schema text-to-SQL ability. The retention probe is small and is a regression check, not a broad capability benchmark. Training throughput, final accuracy, replay drift, and checkpoint quality are not yet measured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: `@Epistetechnician, 2026-12-02`
