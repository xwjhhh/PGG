# Predicted-Gain Gating (PGG)

This repository contains code and configuration for the paper's main
humanoid-control experiments, paired diagnostics, matched-budget joint
baseline, and ablations. It describes the December 26, 2026 protocol and does
not distribute the manuscript, motion data, checkpoints, or results.

**Before-publication restriction:** Original PGG material is not licensed for
use before the paper is formally published. Publication alone does not grant
a license. See [LICENSE](LICENSE) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Experiment matrix

The planned matrix contains **228 LAFAN1 evaluations** (15 methods over five
orders and three training seeds, plus three shared joint-baseline evaluations)
and **48 HumanTracker evaluations**. These are evaluation configurations, not
276 independent trainings. Sequential methods sharing an order/seed also
share the backbone and correction bank. Task 01?04 pilot overlap is
deduplicated in the queue.

| Task | Experiments |
| --- | --- |
| 01?04 | Pilot controls, routing confusion, task-ID oracle, and paired-gain checks |
| 05 | Main comparison: `never`, `always`, `fixed456`, `task_id`, `gain_accuracy`, `stay`, `hindsight`, `return` |
| 06 | Same-weight controls: `dwell`, `reference`, `true_gate` |
| 07 | Ablations: `single`, `h8`, `h16`, `no_xi` |
| 08 | Matched-budget joint training, once per seed |
| 09?11 | Protocol, action-category, and paired summary reports |
| 12 | Frozen transfer evaluation on the 2,500-clip HumanTracker test set |

`stay` accumulates predicted gains per correction source using a 32-step
rollout. `single` keeps only the most recent gain, and `h8`/`h16` shorten the
rollout while keeping the 32-step decision interval. `no_xi` centers only the
world model's physics input; `return` uses the correction for the first eight
steps of the 32-step imagined branch. `hindsight` is a fixed post-hoc
diagnostic, not a deployable selection rule. The five supplementary
comparisons (`h8`, `h16`, `return`, `no_xi`, `hindsight`) use the same 15
order/seed pairs.

## Plan and CPU checks

From the repository root, use Python 3.11 or newer with assertions enabled:

```sh
python -B run.py --plan
python -B run.py --plan --only 05,06,07,08
python -B -m unittest discover -s tests -v
```

Planning does not write results and requires neither a GPU nor the experiment
archive. Unit tests skip PyTorch-dependent checks if PyTorch is unavailable.

## Authorized reproduction

Full evaluation requires Linux x86-64, a CUDA GPU, and the matching experiment
archive. The public clone is not a standalone reproduction: it excludes
motion and robot data, HumanTracker source/data, checkpoints, and historical
results. See [`reproduction/server_versions.json`](reproduction/server_versions.json)
for reference versions.

The runner expects an original `PGG_CL87_CL114` archive, or `inputs/` assembled
from the original archive/workspace. The helper only reads local paths and
validates hashes; it does not fetch assets or launch experiments.

```sh
python -B server_inputs.py --source /path/to/PGG_CL87_CL114 --local-archive --check
python -B server_inputs.py --source /path/to/PGG_CL87_CL114 --local-archive
python -B run.py --plan --archive inputs
python -B run.py --run --archive inputs --gpu 0 --until 11
```

The `server_inputs.py` source can also be an original server workspace root
containing its `cl-archi/` and `blinkmimic-main/` trees (omit
`--local-archive`). To run task 12, add `--only 12` and
`--humantracker /path/to/humantracker_sources`, containing the matching
`official_test.json` and `test/` tree. Keep outputs outside the source archive;
use a new `--out` directory after changing weights, code, or configuration.
Task 11 requires a complete matrix before writing the full summary.

Bundled reconstruction files that referenced a server root replace it with
`<PGG_ARCHIVE_ROOT>`. The index retains separate source and distributed-file
SHA-256 values so the original-byte provenance of each normalized copy is
preserved. Input files fetched from the user's source archive or workspace are
checked against their archived source hashes before use.

## Source map

- [`run.py`](run.py), [`tasks.json`](tasks.json): experiment queue and protocol.
- [`lib/controller.py`](lib/controller.py), [`lib/evaluate.py`](lib/evaluate.py):
  PGG rules, ablations, and shared evaluator.
- [`lib/train_matrix.py`](lib/train_matrix.py): backbone and correction-bank setup.
- [`lib/true_gain.py`](lib/true_gain.py), [`lib/heldout.py`](lib/heldout.py):
  paired-branch diagnostics and held-out evaluation.
- [`lib/report.py`](lib/report.py), [`lib/supplement.py`](lib/supplement.py):
  CSV reports and coverage checks.
- [`reproduction/`](reproduction/): reference scoring, training, and reconstruction
  sources/configurations?not historical training runs.
