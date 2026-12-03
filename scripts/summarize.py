"""Success-rate table (task x condition) from evaluation results.

    python scripts/summarize.py results/*.jsonl            # scripts/evaluate.py output
    python scripts/summarize.py results/vla-eval/*.json    # vla-eval result files (fermata.vla_eval.CollaParteBenchmark)

Cells are success % (episodes). The last row is the mean over tasks of each column for the ten tasks of the paper tables
(fabrica_stool is released but not in them). A repeated (condition, eval episode) counts once.
"""
import json
import sys
from pathlib import Path

from fermata.tasks import BENCHMARK_TASKS, CONDITIONS

PAPER_TASKS = tuple(t for t in BENCHMARK_TASKS if t != "fabrica_stool")


def results(paths):
    """Every per-episode result dict in the files (JSON lines, or vla-eval JSON where they sit under episodes' metrics)."""
    def walk(x):
        if isinstance(x, dict):
            if "termination_reason" in x and "condition" in x:
                yield x
            else:
                for v in x.values():
                    yield from walk(v)
        elif isinstance(x, list):
            for v in x:
                yield from walk(v)

    for path in paths:
        text = Path(path).read_text()
        docs = [json.loads(line) for line in text.splitlines() if line.strip()] if path.endswith(".jsonl") else [json.loads(text)]
        for doc in docs:
            yield from walk(doc)


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    cells = {}
    for r in results(sys.argv[1:]):
        cells[(r["condition"], r.get("eval_episode_id", r["episode_id"]))] = (r["task"], bool(r["success"]))
    table = {}
    for (condition, _), (task, success) in cells.items():
        table.setdefault((task, condition), []).append(success)
    conditions = [c for c in CONDITIONS if any(k[1] == c for k in table)]
    rate = lambda v: 100.0 * sum(v) / len(v)  # noqa: E731
    print("| task | " + " | ".join(conditions) + " |")
    print("|---|" + "---|" * len(conditions))
    for task in BENCHMARK_TASKS:
        if any(k[0] == task for k in table):
            print(f"| {task} | " + " | ".join(f"{rate(table[task, c]):.1f} ({len(table[task, c])})" if (task, c) in table else "-"
                                             for c in conditions) + " |")
    means = []
    for c in conditions:
        v = [rate(table[t, c]) for t in PAPER_TASKS if (t, c) in table]
        means.append(f"{sum(v) / len(v):.1f} [{len(v)} tasks]" if v else "-")
    print("| mean, paper tasks | " + " | ".join(means) + " |")


if __name__ == "__main__":
    main()
