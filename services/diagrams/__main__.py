"""
Command line of the diagram service.

    python -m services.diagrams --runs results/agenticcore/<A> results/agenticcore/<B> --out figures/compare
    python -m services.diagrams --runs <A> <B> --labels llama3.1-8b qwen2.5-14b --out figures/compare
    python -m services.diagrams --runs results/thoughtcore/<run> --out figures/one_run     # one run works too

Writes <out>/comparison.md and one PNG per available metric (see metric_catalog.py), plus latency,
TTFT and throughput distributions, an accuracy-vs-latency plot and, for ThoughtCore runs, heatmaps.
"""
import argparse
import sys
from pathlib import Path

from services.diagrams import charts
from services.diagrams.metric_catalog import METRICS
from services.diagrams.report import comparison_markdown
from services.diagrams.run_loader import load_runs


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Compare experiment runs (e.g. different models): TTFT, throughput, "
                                                 "latency, accuracy, reliability")
    parser.add_argument("--runs", nargs="+", required=True, help="run directories (each with metrics.json)")
    parser.add_argument("--labels", nargs="+", help="a name per run (default: the run's --model-label)")
    parser.add_argument("--out", default="figures/comparison", help="output directory")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    runs = load_runs(args.runs, args.labels)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    figures, skipped = [], []
    for metric in METRICS:
        path = out / metric.filename
        (figures if charts.metric_by_model(runs, metric, path) else skipped).append(path)
    for name, draw in [("latency_distribution.png", charts.latency_distribution),
                       ("ttft_distribution.png", charts.ttft_distribution),
                       ("throughput_distribution.png", charts.throughput_distribution),
                       ("accuracy_vs_latency_by_model.png", charts.accuracy_vs_latency)]:
        (figures if draw(runs, out / name) else skipped).append(out / name)
    figures += charts.thoughtcore_heatmaps(runs, out)

    (out / "comparison.md").write_text(comparison_markdown(runs, figures), encoding="utf-8")
    print(f"Compared {len(runs)} run(s): {', '.join(run.label for run in runs)}")
    print(f"Wrote {len(figures)} figures and comparison.md to {out}")
    if skipped:
        print("Skipped (no data in these runs, e.g. server metrics of a mock run): " + ", ".join(p.name for p in skipped))
    return 0


if __name__ == "__main__":
    sys.exit(main())
