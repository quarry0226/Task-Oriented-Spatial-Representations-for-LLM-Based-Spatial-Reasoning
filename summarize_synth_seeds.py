import argparse
import json
import math
import random
import re
from pathlib import Path

import matplotlib.pyplot as plt


SEED_RE = re.compile(r"paper_result_(?P<model>.+)_seed(?P<seed>\d+)_")


def sum_stats(all_results, level_name, hypothesis=None, q_type_contains=None):
    correct = 0
    total = 0

    for scene_results in all_results.values():
        level = scene_results.get(level_name)
        if not level:
            continue

        if hypothesis:
            stats = level.get("by_hypothesis", {}).get(hypothesis)
            if stats and stats.get("total", 0) > 0:
                correct += stats.get("correct", 0)
                total += stats.get("total", 0)
                continue

        if hypothesis or q_type_contains:
            for d in level.get("details", []):
                if hypothesis and d.get("hypothesis") != hypothesis:
                    continue
                if q_type_contains and q_type_contains not in d.get("type", ""):
                    continue
                total += 1
                if d.get("correct"):
                    correct += 1
        else:
            correct += level.get("correct", 0)
            total += level.get("total", 0)

    acc = (correct / total) if total > 0 else 0.0
    return acc, correct, total


def bootstrap_ci(values, iters=10000, seed=42):
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    samples = []
    for _ in range(iters):
        s = [values[rng.randrange(n)] for _ in range(n)]
        samples.append(sum(s) / n)
    samples.sort()
    low = samples[int(0.025 * iters)]
    high = samples[int(0.975 * iters)]
    return low, high


def mean_std(values):
    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return mean, math.sqrt(var)


def compute_effects(all_results):
    h1_l1, _, _ = sum_stats(all_results, "L1_hard", hypothesis="H1")
    h1_l2, _, _ = sum_stats(all_results, "L2_hard", hypothesis="H1")
    h2_l2, _, _ = sum_stats(all_results, "L2_hard", hypothesis="H2")
    h2_l3a, _, _ = sum_stats(all_results, "L3a_hard", hypothesis="H2")
    h3_l3a, _, _ = sum_stats(all_results, "L3a_rspec")
    h3_l3b, _, _ = sum_stats(all_results, "L3b_rspec")
    h4_l3b, _, _ = sum_stats(all_results, "L3b_dist")
    h4_l4, _, _ = sum_stats(all_results, "L4_dist")

    return {
        "H1": (h1_l2 - h1_l1) * 100.0,
        "H2": (h2_l3a - h2_l2) * 100.0,
        "H3": (h3_l3b - h3_l3a) * 100.0,
        "H4": (h4_l4 - h4_l3b) * 100.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="paper/results", help="input directory with JSON results")
    parser.add_argument("--model", default="gpt-oss_20b", help="model name in filename (safe model name)")
    parser.add_argument("--output-prefix", default="synth_seed_summary", help="output prefix")
    parser.add_argument("--plot", action="store_true", help="save effect plot")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    files = sorted(input_dir.glob(f"paper_result_{args.model}_seed*.json"))

    by_seed = {}
    for path in files:
        m = SEED_RE.search(path.name)
        if not m:
            continue
        seed = int(m.group("seed"))
        with open(path, "r", encoding="utf-8") as f:
            all_results = json.load(f)
        by_seed[seed] = {
            "path": str(path),
            "effects": compute_effects(all_results),
        }

    if not by_seed:
        raise SystemExit("no matching result files found")

    seeds = sorted(by_seed.keys())
    effects_by_metric = {k: [] for k in ["H1", "H2", "H3", "H4"]}
    for seed in seeds:
        for k, v in by_seed[seed]["effects"].items():
            effects_by_metric[k].append(v)

    summary = {"seeds": seeds, "per_seed": by_seed, "summary": {}}
    for k, values in effects_by_metric.items():
        mean, std = mean_std(values)
        ci_low, ci_high = bootstrap_ci(values)
        summary["summary"][k] = {
            "mean": mean,
            "std": std,
            "ci_low": ci_low,
            "ci_high": ci_high,
        }

    output_prefix = Path(args.output_prefix)
    if output_prefix.suffix:
        output_prefix = output_prefix.with_suffix("")

    out_json = input_dir / f"{output_prefix.name}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    out_md = input_dir / f"{output_prefix.name}.md"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("# Synthetic Scene Seed Summary (gpt-oss:20b)\n\n")
        f.write("## Per-seed effects (%p)\n\n")
        f.write("| Seed | H1 | H2 | H3 | H4 |\n")
        f.write("|------|----|----|----|----|\n")
        for seed in seeds:
            eff = by_seed[seed]["effects"]
            f.write(f"| {seed} | {eff['H1']:+.1f} | {eff['H2']:+.1f} | {eff['H3']:+.1f} | {eff['H4']:+.1f} |\n")
        f.write("\n## Mean/Std/95% CI (%p)\n\n")
        f.write("| Metric | Mean | Std | 95% CI |\n")
        f.write("|--------|------|-----|--------|\n")
        for k in ["H1", "H2", "H3", "H4"]:
            s = summary["summary"][k]
            f.write(f"| {k} | {s['mean']:+.1f} | {s['std']:.1f} | [{s['ci_low']:+.1f}, {s['ci_high']:+.1f}] |\n")

    if args.plot:
        labels = ["H1", "H2", "H3", "H4"]
        means = [summary["summary"][k]["mean"] for k in labels]
        cis = [summary["summary"][k]["ci_high"] - summary["summary"][k]["mean"] for k in labels]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(labels, means, yerr=cis, capsize=5, color=["#4C78A8", "#F58518", "#54A24B", "#B279A2"])
        ax.axhline(0, color="#666666", linewidth=0.8)
        ax.set_ylabel("Effect size (%p)")
        ax.set_title("Synthetic Scene Effects (mean ± 95% CI)")
        fig.tight_layout()
        fig_path = input_dir / f"{output_prefix.name}.png"
        fig.savefig(fig_path, dpi=200)

    print(f"Wrote {out_json}")
    print(f"Wrote {out_md}")
    if args.plot:
        print(f"Wrote {input_dir / f'{output_prefix.name}.png'}")


if __name__ == "__main__":
    main()
