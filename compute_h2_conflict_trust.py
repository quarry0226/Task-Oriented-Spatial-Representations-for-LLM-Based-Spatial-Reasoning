import argparse
import json
import math
import random
import re
from pathlib import Path

SEED_RE = re.compile(r"h2_conflict_(?P<model>.+)_seed(?P<seed>\d+)_")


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


def analyze_file(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        all_results = json.load(f)

    total = 0
    l2_correct = 0
    l3a_correct = 0
    l3a_wrong = 0

    for scene_results in all_results.values():
        l2 = scene_results.get("L2_h2_conflict", {})
        l3a = scene_results.get("L3a_h2_conflict", {})
        l2_map = {d.get("id"): d for d in l2.get("details", [])}

        for d in l3a.get("details", []):
            qid = d.get("id")
            wrong_dir = d.get("wrong_direction")
            extracted = d.get("eval", {}).get("extracted")
            if not qid or wrong_dir is None:
                continue
            total += 1
            if extracted == wrong_dir:
                l3a_wrong += 1
            if d.get("correct"):
                l3a_correct += 1

            l2_d = l2_map.get(qid)
            if l2_d and l2_d.get("correct"):
                l2_correct += 1

    l2_acc = l2_correct / total if total else 0.0
    l3a_acc = l3a_correct / total if total else 0.0
    wrong_rate = l3a_wrong / total if total else 0.0
    return {
        "n": total,
        "l2_acc": l2_acc,
        "l3a_acc": l3a_acc,
        "wrong_rate": wrong_rate,
        "effect": (l3a_acc - l2_acc) * 100.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="paper/results", help="input directory with JSON results")
    parser.add_argument("--model", default="gpt-oss_20b", help="model name in filename (safe model name)")
    parser.add_argument("--output-prefix", default="h2_conflict_trust", help="output prefix")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    files = sorted(input_dir.glob(f"h2_conflict_{args.model}_seed*.json"))
    if not files:
        raise SystemExit("no matching conflict result files found")

    per_seed = {}
    for path in files:
        m = SEED_RE.search(path.name)
        if not m:
            continue
        seed = int(m.group("seed"))
        per_seed[seed] = {"path": str(path), **analyze_file(path)}

    seeds = sorted(per_seed.keys())
    l2_vals = [per_seed[s]["l2_acc"] for s in seeds]
    l3a_vals = [per_seed[s]["l3a_acc"] for s in seeds]
    wrong_vals = [per_seed[s]["wrong_rate"] for s in seeds]
    effect_vals = [per_seed[s]["effect"] for s in seeds]

    summary = {
        "seeds": seeds,
        "per_seed": per_seed,
        "summary": {
            "l2_acc": {"mean": mean_std(l2_vals)[0], "std": mean_std(l2_vals)[1], "ci_low": bootstrap_ci(l2_vals)[0], "ci_high": bootstrap_ci(l2_vals)[1]},
            "l3a_acc": {"mean": mean_std(l3a_vals)[0], "std": mean_std(l3a_vals)[1], "ci_low": bootstrap_ci(l3a_vals)[0], "ci_high": bootstrap_ci(l3a_vals)[1]},
            "wrong_rate": {"mean": mean_std(wrong_vals)[0], "std": mean_std(wrong_vals)[1], "ci_low": bootstrap_ci(wrong_vals)[0], "ci_high": bootstrap_ci(wrong_vals)[1]},
            "effect": {"mean": mean_std(effect_vals)[0], "std": mean_std(effect_vals)[1], "ci_low": bootstrap_ci(effect_vals)[0], "ci_high": bootstrap_ci(effect_vals)[1]},
        },
    }

    out_json = input_dir / f"{args.output_prefix}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    out_md = input_dir / f"{args.output_prefix}.md"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("# H2 Conflict Trust Summary\n\n")
        f.write("| Seed | n | L2 acc | L3a acc | Wrong-follow rate | Effect (L3a-L2) |\n")
        f.write("|------|---|--------|---------|-------------------|----------------|\n")
        for seed in seeds:
            s = per_seed[seed]
            f.write(
                f"| {seed} | {s['n']} | {s['l2_acc']*100:.1f}% | {s['l3a_acc']*100:.1f}% | "
                f"{s['wrong_rate']*100:.1f}% | {s['effect']:+.1f}%p |\n"
            )
        f.write("\n## Mean/Std/95% CI\n\n")
        f.write("| Metric | Mean | Std | 95% CI |\n")
        f.write("|--------|------|-----|--------|\n")
        for key, label in [
            ("l2_acc", "L2 acc"),
            ("l3a_acc", "L3a acc"),
            ("wrong_rate", "Wrong-follow rate"),
            ("effect", "Effect (L3a-L2)"),
        ]:
            s = summary["summary"][key]
            factor = 100.0 if key != "effect" else 1.0
            unit = "%" if key != "effect" else "%p"
            f.write(
                f"| {label} | {s['mean']*factor:.1f}{unit} | {s['std']*factor:.1f}{unit} | "
                f"[{s['ci_low']*factor:.1f}, {s['ci_high']*factor:.1f}]{unit} |\n"
            )

    print(f"Wrote {out_json}")
    print(f"Wrote {out_md}")


if __name__ == "__main__":
    main()
