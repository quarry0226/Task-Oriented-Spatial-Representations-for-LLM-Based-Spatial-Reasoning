import argparse
import json
import math
import random
import re
from pathlib import Path


SEED_RE = re.compile(r"paper_result_(?P<model>.+)_seed(?P<seed>\d+)_")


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


def compute_transition(all_results):
    b = 0
    c = 0
    n = 0

    for scene_results in all_results.values():
        l2 = scene_results.get("L2_hard", {})
        l3a = scene_results.get("L3a_hard", {})
        map_l2 = {}
        for d in l2.get("details", []):
            if d.get("hypothesis") != "H2":
                continue
            map_l2[d.get("id")] = bool(d.get("correct"))

        for d in l3a.get("details", []):
            if d.get("hypothesis") != "H2":
                continue
            qid = d.get("id")
            if qid not in map_l2:
                continue
            a_correct = map_l2[qid]
            b_correct = bool(d.get("correct"))
            n += 1
            if a_correct and not b_correct:
                b += 1
            elif (not a_correct) and b_correct:
                c += 1

    p_ci = (b / n) if n > 0 else 0.0
    p_flip = (b / (b + c)) if (b + c) > 0 else 0.0
    return {"n": n, "b": b, "c": c, "p_ci": p_ci, "p_flip": p_flip}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="paper/results", help="input directory with JSON results")
    parser.add_argument("--model", default="gpt-oss_20b", help="model name in filename (safe model name)")
    parser.add_argument("--output-prefix", default="h2_transition_summary", help="output prefix")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    files = sorted(input_dir.glob(f"paper_result_{args.model}_seed*.json"))

    per_seed = {}
    for path in files:
        m = SEED_RE.search(path.name)
        if not m:
            continue
        seed = int(m.group("seed"))
        with open(path, "r", encoding="utf-8") as f:
            all_results = json.load(f)
        per_seed[seed] = {"path": str(path), **compute_transition(all_results)}

    if not per_seed:
        raise SystemExit("no matching result files found")

    seeds = sorted(per_seed.keys())
    p_ci_vals = [per_seed[s]["p_ci"] for s in seeds]
    p_flip_vals = [per_seed[s]["p_flip"] for s in seeds]

    mean_ci, std_ci = mean_std(p_ci_vals)
    mean_flip, std_flip = mean_std(p_flip_vals)
    ci_low, ci_high = bootstrap_ci(p_ci_vals)
    flip_low, flip_high = bootstrap_ci(p_flip_vals)

    summary = {
        "seeds": seeds,
        "per_seed": per_seed,
        "summary": {
            "p_correct_to_incorrect": {
                "mean": mean_ci,
                "std": std_ci,
                "ci_low": ci_low,
                "ci_high": ci_high,
            },
            "p_correct_to_incorrect_given_flip": {
                "mean": mean_flip,
                "std": std_flip,
                "ci_low": flip_low,
                "ci_high": flip_high,
            },
        },
    }

    output_prefix = Path(args.output_prefix)
    if output_prefix.suffix:
        output_prefix = output_prefix.with_suffix("")

    out_json = input_dir / f"{output_prefix.name}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    out_md = input_dir / f"{output_prefix.name}.md"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("# H2 Transition Summary (L2 -> L3a)\n\n")
        f.write("## Per-seed transitions\n\n")
        f.write("| Seed | n | b (C->I) | c (I->C) | P(C->I) | P(C->I | flip) |\n")
        f.write("|------|---|----------|----------|---------|-----------------|\n")
        for seed in seeds:
            s = per_seed[seed]
            f.write(
                f"| {seed} | {s['n']} | {s['b']} | {s['c']} | "
                f"{s['p_ci']*100:.1f}% | {s['p_flip']*100:.1f}% |\n"
            )
        f.write("\n## Mean/Std/95% CI\n\n")
        f.write("| Metric | Mean | Std | 95% CI |\n")
        f.write("|--------|------|-----|--------|\n")
        s1 = summary["summary"]["p_correct_to_incorrect"]
        s2 = summary["summary"]["p_correct_to_incorrect_given_flip"]
        f.write(
            f"| P(C->I) | {s1['mean']*100:.1f}% | {s1['std']*100:.1f}% | "
            f"[{s1['ci_low']*100:.1f}%, {s1['ci_high']*100:.1f}%] |\n"
        )
        f.write(
            f"| P(C->I | flip) | {s2['mean']*100:.1f}% | {s2['std']*100:.1f}% | "
            f"[{s2['ci_low']*100:.1f}%, {s2['ci_high']*100:.1f}%] |\n"
        )

    print(f"Wrote {out_json}")
    print(f"Wrote {out_md}")


if __name__ == "__main__":
    main()
