import argparse
import json
import math
import random
import re
from pathlib import Path

from experiment_paper import (
    create_scene_small,
    create_scene_medium,
    create_scene_large,
    load_gis_scene,
)

SEED_RE = re.compile(r"paper_result_(?P<model>.+)_seed(?P<seed>\d+)_")


def direction_from_vector(dx: float, dy: float) -> str:
    if abs(dx) < 5 and abs(dy) < 5:
        return "SAME"

    angle = math.degrees(math.atan2(dy, dx))
    if -22.5 <= angle < 22.5:
        return "E"
    if 22.5 <= angle < 67.5:
        return "NE"
    if 67.5 <= angle < 112.5:
        return "N"
    if 112.5 <= angle < 157.5:
        return "NW"
    if angle >= 157.5 or angle < -157.5:
        return "W"
    if -157.5 <= angle < -112.5:
        return "SW"
    if -112.5 <= angle < -67.5:
        return "S"
    return "SE"


def boundary_direction(from_obj, to_obj) -> str:
    dx = to_obj.x - from_obj.x
    dy = to_obj.y - from_obj.y
    half_w = (from_obj.width / 2.0) + (to_obj.width / 2.0)
    half_d = (from_obj.depth / 2.0) + (to_obj.depth / 2.0)

    if abs(dx) <= half_w:
        dx_edge = 0.0
    else:
        dx_edge = math.copysign(abs(dx) - half_w, dx)

    if abs(dy) <= half_d:
        dy_edge = 0.0
    else:
        dy_edge = math.copysign(abs(dy) - half_d, dy)

    return direction_from_vector(dx_edge, dy_edge)


def centroid_direction(from_obj, to_obj) -> str:
    return direction_from_vector(to_obj.x - from_obj.x, to_obj.y - from_obj.y)


def extract_from_to(question: str):
    match = re.search(r"direction from (OBJ_\d+) to (OBJ_\d+)", question)
    if not match:
        return None, None
    return match.group(1), match.group(2)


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


def load_scenes():
    scenes = [create_scene_small(), create_scene_medium(), create_scene_large()]
    return {s.name: s for s in scenes}


def analyze_file(path: Path, scenes: dict):
    with open(path, "r", encoding="utf-8") as f:
        all_results = json.load(f)

    mismatch_total = 0
    total = 0

    stats = {
        "match": {"l2_correct": 0, "l2_total": 0, "l3a_correct": 0, "l3a_total": 0},
        "mismatch": {"l2_correct": 0, "l2_total": 0, "l3a_correct": 0, "l3a_total": 0},
    }

    for scene_name, scene_results in all_results.items():
        scene = scenes.get(scene_name)
        if not scene:
            continue
        obj_map = {o.id: o for o in scene.objects}

        l2_details = [d for d in scene_results.get("L2_hard", {}).get("details", [])
                      if d.get("hypothesis") == "H2"]
        l3a_details = {d.get("id"): d for d in scene_results.get("L3a_hard", {}).get("details", [])
                       if d.get("hypothesis") == "H2"}

        for d in l2_details:
            from_id, to_id = extract_from_to(d.get("question", ""))
            if not from_id or not to_id:
                continue
            from_obj = obj_map.get(from_id)
            to_obj = obj_map.get(to_id)
            if not from_obj or not to_obj:
                continue

            cen_dir = centroid_direction(from_obj, to_obj)
            bnd_dir = boundary_direction(from_obj, to_obj)
            is_mismatch = (cen_dir != bnd_dir) and (bnd_dir != "SAME")
            bucket = "mismatch" if is_mismatch else "match"

            total += 1
            if is_mismatch:
                mismatch_total += 1

            stats[bucket]["l2_total"] += 1
            if d.get("correct"):
                stats[bucket]["l2_correct"] += 1

            l3a = l3a_details.get(d.get("id"))
            if l3a:
                stats[bucket]["l3a_total"] += 1
                if l3a.get("correct"):
                    stats[bucket]["l3a_correct"] += 1

    mismatch_rate = (mismatch_total / total) if total > 0 else 0.0

    def acc(bucket, key):
        if stats[bucket][f"{key}_total"] == 0:
            return 0.0
        return stats[bucket][f"{key}_correct"] / stats[bucket][f"{key}_total"]

    out = {
        "mismatch_rate": mismatch_rate,
        "match": {
            "l2_acc": acc("match", "l2"),
            "l3a_acc": acc("match", "l3a"),
        },
        "mismatch": {
            "l2_acc": acc("mismatch", "l2"),
            "l3a_acc": acc("mismatch", "l3a"),
        }
    }
    out["match"]["effect"] = (out["match"]["l3a_acc"] - out["match"]["l2_acc"]) * 100.0
    out["mismatch"]["effect"] = (out["mismatch"]["l3a_acc"] - out["mismatch"]["l2_acc"]) * 100.0
    if total == 0:
        return None
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="paper/results", help="input directory with JSON results")
    parser.add_argument("--model", default="gpt-oss_20b", help="model name in filename (safe model name)")
    parser.add_argument("--output-prefix", default="h2_boundary_summary", help="output prefix")
    parser.add_argument("--gis", action="store_true", help="analyze GIS scene (Daejeon City Hall)")
    parser.add_argument("--gis-path", type=str, default="paper/gis/daejeon_cityhall_scene.json", help="GIS scene JSON path")
    parser.add_argument("--gis-max-objects", type=int, default=12, help="max objects for GIS scene")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    files = sorted(input_dir.glob(f"paper_result_{args.model}_seed*.json"))
    if not files:
        raise SystemExit("no matching result files found")

    scenes = None
    if not args.gis:
        scenes = load_scenes()
    per_seed = {}
    for path in files:
        m = SEED_RE.search(path.name)
        if not m:
            continue
        seed = int(m.group("seed"))
        if args.gis:
            gis_scene = load_gis_scene(args.gis_path, seed=seed, max_objects=args.gis_max_objects)
            seed_scenes = {gis_scene.name: gis_scene}
            result = analyze_file(path, seed_scenes)
        else:
            result = analyze_file(path, scenes)
        if result is None:
            continue
        per_seed[seed] = result

    seeds = sorted(per_seed.keys())
    if not seeds:
        raise SystemExit("no matching scenes found in result files")
    mismatch_vals = [per_seed[s]["mismatch_rate"] for s in seeds]
    match_eff = [per_seed[s]["match"]["effect"] for s in seeds]
    mismatch_eff = [per_seed[s]["mismatch"]["effect"] for s in seeds]

    summary = {
        "seeds": seeds,
        "per_seed": per_seed,
        "summary": {
            "mismatch_rate": {
                "mean": mean_std(mismatch_vals)[0],
                "std": mean_std(mismatch_vals)[1],
                "ci_low": bootstrap_ci(mismatch_vals)[0],
                "ci_high": bootstrap_ci(mismatch_vals)[1],
            },
            "effect_match": {
                "mean": mean_std(match_eff)[0],
                "std": mean_std(match_eff)[1],
                "ci_low": bootstrap_ci(match_eff)[0],
                "ci_high": bootstrap_ci(match_eff)[1],
            },
            "effect_mismatch": {
                "mean": mean_std(mismatch_eff)[0],
                "std": mean_std(mismatch_eff)[1],
                "ci_low": bootstrap_ci(mismatch_eff)[0],
                "ci_high": bootstrap_ci(mismatch_eff)[1],
            },
        },
    }

    out_json = input_dir / f"{args.output_prefix}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    out_md = input_dir / f"{args.output_prefix}.md"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("# H2 Boundary vs Centroid Summary\n\n")
        f.write("| Seed | Mismatch rate | Effect (match) | Effect (mismatch) |\n")
        f.write("|------|---------------|----------------|-------------------|\n")
        for seed in seeds:
            s = per_seed[seed]
            f.write(
                f"| {seed} | {s['mismatch_rate']*100:.1f}% | "
                f"{s['match']['effect']:+.1f}%p | {s['mismatch']['effect']:+.1f}%p |\n"
            )

        f.write("\n## Mean/Std/95% CI\n\n")
        f.write("| Metric | Mean | Std | 95% CI |\n")
        f.write("|--------|------|-----|--------|\n")
        m = summary["summary"]["mismatch_rate"]
        f.write(f"| Mismatch rate | {m['mean']*100:.1f}% | {m['std']*100:.1f}% | [{m['ci_low']*100:.1f}%, {m['ci_high']*100:.1f}%] |\n")
        em = summary["summary"]["effect_match"]
        f.write(f"| Effect (match) | {em['mean']:+.1f}%p | {em['std']:.1f} | [{em['ci_low']:+.1f}, {em['ci_high']:+.1f}] |\n")
        ems = summary["summary"]["effect_mismatch"]
        f.write(f"| Effect (mismatch) | {ems['mean']:+.1f}%p | {ems['std']:.1f} | [{ems['ci_low']:+.1f}, {ems['ci_high']:+.1f}] |\n")

    print(f"Wrote {out_json}")
    print(f"Wrote {out_md}")


if __name__ == "__main__":
    main()
