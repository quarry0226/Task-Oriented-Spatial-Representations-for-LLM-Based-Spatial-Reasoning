"""
Summarize GIS experiment results (seed repeats) and error patterns.

Outputs:
- paper/results/gis_summary_seed5.json
- paper/results/gis_summary_seed5.md
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import mean, pstdev
from typing import Dict, List, Optional, Tuple


DEFAULT_RESULT_DIR = Path("paper/results")
DEFAULT_OUTPUT_PREFIX = "gis_summary_seed5"


LEVELS = [
    "L1_hard",
    "L2_hard",
    "L3a_hard",
    "L3b_hard",
    "L3a_rspec",
    "L3b_rspec",
    "L3b_dist",
    "L4_dist",
    "L2_lenmatch_hard",
    "L2_sem_only_h2",
    "L3a_rel_only_h2",
]

PAIR_KEYS = [
    ("H1_L1_to_L2", "L1_hard", "L2_hard"),
    ("H2_L2_to_L3a", "L2_hard", "L3a_hard"),
    ("H3_L3a_to_L3b", "L3a_rspec", "L3b_rspec"),
    ("H4_L3b_to_L4", "L3b_dist", "L4_dist"),
    ("Len_L2_to_L2len", "L2_hard", "L2_lenmatch_hard"),
    ("H2_sem_to_rel_only", "L2_sem_only_h2", "L3a_rel_only_h2"),
]


def find_gis_scene_key(data: Dict) -> Optional[str]:
    for key in data.keys():
        if isinstance(key, str) and key.startswith("GIS_"):
            return key
    return None


def load_gis_results(result_dir: Path) -> List[Tuple[str, int, Path, Dict]]:
    latest: Dict[Tuple[str, int], Tuple[Path, Dict, float]] = {}
    pattern = re.compile(r"paper_result_(.+?)_seed(\d+)_")
    for path in result_dir.glob("paper_result_*_seed*.json"):
        match = pattern.search(path.name)
        if not match:
            continue
        model_key = match.group(1)
        seed = int(match.group(2))
        data = json.loads(path.read_text(encoding="utf-8"))
        scene_key = find_gis_scene_key(data)
        if not scene_key:
            continue
        mtime = path.stat().st_mtime
        key = (model_key, seed)
        current = latest.get(key)
        if current is None or mtime > current[2]:
            latest[key] = (path, data, mtime)
    files = [(model, seed, entry[0], entry[1]) for (model, seed), entry in latest.items()]
    return sorted(files, key=lambda x: (x[0], x[1]))


def accuracy(stats: Dict) -> float:
    total = stats.get("total", 0)
    correct = stats.get("correct", 0)
    return (correct / total * 100.0) if total else 0.0


def summarize_levels(entries: List[Dict], level: str) -> Optional[Dict]:
    accs = []
    for scene in entries:
        if level not in scene:
            continue
        accs.append(accuracy(scene[level]))
    if not accs:
        return None
    return {"mean": mean(accs), "std": pstdev(accs), "n": len(accs)}


def summarize_pairs(entries: List[Dict], level_a: str, level_b: str) -> Optional[Dict]:
    effects = []
    for scene in entries:
        if level_a not in scene or level_b not in scene:
            continue
        effects.append(accuracy(scene[level_b]) - accuracy(scene[level_a]))
    if not effects:
        return None
    return {"mean": mean(effects), "std": pstdev(effects), "n": len(effects)}


def categorize_direction_error(detail: Dict) -> str:
    extracted = detail.get("eval", {}).get("extracted")
    if extracted is None:
        return "no_direction"
    return "direction_mismatch"


def categorize_object_error(detail: Dict) -> str:
    eval_info = detail.get("eval", {})
    extracted = eval_info.get("extracted")
    expected = eval_info.get("expected") or []
    if extracted is None:
        return "missing_answer"
    if isinstance(expected, list) and extracted not in expected:
        return "wrong_object"
    return "other"


def summarize_error_patterns(entries: List[Dict], level: str, hypothesis: Optional[str] = None) -> Dict[str, Dict]:
    counts: Dict[str, int] = {}
    total_errors = 0
    total_questions = 0

    for scene in entries:
        if level not in scene:
            continue
        details = scene[level].get("details", [])
        for detail in details:
            if hypothesis and detail.get("hypothesis") != hypothesis:
                continue
            total_questions += 1
            if detail.get("correct"):
                continue
            total_errors += 1
            q_type = detail.get("type", "")
            if "direction" in q_type:
                key = categorize_direction_error(detail)
            else:
                key = categorize_object_error(detail)
            counts[key] = counts.get(key, 0) + 1

    ratios = {}
    for k, v in counts.items():
        ratios[k] = v / total_errors if total_errors else 0.0

    return {
        "total_questions": total_questions,
        "total_errors": total_errors,
        "counts": counts,
        "ratios": ratios,
    }


def to_md_table(rows: List[List[str]]) -> str:
    if not rows:
        return ""
    header = rows[0]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    for row in rows[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Summarize GIS experiment results")
    parser.add_argument("--input-dir", type=str, default=str(DEFAULT_RESULT_DIR), help="input directory with result JSONs")
    parser.add_argument("--output-prefix", type=str, default=DEFAULT_OUTPUT_PREFIX, help="output file prefix")
    args = parser.parse_args()

    result_dir = Path(args.input_dir)
    results = load_gis_results(result_dir)
    grouped: Dict[str, List[Dict]] = {}
    seeds_by_model: Dict[str, List[int]] = {}

    for model_key, seed, _, data in results:
        scene_key = find_gis_scene_key(data)
        if not scene_key:
            continue
        grouped.setdefault(model_key, []).append(data[scene_key])
        seeds_by_model.setdefault(model_key, []).append(seed)

    summary = {}
    for model_key, entries in grouped.items():
        model_summary = {
            "seeds": sorted(seeds_by_model.get(model_key, [])),
            "levels": {},
            "pairs": {},
            "errors": {},
        }
        for level in LEVELS:
            stats = summarize_levels(entries, level)
            if stats:
                model_summary["levels"][level] = stats
        for key, level_a, level_b in PAIR_KEYS:
            stats = summarize_pairs(entries, level_a, level_b)
            if stats:
                model_summary["pairs"][key] = stats

        # Error patterns
        model_summary["errors"]["H2_rel"] = summarize_error_patterns(entries, "L3a_hard", hypothesis="H2")
        model_summary["errors"]["H3_rules"] = summarize_error_patterns(entries, "L3b_rspec", hypothesis="H3")
        model_summary["errors"]["H4_dist"] = summarize_error_patterns(entries, "L4_dist")

        summary[model_key] = model_summary

    out_json = result_dir / f"{args.output_prefix}.json"
    out_md = result_dir / f"{args.output_prefix}.md"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown summary
    title = args.output_prefix.replace("_", " ")
    md_lines = [f"# GIS Seed-5 Summary ({title})"]

    # Pair effects table
    rows = [["Model", "H1 L1->L2", "H2 L2->L3a", "H3 L3a->L3b", "H4 L3b->L4"]]
    for model_key, model_summary in summary.items():
        pairs = model_summary.get("pairs", {})
        def fmt(key: str) -> str:
            s = pairs.get(key)
            if not s:
                return "-"
            return f"{s['mean']:+.1f}+/-{s['std']:.1f}"
        rows.append([
            model_key,
            fmt("H1_L1_to_L2"),
            fmt("H2_L2_to_L3a"),
            fmt("H3_L3a_to_L3b"),
            fmt("H4_L3b_to_L4"),
        ])
    md_lines.append("\n## Pair Effects (mean+/-std, %p)")
    md_lines.append(to_md_table(rows))

    # Error patterns
    md_lines.append("\n## Error Patterns (Incorrect Only)")
    for model_key, model_summary in summary.items():
        md_lines.append(f"\n### {model_key}")
        for key, title in [
            ("H2_rel", "H2 relation (L3a_hard, H2 only)"),
            ("H3_rules", "H3 rules (L3b_rspec, H3 only)"),
            ("H4_dist", "H4 distance (L4_dist)"),
        ]:
            err = model_summary["errors"].get(key, {})
            counts = err.get("counts", {})
            total = err.get("total_errors", 0)
            row = [["Type", "Count", "Rate"]]
            for k, v in counts.items():
                rate = (v / total * 100) if total else 0.0
                row.append([k, str(v), f"{rate:.1f}%"])
            md_lines.append(f"\n- {title} (errors: {total})")
            if len(row) > 1:
                md_lines.append(to_md_table(row))
            else:
                md_lines.append("  - no errors recorded")

    out_md.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Saved {out_json}")
    print(f"Saved {out_md}")


if __name__ == "__main__":
    main()
