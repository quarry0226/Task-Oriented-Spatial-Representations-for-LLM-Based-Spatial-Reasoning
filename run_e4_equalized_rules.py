"""
E4: Rule Count Equalization Experiment

균등화된 rule 수(각 10개)로 H3 효과를 재측정하여,
기존 결과의 rule-count confound를 해소합니다.

비교:
  - 기존 씬 (Small:9, Medium:10, Large:12 rules)
  - 균등화 씬 (Small:10, Medium:10, Large:10 rules)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None
if load_dotenv:
    load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

sys.stdout.reconfigure(encoding="utf-8")

import json
import random
from datetime import datetime
from pathlib import Path

import experiment_paper as ep


def run_e4(
    model: str = "gpt-oss:20b",
    provider: str = "ollama",
    seeds: list = None,
    h3_per_scene: int = 35,
    output_dir: str = "experiments/results",
):
    if seeds is None:
        seeds = [42, 43, 44, 45, 46]

    ep.MODEL = model
    ep.MODEL_PROVIDER = provider

    original_scenes = ep.get_all_scenes()
    equalized_scenes = ep.get_equalized_scenes()

    all_runs = []

    for seed in seeds:
        rng_orig = random.Random(seed)
        rng_eq = random.Random(seed)
        random.seed(seed)

        seed_result = {"seed": seed, "model": model, "scenes": {}}

        for orig, eq in zip(original_scenes, equalized_scenes):
            print(f"\n  seed={seed} | {orig.name} (rules: {len(orig.rules)}) vs eq (rules: {len(eq.rules)})")

            scene_data = {}

            # Original: L3a vs L3b
            rspec_q_orig = ep.generate_rspec_constraint_questions(orig, h3_per_scene, rng_orig)
            print(f"    original L3a: ", end="", flush=True)
            r_l3a = ep.run_level_test(orig, "L3a_rspec", ep.format_level3a, rspec_q_orig, False)
            l3a_acc = r_l3a["correct"] / r_l3a["total"] * 100 if r_l3a["total"] else 0
            print(f"{l3a_acc:.1f}%")

            print(f"    original L3b: ", end="", flush=True)
            r_l3b = ep.run_level_test(orig, "L3b_rspec", ep.format_level3b, rspec_q_orig, True)
            l3b_acc = r_l3b["correct"] / r_l3b["total"] * 100 if r_l3b["total"] else 0
            print(f"{l3b_acc:.1f}%")

            scene_data["original"] = {
                "n_rules": len(orig.rules),
                "L3a_accuracy": l3a_acc,
                "L3b_accuracy": l3b_acc,
                "H3_effect": l3b_acc - l3a_acc,
                "L3a_detail": {"correct": r_l3a["correct"], "total": r_l3a["total"]},
                "L3b_detail": {"correct": r_l3b["correct"], "total": r_l3b["total"]},
            }

            # Equalized: L3a vs L3b
            rspec_q_eq = ep.generate_rspec_constraint_questions(eq, h3_per_scene, rng_eq)
            print(f"    equalized L3a: ", end="", flush=True)
            r_l3a_eq = ep.run_level_test(eq, "L3a_rspec_eq", ep.format_level3a, rspec_q_eq, False)
            l3a_eq_acc = r_l3a_eq["correct"] / r_l3a_eq["total"] * 100 if r_l3a_eq["total"] else 0
            print(f"{l3a_eq_acc:.1f}%")

            print(f"    equalized L3b: ", end="", flush=True)
            r_l3b_eq = ep.run_level_test(eq, "L3b_rspec_eq", ep.format_level3b, rspec_q_eq, True)
            l3b_eq_acc = r_l3b_eq["correct"] / r_l3b_eq["total"] * 100 if r_l3b_eq["total"] else 0
            print(f"{l3b_eq_acc:.1f}%")

            scene_data["equalized"] = {
                "n_rules": len(eq.rules),
                "L3a_accuracy": l3a_eq_acc,
                "L3b_accuracy": l3b_eq_acc,
                "H3_effect": l3b_eq_acc - l3a_eq_acc,
                "L3a_detail": {"correct": r_l3a_eq["correct"], "total": r_l3a_eq["total"]},
                "L3b_detail": {"correct": r_l3b_eq["correct"], "total": r_l3b_eq["total"]},
            }

            seed_result["scenes"][orig.name] = scene_data

        all_runs.append(seed_result)

    # Save
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_model = model.replace(":", "_")
    outfile = os.path.join(output_dir, f"e4_equalized_{safe_model}_{ts}.json")
    with open(outfile, "w", encoding="utf-8") as f:
        json.dump(all_runs, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {outfile}")

    # Summary
    print("\n" + "=" * 70)
    print("E4 SUMMARY: H3 Effect (L3b - L3a) by Scene")
    print("=" * 70)
    for scene_name in all_runs[0]["scenes"]:
        orig_effects = [r["scenes"][scene_name]["original"]["H3_effect"] for r in all_runs]
        eq_effects = [r["scenes"][scene_name]["equalized"]["H3_effect"] for r in all_runs]
        orig_rules = all_runs[0]["scenes"][scene_name]["original"]["n_rules"]
        eq_rules = all_runs[0]["scenes"][scene_name]["equalized"]["n_rules"]
        print(f"\n  {scene_name}:")
        print(f"    Original ({orig_rules} rules): H3 = {sum(orig_effects)/len(orig_effects):+.1f}%p")
        print(f"    Equalized ({eq_rules} rules): H3 = {sum(eq_effects)/len(eq_effects):+.1f}%p")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="E4: Rule Count Equalization Experiment")
    parser.add_argument("--model", default="gpt-oss:20b")
    parser.add_argument("--provider", default="ollama", choices=["ollama", "openai", "anthropic"])
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--h3-per-scene", type=int, default=35)
    parser.add_argument("--output-dir", default="experiments/results")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",")]
    run_e4(model=args.model, provider=args.provider, seeds=seeds,
           h3_per_scene=args.h3_per_scene, output_dir=args.output_dir)
