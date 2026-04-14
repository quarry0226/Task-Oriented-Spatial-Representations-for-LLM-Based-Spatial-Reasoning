"""
E7: Quantization Ablation — qwen3:8b Q4 vs Q8

H2(좌표 기반 방향)와 H4(거리 계산) 서브셋에서
양자화 수준이 numerical vulnerability에 미치는 영향을 측정.
"""
import sys, os, json, random, time
sys.path.insert(0, os.path.dirname(__file__))
sys.stdout.reconfigure(encoding="utf-8")
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
except ImportError:
    pass

from datetime import datetime
from pathlib import Path
import experiment_paper as ep

SEEDS = [42, 43, 44, 45, 46]
MODELS = ["qwen3:8b", "qwen3:8b-q8_0"]
OUTPUT_DIR = "experiments/results"

ep.MODEL_PROVIDER = "ollama"
scenes = [ep.create_scene_small()]  # Small 씬만 (subset)

all_results = {}

for model in MODELS:
    ep.MODEL = model
    print(f"\n{'='*60}")
    print(f"  MODEL: {model}")
    print(f"{'='*60}")

    model_runs = []
    for seed in SEEDS:
        rng = random.Random(seed)
        random.seed(seed)
        scene = scenes[0]

        hard_q = ep.generate_hard_questions(scene, rng, h2_count=25)
        h2_q = [q for q in hard_q if q.get("hypothesis") == "H2"]
        dist_q = ep.generate_distance_questions(scene, 34, rng)

        seed_data = {"seed": seed}

        # H2: L2 vs L3a
        print(f"  seed={seed} | H2 L2: ", end="", flush=True)
        r_l2 = ep.run_level_test(scene, "L2", ep.format_level2, h2_q)
        l2a = r_l2["correct"] / r_l2["total"] * 100 if r_l2["total"] else 0
        print(f"{l2a:.1f}%")

        print(f"  seed={seed} | H2 L3a: ", end="", flush=True)
        r_l3 = ep.run_level_test(scene, "L3a", ep.format_level3a, h2_q, include_question_context=True)
        l3a = r_l3["correct"] / r_l3["total"] * 100 if r_l3["total"] else 0
        print(f"{l3a:.1f}%")

        seed_data["H2_L2"] = l2a
        seed_data["H2_L3a"] = l3a
        seed_data["H2_effect"] = l3a - l2a

        # H4: L3b vs L4
        print(f"  seed={seed} | H4 L3b: ", end="", flush=True)
        r_l3b = ep.run_level_test(scene, "L3b_dist", ep.format_level3b, dist_q, True)
        l3b = r_l3b["correct"] / r_l3b["total"] * 100 if r_l3b["total"] else 0
        print(f"{l3b:.1f}%")

        print(f"  seed={seed} | H4 L4: ", end="", flush=True)
        r_l4 = ep.run_level_test(scene, "L4_dist", ep.format_level4, dist_q, True, include_distance_context=True)
        l4a = r_l4["correct"] / r_l4["total"] * 100 if r_l4["total"] else 0
        print(f"{l4a:.1f}%")

        seed_data["H4_L3b"] = l3b
        seed_data["H4_L4"] = l4a
        seed_data["H4_effect"] = l4a - l3b

        model_runs.append(seed_data)

    all_results[model] = model_runs

# Save
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
outfile = os.path.join(OUTPUT_DIR, f"e7_quantization_{ts}.json")
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
with open(outfile, "w", encoding="utf-8") as f:
    json.dump(all_results, f, ensure_ascii=False, indent=2)
print(f"\nSaved: {outfile}")

# Summary
print(f"\n{'='*60}")
print("  E7 SUMMARY: Q4 vs Q8 (qwen3:8b, Small scene)")
print(f"{'='*60}")
for model in MODELS:
    runs = all_results[model]
    h2_effs = [r["H2_effect"] for r in runs]
    h4_effs = [r["H4_effect"] for r in runs]
    h2_l2 = [r["H2_L2"] for r in runs]
    h4_l3b = [r["H4_L3b"] for r in runs]
    h4_l4 = [r["H4_L4"] for r in runs]
    print(f"\n  {model}:")
    print(f"    H2: L2={sum(h2_l2)/len(h2_l2):.1f}%, effect={sum(h2_effs)/len(h2_effs):+.1f}%p")
    print(f"    H4: L3b={sum(h4_l3b)/len(h4_l3b):.1f}%, L4={sum(h4_l4)/len(h4_l4):.1f}%, effect={sum(h4_effs)/len(h4_effs):+.1f}%p")
