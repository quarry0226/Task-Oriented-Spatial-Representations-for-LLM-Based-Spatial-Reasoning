"""
E1: Multi-Anchor Relation Generation Experiment

세 가지 관계 생성 모드를 동일 질문셋에서 비교:
  - single:  OBJ_01 기준 단일 앵커 관계 (기존)
  - allpair: 모든 객체 쌍 관계
  - query-relevant: 질문 관련 쌍 + 앵커 관계

H2 질문만 실행하여 relation mode가 interference에 미치는 영향 측정.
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
import time
from datetime import datetime
from pathlib import Path

import experiment_paper as ep


def run_e1(
    model: str = "gpt-oss:20b",
    provider: str = "ollama",
    seeds: list = None,
    output_dir: str = "experiments/results",
):
    if seeds is None:
        seeds = [42, 43, 44, 45, 46]

    ep.MODEL = model
    ep.MODEL_PROVIDER = provider

    scenes = ep.get_all_scenes()
    modes = ["single", "allpair", "query-relevant"]

    all_runs = []

    for seed in seeds:
        rng = random.Random(seed)
        random.seed(seed)

        seed_result = {"seed": seed, "model": model, "scenes": {}}

        for scene in scenes:
            hard_questions = ep.generate_hard_questions(scene, rng, h2_count=25)
            h2_questions = [q for q in hard_questions if q.get("hypothesis") == "H2"]

            scene_data = {"n_questions": len(h2_questions), "modes": {}}

            for mode in modes:
                print(f"  seed={seed} | {scene.name} | mode={mode} | ", end="", flush=True)

                results = {
                    "correct": 0, "total": 0, "details": [],
                    "anchor_correct": 0, "anchor_total": 0,
                    "nonanchor_correct": 0, "nonanchor_total": 0,
                }

                # L2 baseline (좌표만, 관계 없음)
                l2_text = ep.format_level2(scene)

                # L3a with chosen mode
                if mode == "single":
                    l3a_text = ep.format_level3a(scene)
                elif mode == "allpair":
                    l3a_text = ep.format_level3a_allpair(scene)
                else:
                    l3a_text = None  # per-question

                for q in h2_questions:
                    # Determine if anchor-referenced
                    is_anchor = (q.get("from_id") == "OBJ_01" or q.get("to_id") == "OBJ_01")

                    # Build L3a text for query-relevant mode
                    if mode == "query-relevant":
                        from_id = q.get("from_id", "")
                        to_id = q.get("to_id", "")
                        base = ep.format_level2(scene)
                        qr_rels = ep.build_relation_lines_query_relevant(scene, from_id, to_id)
                        rel_lines = [f"REL: {r}" for r in qr_rels]
                        scene_text = "\n".join([base, "", "[Relations]", *rel_lines])
                    else:
                        scene_text = l3a_text

                    ctx_parts = []
                    if q.get("relation_facts"):
                        ctx_parts.append("\n".join(q["relation_facts"]))
                    extra = "\n".join(ctx_parts).strip()

                    prompt = ep.create_format_forced_prompt(scene_text, q["q"], q["type"], extra)
                    prompt = ep.adapt_prompt_for_model(prompt, model)

                    start = time.time()
                    response = ep.call_model(prompt)
                    elapsed = time.time() - start

                    is_correct, note, eval_det = ep.evaluate_response(response, q, False)
                    if ep.REQUEST_PAUSE_SEC > 0:
                        time.sleep(ep.REQUEST_PAUSE_SEC)

                    results["total"] += 1
                    if is_correct:
                        results["correct"] += 1

                    if is_anchor:
                        results["anchor_total"] += 1
                        if is_correct:
                            results["anchor_correct"] += 1
                    else:
                        results["nonanchor_total"] += 1
                        if is_correct:
                            results["nonanchor_correct"] += 1

                    results["details"].append({
                        "id": q.get("id"),
                        "correct": is_correct,
                        "is_anchor": is_anchor,
                        "response": response[:200],
                        "eval": eval_det,
                        "time": elapsed,
                    })

                acc = results["correct"] / results["total"] * 100 if results["total"] else 0
                anc_acc = results["anchor_correct"] / results["anchor_total"] * 100 if results["anchor_total"] else 0
                non_acc = results["nonanchor_correct"] / results["nonanchor_total"] * 100 if results["nonanchor_total"] else 0
                print(f"{acc:.1f}% (anchor:{anc_acc:.0f}%, non-anchor:{non_acc:.0f}%)")

                scene_data["modes"][mode] = {
                    "accuracy": acc,
                    "correct": results["correct"],
                    "total": results["total"],
                    "anchor_accuracy": anc_acc,
                    "anchor_n": results["anchor_total"],
                    "nonanchor_accuracy": non_acc,
                    "nonanchor_n": results["nonanchor_total"],
                    "details": results["details"],
                }

            # L2 baseline for comparison
            print(f"  seed={seed} | {scene.name} | mode=L2_baseline | ", end="", flush=True)
            l2_res = ep.run_level_test(scene, "L2_h2", ep.format_level2, h2_questions)
            l2_acc = l2_res["correct"] / l2_res["total"] * 100 if l2_res["total"] else 0
            print(f"{l2_acc:.1f}%")
            scene_data["L2_baseline"] = {
                "accuracy": l2_acc,
                "correct": l2_res["correct"],
                "total": l2_res["total"],
            }

            seed_result["scenes"][scene.name] = scene_data

        all_runs.append(seed_result)

    # Save
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_model = model.replace(":", "_")
    outfile = os.path.join(output_dir, f"e1_multianchor_{safe_model}_{ts}.json")
    with open(outfile, "w", encoding="utf-8") as f:
        json.dump(all_runs, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {outfile}")

    # Summary
    print("\n" + "=" * 70)
    print("E1 SUMMARY: H2 Accuracy by Relation Mode (mean across seeds)")
    print("=" * 70)
    for scene_name in all_runs[0]["scenes"]:
        print(f"\n  {scene_name}:")
        l2_vals = [r["scenes"][scene_name]["L2_baseline"]["accuracy"] for r in all_runs]
        print(f"    L2 baseline:    {sum(l2_vals)/len(l2_vals):.1f}%")
        for mode in modes:
            vals = [r["scenes"][scene_name]["modes"][mode]["accuracy"] for r in all_runs]
            anc_vals = [r["scenes"][scene_name]["modes"][mode]["anchor_accuracy"] for r in all_runs]
            non_vals = [r["scenes"][scene_name]["modes"][mode]["nonanchor_accuracy"] for r in all_runs]
            mean_acc = sum(vals) / len(vals)
            mean_anc = sum(anc_vals) / len(anc_vals)
            mean_non = sum(non_vals) / len(non_vals)
            effect = mean_acc - sum(l2_vals) / len(l2_vals)
            print(f"    {mode:16s}: {mean_acc:.1f}% (effect:{effect:+.1f}%p, anc:{mean_anc:.0f}%, non-anc:{mean_non:.0f}%)")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="E1: Multi-Anchor Experiment")
    parser.add_argument("--model", default="gpt-oss:20b")
    parser.add_argument("--provider", default="ollama", choices=["ollama", "openai", "anthropic"])
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--output-dir", default="experiments/results")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",")]
    run_e1(model=args.model, provider=args.provider, seeds=seeds, output_dir=args.output_dir)
