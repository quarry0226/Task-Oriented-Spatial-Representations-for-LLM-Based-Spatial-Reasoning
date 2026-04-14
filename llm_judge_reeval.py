"""
E8: LLM-as-Judge Parsing Re-evaluation

기존 결과 JSON에서 format_ok=False인 응답을 추출하여
LLM(GPT-5.2)으로 재판정합니다.

regex 파싱 실패가 실제 추론 실패인지 형식 불일치인지를 구분합니다.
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
import time
import requests
from pathlib import Path
from datetime import datetime


OLLAMA_URL = "http://localhost:11434/api/generate"
JUDGE_MODEL = "gemma3:27b"


def call_judge(question: str, response: str, expected: str) -> dict:
    """LLM-as-Judge: 응답이 올바른 답을 포함하는지 판정 (Ollama)"""
    prompt = f"""You are evaluating whether a spatial reasoning response contains the correct answer.

Question: {question}
Expected answer: {expected}
Model response: {response}

Does the response contain or imply the correct answer "{expected}"?
Consider the answer correct even if the format is non-standard, as long as the reasoning leads to the right answer.

Reply with exactly one word: CORRECT or INCORRECT"""

    for attempt in range(3):
        try:
            resp = requests.post(
                OLLAMA_URL,
                json={
                    "model": JUDGE_MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.0, "num_predict": 10},
                },
                timeout=60,
            )
            if resp.status_code == 200:
                text = resp.json().get("response", "").strip().upper()
                # "CORRECT" in "INCORRECT" == True 방지
                verdict = text.strip().startswith("CORRECT") and not text.strip().startswith("INCORRECT")
                return {"judge_verdict": verdict, "judge_raw": text}
        except Exception:
            pass
        time.sleep(1)
    return {"judge_verdict": None, "judge_raw": "API_ERROR"}


def extract_failed_items(results_dir: str):
    """기존 결과에서 format_ok=False 아이템 추출"""
    items = []
    for json_file in Path(results_dir).rglob("paper_result_*.json"):
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue

        model_name = json_file.stem
        for scene_name, scene_data in data.items():
            for level_name, level_data in scene_data.items():
                if not isinstance(level_data, dict) or "details" not in level_data:
                    continue
                for detail in level_data["details"]:
                    if not detail.get("format_ok", True) and detail.get("response") and not detail.get("correct", False):
                        expected = ""
                        ev = detail.get("eval", {})
                        if ev.get("expected"):
                            exp = ev["expected"]
                            if isinstance(exp, list):
                                expected = exp[0] if exp else ""
                            else:
                                expected = str(exp)
                        if not expected and detail.get("correct_direction"):
                            expected = detail["correct_direction"]

                        items.append({
                            "source_file": str(json_file.name),
                            "scene": scene_name,
                            "level": level_name,
                            "item_id": detail.get("id", "?"),
                            "question": detail.get("question", ""),
                            "response": detail.get("response", ""),
                            "expected": expected,
                            "regex_correct": detail.get("correct", False),
                            "type": detail.get("type", ""),
                            "model": model_name,
                        })
    return items


def run_e8(results_dir: str = "experiments/results", output_dir: str = "experiments/results",
           max_items: int = 200):
    print("Extracting format_ok=False items...")
    items = extract_failed_items(results_dir)
    print(f"Found {len(items)} parse-failed items")

    if not items:
        print("No items to re-evaluate.")
        return

    # Limit to avoid excessive API calls
    if len(items) > max_items:
        print(f"Limiting to {max_items} items")
        items = items[:max_items]

    # Group by model for reporting
    model_stats = {}

    for i, item in enumerate(items):
        if not item["expected"]:
            item["judge_verdict"] = None
            item["judge_raw"] = "NO_EXPECTED"
            continue

        print(f"  [{i+1}/{len(items)}] {item['item_id']} ({item['type']}): ", end="", flush=True)
        result = call_judge(item["question"], item["response"], item["expected"])
        item.update(result)
        print(f"regex={item['regex_correct']}, judge={result['judge_verdict']}")
        time.sleep(0.2)

        model_key = item["source_file"].split("_seed")[0] if "_seed" in item["source_file"] else item["source_file"]
        if model_key not in model_stats:
            model_stats[model_key] = {"total": 0, "regex_correct": 0, "judge_correct": 0, "upgraded": 0}
        model_stats[model_key]["total"] += 1
        if item["regex_correct"]:
            model_stats[model_key]["regex_correct"] += 1
        if result["judge_verdict"]:
            model_stats[model_key]["judge_correct"] += 1
        if not item["regex_correct"] and result["judge_verdict"]:
            model_stats[model_key]["upgraded"] += 1

    # Save
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    outfile = os.path.join(output_dir, f"e8_llm_judge_{ts}.json")
    with open(outfile, "w", encoding="utf-8") as f:
        json.dump({
            "judge_model": JUDGE_MODEL,
            "total_items": len(items),
            "model_stats": model_stats,
            "items": items,
        }, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {outfile}")

    # Summary
    print("\n" + "=" * 70)
    print("E8 SUMMARY: Regex vs LLM-as-Judge")
    print("=" * 70)
    for model_key, stats in model_stats.items():
        total = stats["total"]
        upgraded = stats["upgraded"]
        judge_corr = stats["judge_correct"]
        print(f"\n  {model_key}:")
        print(f"    Parse-failed items: {total}")
        print(f"    Judge says correct:  {judge_corr} ({judge_corr/total*100:.1f}% of failures)")
        print(f"    Upgraded (regex wrong → judge correct): {upgraded}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="E8: LLM-as-Judge Re-evaluation")
    parser.add_argument("--results-dir", default="experiments/results")
    parser.add_argument("--output-dir", default="experiments/results")
    parser.add_argument("--max-items", type=int, default=200)
    parser.add_argument("--judge-model", default="gpt-5.2")
    args = parser.parse_args()

    JUDGE_MODEL = args.judge_model
    run_e8(results_dir=args.results_dir, output_dir=args.output_dir, max_items=args.max_items)
