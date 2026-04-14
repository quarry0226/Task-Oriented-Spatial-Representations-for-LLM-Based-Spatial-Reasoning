# Reproducibility Package

Experiment scripts and data for reproducing all results in:

> **Task-Oriented Spatial Representations for LLM-Based Spatial Reasoning: An Empirical Framework with Multi-Layer Controls**
> (Lee et al., IEEE Access, 2026)

## Directory Structure

```
experiments/
├── experiment_paper.py             # Main experiment: scenes, prompts, models, evaluation
├── osm_scene_builder.py            # GIS scene extraction from OpenStreetMap
├── run_e1_multianchor.py           # E1: Multi-anchor relation generation (3 modes)
├── run_e4_equalized_rules.py       # E4: Rule count equalization (10 rules/scene)
├── run_e7_quantization.py          # E7: Quantization ablation (Q4 vs Q8)
├── llm_judge_reeval.py             # E8: LLM-as-Judge parsing re-evaluation
├── compute_h2_transition.py        # H2 transition analysis (L2 -> L3a flips)
├── compute_h2_conflict_trust.py    # H2 conflict-trust analysis (WFR)
├── analyze_h2_boundary.py          # H2 centroid vs boundary direction analysis
├── summarize_gis_results.py        # Aggregate GIS experiment results
├── summarize_synth_seeds.py        # Aggregate synthetic experiment results
├── run_gis_batch.ps1               # PowerShell batch runner for GIS experiments
├── .env.example                    # API key template (for commercial models)
├── gis/                            # GIS data (Daejeon, 4 regions, OSM-derived)
└── results/                        # Experiment results (JSON)
```

## Prerequisites

- Python 3.8+
- [Ollama](https://ollama.ai/) with the following models installed:
  - `gpt-oss:20b` (primary model)
  - `qwen3:8b`, `gemma3:27b`, `llama3.1:8b` (generalization models)
  - `qwen3:8b-q8_0` (for E7 quantization ablation)
- For commercial models (optional): OpenAI/Anthropic API keys

```bash
pip install requests python-dotenv numpy scipy matplotlib

# Install Ollama models
ollama pull gpt-oss:20b
ollama pull qwen3:8b
ollama pull gemma3:27b
ollama pull llama3.1:8b
```

## Reproducing Main Results (Tables 8-19 in the paper)

```bash
# Synthetic scenes, primary model, 5 seeds (Table 8-13, 15)
python experiment_paper.py --run --seeds 42,43,44,45,46

# GIS scene - City Hall (Table 16-17)
python experiment_paper.py --run --gis-only --seeds 42,43,44,45,46

# GIS scene - other regions
python experiment_paper.py --run --gis-only \
  --gis-path gis/daejeon_station_scene.json --seeds 42,43,44,45,46

# Other models
python experiment_paper.py --run --model qwen3:8b --seeds 42,43,44,45,46
python experiment_paper.py --run --model gemma3:27b --seeds 42,43,44,45,46
python experiment_paper.py --run --model llama3.1:8b --seeds 42,43,44,45,46

# Commercial models (requires API keys in .env)
cp .env.example .env  # then add your API keys
python experiment_paper.py --run --model gpt-5.2 --provider openai --seeds 6,7,8,9,10
python experiment_paper.py --run --model claude-sonnet-4-5-20250929 --provider anthropic --seeds 6,7,8,9,10
```

## Reproducing Supplementary Experiments (E1, E4, E7, E8, E9)

```bash
# E1: Multi-anchor relation comparison (Section IV-C7, Table E1, Fig 13)
python run_e1_multianchor.py --seeds 42,43,44,45,46

# E4: Rule count equalization (Section IV-D, Table E4)
python run_e4_equalized_rules.py --seeds 42,43,44,45,46

# E7: Quantization ablation (Appendix, Table E7)
ollama pull qwen3:8b-q8_0
python run_e7_quantization.py

# E8: LLM-as-Judge re-evaluation (Section V-H)
python llm_judge_reeval.py --results-dir results

# E9: Subgroup expansion (Section IV-C5)
python experiment_paper.py --run --h2-per-scene 40 --seeds 42,43,44,45,46
```

## Reproducing Analysis (Control Experiments)

```bash
# H2 transition analysis (Fig 5)
python compute_h2_transition.py --input-dir results

# H2 conflict-trust analysis (Table 10, Fig 6)
python compute_h2_conflict_trust.py --input-dir results

# H2 centroid vs boundary analysis (Fig 12)
python analyze_h2_boundary.py --input-dir results

# Aggregate results
python summarize_synth_seeds.py
python summarize_gis_results.py
```

## Spatial Abstraction Hierarchy

| Level | Content | Hypothesis |
|-------|---------|------------|
| L1 | Coordinates, dimensions | Baseline |
| L2 | + Names, categories | H1: Semantic prerequisite |
| L3a | + NL spatial relations (single-anchor) | H2: Relational interference |
| L3b | + Domain-specific rules | H3: Conditional rule benefit |
| L4 | + Pre-computed distance tables | H4: Numerical compensation |

## Output Format

Each experiment produces a JSON file in `results/`:

```json
{
  "scene_name": {
    "level_name": {
      "correct": 20,
      "total": 25,
      "details": [
        {
          "id": "H2_01",
          "question": "...",
          "response": "...",
          "correct": true,
          "hypothesis": "H2",
          "eval": { "extracted": "NE", "expected": "NE", "match_type": "exact" }
        }
      ]
    }
  }
}
```

## Notes

- All experiments use `temperature=0.1` (except `llama3.1:8b` which uses `0.0`)
- Results may vary slightly due to residual stochasticity; 5-seed replication mitigates this
- GIS data was extracted from OpenStreetMap (April 2025) using the Overpass API
- Total task items per full run: 361 (Easy: 15, H1: 45, H2: 75, H3: 100, H4: 102, H2-conflict: 75)
