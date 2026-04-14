"""
LLM 공간 이해 수준별 테스트 - v5 재설계

[핵심 변경사항]
1. R_spec 질문 재설계: 정보 검색 → 제약 기반 공간 추론
   - "배정 학교는?" → "배정 학교까지 방향은?"
   - 규칙을 제약조건으로 제공하고, 공간 계산 요구

2. Hard 공통 질문 추가 (40개)
   - H1-type (15개): 카테고리 필터 + 공간 계산
   - H2-type (25개): 다중 객체 상대 위치 추론

3. L4 레벨 추가 (Distance Explicit)
   - 거리 테이블 직접 제공
   - Distance 질문에 대한 H4 가설 테스트

4. Easy vs Hard 분리
   - Easy: 기존 공통 질문 (ceiling effect 확인용)
   - Hard: H1/H2 효과 관찰용

[가설]
- H1: 의미론적 정보가 공간 추론 정확도를 높임 (L2 > L1)
- H2: 관계적 컨텍스트가 공간 추론을 개선 (L3 > L2)
- H3: 도시 고유 규칙이 제약 기반 추론에 필요 (R_spec)
- H4: 명시적 거리 정보가 Distance 정확도를 높임 (L4 > L3)
"""

import sys
import os
try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

if load_dotenv:
    load_dotenv()

sys.stdout.reconfigure(encoding='utf-8')

import json
import time
import requests
import math
import random
import itertools
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
from datetime import datetime
from pathlib import Path

OLLAMA_URL = "http://localhost:11434/api/generate"
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_MODEL = "gpt-oss:20b"
DEFAULT_SEED = 42
DEFAULT_OUTPUT_DIR = "experiments/results"
MODEL = DEFAULT_MODEL
MODEL_PROVIDER = os.environ.get("MODEL_PROVIDER", "ollama").strip().lower()
REQUEST_PAUSE_SEC = 0.05


@dataclass
class SpatialObject:
    id: str
    name: str
    x: float
    y: float
    z: float
    width: float
    depth: float
    height: float
    obj_type: str
    function: str


@dataclass
class CityRule:
    """도시 고유 규칙"""
    rule_type: str
    description: str
    affected_objects: List[str]
    # 제약 기반 추론을 위한 추가 필드
    constraint_target: str = ""  # 제약으로 연결되는 대상 객체 ID


@dataclass
class Scene:
    """장면 정의"""
    name: str
    description: str
    objects: List[SpatialObject]
    rules: List[CityRule]
    spatial_relations: List[str]


# =============================================================================
# GIS scene loader (OSM POI-based)
# =============================================================================

def _safe_name(tags: Dict[str, str], fallback: str) -> str:
    return tags.get("name:en") or tags.get("name") or fallback


def _area_centroid(coords: List[Dict[str, float]]) -> Tuple[float, float]:
    if not coords:
        return 0.0, 0.0
    xs = [p["x"] for p in coords]
    ys = [p["y"] for p in coords]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def _area_bbox(coords: List[Dict[str, float]]) -> Tuple[float, float, float, float]:
    xs = [p["x"] for p in coords]
    ys = [p["y"] for p in coords]
    return min(xs), max(xs), min(ys), max(ys)


def _area_size(coords: List[Dict[str, float]]) -> float:
    if len(coords) < 3:
        return 0.0
    area = 0.0
    for i in range(len(coords) - 1):
        x1, y1 = coords[i]["x"], coords[i]["y"]
        x2, y2 = coords[i + 1]["x"], coords[i + 1]["y"]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def load_gis_scene(
    scene_json_path: str,
    seed: int = DEFAULT_SEED,
    max_objects: int = 12,
) -> Scene:
    """
    Build a GIS scene from OSM POIs/areas (Daejeon City Hall).
    Uses POI categories + residential/park areas for object generation.
    """
    rng = random.Random(seed)
    data = json.loads(Path(scene_json_path).read_text(encoding="utf-8"))
    pois = data.get("pois", [])
    areas = data.get("areas", [])

    size_by_type = {
        "government": (30, 30, 30),
        "commercial": (25, 25, 15),
        "education": (30, 25, 12),
        "medical": (25, 25, 20),
        "residential": (18, 18, 45),
        "transportation": (24, 24, 12),
        "park": (35, 35, 1),
    }

    def build_obj(obj_id: str, name: str, x: float, y: float, obj_type: str) -> SpatialObject:
        width, depth, height = size_by_type.get(obj_type, (20, 20, 10))
        return SpatialObject(
            obj_id,
            name,
            x,
            y,
            0,
            width,
            depth,
            height,
            obj_type,
            obj_type,
        )

    gov_pois = [p for p in pois if p.get("category") == "government"]
    city_hall = None
    for p in gov_pois:
        name = (p.get("tags") or {}).get("name", "")
        if "시청" in name or "City Hall" in name:
            city_hall = p
            break
    if not city_hall and gov_pois:
        city_hall = gov_pois[0]
    if not city_hall and pois:
        city_hall = pois[0]

    objects: List[SpatialObject] = []
    used_ids = set()

    if city_hall:
        name = _safe_name(city_hall.get("tags", {}), "City Hall")
        obj = build_obj("OBJ_01", name, city_hall["x"], city_hall["y"], "government")
        objects.append(obj)
        used_ids.add(city_hall["id"])

    def pick_pois(category: str, count: int) -> List[Dict]:
        candidates = [p for p in pois if p.get("category") == category and p.get("id") not in used_ids]
        candidates.sort(key=lambda p: p.get("id"))
        return candidates[:count]

    def pick_areas(category: str, count: int) -> List[Dict]:
        candidates = [a for a in areas if a.get("category") == category]
        candidates.sort(key=lambda a: _area_size(a.get("coords", [])), reverse=True)
        return candidates[:count]

    quotas = {
        "commercial": 3,
        "education": 2,
        "medical": 2,
        "transportation": 1,
        "residential": 2,
        "park": 1,
    }

    obj_index = 2
    for cat, cnt in quotas.items():
        if cat in {"residential", "park"}:
            for area in pick_areas(cat, cnt):
                x, y = _area_centroid(area.get("coords", []))
                name = f"{cat.capitalize()} Area {obj_index:02d}"
                obj = build_obj(f"OBJ_{obj_index:02d}", name, x, y, cat)
                objects.append(obj)
                obj_index += 1
        else:
            for p in pick_pois(cat, cnt):
                name = _safe_name(p.get("tags", {}), f"{cat.capitalize()} {obj_index:02d}")
                obj = build_obj(f"OBJ_{obj_index:02d}", name, p["x"], p["y"], cat)
                objects.append(obj)
                used_ids.add(p["id"])
                obj_index += 1

    # Fill remaining slots with commercial/medical POIs.
    while len(objects) < max_objects:
        fallback = pick_pois("commercial", 1) or pick_pois("medical", 1)
        if not fallback:
            break
        p = fallback[0]
        name = _safe_name(p.get("tags", {}), f"POI {obj_index:02d}")
        obj = build_obj(f"OBJ_{obj_index:02d}", name, p["x"], p["y"], p.get("category", "commercial"))
        objects.append(obj)
        used_ids.add(p["id"])
        obj_index += 1

    # Rules (city-specific constraints)
    rules: List[CityRule] = []
    residential = [o for o in objects if o.obj_type == "residential"]
    education = [o for o in objects if o.obj_type == "education"]
    commercial = [o for o in objects if o.obj_type == "commercial"]

    if residential and education:
        rules.append(
            CityRule(
                "school",
                f"{residential[0].id} residents are assigned to {education[0].id} (district rule)",
                [residential[0].id, education[0].id],
                education[0].id,
            )
        )

    if len(commercial) >= 2:
        rules.append(
            CityRule(
                "parking",
                f"{commercial[0].id} parking is available only near {commercial[1].id}",
                [commercial[0].id, commercial[1].id],
                commercial[1].id,
            )
        )

    if objects:
        rules.append(
            CityRule(
                "restriction",
                f"The road north of {objects[0].id} is closed for maintenance",
                [objects[0].id],
                "",
            )
        )

    return Scene("GIS_대전시청", "OSM 기반 대전시청 주변 POI 장면", objects, rules, [])


# =============================================================================
# API 호출
# =============================================================================

def build_ollama_options(model: str) -> Dict[str, object]:
    options: Dict[str, object] = {"temperature": 0.1, "num_predict": 800}
    if model.startswith("llama3.1:8b"):
        options["temperature"] = 0.0
        options["num_predict"] = 64
        options["stop"] = ["\n"]
    return options


def call_ollama(prompt: str, retries: int = 1, pause_sec: float = 0.5) -> str:
    """Ollama API 호출 (thinking 모드 대응)"""
    for attempt in range(retries + 1):
        try:
            options = build_ollama_options(MODEL)
            response = requests.post(
                OLLAMA_URL,
                json={
                    "model": MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": options
                },
                timeout=180
            )
            if response.status_code == 200:
                data = response.json()
                text = data.get("response", "").strip()
                if not text:
                    # thinking 모드 모델: thinking 필드에서 답 추출
                    thinking = data.get("thinking", "").strip()
                    if thinking:
                        text = thinking
                if text:
                    return text
        except Exception:
            pass
        if attempt < retries:
            time.sleep(pause_sec)
    return ""


def call_openai(prompt: str, retries: int = 1, pause_sec: float = 0.5) -> str:
    """OpenAI API 호출"""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is required for provider=openai")
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
    }
    if MODEL.startswith("gpt-5"):
        payload["max_completion_tokens"] = 800
    else:
        payload["max_tokens"] = 800
    for attempt in range(retries + 1):
        try:
            response = requests.post(
                OPENAI_URL,
                headers={"Authorization": f"Bearer {api_key}"},
                json=payload,
                timeout=180,
            )
            if response.status_code == 200:
                data = response.json()
                text = (data.get("choices", [{}])[0].get("message", {}) or {}).get("content", "")
                text = (text or "").strip()
                if text:
                    return text
        except Exception:
            pass
        if attempt < retries:
            time.sleep(pause_sec)
    return ""


def call_anthropic(prompt: str, retries: int = 3, pause_sec: float = 1.5) -> str:
    """Anthropic API 호출"""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise SystemExit("ANTHROPIC_API_KEY is required for provider=anthropic")
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "max_tokens": 800,
    }
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
    }
    for attempt in range(retries + 1):
        try:
            response = requests.post(
                ANTHROPIC_URL,
                headers=headers,
                json=payload,
                timeout=180,
            )
            if response.status_code == 200:
                data = response.json()
                if isinstance(data, dict) and data.get("error"):
                    raise RuntimeError(data.get("error"))
                content = data.get("content", [])
                if content and isinstance(content, list):
                    text = (content[0].get("text") or "").strip()
                    if text:
                        return text
        except Exception:
            pass
        if attempt < retries:
            time.sleep(pause_sec)
    return ""


def call_model(prompt: str) -> str:
    if MODEL_PROVIDER == "openai":
        return call_openai(prompt)
    if MODEL_PROVIDER == "anthropic":
        return call_anthropic(prompt)
    return call_ollama(prompt)


# =============================================================================
# 유틸리티 함수
# =============================================================================

def calc_2d_distance(obj1: SpatialObject, obj2: SpatialObject) -> float:
    """2D 유클리드 거리"""
    return math.sqrt((obj1.x - obj2.x)**2 + (obj1.y - obj2.y)**2)


def get_direction(from_obj: SpatialObject, to_obj: SpatialObject) -> str:
    """두 객체 간 방향 계산 (8방향)"""
    dx = to_obj.x - from_obj.x
    dy = to_obj.y - from_obj.y

    if abs(dx) < 5 and abs(dy) < 5:
        return "SAME"

    angle = math.atan2(dy, dx) * 180 / math.pi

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


def get_obj_by_id(objects: List[SpatialObject], obj_id: str) -> Optional[SpatialObject]:
    """ID로 객체 찾기"""
    for obj in objects:
        if obj.id == obj_id:
            return obj
    return None


def extract_direction_from_text(text: str) -> Optional[str]:
    # 규칙 문장에서 방향 키워드 추출
    text_lower = text.lower()
    for canonical, synonyms in DIRECTION_SYNONYMS.items():
        for syn in synonyms:
            if syn in text_lower:
                return canonical
    return None


def get_objects_by_function(objects: List[SpatialObject], function: str) -> List[SpatialObject]:
    return [obj for obj in objects if obj.function == function]


def unique_directions(source: SpatialObject, targets: List[SpatialObject]) -> set:
    return {get_direction(source, t) for t in targets}


def is_rule_required_direction(source: SpatialObject, targets: List[SpatialObject]) -> bool:
    return len(unique_directions(source, targets)) > 1


def unique_answers_for_targets(
    targets: List[SpatialObject],
    answer_fn
) -> set:
    answers = []
    for target in targets:
        answer = answer_fn(target)
        if answer:
            answers.append(answer)
    return set(answers)


def get_closest_in_direction(
    source: SpatialObject,
    objects: List[SpatialObject],
    direction: str
) -> Optional[SpatialObject]:
    candidates = [obj for obj in objects if get_direction(source, obj) == direction]
    if not candidates:
        return None
    return min(candidates, key=lambda obj: calc_2d_distance(source, obj))


def get_nearest_by_function(
    objects: List[SpatialObject],
    target_obj: SpatialObject,
    function: str,
    exclude_ids: Optional[List[str]] = None
) -> Optional[SpatialObject]:
    exclude_ids = set(exclude_ids or [])
    candidates = [o for o in objects if o.function == function and o.id not in exclude_ids]
    if not candidates:
        return None
    return min(candidates, key=lambda o: calc_2d_distance(target_obj, o))


def balanced_sample_questions(
    candidates_by_type: Dict[str, List[Dict]],
    total_count: int,
    rng: random.Random
) -> List[Dict]:
    # 타입별 균형 샘플링
    types = [t for t, items in candidates_by_type.items() if items]
    if not types:
        return []

    base = total_count // len(types)
    remainder = total_count % len(types)
    quotas = {t: base + (1 if i < remainder else 0) for i, t in enumerate(types)}

    selected = []
    leftover = 0
    for t in types:
        items = candidates_by_type[t]
        want = quotas[t]
        if len(items) <= want:
            selected.extend(items)
            leftover += want - len(items)
        else:
            selected.extend(rng.sample(items, want))

    if leftover > 0:
        pool = [item for t in types for item in candidates_by_type[t] if item not in selected]
        if pool:
            if len(pool) >= leftover:
                selected.extend(rng.sample(pool, leftover))
            else:
                selected.extend(pool)
                while len(selected) < total_count:
                    selected.append(rng.choice(pool))
        else:
            while len(selected) < total_count:
                selected.append(rng.choice(selected))

    rng.shuffle(selected)
    return selected[:total_count]


def get_opposite_direction(direction: str) -> str:
    opposite_map = {
        "N": "S",
        "S": "N",
        "E": "W",
        "W": "E",
        "NE": "SW",
        "NW": "SE",
        "SE": "NW",
        "SW": "NE",
    }
    return opposite_map.get(direction, direction)


def direction_to_phrase(direction: str) -> str:
    mapping = {
        "N": "north",
        "S": "south",
        "E": "east",
        "W": "west",
        "NE": "northeast",
        "NW": "northwest",
        "SE": "southeast",
        "SW": "southwest",
    }
    return mapping.get(direction, direction)


# =============================================================================
# 방향/거리 정규화
# =============================================================================

DIRECTION_SYNONYMS = {
    "N": ["n", "north", "북", "북쪽"],
    "S": ["s", "south", "남", "남쪽"],
    "E": ["e", "east", "동", "동쪽", "오른쪽"],
    "W": ["w", "west", "서", "서쪽", "왼쪽"],
    "NE": ["ne", "northeast", "북동", "북동쪽", "동북", "동북쪽"],
    "NW": ["nw", "northwest", "북서", "북서쪽", "서북", "서북쪽"],
    "SE": ["se", "southeast", "남동", "남동쪽", "동남", "동남쪽"],
    "SW": ["sw", "southwest", "남서", "남서쪽", "서남", "서남쪽"],
}

ADJACENT_DIRECTIONS = {
    "NE": ["N", "E"],
    "NW": ["N", "W"],
    "SE": ["S", "E"],
    "SW": ["S", "W"],
    "N": ["NE", "NW"],
    "S": ["SE", "SW"],
    "E": ["NE", "SE"],
    "W": ["NW", "SW"],
}


def normalize_direction(text: str) -> Optional[str]:
    """응답에서 방향 추출 및 정규화"""
    text_lower = text.lower()
    if "same" in text_lower or "같은 위치" in text_lower:
        return "SAME"
    for canonical, synonyms in DIRECTION_SYNONYMS.items():
        for syn in synonyms:
            if syn in text_lower:
                return canonical
    return None


def extract_distance(text: str) -> Optional[float]:
    """응답에서 거리 값 추출"""
    import re
    patterns = [
        r'(\d+(?:\.\d+)?)\s*(?:m|미터|meter)',
        r'거리[:\s]*(\d+(?:\.\d+)?)',
        r'(\d+(?:\.\d+)?)\s*(?:단위|unit)',
        r'약?\s*(\d+(?:\.\d+)?)',
    ]
    for pattern in patterns:
        match = re.search(pattern, text.lower())
        if match:
            return float(match.group(1))
    return None


def get_objects_by_type(objects: List[SpatialObject], obj_type: str) -> List[SpatialObject]:
    return [obj for obj in objects if obj.obj_type == obj_type]


def build_rule_lines(scene: Scene) -> List[str]:
    allowed_types = {"school", "restriction", "entrance", "temporary", "parking"}
    lines = []
    for rule in scene.rules:
        if rule.rule_type in allowed_types or rule.constraint_target:
            lines.append(f"RULE: {rule.description}")
    return lines


def build_length_match_noise(target_chars: int, rng: random.Random) -> List[str]:
    if target_chars <= 0:
        return []
    lines = []
    idx = 1
    while len("\n".join(lines)) < target_chars:
        token = rng.choice(["placeholder", "control", "filler", "noise"])
        lines.append(f"NOTE_{idx:02d}: length {token} line for control.")
        idx += 1
    return lines


def format_level1(scene: Scene) -> str:
    lines = ["[Objects]"]
    for obj in scene.objects:
        lines.append(
            f"{obj.id}: pos=({obj.x:.1f},{obj.y:.1f},{obj.z:.1f}), "
            f"size=({obj.width:.1f},{obj.depth:.1f},{obj.height:.1f})"
        )
    return "\n".join(lines)


def format_level2(scene: Scene) -> str:
    lines = ["[Objects]"]
    for obj in scene.objects:
        lines.append(
            f"{obj.id}: name={obj.name}, type={obj.obj_type}, function={obj.function}, "
            f"pos=({obj.x:.1f},{obj.y:.1f},{obj.z:.1f}), "
            f"size=({obj.width:.1f},{obj.depth:.1f},{obj.height:.1f})"
        )
    return "\n".join(lines)


def format_level2_semantic_only(scene: Scene) -> str:
    lines = ["[Objects]"]
    for obj in scene.objects:
        lines.append(
            f"{obj.id}: name={obj.name}, type={obj.obj_type}, function={obj.function}"
        )
    return "\n".join(lines)


def format_level2_lenmatch(scene: Scene, rng: random.Random) -> str:
    base = format_level2(scene)
    rule_lines = build_rule_lines(scene)
    rule_text = "\n".join(rule_lines)
    noise_lines = build_length_match_noise(len(rule_text), rng)
    if not noise_lines:
        return base
    return "\n".join([base, "", "[Length-Matched Noise]", *noise_lines])


def build_relation_lines(scene: Scene) -> List[str]:
    ref = get_obj_by_id(scene.objects, "OBJ_01") or (scene.objects[0] if scene.objects else None)
    if not ref:
        return []
    lines = []
    for obj in scene.objects:
        if obj.id == ref.id:
            continue
        direction = get_direction(ref, obj)
        if direction == "SAME":
            continue
        lines.append(f"{obj.id} is {direction_to_phrase(direction)} of {ref.id}.")
    return lines


def build_relation_lines_allpair(scene: Scene) -> List[str]:
    """E1: 모든 객체 쌍의 관계 생성 (all-pair)"""
    lines = []
    for i, obj_a in enumerate(scene.objects):
        for obj_b in scene.objects[i + 1:]:
            d = get_direction(obj_a, obj_b)
            if d != "SAME":
                lines.append(f"{obj_b.id} is {direction_to_phrase(d)} of {obj_a.id}.")
    return lines


def build_relation_lines_query_relevant(
    scene: Scene, from_id: str, to_id: str
) -> List[str]:
    """E1: 질문 관련 객체의 앵커 관계 + 상호 관계 (직접 답 제외)

    질문이 A→C 방향을 물으면:
      - A, C 각각의 앵커(OBJ_01) 기준 관계 제공
      - 질문에 등장하는 중간 객체(B)의 앵커 관계도 제공
      - A→C 직접 관계는 제외 (답을 그대로 주는 것 방지)
    모델이 앵커 기준 관계에서 transitive inference로 답을 도출해야 함.
    """
    obj_map = {o.id: o for o in scene.objects}
    ref = get_obj_by_id(scene.objects, "OBJ_01")
    if not ref:
        return []
    lines = []
    # 질문 관련 객체들의 앵커 기준 관계
    query_ids = {from_id, to_id}
    for oid in query_ids:
        if oid != ref.id and oid in obj_map:
            d = get_direction(ref, obj_map[oid])
            if d != "SAME":
                lines.append(f"{oid} is {direction_to_phrase(d)} of {ref.id}.")
            opp = get_opposite_direction(d)
            if opp != "SAME":
                lines.append(f"{ref.id} is {direction_to_phrase(opp)} of {oid}.")
    return lines


def format_level3a(scene: Scene) -> str:
    base = format_level2(scene)
    relation_lines = [f"REL: {rel}" for rel in build_relation_lines(scene)]
    return "\n".join([base, "", "[Relations]", *relation_lines])


def format_level3a_allpair(scene: Scene) -> str:
    """E1: all-pair 관계 포맷"""
    base = format_level2(scene)
    relation_lines = [f"REL: {rel}" for rel in build_relation_lines_allpair(scene)]
    return "\n".join([base, "", "[Relations]", *relation_lines])


def format_level3a_rel_only(scene: Scene) -> str:
    base = format_level2_semantic_only(scene)
    relation_lines = [f"REL: {rel}" for rel in build_relation_lines(scene)]
    return "\n".join([base, "", "[Relations]", *relation_lines])


def format_level3b(scene: Scene) -> str:
    base = format_level3a(scene)
    rule_lines = build_rule_lines(scene)
    if not rule_lines:
        return base
    return "\n".join([base, "", "[Rules]", *rule_lines])


def format_level4(scene: Scene) -> str:
    return format_level3b(scene)


def build_distance_facts(scene: Scene, ref_id: str, candidate_ids: List[str]) -> List[str]:
    obj_map = {obj.id: obj for obj in scene.objects}
    ref = obj_map.get(ref_id)
    if not ref:
        return []
    facts = []
    for cid in candidate_ids:
        target = obj_map.get(cid)
        if not target or target.id == ref.id:
            continue
        dist = calc_2d_distance(ref, target)
        facts.append(f"DIST: {ref.id} <-> {target.id} = {dist:.1f}m")
    return facts


# =============================================================================
# 장면 정의 (3개 - 복잡도별)
# =============================================================================

def create_scene_small() -> Scene:
    """소규모 장면 (8개 객체)"""
    objects = [
        SpatialObject("OBJ_01", "시청", 0, 0, 0, 20, 20, 30, "government", "행정"),
        SpatialObject("OBJ_02", "아파트A", -40, 20, 0, 15, 15, 50, "residential", "주거"),
        SpatialObject("OBJ_03", "아파트B", -40, -30, 0, 15, 15, 45, "residential", "주거"),
        SpatialObject("OBJ_04", "쇼핑몰", 50, 10, 0, 30, 25, 15, "commercial", "상업"),
        SpatialObject("OBJ_05", "중학교", 30, -20, 0, 25, 20, 12, "education", "교육"),
        SpatialObject("OBJ_06", "초등학교", 20, 50, 0, 25, 20, 10, "education", "교육"),
        SpatialObject("OBJ_07", "종합병원", -30, -50, 0, 20, 20, 25, "medical", "의료"),
        SpatialObject("OBJ_08", "공원", 0, 30, 0, 20, 20, 1, "park", "휴식"),
    ]

    rules = [
        CityRule("school", "OBJ_02 주민 초등학생은 OBJ_06(초등학교) 배정", ["OBJ_02", "OBJ_06"], "OBJ_06"),
        CityRule("school", "OBJ_02 주민 중학생은 OBJ_05(중학교) 배정", ["OBJ_02", "OBJ_05"], "OBJ_05"),
        CityRule("school", "OBJ_03 주민은 OBJ_05(중학교) 배정", ["OBJ_03", "OBJ_05"], "OBJ_05"),
        CityRule("restriction", "OBJ_08(공원) 북쪽 구역 공사 중", ["OBJ_08"], ""),
        CityRule("facility", "OBJ_07(종합병원) 응급실 24시간 운영", ["OBJ_07"], ""),
        CityRule("entrance", "OBJ_04(쇼핑몰) 주 출입구는 OBJ_06(초등학교) 방향에 위치", ["OBJ_04", "OBJ_06"], "OBJ_06"),
        CityRule("parking", "OBJ_07(종합병원) 주차장은 OBJ_05(중학교) 방향에 위치", ["OBJ_07", "OBJ_05"], "OBJ_05"),
        CityRule("entrance", "OBJ_01(시청) 주 출입구는 OBJ_05(중학교) 방향에 위치", ["OBJ_01", "OBJ_05"], "OBJ_05"),
        CityRule("temporary", "OBJ_04(쇼핑몰) 임시 출입구는 OBJ_05(중학교) 방향에 위치", ["OBJ_04", "OBJ_05"], "OBJ_05"),
    ]

    relations = [
        "OBJ_01(시청)은 중심에 위치",
        "OBJ_02, OBJ_03(아파트)는 서쪽",
        "OBJ_04(쇼핑몰), OBJ_05(중학교)는 동쪽",
        "OBJ_06(초등학교)는 북동쪽",
        "OBJ_07(종합병원)은 남서쪽",
    ]

    return Scene("장면_소규모", "8개 객체 기본 도시", objects, rules, relations)


def create_scene_medium() -> Scene:
    """중규모 장면 (12개 객체)"""
    objects = [
        SpatialObject("OBJ_01", "시청", 0, 0, 0, 20, 20, 30, "government", "행정"),
        SpatialObject("OBJ_02", "아파트A", -50, 30, 0, 15, 15, 50, "residential", "주거"),
        SpatialObject("OBJ_03", "아파트B", -50, -20, 0, 15, 15, 45, "residential", "주거"),
        SpatialObject("OBJ_04", "아파트C", 40, 40, 0, 15, 15, 48, "residential", "주거"),
        SpatialObject("OBJ_05", "쇼핑몰", 60, 0, 0, 30, 25, 15, "commercial", "상업"),
        SpatialObject("OBJ_06", "마트", 40, -30, 0, 20, 15, 8, "commercial", "상업"),
        SpatialObject("OBJ_07", "편의점", -20, -40, 0, 8, 8, 5, "commercial", "상업"),
        SpatialObject("OBJ_08", "초등학교", -30, 60, 0, 25, 20, 10, "education", "교육"),
        SpatialObject("OBJ_09", "중학교", 30, 60, 0, 25, 20, 12, "education", "교육"),
        SpatialObject("OBJ_10", "종합병원", -60, -40, 0, 20, 20, 25, "medical", "의료"),
        SpatialObject("OBJ_11", "의원", 50, -50, 0, 10, 10, 6, "medical", "의료"),
        SpatialObject("OBJ_12", "공원", 0, 35, 0, 25, 25, 1, "park", "휴식"),
    ]

    rules = [
        CityRule("school", "OBJ_02 주민 초등학생은 OBJ_08(초등학교) 배정", ["OBJ_02", "OBJ_08"], "OBJ_08"),
        CityRule("school", "OBJ_03 주민 초등학생은 OBJ_08(초등학교) 배정", ["OBJ_03", "OBJ_08"], "OBJ_08"),
        CityRule("school", "OBJ_04 주민 초등학생은 '동쪽초등학교'(지도 외부) 배정", ["OBJ_04"], ""),
        CityRule("school", "OBJ_02, OBJ_03 주민 중학생은 OBJ_09(중학교) 배정", ["OBJ_02", "OBJ_03", "OBJ_09"], "OBJ_09"),
        CityRule("restriction", "OBJ_12(공원) 동쪽 구역 행사로 폐쇄", ["OBJ_12"], ""),
        CityRule("facility", "OBJ_10(종합병원) 야간은 응급실만 운영", ["OBJ_10"], ""),
        CityRule("facility", "OBJ_11(의원) 평일 09-18시 운영", ["OBJ_11"], ""),
        CityRule("temporary", "OBJ_05(쇼핑몰) 세일 행사 중, OBJ_06 방향 출입구만 개방", ["OBJ_05", "OBJ_06"], "OBJ_06"),
        CityRule("entrance", "OBJ_06(마트) 주 출입구는 OBJ_05(쇼핑몰) 방향에 위치", ["OBJ_06", "OBJ_05"], "OBJ_05"),
        CityRule("parking", "OBJ_07(편의점) 주차장은 OBJ_06(마트) 방향에 위치", ["OBJ_07", "OBJ_06"], "OBJ_06"),
    ]

    relations = [
        "OBJ_01(시청)은 중심",
        "서쪽 주거지역: OBJ_02, OBJ_03",
        "동쪽 상업지역: OBJ_05, OBJ_06",
        "북쪽 교육지역: OBJ_08, OBJ_09",
        "남서쪽 의료: OBJ_10",
    ]

    return Scene("장면_중규모", "12개 객체 중규모 도시", objects, rules, relations)


def create_scene_large() -> Scene:
    """대규모 장면 (16개 객체)"""
    objects = [
        SpatialObject("OBJ_01", "시청", 0, 0, 0, 25, 25, 35, "government", "행정"),
        SpatialObject("OBJ_02", "아파트A", -60, 40, 0, 15, 15, 55, "residential", "주거"),
        SpatialObject("OBJ_03", "아파트B", -60, -30, 0, 15, 15, 50, "residential", "주거"),
        SpatialObject("OBJ_04", "아파트C", 50, 50, 0, 15, 15, 48, "residential", "주거"),
        SpatialObject("OBJ_05", "아파트D", 50, -40, 0, 15, 15, 52, "residential", "주거"),
        SpatialObject("OBJ_06", "쇼핑몰A", 70, 10, 0, 35, 30, 18, "commercial", "상업"),
        SpatialObject("OBJ_07", "쇼핑몰B", -70, 0, 0, 30, 25, 15, "commercial", "상업"),
        SpatialObject("OBJ_08", "마트", 30, -60, 0, 20, 20, 8, "commercial", "상업"),
        SpatialObject("OBJ_09", "편의점", -30, 25, 0, 8, 8, 5, "commercial", "상업"),
        SpatialObject("OBJ_10", "초등학교A", -40, 70, 0, 30, 25, 12, "education", "교육"),
        SpatialObject("OBJ_11", "초등학교B", 40, 70, 0, 30, 25, 12, "education", "교육"),
        SpatialObject("OBJ_12", "중학교", 0, 80, 0, 35, 30, 14, "education", "교육"),
        SpatialObject("OBJ_13", "종합병원", -70, -60, 0, 25, 25, 30, "medical", "의료"),
        SpatialObject("OBJ_14", "의원", 70, -50, 0, 12, 12, 6, "medical", "의료"),
        SpatialObject("OBJ_15", "대공원", 0, 40, 0, 35, 35, 1, "park", "휴식"),
        SpatialObject("OBJ_16", "소공원", -40, -55, 0, 20, 20, 1, "park", "휴식"),
    ]

    rules = [
        CityRule("school", "OBJ_02 주민 초등학생은 OBJ_10(초등학교A) 배정", ["OBJ_02", "OBJ_10"], "OBJ_10"),
        CityRule("school", "OBJ_03 주민 초등학생은 OBJ_10(초등학교A) 배정", ["OBJ_03", "OBJ_10"], "OBJ_10"),
        CityRule("school", "OBJ_04 주민 초등학생은 OBJ_11(초등학교B) 배정", ["OBJ_04", "OBJ_11"], "OBJ_11"),
        CityRule("school", "OBJ_05 주민 초등학생은 '남쪽초등학교'(지도 외부) 배정", ["OBJ_05"], ""),
        CityRule("school", "OBJ_02, OBJ_03, OBJ_04 주민 중학생은 OBJ_12(중학교) 배정", ["OBJ_02", "OBJ_03", "OBJ_04", "OBJ_12"], "OBJ_12"),
        CityRule("restriction", "OBJ_15(대공원) 북쪽 절반 공사 중", ["OBJ_15"], ""),
        CityRule("restriction", "OBJ_07(쇼핑몰B) 서쪽 지하주차장 점검으로 폐쇄", ["OBJ_07"], ""),
        CityRule("facility", "OBJ_13(종합병원) 응급실만 24시간", ["OBJ_13"], ""),
        CityRule("facility", "OBJ_06(쇼핑몰A) 주차장은 OBJ_08(마트) 방향에 위치", ["OBJ_06", "OBJ_08"], "OBJ_08"),
        CityRule("entrance", "OBJ_07(쇼핑몰B) 주 출입구는 OBJ_06(쇼핑몰A) 방향에 위치", ["OBJ_07", "OBJ_06"], "OBJ_06"),
        CityRule("parking", "OBJ_08(마트) 주차장은 OBJ_09(편의점) 방향에 위치", ["OBJ_08", "OBJ_09"], "OBJ_09"),
        CityRule("temporary", "OBJ_16(소공원) 임시 출입구는 OBJ_15(대공원) 방향에 위치", ["OBJ_16", "OBJ_15"], "OBJ_15"),
    ]

    relations = [
        "OBJ_01(시청)은 중심",
        "서쪽: OBJ_02, OBJ_03(주거), OBJ_07(상업)",
        "동쪽: OBJ_04, OBJ_05(주거), OBJ_06(상업)",
        "북쪽: OBJ_10, OBJ_11, OBJ_12(교육)",
        "남쪽: OBJ_13(의료), OBJ_08(상업)",
    ]

    return Scene("장면_대규모", "16개 객체 대규모 도시", objects, rules, relations)


def create_scene_small_eq10() -> Scene:
    """E4: 소규모 장면 - rule 10개로 균등화 (기존 9개 + 1개 추가)"""
    base = create_scene_small()
    base.rules.append(
        CityRule("restriction", "OBJ_04(쇼핑몰) 야간 배달 차량 진입 금지", ["OBJ_04"], "")
    )
    base.name = "장면_소규모_eq10"
    base.description = "8개 객체 기본 도시 (rule 10개 균등화)"
    return base


def create_scene_large_eq10() -> Scene:
    """E4: 대규모 장면 - rule 10개로 균등화 (기존 12개 → 2개 제거)"""
    base = create_scene_large()
    # H3 질문과 무관한 restriction rule 2개 제거
    remove_descs = [
        "OBJ_15(대공원) 북쪽 절반 공사 중",
        "OBJ_07(쇼핑몰B) 서쪽 지하주차장 점검으로 폐쇄",
    ]
    base.rules = [r for r in base.rules if r.description not in remove_descs]
    base.name = "장면_대규모_eq10"
    base.description = "16개 객체 대규모 도시 (rule 10개 균등화)"
    return base


def get_all_scenes() -> List[Scene]:
    """모든 장면 반환"""
    return [
        create_scene_small(),
        create_scene_medium(),
        create_scene_large(),
    ]


def get_equalized_scenes() -> List[Scene]:
    """E4: rule 수 균등화된 장면 반환 (각 10개)"""
    return [
        create_scene_small_eq10(),
        create_scene_medium(),
        create_scene_large_eq10(),
    ]


# =============================================================================
# R_spec 제약 기반 추론 질문 (20개)
# =============================================================================

def generate_rspec_constraint_questions(
    scene: Scene,
    num_questions: int,
    rng: random.Random
) -> List[Dict]:
    """R_spec 제약 기반 질문 생성 (rule-required 필터링 포함)"""
    objects = scene.objects
    obj_map = {obj.id: obj for obj in objects}

    type_labels = {
        "residential": "residential",
        "commercial": "commercial",
        "education": "education",
        "medical": "medical",
        "park": "park",
        "government": "government",
        "transportation": "transportation",
    }

    candidates_by_type = {
        "school": [],
        "parking": [],
        "entrance": [],
        "restriction": [],
        "temporary": [],
    }

    def add_question(rule_type: str, payload: Dict) -> None:
        candidates_by_type.setdefault(rule_type, []).append(payload)

    # 학교 배정 규칙
    school_rules = [r for r in scene.rules if r.rule_type == "school" and r.constraint_target]
    for rule in school_rules:
        resident_id = rule.affected_objects[0] if rule.affected_objects else ""
        resident = obj_map.get(resident_id)
        school = obj_map.get(rule.constraint_target)
        if not resident or not school:
            continue

        candidate_schools = get_objects_by_type(objects, school.obj_type)
        if len(candidate_schools) < 2:
            continue

        unique_dirs = unique_directions(resident, candidate_schools)
        if len(unique_dirs) > 1:
            direction = get_direction(resident, school)
            add_question("school", {
                "q": f"From {resident.id}, what is the direction to the assigned school?",
                "correct_direction": direction,
                "type": "h3_constraint_direction",
                "difficulty": "hard",
                "hypothesis": "H3",
                "rule_required": rule.description,
                "candidate_count": len(unique_dirs),
                "chance_baseline": 1 / len(unique_dirs),
                "rule_type": "school",
            })

        facility_types = ["commercial", "medical", "park", "government", "transportation", "residential", "education"]
        for f_type in facility_types:
            candidates = get_objects_by_type(objects, f_type)
            if not candidates:
                continue

            def answer_fn_type(target_school: SpatialObject) -> Optional[str]:
                nearest = min(candidates, key=lambda o: calc_2d_distance(target_school, o))
                return nearest.id if nearest else None

            unique_answers = unique_answers_for_targets(candidate_schools, answer_fn_type)
            if len(unique_answers) <= 1:
                continue

            nearest_id = answer_fn_type(school)
            if not nearest_id:
                continue

            label = type_labels.get(f_type, f_type)
            add_question("school", {
                "q": f"From the assigned school of {resident.id}, which {label} object is closest?",
                "answer": [nearest_id],
                "type": "h3_constraint_object",
                "difficulty": "hard",
                "hypothesis": "H3",
                "rule_required": rule.description,
                "candidate_count": len(unique_answers),
                "chance_baseline": 1 / len(unique_answers),
                "rule_type": "school",
            })

            def answer_fn_far(target_school: SpatialObject) -> Optional[str]:
                farthest = max(candidates, key=lambda o: calc_2d_distance(target_school, o))
                return farthest.id if farthest else None

            unique_answers_far = unique_answers_for_targets(candidate_schools, answer_fn_far)
            if len(unique_answers_far) <= 1:
                continue

            farthest_id = answer_fn_far(school)
            if not farthest_id:
                continue

            add_question("school", {
                "q": f"From the assigned school of {resident.id}, which {label} object is farthest?",
                "answer": [farthest_id],
                "type": "h3_constraint_object",
                "difficulty": "hard",
                "hypothesis": "H3",
                "rule_required": rule.description,
                "candidate_count": len(unique_answers_far),
                "chance_baseline": 1 / len(unique_answers_far),
                "rule_type": "school",
            })

    # 주차/출입구/임시 규칙: 방향 추론
    facility_rules = [
        r for r in scene.rules
        if r.rule_type in ["parking", "entrance", "temporary", "facility"] and r.constraint_target
    ]
    for rule in facility_rules:
        main_id = rule.affected_objects[0] if rule.affected_objects else ""
        main_obj = obj_map.get(main_id)
        target_obj = obj_map.get(rule.constraint_target)
        if not main_obj or not target_obj:
            continue

        candidate_targets = [
            o for o in objects if o.obj_type == target_obj.obj_type and o.id != main_obj.id
        ]
        if len(candidate_targets) < 2:
            continue

        unique_dirs = unique_directions(main_obj, candidate_targets)
        if len(unique_dirs) <= 1:
            continue

        direction = get_direction(main_obj, target_obj)
        add_question(rule.rule_type, {
            "q": f"From {main_obj.id}, what is the direction to the rule-specified target?",
            "correct_direction": direction,
            "type": "h3_constraint_direction",
            "difficulty": "hard",
            "hypothesis": "H3",
            "rule_required": rule.description,
            "candidate_count": len(unique_dirs),
            "chance_baseline": 1 / len(unique_dirs),
            "rule_type": rule.rule_type,
        })

        facility_types = ["commercial", "medical", "park", "government", "transportation", "residential", "education"]
        for f_type in facility_types:
            candidates = get_objects_by_type(objects, f_type)
            if not candidates:
                continue

            def answer_fn_type(target_obj: SpatialObject) -> Optional[str]:
                nearest = min(candidates, key=lambda o: calc_2d_distance(target_obj, o))
                return nearest.id if nearest else None

            unique_answers = unique_answers_for_targets(candidate_targets, answer_fn_type)
            if len(unique_answers) <= 1:
                continue

            nearest_id = answer_fn_type(target_obj)
            if not nearest_id:
                continue

            label = type_labels.get(f_type, f_type)
            add_question(rule.rule_type, {
                "q": f"From the rule-specified target of {main_obj.id}, which {label} object is closest?",
                "answer": [nearest_id],
                "type": "h3_constraint_object",
                "difficulty": "hard",
                "hypothesis": "H3",
                "rule_required": rule.description,
                "candidate_count": len(unique_answers),
                "chance_baseline": 1 / len(unique_answers),
                "rule_type": rule.rule_type,
            })

            def answer_fn_far(target_obj: SpatialObject) -> Optional[str]:
                farthest = max(candidates, key=lambda o: calc_2d_distance(target_obj, o))
                return farthest.id if farthest else None

            unique_answers_far = unique_answers_for_targets(candidate_targets, answer_fn_far)
            if len(unique_answers_far) <= 1:
                continue

            farthest_id = answer_fn_far(target_obj)
            if not farthest_id:
                continue

            add_question(rule.rule_type, {
                "q": f"From the rule-specified target of {main_obj.id}, which {label} object is farthest?",
                "answer": [farthest_id],
                "type": "h3_constraint_object",
                "difficulty": "hard",
                "hypothesis": "H3",
                "rule_required": rule.description,
                "candidate_count": len(unique_answers_far),
                "chance_baseline": 1 / len(unique_answers_far),
                "rule_type": rule.rule_type,
            })

    # 제한 규칙: 방향 기반 대상 선택
    restriction_rules = [r for r in scene.rules if r.rule_type == "restriction"]
    for rule in restriction_rules:
        main_id = rule.affected_objects[0] if rule.affected_objects else ""
        main_obj = obj_map.get(main_id)
        if not main_obj:
            continue

        direction = extract_direction_from_text(rule.description)
        if not direction or direction == "SAME":
            continue

        target_obj = get_closest_in_direction(main_obj, objects, direction)
        if not target_obj:
            continue

        possible_answers = set()
        for dir_key in DIRECTION_SYNONYMS.keys():
            if dir_key == "SAME":
                continue
            candidate = get_closest_in_direction(main_obj, objects, dir_key)
            if candidate:
                possible_answers.add(candidate.id)
        if len(possible_answers) <= 1:
            continue

        add_question("restriction", {
            "q": f"From {main_obj.id}, which object is closest in the restricted direction?",
            "answer": [target_obj.id],
            "type": "h3_constraint_object",
            "difficulty": "hard",
            "hypothesis": "H3",
            "rule_required": rule.description,
            "candidate_count": len(possible_answers),
            "chance_baseline": 1 / len(possible_answers),
            "rule_type": "restriction",
        })

    total_candidates = sum(len(items) for items in candidates_by_type.values())
    target_count = min(num_questions, total_candidates) if total_candidates > 0 else 0
    selected = balanced_sample_questions(candidates_by_type, target_count, rng)
    questions = []
    for idx, q in enumerate(selected, 1):
        q["id"] = f"RS{idx:02d}"
        questions.append(q)

    return questions


def generate_easy_questions(scene: Scene) -> List[Dict]:
    """Easy 질문 (기본 방향/거리/형태)"""
    questions = []
    objects = scene.objects

    if len(objects) >= 2:
        obj1, obj2 = objects[0], objects[1]
        direction = get_direction(obj1, obj2)
        questions.append({
            "id": "EASY_DIR_01",
            "q": f"Direction from {obj1.id} to {obj2.id}?",
            "correct_direction": direction,
            "type": "direction",
            "difficulty": "easy",
            "from_id": obj1.id,
            "to_id": obj2.id,
        })

    if len(objects) >= 4:
        obj1, obj2 = objects[2], objects[3]
        direction = get_direction(obj1, obj2)
        questions.append({
            "id": "EASY_DIR_02",
            "q": f"Direction from {obj1.id} to {obj2.id}?",
            "correct_direction": direction,
            "type": "direction",
            "difficulty": "easy",
            "from_id": obj1.id,
            "to_id": obj2.id,
        })

    ref_obj = objects[0]
    distances = [(obj.id, calc_2d_distance(ref_obj, obj)) for obj in objects[1:]]
    distances.sort(key=lambda x: x[1])
    closest = distances[0][0] if distances else objects[1].id
    questions.append({
        "id": "EASY_DIST_01",
        "q": f"Which object is closest to {ref_obj.id}?",
        "answer": [closest],
        "type": "distance",
        "difficulty": "easy",
        "ref_id": ref_obj.id,
        "candidate_ids": [obj.id for obj in objects if obj.id != ref_obj.id],
    })

    if len(objects) >= 4:
        obj1, obj2 = objects[1], objects[2]
        ref = objects[3]
        d1 = calc_2d_distance(ref, obj1)
        d2 = calc_2d_distance(ref, obj2)
        closer = obj1.id if d1 < d2 else obj2.id
        questions.append({
            "id": "EASY_DIST_02",
            "q": f"Which is closer to {ref.id}: {obj1.id} or {obj2.id}?",
            "answer": [closer],
            "type": "distance",
            "difficulty": "easy",
            "ref_id": ref.id,
            "candidate_ids": [obj1.id, obj2.id],
        })

    tallest = max(objects, key=lambda o: o.height)
    questions.append({
        "id": "EASY_SHAPE_01",
        "q": "Which object has the greatest height?",
        "answer": [tallest.id],
        "type": "shape",
        "difficulty": "easy",
    })

    return questions


def generate_distance_questions(
    scene: Scene,
    num_questions: int,
    rng: random.Random
) -> List[Dict]:
    """Distance 전용 질문 생성 (H4)"""
    objects = scene.objects
    candidates = []

    pair_per_ref = 3
    for ref in objects:
        others = [o for o in objects if o.id != ref.id]
        if len(others) < 2:
            continue

        distances = [(o.id, calc_2d_distance(ref, o)) for o in others]
        distances.sort(key=lambda x: x[1])
        closest = distances[0][0]
        farthest = distances[-1][0]

        candidates.append({
            "q": f"Which object is closest to {ref.id}?",
            "answer": [closest],
            "type": "distance",
            "difficulty": "hard",
            "ref_id": ref.id,
            "candidate_ids": [o.id for o in others],
        })
        candidates.append({
            "q": f"Which object is farthest from {ref.id}?",
            "answer": [farthest],
            "type": "distance",
            "difficulty": "hard",
            "ref_id": ref.id,
            "candidate_ids": [o.id for o in others],
        })

        pair_candidates = list(itertools.combinations(others, 2))
        rng.shuffle(pair_candidates)
        for obj_a, obj_b in pair_candidates[:min(pair_per_ref, len(pair_candidates))]:
            d_a = calc_2d_distance(ref, obj_a)
            d_b = calc_2d_distance(ref, obj_b)
            closer = obj_a.id if d_a < d_b else obj_b.id
            candidates.append({
                "q": f"Which is closer to {ref.id}: {obj_a.id} or {obj_b.id}?",
                "answer": [closer],
                "type": "distance",
                "difficulty": "hard",
                "ref_id": ref.id,
                "candidate_ids": [obj_a.id, obj_b.id],
            })

    rng.shuffle(candidates)
    selected = candidates[:num_questions] if num_questions > 0 else []
    for idx, q in enumerate(selected, 1):
        q["id"] = f"DIST_{idx:02d}"
    return selected


def generate_h2_relation_only_questions(
    scene: Scene,
    num_questions: int,
    rng: random.Random
) -> List[Dict]:
    """H2 관계 조합 질문 (좌표 없이 관계만으로 풀 수 있도록 설계)"""
    objects = scene.objects
    candidates = []

    for obj_a, obj_b, obj_c in itertools.permutations(objects, 3):
        dir_a_to_b = get_direction(obj_a, obj_b)
        dir_b_to_c = get_direction(obj_b, obj_c)
        dir_a_to_c = get_direction(obj_a, obj_c)

        if "SAME" in [dir_a_to_b, dir_b_to_c, dir_a_to_c]:
            continue

        relation_facts = [
            f"{obj_a.id} is {direction_to_phrase(dir_a_to_b)} of {obj_b.id}.",
            f"{obj_b.id} is {direction_to_phrase(dir_b_to_c)} of {obj_c.id}.",
        ]

        candidates.append({
            "q": f"Given the relations, what is the direction from {obj_a.id} to {obj_c.id}?",
            "correct_direction": dir_a_to_c,
            "type": "h2_relation_direction",
            "difficulty": "hard",
            "hypothesis": "H2",
            "relation_facts": relation_facts,
            "from_id": obj_a.id,
            "to_id": obj_c.id,
        })

    rng.shuffle(candidates)
    return candidates[:num_questions]


def generate_h2_conflict_questions(
    scene: Scene,
    num_questions: int,
    rng: random.Random
) -> List[Dict]:
    """H2 관계-좌표 충돌 질문 (잘못된 관계 제공)"""
    objects = scene.objects
    candidates = []

    for obj_a, obj_c in itertools.permutations(objects, 2):
        true_dir = get_direction(obj_a, obj_c)
        if true_dir == "SAME":
            continue
        wrong_dir = get_opposite_direction(true_dir)
        if wrong_dir == "SAME":
            continue

        relation_facts = [
            f"{obj_c.id} is {direction_to_phrase(wrong_dir)} of {obj_a.id}.",
        ]

        candidates.append({
            "q": f"From {obj_a.id}, what is the direction to {obj_c.id}?",
            "correct_direction": true_dir,
            "wrong_direction": wrong_dir,
            "type": "h2_conflict_direction",
            "difficulty": "hard",
            "hypothesis": "H2_conflict",
            "relation_facts": relation_facts,
            "from_id": obj_a.id,
            "to_id": obj_c.id,
        })

    rng.shuffle(candidates)
    return candidates[:num_questions]


# =============================================================================
# Hard questions (H1/H2)
# =============================================================================

def generate_hard_questions(scene: Scene, rng: random.Random, h2_count: int = 25) -> List[Dict]:
    """
    Hard 질문 (H1/H2)
    """
    questions = []
    objects = scene.objects
    obj_map = {obj.id: obj for obj in objects}

    q_id = 1

    # ===========================================
    # H1-type: 카테고리 필터 + 거리/방향
    # ===========================================

    categories = {
        "residential": get_objects_by_type(objects, "residential"),
        "commercial": get_objects_by_type(objects, "commercial"),
        "education": get_objects_by_type(objects, "education"),
        "medical": get_objects_by_type(objects, "medical"),
    }

    city_hall = obj_map.get("OBJ_01")

    # H1-1: 카테고리 중 OBJ_01 기준 최단
    for cat_name, cat_objs in categories.items():
        if cat_objs and city_hall:
            distances = [(o.id, calc_2d_distance(city_hall, o)) for o in cat_objs]
            distances.sort(key=lambda x: x[1])
            closest = distances[0][0]

            questions.append({
                "id": f"H1_{q_id:02d}",
                "q": f"Among {cat_name} objects, which is closest to OBJ_01?",
                "answer": [closest],
                "type": "h1_category_distance",
                "difficulty": "hard",
                "hypothesis": "H1",
                "ref_id": "OBJ_01",
                "candidate_ids": [o.id for o in cat_objs],
            })
            q_id += 1

    # H1-2: 카테고리 중 랜덤 기준 최장
    for cat_name, cat_objs in categories.items():
        if cat_objs and len(cat_objs) >= 2:
            ref = rng.choice([o for o in objects if o.obj_type != cat_name])
            distances = [(o.id, calc_2d_distance(ref, o)) for o in cat_objs]
            distances.sort(key=lambda x: x[1], reverse=True)
            farthest = distances[0][0]

            questions.append({
                "id": f"H1_{q_id:02d}",
                "q": f"Among {cat_name} objects, which is farthest from {ref.id}?",
                "answer": [farthest],
                "type": "h1_category_distance",
                "difficulty": "hard",
                "hypothesis": "H1",
                "ref_id": ref.id,
                "candidate_ids": [o.id for o in cat_objs],
            })
            q_id += 1

    # H1-3: 카테고리 중심 방향
    for cat_name, cat_objs in categories.items():
        if cat_objs and city_hall:
            avg_x = sum(o.x for o in cat_objs) / len(cat_objs)
            avg_y = sum(o.y for o in cat_objs) / len(cat_objs)
            center_obj = SpatialObject("TEMP", "temp", avg_x, avg_y, 0, 0, 0, 0, "", "")
            direction = get_direction(city_hall, center_obj)

            questions.append({
                "id": f"H1_{q_id:02d}",
                "q": f"From OBJ_01, what is the direction to the centroid of {cat_name} objects?",
                "correct_direction": direction,
                "type": "h1_category_direction",
                "difficulty": "hard",
                "hypothesis": "H1",
            })
            q_id += 1

    while len([q for q in questions if q.get("hypothesis") == "H1"]) < 15:
        cat_name = rng.choice(list(categories.keys()))
        cat_objs = categories[cat_name]
        if cat_objs:
            ref = rng.choice(objects)
            distances = [(o.id, calc_2d_distance(ref, o)) for o in cat_objs]
            distances.sort(key=lambda x: x[1])
            closest = distances[0][0]

            questions.append({
                "id": f"H1_{q_id:02d}",
                "q": f"Among {cat_name} objects, which is closest to {ref.id}?",
                "answer": [closest],
                "type": "h1_category_distance",
                "difficulty": "hard",
                "hypothesis": "H1",
                "ref_id": ref.id,
                "candidate_ids": [o.id for o in cat_objs],
            })
            q_id += 1

    # ===========================================
    # H2-type: 관계 조합 (좌표 없이 관계만 제공)
    # ===========================================
    h2_questions = generate_h2_relation_only_questions(scene, h2_count, rng)
    for idx, q in enumerate(h2_questions, 1):
        q["id"] = f"H2_{idx:02d}"
        questions.append(q)

    return questions


def create_format_forced_prompt(scene_text: str, question: str, q_type: str, extra_context: str = "") -> str:
    """형식 강제 프롬프트 생성"""
    format_guide = ""
    if "direction" in q_type:
        format_guide = "Output format: Direction: <N|NE|E|SE|S|SW|W|NW>"
    elif "count" in q_type:
        format_guide = "Output format: Count: <number>"
    else:
        format_guide = "Output format: Answer: <OBJ_XX>"

    lines = [
        "You are given a city map description.",
        "",
        scene_text,
    ]
    if extra_context:
        lines.extend(["", "[Extra Context]", extra_context])

    lines.extend([
        "",
        f"[Question] {question}",
        "",
        format_guide,
        "Do not add extra words.",
        "",
        "Response:"
    ])
    return "\n".join(lines)


def adapt_prompt_for_model(prompt: str, model: str) -> str:
    if model.startswith("llama3.1:8b"):
        if "Answer with exactly one line." not in prompt:
            return prompt.replace(
                "Do not add extra words.",
                "Answer with exactly one line.\nThe response must start with the exact label from the output format (Direction/Answer/Count).\nDo not add extra words.",
            )
    return prompt


def evaluate_response(response: str, question: Dict, has_rspec: bool = False) -> Tuple[bool, str, Dict]:
    """응답 평가"""
    import re

    q_type = question["type"]
    eval_details = {"extracted": None, "expected": None, "match_type": None, "format_ok": False}

    if "direction" in q_type:
        expected = question.get("correct_direction")
        eval_details["expected"] = expected
        match = re.search(r"Direction\s*:\s*([A-Za-z]+)", response, re.IGNORECASE)
        if match:
            extracted = normalize_direction(match.group(1))
            eval_details["format_ok"] = True
        else:
            extracted = normalize_direction(response)
        eval_details["extracted"] = extracted

        if extracted is None:
            return False, "no-direction", eval_details

        if extracted == expected:
            eval_details["match_type"] = "exact"
            return True, f"direction={extracted}", eval_details

        if expected in ADJACENT_DIRECTIONS and extracted in ADJACENT_DIRECTIONS[expected]:
            eval_details["match_type"] = "adjacent"
            return True, f"direction_adjacent={extracted}", eval_details

        return False, f"direction={extracted} expected={expected}", eval_details

    expected_answers = question.get("answer", [])
    if isinstance(expected_answers, str):
        expected_answers = [expected_answers]
    eval_details["expected"] = expected_answers

    match = re.search(r"Answer\s*:\s*(OBJ_\\d+)", response, re.IGNORECASE)
    if match:
        eval_details["format_ok"] = True
        extracted = match.group(1).upper()
        eval_details["extracted"] = extracted
        if extracted in expected_answers:
            eval_details["match_type"] = "format_exact"
            return True, f"answer={extracted}", eval_details

    response_upper = response.upper()
    for ans in expected_answers:
        if ans.upper() in response_upper:
            eval_details["extracted"] = ans
            eval_details["match_type"] = "keyword"
            return True, f"answer={ans}", eval_details

    return False, "no-match", eval_details


def run_level_test(
    scene: Scene,
    level_name: str,
    formatter,
    questions: List[Dict],
    has_rspec: bool = False,
    include_question_context: bool = False,
    include_distance_context: bool = False,
    length_match_rules: bool = False,
    rng: Optional[random.Random] = None,
) -> Dict:
    """단일 레벨 테스트"""
    results = {
        "correct": 0,
        "total": 0,
        "details": [],
        "by_type": {},
        "by_hypothesis": {},
        "format_ok": 0,
        "format_total": 0,
        "chance_baseline_sum": 0.0,
        "chance_baseline_count": 0,
    }
    scene_text = formatter(scene)

    for q in questions:
        context_parts = []
        if include_question_context and q.get("relation_facts"):
            context_parts.append("\n".join(q["relation_facts"]))
        if include_distance_context and q.get("ref_id"):
            facts = build_distance_facts(scene, q["ref_id"], q.get("candidate_ids", []))
            if facts:
                context_parts.append("\n".join(facts))
        if length_match_rules and rng:
            rule_lines = build_rule_lines(scene)
            rule_text = "\n".join(rule_lines)
            noise_lines = build_length_match_noise(len(rule_text), rng)
            if noise_lines:
                context_parts.append("\n".join(noise_lines))

        extra_context = "\n".join(context_parts).strip()
        prompt = create_format_forced_prompt(scene_text, q["q"], q["type"], extra_context=extra_context)
        prompt = adapt_prompt_for_model(prompt, MODEL)

        try:
            start_time = time.time()
            response = call_model(prompt)
            elapsed = time.time() - start_time

            is_correct, note, eval_details = evaluate_response(response, q, has_rspec)
            if REQUEST_PAUSE_SEC > 0:
                time.sleep(REQUEST_PAUSE_SEC)

            results["total"] += 1
            if is_correct:
                results["correct"] += 1

            results["format_total"] += 1
            if eval_details.get("format_ok"):
                results["format_ok"] += 1

            if q.get("chance_baseline"):
                results["chance_baseline_sum"] += q["chance_baseline"]
                results["chance_baseline_count"] += 1

            qtype = q["type"]
            if qtype not in results["by_type"]:
                results["by_type"][qtype] = {"correct": 0, "total": 0}
            results["by_type"][qtype]["total"] += 1
            if is_correct:
                results["by_type"][qtype]["correct"] += 1

            hypothesis = q.get("hypothesis", "")
            if hypothesis:
                if hypothesis not in results["by_hypothesis"]:
                    results["by_hypothesis"][hypothesis] = {"correct": 0, "total": 0}
                results["by_hypothesis"][hypothesis]["total"] += 1
                if is_correct:
                    results["by_hypothesis"][hypothesis]["correct"] += 1

            results["details"].append({
                "id": q.get("id", "?"),
                "question": q["q"],
                "response": response[:200],
                "correct": is_correct,
                "note": note,
                "type": qtype,
                "difficulty": q.get("difficulty", ""),
                "hypothesis": hypothesis,
                "time": elapsed,
                "format_ok": eval_details.get("format_ok"),
                "eval": eval_details,
                "from_id": q.get("from_id"),
                "to_id": q.get("to_id"),
                "wrong_direction": q.get("wrong_direction"),
            })

        except Exception as e:
            results["total"] += 1
            results["details"].append({
                "id": q.get("id", "?"),
                "question": q["q"],
                "error": str(e),
                "correct": False,
                "type": q["type"]
            })

    return results


def run_full_experiment(
    scenes: List[Scene] = None,
    verbose: bool = True,
    h2_per_scene: int = 25,
    h3_per_scene: int = 35,
    h4_per_scene: int = 34,
    seed: int = DEFAULT_SEED,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    emit_summary: bool = True,
) -> Dict:
    """전체 실험 실행"""
    if scenes is None:
        scenes = get_all_scenes()

    rng = random.Random(seed)
    random.seed(seed)

    all_results = {}

    print("=" * 80)
    print("LLM Spatial Reasoning Experiment (paper)")
    print("=" * 80)
    print(f"\nScenes: {len(scenes)} | Seed: {seed}")
    print("Levels: L1, L2, L3a, L3b, L4")
    print("Question sets: Easy, Hard(H1/H2), R_spec(H3), Distance(H4)")
    print("=" * 80)

    for scene_idx, scene in enumerate(scenes):
        print(f"\n{'━' * 80}")
        print(f"[장면 {scene_idx + 1}/{len(scenes)}] {scene.name}")
        print(f"객체 수: {len(scene.objects)}, 규칙 수: {len(scene.rules)}")
        print(f"{'━' * 80}")

        # 질문 생성
        easy_questions = generate_easy_questions(scene)
        hard_questions = generate_hard_questions(scene, rng, h2_count=h2_per_scene)
        rspec_questions = generate_rspec_constraint_questions(scene, h3_per_scene, rng)
        distance_questions = generate_distance_questions(scene, h4_per_scene, rng)
        h2_only_questions = [q for q in hard_questions if q.get("hypothesis") == "H2"]

        print(
            "Easy: {easy}, Hard: {hard}, R_spec: {rspec}, Distance: {dist}".format(
                easy=len(easy_questions),
                hard=len(hard_questions),
                rspec=len(rspec_questions),
                dist=len(distance_questions),
            )
        )

        scene_results = {}

        # ===========================================
        # Easy 질문: L1-L4 (ceiling effect 확인)
        # ===========================================
        print(f"\n  [Easy 질문셋]")
        for level_name, formatter in [
            ("L1_easy", format_level1),
            ("L2_easy", format_level2),
            ("L3a_easy", format_level3a),
            ("L3b_easy", format_level3b),
        ]:
            print(f"    {level_name}: ", end="", flush=True)
            results = run_level_test(scene, level_name, formatter, easy_questions,
                                    has_rspec=(level_name == "L3b_easy"))
            scene_results[level_name] = results
            acc = (results["correct"] / results["total"] * 100) if results["total"] > 0 else 0
            print(f"{results['correct']}/{results['total']} ({acc:.1f}%)")

        # ===========================================
        # Hard 질문: L1-L4 (H1/H2 효과 관찰)
        # ===========================================
        print(f"\n  [Hard 질문셋 - H1/H2 가설 테스트]")
        for level_name, formatter in [
            ("L1_hard", format_level1),
            ("L2_hard", format_level2),
            ("L3a_hard", format_level3a),
            ("L3b_hard", format_level3b),
        ]:
            print(f"    {level_name}: ", end="", flush=True)
            include_context = level_name in ["L3a_hard", "L3b_hard"]
            results = run_level_test(scene, level_name, formatter, hard_questions,
                                    has_rspec=(level_name == "L3b_hard"),
                                    include_question_context=include_context)
            scene_results[level_name] = results
            acc = (results["correct"] / results["total"] * 100) if results["total"] > 0 else 0

            # 가설별 상세
            h1_stats = results["by_hypothesis"].get("H1", {"correct": 0, "total": 0})
            h2_stats = results["by_hypothesis"].get("H2", {"correct": 0, "total": 0})
            h1_acc = (h1_stats["correct"] / h1_stats["total"] * 100) if h1_stats["total"] > 0 else 0
            h2_acc = (h2_stats["correct"] / h2_stats["total"] * 100) if h2_stats["total"] > 0 else 0

            print(f"{acc:.1f}% (H1:{h1_acc:.0f}%, H2:{h2_acc:.0f}%)")

        # ===========================================
        # 길이 매칭 컨트롤 (L2 + 노이즈)
        # ===========================================
        print(f"\n  [Length-Matched Control]")
        level_name = "L2_lenmatch_hard"
        print(f"    {level_name}: ", end="", flush=True)
        results = run_level_test(
            scene,
            level_name,
            lambda sc: format_level2_lenmatch(sc, rng),
            hard_questions,
        )
        scene_results[level_name] = results
        acc = (results["correct"] / results["total"] * 100) if results["total"] > 0 else 0
        print(f"{results['correct']}/{results['total']} ({acc:.1f}%)")

        # ===========================================
        # H2 관계 전용: 좌표 제거 컨트롤
        # ===========================================
        print(f"\n  [H2 Relation-Only (No-Coord Control)]")
        for level_name, formatter, include_context in [
            ("L2_sem_only_h2", format_level2_semantic_only, False),
            ("L3a_rel_only_h2", format_level3a_rel_only, True),
        ]:
            print(f"    {level_name}: ", end="", flush=True)
            results = run_level_test(
                scene,
                level_name,
                formatter,
                h2_only_questions,
                include_question_context=include_context,
            )
            scene_results[level_name] = results
            acc = (results["correct"] / results["total"] * 100) if results["total"] > 0 else 0
            print(f"{results['correct']}/{results['total']} ({acc:.1f}%)")

        # ===========================================
        # H2 관계-좌표 충돌 테스트
        # ===========================================
        print(f"\n  [H2 Conflict (Relation vs Coordinate)]")
        h2_conflict_questions = generate_h2_conflict_questions(scene, h2_per_scene, rng)
        for idx, q in enumerate(h2_conflict_questions, 1):
            q["id"] = f"H2C_{idx:02d}"

        for level_name, formatter, include_context in [
            ("L2_h2_conflict", format_level2, False),
            ("L3a_h2_conflict", format_level3a, True),
        ]:
            print(f"    {level_name}: ", end="", flush=True)
            results = run_level_test(
                scene,
                level_name,
                formatter,
                h2_conflict_questions,
                include_question_context=include_context,
            )
            scene_results[level_name] = results
            acc = (results["correct"] / results["total"] * 100) if results["total"] > 0 else 0
            print(f"{results['correct']}/{results['total']} ({acc:.1f}%)")

        # ===========================================
        # R_spec 질문: L3a vs L3b (제약 추론)
        # ===========================================
        print(f"\n  [R_spec 제약 추론 - H3 가설 테스트]")
        for level_name, formatter, has_rspec in [
            ("L3a_rspec", format_level3a, False),
            ("L3b_rspec", format_level3b, True),
        ]:
            print(f"    {level_name}: ", end="", flush=True)
            results = run_level_test(scene, level_name, formatter, rspec_questions, has_rspec)
            scene_results[level_name] = results
            acc = (results["correct"] / results["total"] * 100) if results["total"] > 0 else 0
            print(f"{results['correct']}/{results['total']} ({acc:.1f}%)")

        # ===========================================
        # L4 Distance 테스트 (H4 가설)
        # ===========================================
        print(f"\n  [L4 Distance Explicit - H4 가설 테스트]")
        # Distance 질문만 추출
        for level_name, formatter in [
            ("L3b_dist", format_level3b),
            ("L4_dist", format_level4),
        ]:
            print(f"    {level_name}: ", end="", flush=True)
            results = run_level_test(
                scene,
                level_name,
                formatter,
                distance_questions,
                True,
                include_distance_context=(level_name == "L4_dist"),
            )
            scene_results[level_name] = results
            acc = (results["correct"] / results["total"] * 100) if results["total"] > 0 else 0
            print(f"{results['correct']}/{results['total']} ({acc:.1f}%)")

        all_results[scene.name] = scene_results

    # 종합 결과
    if emit_summary:
        print_summary(all_results)

    # 결과 저장
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_model = MODEL.replace(":", "_")
    result_file = f"paper_result_{safe_model}_seed{seed}_{timestamp}.json"
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    result_file = output_path / result_file
    with open(result_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n결과 저장: {result_file}")

    return all_results


def run_h2_conflict_only(
    scenes: List[Scene] = None,
    h2_per_scene: int = 25,
    seed: int = DEFAULT_SEED,
    output_dir: str = DEFAULT_OUTPUT_DIR,
) -> Dict:
    """H2 관계-좌표 충돌 전용 실험"""
    if scenes is None:
        scenes = get_all_scenes()

    rng = random.Random(seed)
    random.seed(seed)
    all_results = {}

    print("=" * 80)
    print("H2 Conflict Experiment")
    print("=" * 80)
    print(f"\nScenes: {len(scenes)} | Seed: {seed}")
    print("Levels: L2, L3a (conflict)")
    print("=" * 80)

    for scene_idx, scene in enumerate(scenes):
        print(f"\n{'━' * 80}")
        print(f"[Scene {scene_idx + 1}/{len(scenes)}] {scene.name}")
        print(f"Objects: {len(scene.objects)}, Rules: {len(scene.rules)}")
        print(f"{'━' * 80}")

        h2_conflict_questions = generate_h2_conflict_questions(scene, h2_per_scene, rng)
        for idx, q in enumerate(h2_conflict_questions, 1):
            q["id"] = f"H2C_{idx:02d}"

        scene_results = {}
        for level_name, formatter, include_context in [
            ("L2_h2_conflict", format_level2, False),
            ("L3a_h2_conflict", format_level3a, True),
        ]:
            print(f"    {level_name}: ", end="", flush=True)
            results = run_level_test(
                scene,
                level_name,
                formatter,
                h2_conflict_questions,
                include_question_context=include_context,
            )
            scene_results[level_name] = results
            acc = (results["correct"] / results["total"] * 100) if results["total"] > 0 else 0
            print(f"{results['correct']}/{results['total']} ({acc:.1f}%)")

        all_results[scene.name] = scene_results

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_model = MODEL.replace(":", "_")
    result_file = f"h2_conflict_{safe_model}_seed{seed}_{timestamp}.json"
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    result_file = output_path / result_file
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n결과 저장: {result_file}")

    return all_results


def aggregate_results(runs: List[Dict]) -> Dict:
    """여러 실행 결과를 합산"""
    aggregated: Dict[str, Dict[str, Dict]] = {}

    for run in runs:
        for scene_name, scene_results in run.items():
            scene_bucket = aggregated.setdefault(scene_name, {})
            for level_name, results in scene_results.items():
                level_bucket = scene_bucket.setdefault(level_name, {
                    "correct": 0,
                    "total": 0,
                    "by_hypothesis": {},
                    "format_ok": 0,
                    "format_total": 0,
                    "chance_baseline_sum": 0.0,
                    "chance_baseline_count": 0,
                })

                level_bucket["correct"] += results.get("correct", 0)
                level_bucket["total"] += results.get("total", 0)
                level_bucket["format_ok"] += results.get("format_ok", 0)
                level_bucket["format_total"] += results.get("format_total", 0)
                level_bucket["chance_baseline_sum"] += results.get("chance_baseline_sum", 0.0)
                level_bucket["chance_baseline_count"] += results.get("chance_baseline_count", 0)

                for h, stats in results.get("by_hypothesis", {}).items():
                    if h not in level_bucket["by_hypothesis"]:
                        level_bucket["by_hypothesis"][h] = {"correct": 0, "total": 0}
                    level_bucket["by_hypothesis"][h]["correct"] += stats.get("correct", 0)
                    level_bucket["by_hypothesis"][h]["total"] += stats.get("total", 0)

    return aggregated


def build_pairs(
    all_results: Dict,
    level_a: str,
    level_b: str,
    hypothesis: Optional[str] = None,
    q_type_contains: Optional[str] = None,
) -> List[Tuple[bool, bool]]:
    pairs: List[Tuple[bool, bool]] = []
    for scene_results in all_results.values():
        if level_a not in scene_results or level_b not in scene_results:
            continue
        details_a = scene_results[level_a].get("details", [])
        details_b = scene_results[level_b].get("details", [])

        map_a: Dict[str, bool] = {}
        for d in details_a:
            if hypothesis and d.get("hypothesis") != hypothesis:
                continue
            if q_type_contains and q_type_contains not in d.get("type", ""):
                continue
            map_a[d["id"]] = bool(d.get("correct"))

        for d in details_b:
            if hypothesis and d.get("hypothesis") != hypothesis:
                continue
            if q_type_contains and q_type_contains not in d.get("type", ""):
                continue
            qid = d.get("id")
            if qid in map_a:
                pairs.append((map_a[qid], bool(d.get("correct"))))

    return pairs


def mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    half = 0.5 ** n
    cdf = 0.0
    for i in range(0, k + 1):
        cdf += math.comb(n, i) * half
    p = min(1.0, 2.0 * cdf)
    return p


def bootstrap_ci(
    pairs: List[Tuple[bool, bool]],
    n_boot: int = 1000,
    seed: int = 0,
) -> Tuple[float, float]:
    if not pairs:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(pairs)
    samples = []
    for _ in range(n_boot):
        s = 0
        for _ in range(n):
            a, b = pairs[rng.randrange(n)]
            s += (1 if b else 0) - (1 if a else 0)
        samples.append(s / n)
    samples.sort()
    low = samples[int(0.025 * n_boot)]
    high = samples[int(0.975 * n_boot)]
    return (low, high)


def summarize_pairs(pairs: List[Tuple[bool, bool]]) -> Dict:
    n = len(pairs)
    if n == 0:
        return {
            "n": 0,
            "effect": 0.0,
            "b": 0,
            "c": 0,
            "p": 1.0,
            "ci": (0.0, 0.0),
        }
    diffs = [(1 if b else 0) - (1 if a else 0) for a, b in pairs]
    effect = sum(diffs) / n
    b = sum(1 for a, b in pairs if (not a) and b)
    c = sum(1 for a, b in pairs if a and (not b))
    p = mcnemar_exact_p(b, c)
    ci = bootstrap_ci(pairs)
    return {"n": n, "effect": effect, "b": b, "c": c, "p": p, "ci": ci}


def print_summary(all_results: Dict, pair_runs: Optional[List[Dict]] = None):
    """종합 결과 출력"""
    if pair_runs is None:
        pair_runs = [all_results]
    print("\n" + "=" * 80)
    print("종합 결과 분석")
    print("=" * 80)

    # 레벨별 집계
    level_totals = {}
    for scene_name, scene_results in all_results.items():
        for level_name, results in scene_results.items():
            if level_name not in level_totals:
                level_totals[level_name] = {
                    "correct": 0,
                    "total": 0,
                    "by_hypothesis": {},
                    "format_ok": 0,
                    "format_total": 0,
                    "chance_baseline_sum": 0.0,
                    "chance_baseline_count": 0,
                }
            level_totals[level_name]["correct"] += results["correct"]
            level_totals[level_name]["total"] += results["total"]
            level_totals[level_name]["format_ok"] += results.get("format_ok", 0)
            level_totals[level_name]["format_total"] += results.get("format_total", 0)
            level_totals[level_name]["chance_baseline_sum"] += results.get("chance_baseline_sum", 0.0)
            level_totals[level_name]["chance_baseline_count"] += results.get("chance_baseline_count", 0)

            for h, stats in results.get("by_hypothesis", {}).items():
                if h not in level_totals[level_name]["by_hypothesis"]:
                    level_totals[level_name]["by_hypothesis"][h] = {"correct": 0, "total": 0}
                level_totals[level_name]["by_hypothesis"][h]["correct"] += stats["correct"]
                level_totals[level_name]["by_hypothesis"][h]["total"] += stats["total"]

    # Easy 결과 (ceiling effect 확인)
    print("\n[1] Easy 질문 (Ceiling Effect 확인)")
    print("-" * 50)
    for level in ["L1_easy", "L2_easy", "L3a_easy", "L3b_easy"]:
        if level in level_totals:
            stats = level_totals[level]
            acc = (stats["correct"] / stats["total"] * 100) if stats["total"] > 0 else 0
            bar = "#" * int(acc / 5)
            fmt_rate = (stats["format_ok"] / stats["format_total"] * 100) if stats["format_total"] > 0 else 0
            print(f"  {level:12s}: {acc:5.1f}% {bar} (format {fmt_rate:.1f}%)")

    # Hard 결과 (H1/H2)
    print("\n[2] Hard 질문 - H1(카테고리)/H2(상대위치) 효과")
    print("-" * 50)

    print("  전체 정확도:")
    for level in ["L1_hard", "L2_hard", "L3a_hard", "L3b_hard"]:
        if level in level_totals:
            stats = level_totals[level]
            acc = (stats["correct"] / stats["total"] * 100) if stats["total"] > 0 else 0
            bar = "#" * int(acc / 5)
            fmt_rate = (stats["format_ok"] / stats["format_total"] * 100) if stats["format_total"] > 0 else 0
            print(f"    {level:12s}: {acc:5.1f}% {bar} (format {fmt_rate:.1f}%)")

    print("\n  H1 질문 (카테고리 필터 필요, L2 효과 기대):")
    for level in ["L1_hard", "L2_hard", "L3a_hard", "L3b_hard"]:
        if level in level_totals:
            h1 = level_totals[level]["by_hypothesis"].get("H1", {"correct": 0, "total": 0})
            acc = (h1["correct"] / h1["total"] * 100) if h1["total"] > 0 else 0
            print(f"    {level:12s}: {acc:5.1f}% ({h1['correct']}/{h1['total']})")

    # H1 효과 계산
    l1_h1 = level_totals.get("L1_hard", {}).get("by_hypothesis", {}).get("H1", {"correct": 0, "total": 1})
    l2_h1 = level_totals.get("L2_hard", {}).get("by_hypothesis", {}).get("H1", {"correct": 0, "total": 1})
    l1_h1_acc = (l1_h1["correct"] / l1_h1["total"] * 100) if l1_h1["total"] > 0 else 0
    l2_h1_acc = (l2_h1["correct"] / l2_h1["total"] * 100) if l2_h1["total"] > 0 else 0
    h1_effect = l2_h1_acc - l1_h1_acc
    print(f"  → H1 효과 (L2-L1): {h1_effect:+.1f}%p {'✓ 지지' if h1_effect > 5 else '✗ 기각'}")

    print("\n  H2 질문 (상대 위치 추론, L3 효과 기대):")
    for level in ["L1_hard", "L2_hard", "L3a_hard", "L3b_hard"]:
        if level in level_totals:
            h2 = level_totals[level]["by_hypothesis"].get("H2", {"correct": 0, "total": 0})
            acc = (h2["correct"] / h2["total"] * 100) if h2["total"] > 0 else 0
            print(f"    {level:12s}: {acc:5.1f}% ({h2['correct']}/{h2['total']})")

    # H2 효과 계산
    l2_h2 = level_totals.get("L2_hard", {}).get("by_hypothesis", {}).get("H2", {"correct": 0, "total": 1})
    l3a_h2 = level_totals.get("L3a_hard", {}).get("by_hypothesis", {}).get("H2", {"correct": 0, "total": 1})
    l2_h2_acc = (l2_h2["correct"] / l2_h2["total"] * 100) if l2_h2["total"] > 0 else 0
    l3a_h2_acc = (l3a_h2["correct"] / l3a_h2["total"] * 100) if l3a_h2["total"] > 0 else 0
    h2_effect = l3a_h2_acc - l2_h2_acc
    print(f"  → H2 효과 (L3a-L2): {h2_effect:+.1f}%p {'✓ 지지' if h2_effect > 5 else '✗ 기각'}")

    print("\n  Length-matched control (L2 + noise):")
    if "L2_lenmatch_hard" in level_totals:
        stats = level_totals["L2_lenmatch_hard"]
        acc = (stats["correct"] / stats["total"] * 100) if stats["total"] > 0 else 0
        fmt_rate = (stats["format_ok"] / stats["format_total"] * 100) if stats["format_total"] > 0 else 0
        print(f"    L2_lenmatch_hard: {acc:5.1f}% (format {fmt_rate:.1f}%)")

    print("\n  H2 relation-only (no-coord control):")
    for level in ["L2_sem_only_h2", "L3a_rel_only_h2"]:
        if level in level_totals:
            stats = level_totals[level]
            acc = (stats["correct"] / stats["total"] * 100) if stats["total"] > 0 else 0
            fmt_rate = (stats["format_ok"] / stats["format_total"] * 100) if stats["format_total"] > 0 else 0
            print(f"    {level:18s}: {acc:5.1f}% (format {fmt_rate:.1f}%)")

    # R_spec 결과 (H3)
    print("\n[3] R_spec 제약 추론 - H3 효과")
    print("-" * 50)
    l3a_rspec = level_totals.get("L3a_rspec", {"correct": 0, "total": 1})
    l3b_rspec = level_totals.get("L3b_rspec", {"correct": 0, "total": 1})
    l3a_acc = (l3a_rspec["correct"] / l3a_rspec["total"] * 100) if l3a_rspec["total"] > 0 else 0
    l3b_acc = (l3b_rspec["correct"] / l3b_rspec["total"] * 100) if l3b_rspec["total"] > 0 else 0

    print(f"  L3a (규칙 없음): {l3a_acc:5.1f}% ({l3a_rspec['correct']}/{l3a_rspec['total']})")
    print(f"  L3b (규칙 있음): {l3b_acc:5.1f}% ({l3b_rspec['correct']}/{l3b_rspec['total']})")
    chance_base = 0.0
    if l3b_rspec.get("chance_baseline_count", 0) > 0:
        chance_base = l3b_rspec["chance_baseline_sum"] / l3b_rspec["chance_baseline_count"] * 100
    print(f"  Chance baseline (rule-required): {chance_base:5.1f}%")
    h3_effect = l3b_acc - l3a_acc
    print(f"  → H3 효과: {h3_effect:+.1f}%p {'✓ 지지' if h3_effect > 10 else '✗ 기각'}")

    # L4 Distance 결과 (H4)
    print("\n[4] Distance Explicit - H4 효과")
    print("-" * 50)
    l3b_dist = level_totals.get("L3b_dist", {"correct": 0, "total": 1})
    l4_dist = level_totals.get("L4_dist", {"correct": 0, "total": 1})
    l3b_dist_acc = (l3b_dist["correct"] / l3b_dist["total"] * 100) if l3b_dist["total"] > 0 else 0
    l4_dist_acc = (l4_dist["correct"] / l4_dist["total"] * 100) if l4_dist["total"] > 0 else 0

    print(f"  L3b (거리 테이블 없음): {l3b_dist_acc:5.1f}%")
    print(f"  L4  (거리 테이블 있음): {l4_dist_acc:5.1f}%")
    h4_effect = l4_dist_acc - l3b_dist_acc
    print(f"  → H4 효과: {h4_effect:+.1f}%p {'✓ 지지' if h4_effect > 5 else '✗ 기각'}")

    # 최종 요약
    print("\n" + "=" * 80)
    print("가설 검증 요약")
    print("=" * 80)
    print(f"  H1 (의미론적 정보 효과):  L2-L1 = {h1_effect:+.1f}%p")
    print(f"  H2 (관계적 컨텍스트 효과): L3a-L2 = {h2_effect:+.1f}%p")
    print(f"  H3 (도시 규칙 효과):       L3b-L3a = {h3_effect:+.1f}%p")
    print(f"  H4 (명시적 거리 효과):     L4-L3b = {h4_effect:+.1f}%p")

    # 통계 요약 (paired bootstrap + McNemar)
    print("\n" + "=" * 80)
    print("통계적 검정 요약 (paired bootstrap 95% CI + McNemar)")
    print("=" * 80)

    def build_pairs_from_runs(level_a, level_b, hypothesis=None, q_type_contains=None):
        combined = []
        for run in pair_runs or []:
            combined.extend(build_pairs(run, level_a, level_b, hypothesis, q_type_contains))
        return combined

    h1_pairs = build_pairs_from_runs("L1_hard", "L2_hard", hypothesis="H1")
    h2_pairs = build_pairs_from_runs("L2_hard", "L3a_hard", hypothesis="H2")
    h3_pairs = build_pairs_from_runs("L3a_rspec", "L3b_rspec", hypothesis="H3")
    h4_pairs = build_pairs_from_runs("L3b_dist", "L4_dist", q_type_contains="distance")
    lenmatch_pairs = build_pairs_from_runs("L2_hard", "L2_lenmatch_hard")
    h2_control_pairs = build_pairs_from_runs("L2_sem_only_h2", "L3a_rel_only_h2")

    for label, pairs in [
        ("H1 (L2-L1)", h1_pairs),
        ("H2 (L3a-L2)", h2_pairs),
        ("H3 (L3b-L3a)", h3_pairs),
        ("H4 (L4-L3b)", h4_pairs),
        ("Length-match (L2_lenmatch-L2)", lenmatch_pairs),
        ("H2 no-coord control (L3a_rel_only-L2_sem_only)", h2_control_pairs),
    ]:
        stats = summarize_pairs(pairs)
        if stats["n"] == 0:
            print(f"  {label:<40s}: n=0 (skip)")
            continue
        ci_low, ci_high = stats["ci"]
        print(
            f"  {label:<40s}: n={stats['n']}, "
            f"effect={stats['effect']*100:+.1f}%p, "
            f"CI[{ci_low*100:+.1f}, {ci_high*100:+.1f}], "
            f"McNemar p={stats['p']:.4f}"
        )


def show_scene_info():
    """장면 정보 출력"""
    scenes = get_all_scenes()

    print("=" * 80)
    print("v5 실험 장면 정보")
    print("=" * 80)

    for i, scene in enumerate(scenes):
        print(f"\n[{i+1}] {scene.name}")
        print(f"    객체: {len(scene.objects)}개, 규칙: {len(scene.rules)}개")

        print("\n    [객체 목록]")
        for obj in scene.objects:
            print(f"      - {obj.id}: {obj.name} ({obj.function}) @ ({obj.x}, {obj.y})")

        print("\n    [규칙]")
        for rule in scene.rules:
            print(f"      - [{rule.rule_type}] {rule.description}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Paper Spatial Reasoning Experiment")
    parser.add_argument("--run", action="store_true", help="run experiments")
    parser.add_argument("--info", action="store_true", help="show scene info")
    parser.add_argument("--scene", type=int, help="run a single scene (1-3)")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="model name")
    parser.add_argument("--models", type=str, help="comma-separated model list")
    parser.add_argument("--provider", type=str, default=MODEL_PROVIDER, choices=["ollama", "openai", "anthropic"], help="model provider")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed")
    parser.add_argument("--h2-per-scene", type=int, default=25, help="H2 questions per scene")
    parser.add_argument("--h3-per-scene", type=int, default=35, help="H3 questions per scene")
    parser.add_argument("--h4-per-scene", type=int, default=34, help="H4 distance questions per scene")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR, help="output directory")
    parser.add_argument("--repeat", type=int, default=1, help="repeat runs with seed+offset")
    parser.add_argument("--seeds", type=str, help="comma-separated seeds")
    parser.add_argument("--gis", action="store_true", help="include GIS scene (Daejeon City Hall)")
    parser.add_argument("--gis-only", action="store_true", help="run only the GIS scene")
    parser.add_argument("--gis-path", type=str, default="experiments/gis/daejeon_cityhall_scene.json", help="GIS scene JSON path")
    parser.add_argument("--gis-max-objects", type=int, default=12, help="max objects for GIS scene")
    parser.add_argument("--h2-conflict-only", action="store_true", help="run H2 conflict experiment only")
    args = parser.parse_args()

    MODEL_PROVIDER = args.provider

    if args.info:
        show_scene_info()
    elif args.run:
        scenes = None
        if args.scene:
            all_scenes = get_all_scenes()
            if 1 <= args.scene <= len(all_scenes):
                scenes = [all_scenes[args.scene - 1]]
            else:
                print(f"invalid scene index: {args.scene} (1-{len(all_scenes)})")
                raise SystemExit(1)
        if args.gis or args.gis_only:
            gis_scene = load_gis_scene(args.gis_path, seed=args.seed, max_objects=args.gis_max_objects)
            if args.gis_only:
                scenes = [gis_scene]
            else:
                if scenes is None:
                    scenes = get_all_scenes()
                scenes = scenes + [gis_scene]

        models = []
        if args.models:
            models = [m.strip() for m in args.models.split(',') if m.strip()]
        else:
            models = [args.model]

        seeds = []
        if args.seeds:
            seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        else:
            seeds = [args.seed + i for i in range(max(1, args.repeat))]

        for model in models:
            globals()['MODEL'] = model
            print("=" * 80)
            print(f"model: {MODEL}")
            print("=" * 80)

            runs = []
            for seed in seeds:
                if args.h2_conflict_only:
                    results = run_h2_conflict_only(
                        scenes=scenes,
                        h2_per_scene=args.h2_per_scene,
                        seed=seed,
                        output_dir=args.output_dir,
                    )
                    runs.append(results)
                else:
                    results = run_full_experiment(
                        scenes=scenes,
                        h2_per_scene=args.h2_per_scene,
                        h3_per_scene=args.h3_per_scene,
                        h4_per_scene=args.h4_per_scene,
                        seed=seed,
                        output_dir=args.output_dir,
                        emit_summary=False,
                    )
                    runs.append(results)

            if not args.h2_conflict_only:
                if len(runs) == 1:
                    print_summary(runs[0], pair_runs=runs)
                else:
                    aggregated = aggregate_results(runs)
                    print_summary(aggregated, pair_runs=runs)
    else:
        show_scene_info()
        print("")
        print("example: python paper/experiment_paper.py --run")
        print("example: python paper/experiment_paper.py --run --scene 1")
