"""
Build a GIS scene from OSM (Daejeon Station area) and render a PNG figure.

Outputs:
- paper/gis/daejeon_station_osm.json (raw OSM response)
- paper/gis/daejeon_station_scene.json (parsed nodes/roads/POIs)
- paper/figures/daejeon_station_osm.png (road + POI plot)
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

try:
    import matplotlib.pyplot as plt
except Exception as exc:  # pragma: no cover
    raise SystemExit("matplotlib is required to render figures") from exc


OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.nchc.org.tw/api/interpreter",
]

# Daejeon City Hall (approx)
DEFAULT_CENTER_LAT = 36.3504
DEFAULT_CENTER_LON = 127.3845
DEFAULT_HALF_SIZE_M = 600  # ~1.2km x 1.2km (~1.4 km^2)


@dataclass
class Poi:
    node_id: int
    name: str
    category: str
    lat: float
    lon: float
    x: float
    y: float
    tags: Dict[str, str]


@dataclass
class AreaPolygon:
    category: str
    coords: List[Tuple[float, float]]


@dataclass
class RoadSegment:
    coords: List[Tuple[float, float]]
    highway: str
    width_m: float
    name: str


CATEGORY_COLORS = {
    "transportation": "#d62728",
    "commercial": "#ff7f0e",
    "education": "#1f77b4",
    "medical": "#2ca02c",
    "government": "#9467bd",
    "park": "#8c564b",
    "other": "#7f7f7f",
}

AREA_COLORS = {
    "park": "#c8e6c9",
    "residential": "#f2e6d8",
    "commercial": "#fff1b8",
    "industrial": "#e0e0e0",
    "education": "#dbe9ff",
    "medical": "#d9f2d9",
    "water": "#cfe8f7",
    "other": "#f5f5f5",
}

AREA_EDGE_COLOR = "#b0c4de"

ROAD_WIDTHS_M = {
    "motorway": 7.0,
    "trunk": 6.0,
    "primary": 5.0,
    "secondary": 4.0,
    "tertiary": 3.5,
    "unclassified": 3.0,
    "residential": 3.0,
    "service": 2.5,
    "living_street": 2.5,
    "pedestrian": 3.0,
    "cycleway": 1.6,
    "footway": 1.2,
    "path": 1.0,
    "track": 2.0,
}


def meters_to_degrees(lat: float, meters: float) -> Tuple[float, float]:
    lat_deg = meters / 111_320.0
    lon_deg = meters / (111_320.0 * math.cos(math.radians(lat)))
    return lat_deg, lon_deg


def build_bbox(lat: float, lon: float, half_size_m: float) -> Tuple[float, float, float, float]:
    dlat, dlon = meters_to_degrees(lat, half_size_m)
    south = lat - dlat
    north = lat + dlat
    west = lon - dlon
    east = lon + dlon
    return south, west, north, east


def latlon_to_xy(lat: float, lon: float, lat0: float, lon0: float) -> Tuple[float, float]:
    dlat = (lat - lat0) * 111_320.0
    dlon = (lon - lon0) * 111_320.0 * math.cos(math.radians(lat0))
    return dlon, dlat


def overpass_query(bbox: Tuple[float, float, float, float], urls: Optional[List[str]] = None) -> Dict:
    south, west, north, east = bbox
    query = f"""
    [out:json][timeout:120];
    (
      way["highway"]({south},{west},{north},{east});
      way["building"]({south},{west},{north},{east});
      way["railway"]({south},{west},{north},{east});
      way["waterway"]({south},{west},{north},{east});
      way["natural"="water"]({south},{west},{north},{east});
      way["waterway"="riverbank"]({south},{west},{north},{east});
      way["landuse"]({south},{west},{north},{east});
      way["leisure"]({south},{west},{north},{east});
      way["amenity"]({south},{west},{north},{east});
      node["amenity"]({south},{west},{north},{east});
      node["shop"]({south},{west},{north},{east});
      node["tourism"]({south},{west},{north},{east});
      node["railway"]({south},{west},{north},{east});
      node["public_transport"]({south},{west},{north},{east});
      node["leisure"="park"]({south},{west},{north},{east});
      node["highway"="bus_stop"]({south},{west},{north},{east});
    );
    (._;>;);
    out body;
    """
    last_exc = None
    for url in (urls or OVERPASS_URLS):
        try:
            response = requests.post(url, data={"data": query.strip()}, timeout=150)
            response.raise_for_status()
            return response.json()
        except Exception as exc:
            last_exc = exc
            continue
    if last_exc:
        raise last_exc
    raise RuntimeError("Overpass query failed without exception")


def classify_poi(tags: Dict[str, str]) -> str:
    amenity = tags.get("amenity", "")
    shop = tags.get("shop", "")
    tourism = tags.get("tourism", "")
    railway = tags.get("railway", "")
    public_transport = tags.get("public_transport", "")
    leisure = tags.get("leisure", "")
    highway = tags.get("highway", "")

    if railway in {"station", "halt", "tram_stop", "subway_entrance"}:
        return "transportation"
    if public_transport in {"station", "platform"}:
        return "transportation"
    if amenity in {"bus_station", "ferry_terminal"} or highway == "bus_stop":
        return "transportation"

    if amenity in {"school", "university", "college", "kindergarten"}:
        return "education"
    if amenity in {"hospital", "clinic", "doctors", "pharmacy"}:
        return "medical"
    if amenity in {"townhall", "police", "fire_station", "courthouse"}:
        return "government"
    if leisure == "park":
        return "park"

    if shop:
        return "commercial"
    if amenity in {"restaurant", "cafe", "fast_food", "marketplace", "bank"}:
        return "commercial"
    if tourism:
        return "commercial"

    return "other"

def classify_area(tags: Dict[str, str]) -> str:
    landuse = tags.get("landuse", "")
    leisure = tags.get("leisure", "")
    amenity = tags.get("amenity", "")

    if leisure == "park" or landuse in {"grass", "recreation_ground", "village_green"}:
        return "park"
    if landuse in {"residential"}:
        return "residential"
    if landuse in {"commercial", "retail"}:
        return "commercial"
    if landuse in {"industrial"}:
        return "industrial"
    if amenity in {"school", "university", "college", "kindergarten"}:
        return "education"
    if amenity in {"hospital", "clinic", "doctors", "pharmacy"}:
        return "medical"
    if tags.get("natural") == "water" or tags.get("waterway") == "riverbank":
        return "water"
    return "other"


def parse_width_m(tags: Dict[str, str]) -> Optional[float]:
    value = tags.get("width") or tags.get("est_width") or tags.get("width:carriageway")
    if not value:
        return None
    try:
        import re
        match = re.search(r"(\d+(?:\.\d+)?)", value)
        if match:
            return float(match.group(1))
    except Exception:
        return None
    return None


def road_width_m(tags: Dict[str, str]) -> float:
    width = parse_width_m(tags)
    if width:
        return max(1.0, width)
    highway = tags.get("highway", "")
    return ROAD_WIDTHS_M.get(highway, 2.5)

def parse_osm(
    data: Dict,
    center_lat: float,
    center_lon: float,
) -> Tuple[
    Dict[int, Dict],
    List[RoadSegment],
    List[List[Tuple[float, float]]],
    List[List[Tuple[float, float]]],
    List[List[Tuple[float, float]]],
    List[AreaPolygon],
    List[AreaPolygon],
    List[Poi],
]:
    nodes: Dict[int, Dict] = {}
    ways: List[Dict] = []

    for el in data.get("elements", []):
        if el.get("type") == "node":
            nodes[el["id"]] = el
        elif el.get("type") == "way":
            ways.append(el)

    roads: List[RoadSegment] = []
    buildings: List[List[Tuple[float, float]]] = []
    railways: List[List[Tuple[float, float]]] = []
    waterways: List[List[Tuple[float, float]]] = []
    areas: List[AreaPolygon] = []
    water_areas: List[AreaPolygon] = []
    for way in ways:
        tags = way.get("tags", {})
        is_road = "highway" in tags
        is_building = "building" in tags
        is_railway = "railway" in tags
        is_waterway = "waterway" in tags
        is_water_area = tags.get("natural") == "water" or tags.get("waterway") == "riverbank"
        is_landuse = "landuse" in tags or "leisure" in tags or "amenity" in tags
        if not (is_road or is_building or is_railway or is_waterway or is_water_area or is_landuse):
            continue
        coords = []
        node_ids = way.get("nodes", [])
        for node_id in node_ids:
            node = nodes.get(node_id)
            if not node:
                continue
            x, y = latlon_to_xy(node["lat"], node["lon"], center_lat, center_lon)
            coords.append((x, y))
        if len(coords) < 2:
            continue

        closed = len(node_ids) >= 4 and node_ids[0] == node_ids[-1]

        if is_road:
            roads.append(
                RoadSegment(
                    coords=coords,
                    highway=tags.get("highway", "road"),
                    width_m=road_width_m(tags),
                    name=tags.get("name", ""),
                )
            )
        if is_building and closed:
            buildings.append(coords)
        if is_railway:
            railways.append(coords)
        if is_waterway:
            waterways.append(coords)
        if is_water_area and closed:
            water_areas.append(AreaPolygon(category="water", coords=coords))
        if is_landuse and closed:
            category = classify_area(tags)
            areas.append(AreaPolygon(category=category, coords=coords))

    pois: List[Poi] = []
    for node_id, node in nodes.items():
        tags = node.get("tags", {})
        if not tags:
            continue
        category = classify_poi(tags)
        if category == "other":
            continue
        name = tags.get("name") or tags.get("name:en") or tags.get("amenity") or tags.get("shop") or "POI"
        x, y = latlon_to_xy(node["lat"], node["lon"], center_lat, center_lon)
        pois.append(
            Poi(
                node_id=node_id,
                name=str(name),
                category=category,
                lat=node["lat"],
                lon=node["lon"],
                x=x,
                y=y,
                tags=tags,
            )
        )

    return nodes, roads, buildings, railways, waterways, areas, water_areas, pois


def render_scene(
    roads: List[RoadSegment],
    buildings: List[List[Tuple[float, float]]],
    railways: List[List[Tuple[float, float]]],
    waterways: List[List[Tuple[float, float]]],
    areas: List[AreaPolygon],
    water_areas: List[AreaPolygon],
    pois: List[Poi],
    output_path: Path,
    poi_crop: bool = True,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 8), dpi=200)

    def collect_bounds() -> Optional[Tuple[float, float, float, float]]:
        xs: List[float] = []
        ys: List[float] = []
        for road in roads:
            for x, y in road.coords:
                xs.append(x)
                ys.append(y)
        for coords in buildings + railways + waterways:
            for x, y in coords:
                xs.append(x)
                ys.append(y)
        for poi in pois:
            xs.append(poi.x)
            ys.append(poi.y)
        if not xs or not ys:
            return None
        return min(xs), max(xs), min(ys), max(ys)

    def collect_poi_bounds() -> Optional[Tuple[float, float, float, float]]:
        if len(pois) < 3:
            return None
        xs = [p.x for p in pois]
        ys = [p.y for p in pois]
        return min(xs), max(xs), min(ys), max(ys)

    def collect_poi_dense_bounds(radius_m: float = 300.0) -> Optional[Tuple[float, float, float, float]]:
        if len(pois) < 5:
            return None
        best_center = None
        best_count = 0
        for p in pois:
            count = 0
            for q in pois:
                dx = p.x - q.x
                dy = p.y - q.y
                if dx * dx + dy * dy <= radius_m * radius_m:
                    count += 1
            if count > best_count:
                best_count = count
                best_center = p
        if not best_center or best_count < 3:
            return None
        clustered = [p for p in pois if (p.x - best_center.x) ** 2 + (p.y - best_center.y) ** 2 <= radius_m ** 2]
        if len(clustered) < 3:
            return None
        xs = [p.x for p in clustered]
        ys = [p.y for p in clustered]
        return min(xs), max(xs), min(ys), max(ys)

    bounds = collect_bounds()
    poi_bounds = collect_poi_bounds()
    dense_bounds = collect_poi_dense_bounds()

    for area in areas:
        if len(area.coords) < 3:
            continue
        xs, ys = zip(*area.coords)
        color = AREA_COLORS.get(area.category, AREA_COLORS["other"])
        ax.fill(xs, ys, color=color, alpha=0.6, zorder=0)
        ax.plot(xs, ys, color=AREA_EDGE_COLOR, linewidth=0.5, alpha=0.8, zorder=0.15)

    for area in water_areas:
        if len(area.coords) < 3:
            continue
        xs, ys = zip(*area.coords)
        ax.fill(xs, ys, color=AREA_COLORS["water"], alpha=0.7, zorder=0)
        ax.plot(xs, ys, color="#7fb3d5", linewidth=0.6, alpha=0.9, zorder=0.2)

    for coords in buildings:
        xs, ys = zip(*coords)
        ax.fill(xs, ys, color="#e0e0e0", alpha=0.7, zorder=1)
        ax.plot(xs, ys, color="#8f8f8f", linewidth=0.6, alpha=0.9, zorder=1.2)

    for road in roads:
        xs, ys = zip(*road.coords)
        lw = max(0.6, road.width_m * 0.18)
        ax.plot(xs, ys, color="#bfc7d5", linewidth=lw + 1.2, alpha=0.9, zorder=2)
        ax.plot(xs, ys, color="#8d99ae", linewidth=lw, alpha=0.85, zorder=2.1)

    for coords in railways:
        xs, ys = zip(*coords)
        ax.plot(xs, ys, color="#6d6d6d", linewidth=0.7, alpha=0.7, zorder=2.1, linestyle="--")

    for coords in waterways:
        xs, ys = zip(*coords)
        ax.plot(xs, ys, color="#5dade2", linewidth=0.7, alpha=0.7, zorder=2.05)

    handles = []
    labels = []
    for category, color in CATEGORY_COLORS.items():
        points = [(p.x, p.y, p.name) for p in pois if p.category == category]
        if not points:
            continue
        xs, ys = zip(*[(p[0], p[1]) for p in points])
        ax.scatter(xs, ys, s=24, color=color, alpha=0.9, edgecolor="white", linewidth=0.4, zorder=3)
        # Add POI name labels
        for px, py, pname in points:
            short_name = pname[:18] + "..." if len(pname) > 18 else pname
            ax.annotate(
                short_name,
                (px, py),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=4.5,
                color="#333333",
                alpha=0.85,
                zorder=4,
            )
        handles.append(plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=color, markersize=6))
        labels.append(category)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(handles, labels, loc="upper right", frameon=True, fontsize=7,
              framealpha=0.9, edgecolor="#CCCCCC")

    if bounds:
        min_x, max_x, min_y, max_y = bounds
        pad = max(80.0, 0.08 * max(max_x - min_x, max_y - min_y))
        if poi_crop and (dense_bounds or poi_bounds):
            pmin_x, pmax_x, pmin_y, pmax_y = dense_bounds or poi_bounds
            pad = max(60.0, 0.12 * max(pmax_x - pmin_x, pmax_y - pmin_y))
            ax.set_xlim(pmin_x - pad, pmax_x + pad)
            ax.set_ylim(pmin_y - pad, pmax_y + pad)
            # Scale bar
            scale_len = 100  # 100 meters
            sx = pmax_x + pad - scale_len - 20
            sy = pmin_y - pad + 30
            ax.plot([sx, sx + scale_len], [sy, sy], "k-", linewidth=2, zorder=5)
            ax.text(sx + scale_len / 2, sy - 12, "100 m", ha="center", va="top", fontsize=6, zorder=5)
        else:
            ax.set_xlim(min_x - pad, max_x + pad)
            ax.set_ylim(min_y - pad, max_y + pad)
            # Scale bar
            scale_len = 200  # 200 meters
            sx = max_x + pad - scale_len - 30
            sy = min_y - pad + 40
            ax.plot([sx, sx + scale_len], [sy, sy], "k-", linewidth=2, zorder=5)
            ax.text(sx + scale_len / 2, sy - 15, "200 m", ha="center", va="top", fontsize=6, zorder=5)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def write_scene_json(
    nodes: Dict[int, Dict],
    roads: List[RoadSegment],
    buildings: List[List[Tuple[float, float]]],
    railways: List[List[Tuple[float, float]]],
    waterways: List[List[Tuple[float, float]]],
    areas: List[AreaPolygon],
    water_areas: List[AreaPolygon],
    pois: List[Poi],
    center_lat: float,
    center_lon: float,
    bbox: Tuple[float, float, float, float],
    output_path: Path,
) -> None:
    payload = {
        "center": {"lat": center_lat, "lon": center_lon},
        "bbox": {"south": bbox[0], "west": bbox[1], "north": bbox[2], "east": bbox[3]},
        "nodes": {
            str(node_id): {
                "lat": node["lat"],
                "lon": node["lon"],
                "tags": node.get("tags", {}),
            }
            for node_id, node in nodes.items()
        },
        "roads": [[{"x": x, "y": y} for x, y in road.coords] for road in roads],
        "roads_styled": [
            {
                "highway": road.highway,
                "width_m": road.width_m,
                "name": road.name,
                "coords": [{"x": x, "y": y} for x, y in road.coords],
            }
            for road in roads
        ],
        "buildings": [[{"x": x, "y": y} for x, y in coords] for coords in buildings],
        "railways": [[{"x": x, "y": y} for x, y in coords] for coords in railways],
        "waterways": [[{"x": x, "y": y} for x, y in coords] for coords in waterways],
        "areas": [
            {"category": area.category, "coords": [{"x": x, "y": y} for x, y in area.coords]}
            for area in areas
        ],
        "water_areas": [
            {"category": area.category, "coords": [{"x": x, "y": y} for x, y in area.coords]}
            for area in water_areas
        ],
        "pois": [
            {
                "id": str(p.node_id),
                "name": p.name,
                "category": p.category,
                "lat": p.lat,
                "lon": p.lon,
                "x": p.x,
                "y": p.y,
                "tags": p.tags,
            }
            for p in pois
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build OSM GIS scene and render PNG")
    parser.add_argument("--center-lat", type=float, default=DEFAULT_CENTER_LAT)
    parser.add_argument("--center-lon", type=float, default=DEFAULT_CENTER_LON)
    parser.add_argument("--half-size-m", type=float, default=DEFAULT_HALF_SIZE_M)
    parser.add_argument("--overpass-urls", type=str, default=",".join(OVERPASS_URLS))
    parser.add_argument("--raw-json", type=str, default="paper/gis/daejeon_cityhall_osm.json")
    parser.add_argument("--scene-json", type=str, default="paper/gis/daejeon_cityhall_scene.json")
    parser.add_argument("--figure", type=str, default="paper/figures/daejeon_cityhall_osm.png")
    parser.add_argument("--no-poi-crop", action="store_true", help="disable POI-dense crop")
    parser.add_argument("--force-fetch", action="store_true")
    args = parser.parse_args()

    bbox = build_bbox(args.center_lat, args.center_lon, args.half_size_m)

    raw_path = Path(args.raw_json)
    if raw_path.exists() and not args.force_fetch:
        with raw_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        urls = [u.strip() for u in args.overpass_urls.split(",") if u.strip()]
        data = overpass_query(bbox, urls=urls)
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        with raw_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    nodes, roads, buildings, railways, waterways, areas, water_areas, pois = parse_osm(
        data, args.center_lat, args.center_lon
    )

    write_scene_json(
        nodes,
        roads,
        buildings,
        railways,
        waterways,
        areas,
        water_areas,
        pois,
        args.center_lat,
        args.center_lon,
        bbox,
        Path(args.scene_json),
    )
    render_scene(
        roads,
        buildings,
        railways,
        waterways,
        areas,
        water_areas,
        pois,
        Path(args.figure),
        poi_crop=not args.no_poi_crop,
    )
    print(f"Saved scene JSON: {args.scene_json}")
    print(f"Saved figure: {args.figure}")


if __name__ == "__main__":
    main()
