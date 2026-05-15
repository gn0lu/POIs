#!/usr/bin/env python3
"""
POI field-operations optimizer.

This script analyzes a messy POI spreadsheet and turns it into an operational
execution model for real-world collection projects. It is intentionally built
around field economics: route density, coordinate quality, long-tail city risk,
QA/rejection assumptions, collector-days, and margin.

Example:
    python poi_optimizer.py --input "Germany file 2.xlsx" \
        --price-usd 2.71 --fx 36 --country Germany --region Hesse

The tool does not call paid or external mapping APIs. When scikit-learn is
available it uses local KMeans clustering for route grouping; otherwise it uses
a deterministic latitude/longitude grid fallback.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import textwrap
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Core assumptions
# ---------------------------------------------------------------------------

# The tier definitions are intentionally operational rather than academic.
# Throughput ranges describe accepted POIs a collector can complete in a day
# before rejection/rework buffers are applied.
TIER_CONFIG: Dict[str, Dict[str, Any]] = {
    "A": {
        "name": "Dense urban / walking cluster",
        "throughput_low": 50.0,
        "throughput_base": 60.0,
        "throughput_high": 70.0,
        "default_pay": 35.0,
        "default_transport": 150.0,
        "default_rejection": 0.05,
    },
    "B": {
        "name": "Normal urban cluster",
        "throughput_low": 30.0,
        "throughput_base": 40.0,
        "throughput_high": 50.0,
        "default_pay": 45.0,
        "default_transport": 250.0,
        "default_rejection": 0.07,
    },
    "C": {
        "name": "Secondary city cluster",
        "throughput_low": 20.0,
        "throughput_base": 27.5,
        "throughput_high": 35.0,
        "default_pay": 55.0,
        "default_transport": 400.0,
        "default_rejection": 0.10,
    },
    "D": {
        "name": "Small-town / low-density cluster",
        "throughput_low": 10.0,
        "throughput_base": 15.0,
        "throughput_high": 20.0,
        "default_pay": 70.0,
        "default_transport": 650.0,
        "default_rejection": 0.14,
    },
    "E": {
        "name": "Rural / scattered / long-tail / problematic data",
        "throughput_low": 3.0,
        "throughput_base": 6.5,
        "throughput_high": 10.0,
        "default_pay": 95.0,
        "default_transport": 1000.0,
        "default_rejection": 0.22,
    },
}

TIER_ORDER = ["A", "B", "C", "D", "E"]
TIER_RANK = {tier: idx for idx, tier in enumerate(TIER_ORDER)}
TIER_FROM_RANK = {idx: tier for tier, idx in TIER_RANK.items()}


# Approximate country bounding boxes. These are used only for QA flags and
# coordinate-detection scoring; the script does not discard out-of-country
# coordinates unless they are globally invalid.
COUNTRY_BOUNDS = {
    "germany": {"lat": (47.0, 55.5), "lon": (5.0, 16.0)},
    "thailand": {"lat": (5.0, 21.5), "lon": (97.0, 106.5)},
}


# Column aliases cover common English terms plus field-ops/admin naming used in
# Germany and Thailand. The matching logic normalizes punctuation and accents.
COLUMN_ALIASES: Dict[str, Sequence[str]] = {
    "poi_name": (
        "poi name",
        "poi",
        "name",
        "names",
        "all name",
        "all names",
        "all_names",
        "name en",
        "name de",
        "place name",
        "venue name",
        "business name",
        "store name",
        "shop name",
        "merchant name",
        "outlet name",
        "location name",
        "branch name",
    ),
    "city": (
        "city",
        "town",
        "municipality",
        "locality",
        "place",
        "ort",
        "stadt",
        "gemeinde",
        "l3 asci name",
        "l3_asci_name",
        "l3 name",
        "admin area 3",
        "administrative area level 3",
        "amphoe",
        "khet",
    ),
    "district": (
        "district",
        "county",
        "borough",
        "subdistrict",
        "admin area 2",
        "administrative area level 2",
        "landkreis",
        "kreis",
        "bezirk",
        "l2 asci name",
        "l2_asci_name",
        "l2 name",
        "tambon",
        "khwaeng",
    ),
    "region": (
        "region",
        "state",
        "province",
        "admin area 1",
        "administrative area level 1",
        "bundesland",
        "region name",
        "region_name",
        "l1 asci name",
        "l1_asci_name",
        "l1 name",
        "changwat",
    ),
    "category": (
        "category",
        "type",
        "poi type",
        "place type",
        "business type",
        "type name",
        "type_name",
        "type code",
        "type_code",
        "classification",
        "segment",
        "vertical",
        "industry",
        "class",
    ),
    "address": (
        "address",
        "full address",
        "formatted address",
        "all address",
        "all_address",
        "address en",
        "address de",
        "street address",
        "addr",
        "street",
        "road",
        "strasse",
        "house number",
    ),
    "latitude": (
        "latitude",
        "lat",
        "gps lat",
        "gps latitude",
        "geo lat",
        "geolat",
        "y coordinate",
        "ycoord",
    ),
    "longitude": (
        "longitude",
        "long",
        "lon",
        "lng",
        "gps lon",
        "gps longitude",
        "geo lon",
        "geolng",
        "x coordinate",
        "xcoord",
    ),
}


KEY_COLUMNS = [
    "poi_name",
    "city",
    "district",
    "region",
    "category",
    "address",
    "latitude",
    "longitude",
]


SCENARIOS = {
    "best": {
        "throughput_field": "throughput_high",
        "rejection_multiplier": 0.65,
        "transport_multiplier": 0.90,
        "qa_multiplier": 0.90,
    },
    "base": {
        "throughput_field": "throughput_base",
        "rejection_multiplier": 1.00,
        "transport_multiplier": 1.00,
        "qa_multiplier": 1.00,
    },
    "worst": {
        "throughput_field": "throughput_low",
        "rejection_multiplier": 1.60,
        "transport_multiplier": 1.20,
        "qa_multiplier": 1.15,
    },
}


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass
class DetectedInput:
    """Loaded dataframe plus the sheet/header metadata used to read it."""

    dataframe: pd.DataFrame
    source_type: str
    sheet_name: Optional[str]
    header_row: Optional[int]


@dataclass
class AnalysisContext:
    """Holds normalized data, summaries, and assumptions for report/workbook."""

    raw_df: pd.DataFrame
    working_df: pd.DataFrame
    detected_columns: Dict[str, Optional[str]]
    detection_notes: List[str]
    source_type: str
    sheet_name: Optional[str]
    header_row: Optional[int]
    output_dir: Path
    args: argparse.Namespace
    city_distribution: pd.DataFrame
    district_distribution: pd.DataFrame
    category_distribution: pd.DataFrame
    missing_values: pd.DataFrame
    concentration: pd.DataFrame
    long_tail_summary: pd.DataFrame
    long_tail_locations: pd.DataFrame
    route_clusters: pd.DataFrame
    scenario_model: pd.DataFrame
    scenario_summary: pd.DataFrame
    cluster_engine: str


# ---------------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------------


def normalize_text(value: Any) -> str:
    """Normalize text for matching while keeping the implementation ASCII-safe."""

    if value is None:
        return ""
    text = str(value)
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def slugify(value: Any, fallback: str = "unknown") -> str:
    """Create short, stable identifiers for cluster labels and filenames."""

    text = normalize_text(value)
    if not text:
        text = fallback
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text[:40] or fallback


def clean_series_as_string(series: pd.Series) -> pd.Series:
    """Return a nullable string series with empty values represented as NaN."""

    cleaned = series.astype("string").str.strip()
    cleaned = cleaned.replace(
        {
            "": pd.NA,
            "nan": pd.NA,
            "NaN": pd.NA,
            "None": pd.NA,
            "none": pd.NA,
            "NULL": pd.NA,
            "null": pd.NA,
            "-": pd.NA,
        }
    )
    return cleaned


def extract_preferred_json_text(value: Any, preferred_keys: Sequence[str]) -> Any:
    """Extract a human-readable value from JSON-like POI name/address cells."""

    if value is None or pd.isna(value):
        return pd.NA
    if isinstance(value, dict):
        data = value
    else:
        text = str(value).strip()
        if not text:
            return pd.NA
        if not (text.startswith("{") and text.endswith("}")):
            return value
        try:
            data = json.loads(text)
        except Exception:
            return value

    if not isinstance(data, dict):
        return value

    for key in preferred_keys:
        candidate = data.get(key)
        if candidate is not None and str(candidate).strip():
            return candidate

    for candidate in data.values():
        if candidate is not None and str(candidate).strip():
            return candidate
    return pd.NA


def ensure_unique_columns(columns: Iterable[Any]) -> List[str]:
    """Flatten and uniquify spreadsheet headers without losing original meaning."""

    used: Counter[str] = Counter()
    unique: List[str] = []
    for idx, col in enumerate(columns):
        if isinstance(col, tuple):
            parts = [str(part) for part in col if str(part) and "Unnamed" not in str(part)]
            base = " ".join(parts).strip()
        else:
            base = str(col).strip()
        if not base or base.lower().startswith("unnamed"):
            base = f"Column_{idx + 1}"
        used[base] += 1
        if used[base] == 1:
            unique.append(base)
        else:
            unique.append(f"{base}_{used[base]}")
    return unique


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Avoid repeated try/except blocks for ratio calculations."""

    if denominator in (0, 0.0) or pd.isna(denominator):
        return default
    return float(numerator) / float(denominator)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers for route-spread diagnostics."""

    radius = 6371.0088
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    return 2.0 * radius * math.asin(math.sqrt(a))


def approximate_bbox_area_km2(lat_min: float, lat_max: float, lon_min: float, lon_max: float) -> float:
    """Approximate bounding-box area for density scoring."""

    if any(pd.isna(v) for v in [lat_min, lat_max, lon_min, lon_max]):
        return 0.0
    mid_lat = (lat_min + lat_max) / 2.0
    height = max(0.05, abs(lat_max - lat_min) * 110.574)
    width = max(0.05, abs(lon_max - lon_min) * 111.320 * max(0.05, math.cos(math.radians(mid_lat))))
    return max(0.05, height * width)


def bucket_count(count: int) -> str:
    """Long-tail count buckets used by both CSV outputs and report prose."""

    if count <= 9:
        return "1-9"
    if count <= 19:
        return "10-19"
    if count <= 49:
        return "20-49"
    if count <= 99:
        return "50-99"
    return "100+"


def downgrade_tier(tier: str, steps: int = 1) -> str:
    """Move a tier toward E when data quality or density risk is high."""

    rank = min(TIER_RANK[tier] + steps, TIER_RANK["E"])
    return TIER_FROM_RANK[rank]


def upgrade_tier(tier: str, steps: int = 1) -> str:
    """Move a tier toward A when cluster density is unusually favorable."""

    rank = max(TIER_RANK[tier] - steps, TIER_RANK["A"])
    return TIER_FROM_RANK[rank]


# ---------------------------------------------------------------------------
# Input loading and column detection
# ---------------------------------------------------------------------------


def score_column_name(column: str, key: str) -> int:
    """Score how likely a header maps to one canonical key."""

    normalized = normalize_text(column)
    if not normalized:
        return 0

    score = 0
    aliases = [normalize_text(alias) for alias in COLUMN_ALIASES[key]]

    for alias in aliases:
        if not alias:
            continue
        if normalized == alias:
            score = max(score, 120)
        elif re.search(rf"\b{re.escape(alias)}\b", normalized):
            score = max(score, 100)
        else:
            alias_tokens = set(alias.split())
            column_tokens = set(normalized.split())
            if alias_tokens and alias_tokens.issubset(column_tokens):
                score = max(score, 80)

    # Special handling prevents a generic "name" match from stealing "city name"
    # or "category name" when a more specific key is a better home.
    if key == "poi_name":
        admin_name_patterns = {
            "city name",
            "town name",
            "category name",
            "type name",
            "region name",
            "state name",
            "district name",
            "county name",
            "l0 asci name",
            "l1 asci name",
            "l2 asci name",
            "l3 asci name",
        }
        admin_tokens = {"region", "state", "city", "town", "district", "county", "geoname", "asci", "ascii", "l0", "l1", "l2", "l3"}
        if normalized in admin_name_patterns or ("name" in normalized.split() and admin_tokens.intersection(normalized.split())):
            score -= 90
        if normalized in {"all names", "all name", "poi name", "place name", "venue name", "business name", "store name"}:
            score = max(score, 140)

    # Latitude/longitude are often abbreviated. Make those aliases very strong
    # only when they appear as a separate token, not inside unrelated words.
    if key == "latitude" and re.search(r"\b(lat|latitude|geolat)\b", normalized):
        score = max(score, 130)
    if key == "longitude" and re.search(r"\b(lon|lng|long|longitude|geolng)\b", normalized):
        score = max(score, 130)

    # Geo hierarchy exports often use l1/l2/l3 ASCII names rather than human
    # headers. Prefer those explicit hierarchy fields over generic "region_name"
    # or "geoname" fields when present.
    if key == "city" and normalized in {"l3 asci name", "l3 ascii name", "l3 name"}:
        score = max(score, 170)
    if key == "district" and normalized in {"l2 asci name", "l2 ascii name", "l2 name"}:
        score = max(score, 170)
    if key == "region" and normalized in {"l1 asci name", "l1 ascii name", "l1 name"}:
        score = max(score, 170)
    if key == "category":
        if normalized in {"type name", "category name", "poi type", "business type"}:
            score = max(score, 150)
        if "code" in normalized.split() and "name" not in normalized.split():
            score = min(score, 95)

    return max(score, 0)


def coerce_coordinate(value: Any) -> float:
    """Convert messy coordinate values into floats when possible."""

    if value is None or pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        candidate = float(value)
    else:
        text = str(value).strip()
        if not text:
            return np.nan
        text = text.replace("\u2212", "-")
        # Convert decimal comma values such as "13,4050" to "13.4050".
        if "," in text and "." not in text and re.match(r"^-?\d+,\d+$", text):
            text = text.replace(",", ".")
        match = re.search(r"-?\d+(?:[.,]\d+)?", text)
        if not match:
            return np.nan
        candidate = float(match.group(0).replace(",", "."))

    # Handle common integer-scaled coordinates, e.g. 13405000 for 13.405000.
    abs_value = abs(candidate)
    if abs_value > 180:
        for divisor in (1_000_000, 10_000_000, 100_000):
            scaled = candidate / divisor
            if abs(scaled) <= 180:
                return scaled
    return candidate


def coordinate_value_score(series: pd.Series, key: str, country: Optional[str] = None) -> float:
    """Score numeric plausibility for coordinate detection."""

    numeric = series.map(coerce_coordinate)
    non_null = numeric.dropna()
    if len(non_null) == 0:
        return 0.0

    valid_range = non_null.between(-90, 90) if key == "latitude" else non_null.between(-180, 180)
    score = valid_range.mean() * 35.0

    bounds = COUNTRY_BOUNDS.get(normalize_text(country or ""))
    if bounds:
        low, high = bounds["lat"] if key == "latitude" else bounds["lon"]
        country_match = non_null.between(low - 1.0, high + 1.0).mean()
        score += country_match * 35.0

    # A column with very few distinct values is more likely a code than a
    # coordinate, unless the header is explicit.
    if non_null.nunique(dropna=True) <= 2 and len(non_null) > 10:
        score -= 15.0
    return max(0.0, score)


def detect_columns(df: pd.DataFrame, country: Optional[str] = None) -> Tuple[Dict[str, Optional[str]], List[str]]:
    """Detect canonical key columns using header aliases and value plausibility."""

    detected: Dict[str, Optional[str]] = {key: None for key in KEY_COLUMNS}
    notes: List[str] = []
    available = list(df.columns)
    used_columns: set[str] = set()

    # First pass: use header names, because those are the most explainable.
    scored: Dict[str, List[Tuple[float, str]]] = {key: [] for key in KEY_COLUMNS}
    for column in available:
        for key in KEY_COLUMNS:
            score = float(score_column_name(column, key))
            if key in {"latitude", "longitude"}:
                score += coordinate_value_score(df[column], key, country=country)
            if score > 0:
                scored[key].append((score, column))

    for key in KEY_COLUMNS:
        candidates = sorted(scored[key], reverse=True, key=lambda item: item[0])
        for score, column in candidates:
            if column not in used_columns and score >= 55:
                detected[key] = column
                used_columns.add(column)
                notes.append(f"Detected {key} as '{column}' (score {score:.0f}).")
                break

    # Second pass: if coordinate headers are missing, look for numeric columns
    # whose values strongly resemble lat/lon in the selected country.
    for key in ("latitude", "longitude"):
        if detected[key]:
            continue
        candidates: List[Tuple[float, str]] = []
        for column in available:
            if column in used_columns:
                continue
            score = coordinate_value_score(df[column], key, country=country)
            if score >= 45:
                candidates.append((score, column))
        if candidates:
            score, column = sorted(candidates, reverse=True, key=lambda item: item[0])[0]
            detected[key] = column
            used_columns.add(column)
            notes.append(f"Detected {key} by value pattern as '{column}' (score {score:.0f}).")

    # Third pass: parse combined coordinate columns such as "13.7563, 100.5018".
    if not detected["latitude"] or not detected["longitude"]:
        lat, lon, source = parse_combined_coordinate_column(df, country=country)
        if source:
            df["_parsed_latitude"] = lat
            df["_parsed_longitude"] = lon
            detected["latitude"] = detected["latitude"] or "_parsed_latitude"
            detected["longitude"] = detected["longitude"] or "_parsed_longitude"
            notes.append(f"Parsed combined coordinates from '{source}'.")

    for key, column in detected.items():
        if column is None:
            notes.append(f"Could not confidently detect {key}; downstream outputs will flag this gap.")

    return detected, notes


def parse_combined_coordinate_column(
    df: pd.DataFrame, country: Optional[str] = None
) -> Tuple[pd.Series, pd.Series, Optional[str]]:
    """Find and parse columns containing coordinate pairs."""

    bounds = COUNTRY_BOUNDS.get(normalize_text(country or ""))
    best: Tuple[int, Optional[str], pd.Series, pd.Series] = (
        0,
        None,
        pd.Series(index=df.index, dtype=float),
        pd.Series(index=df.index, dtype=float),
    )

    for column in df.columns:
        normalized = normalize_text(column)
        header_hint = any(token in normalized for token in ["coord", "gps", "lat lon", "lat lng", "location"])
        if not header_hint and df[column].dtype != "object":
            continue

        lat_values: List[float] = []
        lon_values: List[float] = []
        valid_count = 0
        for value in df[column].head(1000):
            parsed = parse_coordinate_pair(value)
            if parsed is None:
                lat_values.append(np.nan)
                lon_values.append(np.nan)
                continue
            lat, lon = parsed
            if bounds:
                lat_low, lat_high = bounds["lat"]
                lon_low, lon_high = bounds["lon"]
                country_match = (lat_low - 1 <= lat <= lat_high + 1) and (lon_low - 1 <= lon <= lon_high + 1)
            else:
                country_match = True
            if -90 <= lat <= 90 and -180 <= lon <= 180 and country_match:
                valid_count += 1
            lat_values.append(lat)
            lon_values.append(lon)

        if valid_count > best[0]:
            full_lat: List[float] = []
            full_lon: List[float] = []
            for value in df[column]:
                parsed = parse_coordinate_pair(value)
                if parsed is None:
                    full_lat.append(np.nan)
                    full_lon.append(np.nan)
                else:
                    full_lat.append(parsed[0])
                    full_lon.append(parsed[1])
            best = (
                valid_count,
                column,
                pd.Series(full_lat, index=df.index, dtype=float),
                pd.Series(full_lon, index=df.index, dtype=float),
            )

    if best[0] >= max(3, min(25, len(df) * 0.05)):
        return best[2], best[3], best[1]
    return (
        pd.Series(index=df.index, dtype=float),
        pd.Series(index=df.index, dtype=float),
        None,
    )


def parse_coordinate_pair(value: Any) -> Optional[Tuple[float, float]]:
    """Parse a single text cell into a latitude/longitude pair."""

    if value is None or pd.isna(value):
        return None
    text = str(value)
    numbers = re.findall(r"-?\d+(?:[.,]\d+)?", text)
    if len(numbers) < 2:
        return None
    first = coerce_coordinate(numbers[0])
    second = coerce_coordinate(numbers[1])
    if pd.isna(first) or pd.isna(second):
        return None

    # Most coordinate-pair columns are "lat, lon"; if the first number cannot
    # be latitude but the second can, swap them.
    lat, lon = float(first), float(second)
    if not (-90 <= lat <= 90) and (-90 <= lon <= 90):
        lat, lon = lon, lat
    if -90 <= lat <= 90 and -180 <= lon <= 180:
        return lat, lon
    return None


def score_header_candidate(df: pd.DataFrame, country: Optional[str] = None) -> float:
    """Score a candidate dataframe read with a particular header row."""

    if df.empty:
        return 0.0

    df = df.copy()
    df.columns = ensure_unique_columns(df.columns)
    non_empty_rows = len(df.dropna(how="all"))
    non_empty_cols = sum(1 for col in df.columns if not df[col].dropna().empty)
    header_score = 0.0
    for column in df.columns:
        header_score += max(score_column_name(column, key) for key in KEY_COLUMNS)

    # Coordinate plausibility helps catch files with generic headers such as
    # "Column A" but usable lat/lon values.
    coord_score = 0.0
    for column in df.columns[:80]:
        coord_score += max(
            coordinate_value_score(df[column], "latitude", country=country),
            coordinate_value_score(df[column], "longitude", country=country),
        )

    return header_score + coord_score + min(non_empty_rows, 500) * 0.05 + non_empty_cols


def load_input_file(input_path: Path, sheet: Optional[str], country: Optional[str]) -> DetectedInput:
    """Read CSV/Excel input and select the most likely sheet/header row."""

    if not input_path.exists():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")

    suffix = input_path.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        separator = "\t" if suffix == ".tsv" else ","
        df = pd.read_csv(input_path, sep=separator, dtype=object)
        df.columns = ensure_unique_columns(df.columns)
        return DetectedInput(df, source_type=suffix.lstrip("."), sheet_name=None, header_row=0)

    if suffix not in {".xlsx", ".xlsm", ".xls"}:
        raise ValueError(f"Unsupported input type '{suffix}'. Use .xlsx, .xlsm, .xls, .csv, or .tsv.")

    excel = pd.ExcelFile(input_path)
    sheet_names = [sheet] if sheet else excel.sheet_names
    if sheet and sheet not in excel.sheet_names:
        raise ValueError(f"Sheet '{sheet}' was not found. Available sheets: {', '.join(excel.sheet_names)}")

    best_score = -1.0
    best_df: Optional[pd.DataFrame] = None
    best_sheet: Optional[str] = None
    best_header: Optional[int] = None

    # Messy operational files often contain title rows or comments before the
    # real header. Test the first few rows and choose the strongest candidate.
    for sheet_name in sheet_names:
        for header_row in range(0, 8):
            try:
                sample = pd.read_excel(
                    excel,
                    sheet_name=sheet_name,
                    header=header_row,
                    nrows=500,
                    dtype=object,
                )
            except Exception:
                continue
            sample.columns = ensure_unique_columns(sample.columns)
            score = score_header_candidate(sample, country=country)
            if score > best_score:
                best_score = score
                best_sheet = sheet_name
                best_header = header_row

    if best_sheet is None or best_header is None:
        raise ValueError("Could not read any usable sheet from the workbook.")

    best_df = pd.read_excel(excel, sheet_name=best_sheet, header=best_header, dtype=object)
    best_df.columns = ensure_unique_columns(best_df.columns)
    best_df = best_df.dropna(how="all").reset_index(drop=True)

    return DetectedInput(best_df, source_type=suffix.lstrip("."), sheet_name=best_sheet, header_row=best_header)


# ---------------------------------------------------------------------------
# Normalization and summary tables
# ---------------------------------------------------------------------------


def build_working_dataframe(
    raw_df: pd.DataFrame, detected_columns: Dict[str, Optional[str]], country: Optional[str]
) -> pd.DataFrame:
    """Create canonical fields without mutating the original user columns."""

    df = raw_df.copy()

    for key in ["poi_name", "city", "district", "region", "category", "address"]:
        source_col = detected_columns.get(key)
        if source_col and source_col in df.columns:
            source_series = df[source_col]
            if key == "poi_name":
                source_series = source_series.map(
                    lambda value: extract_preferred_json_text(
                        value,
                        ("name_en", "name_de", "name", "name_local", "name_und"),
                    )
                )
            elif key == "address":
                source_series = source_series.map(
                    lambda value: extract_preferred_json_text(
                        value,
                        ("address_en", "address_de", "address", "formatted_address", "full_address"),
                    )
                )
            df[f"{key}_clean"] = clean_series_as_string(source_series)
        else:
            df[f"{key}_clean"] = pd.Series(pd.NA, index=df.index, dtype="string")

    lat_col = detected_columns.get("latitude")
    lon_col = detected_columns.get("longitude")
    df["latitude_clean"] = df[lat_col].map(coerce_coordinate) if lat_col in df.columns else np.nan
    df["longitude_clean"] = df[lon_col].map(coerce_coordinate) if lon_col in df.columns else np.nan

    df["has_valid_coordinates"] = (
        df["latitude_clean"].between(-90, 90)
        & df["longitude_clean"].between(-180, 180)
        & ~((df["latitude_clean"].fillna(0) == 0) & (df["longitude_clean"].fillna(0) == 0))
    )

    bounds = COUNTRY_BOUNDS.get(normalize_text(country or ""))
    if bounds:
        lat_low, lat_high = bounds["lat"]
        lon_low, lon_high = bounds["lon"]
        df["inside_country_bounds"] = (
            df["has_valid_coordinates"]
            & df["latitude_clean"].between(lat_low - 0.5, lat_high + 0.5)
            & df["longitude_clean"].between(lon_low - 0.5, lon_high + 0.5)
        )
    else:
        df["inside_country_bounds"] = df["has_valid_coordinates"]

    # Fill grouping values after missingness is measured. Using explicit labels
    # keeps the distributions honest and avoids silent row loss.
    for key, fallback in [
        ("city", "Unknown city"),
        ("district", "Unknown district"),
        ("region", "Unknown region"),
        ("category", "Unknown category"),
    ]:
        df[f"{key}_group"] = df[f"{key}_clean"].fillna(fallback).astype(str).str.strip()
        df.loc[df[f"{key}_group"] == "", f"{key}_group"] = fallback

    # Duplicate and QA flags are directional risk indicators, not grounds for
    # deletion. Field teams often need to inspect duplicates before rejecting.
    duplicate_basis = (
        df["poi_name_clean"].fillna("").astype(str).str.lower().str.strip()
        + "|"
        + df["address_clean"].fillna("").astype(str).str.lower().str.strip()
        + "|"
        + df["city_group"].fillna("").astype(str).str.lower().str.strip()
    )
    df["potential_duplicate_key"] = duplicate_basis
    df["potential_duplicate"] = duplicate_basis.duplicated(keep=False) & (duplicate_basis.str.len() > 2)

    return df


def missing_value_summary(df: pd.DataFrame, detected_columns: Dict[str, Optional[str]]) -> pd.DataFrame:
    """Calculate missing value ratio by canonical key column."""

    rows = []
    total = len(df)
    for key in KEY_COLUMNS:
        if key in {"latitude", "longitude"}:
            clean_col = "latitude_clean" if key == "latitude" else "longitude_clean"
            missing = df[clean_col].isna().sum()
        else:
            clean_col = f"{key}_clean"
            missing = df[clean_col].isna().sum()
        rows.append(
            {
                "key_column": key,
                "detected_source_column": detected_columns.get(key) or "",
                "missing_count": int(missing),
                "missing_ratio": safe_divide(missing, total),
            }
        )
    return pd.DataFrame(rows)


def summarize_distribution(
    df: pd.DataFrame,
    group_col: str,
    label_name: str,
    total_pois: int,
    max_rows: Optional[int] = None,
) -> pd.DataFrame:
    """Build city/district/category distribution tables with QA metrics."""

    if total_pois == 0:
        return pd.DataFrame()

    grouped = (
        df.groupby(group_col, dropna=False)
        .agg(
            poi_count=("__row_id", "count"),
            valid_coordinates=("has_valid_coordinates", "sum"),
            inside_country_bounds=("inside_country_bounds", "sum"),
            missing_address=("address_clean", lambda s: s.isna().sum()),
            potential_duplicates=("potential_duplicate", "sum"),
        )
        .reset_index()
        .rename(columns={group_col: label_name})
        .sort_values(["poi_count", label_name], ascending=[False, True])
    )
    grouped["share_of_total"] = grouped["poi_count"] / total_pois
    grouped["cumulative_share"] = grouped["share_of_total"].cumsum()
    grouped["valid_coordinate_ratio"] = grouped["valid_coordinates"] / grouped["poi_count"]
    grouped["inside_country_bounds_ratio"] = grouped["inside_country_bounds"] / grouped["poi_count"]
    grouped["missing_address_ratio"] = grouped["missing_address"] / grouped["poi_count"]
    grouped["duplicate_signal_ratio"] = grouped["potential_duplicates"] / grouped["poi_count"]
    grouped["count_bucket"] = grouped["poi_count"].map(lambda x: bucket_count(int(x)))

    if label_name == "city":
        grouped["operational_tier"] = grouped.apply(
            lambda row: city_operational_tier(
                int(row["poi_count"]),
                float(row["valid_coordinate_ratio"]),
                str(row[label_name]),
            ),
            axis=1,
        )

    if max_rows is not None:
        grouped = grouped.head(max_rows)
    return grouped.reset_index(drop=True)


def city_operational_tier(poi_count: int, valid_coordinate_ratio: float, city: str) -> str:
    """Assign a city-level execution tier based on volume and data quality."""

    if normalize_text(city) == "unknown city":
        return "E"
    if poi_count >= 100:
        tier = "A"
    elif poi_count >= 50:
        tier = "B"
    elif poi_count >= 20:
        tier = "C"
    elif poi_count >= 10:
        tier = "D"
    else:
        tier = "E"

    if valid_coordinate_ratio < 0.35:
        tier = downgrade_tier(tier, 2)
    elif valid_coordinate_ratio < 0.65:
        tier = downgrade_tier(tier, 1)
    return tier


def build_concentration_table(city_distribution: pd.DataFrame, total_pois: int) -> pd.DataFrame:
    """Top-N city concentration ratios."""

    rows = []
    for top_n in [5, 10, 20, 50]:
        pois = int(city_distribution.head(top_n)["poi_count"].sum()) if not city_distribution.empty else 0
        rows.append(
            {
                "top_n_cities": top_n,
                "poi_count": pois,
                "share_of_total": safe_divide(pois, total_pois),
            }
        )
    return pd.DataFrame(rows)


def build_long_tail_tables(df: pd.DataFrame, city_distribution: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize and extract city long-tail records."""

    if city_distribution.empty:
        empty_summary = pd.DataFrame(
            columns=["count_bucket", "city_count", "poi_count", "share_of_total_pois"]
        )
        return empty_summary, pd.DataFrame()

    total = int(city_distribution["poi_count"].sum())
    summary = (
        city_distribution.groupby("count_bucket")
        .agg(city_count=("city", "count"), poi_count=("poi_count", "sum"))
        .reindex(["1-9", "10-19", "20-49", "50-99", "100+"])
        .fillna(0)
        .reset_index()
    )
    summary["city_count"] = summary["city_count"].astype(int)
    summary["poi_count"] = summary["poi_count"].astype(int)
    summary["share_of_total_pois"] = summary["poi_count"] / max(total, 1)

    city_counts = city_distribution[["city", "poi_count", "count_bucket", "operational_tier"]].rename(
        columns={"poi_count": "city_poi_count", "operational_tier": "city_operational_tier"}
    )
    long_tail_cities = city_counts[city_counts["city_poi_count"] < 20]
    long_tail_locations = df.merge(long_tail_cities, left_on="city_group", right_on="city", how="inner")

    output_cols = [
        "__row_id",
        "poi_name_clean",
        "city_group",
        "district_group",
        "region_group",
        "category_group",
        "address_clean",
        "latitude_clean",
        "longitude_clean",
        "has_valid_coordinates",
        "city_poi_count",
        "count_bucket",
        "city_operational_tier",
    ]
    for col in output_cols:
        if col not in long_tail_locations.columns:
            long_tail_locations[col] = pd.NA
    long_tail_locations = long_tail_locations[output_cols].rename(
        columns={
            "__row_id": "source_row_id",
            "poi_name_clean": "poi_name",
            "city_group": "city",
            "district_group": "district",
            "region_group": "region",
            "category_group": "category",
            "address_clean": "address",
            "latitude_clean": "latitude",
            "longitude_clean": "longitude",
        }
    )
    long_tail_locations["risk_reason"] = np.where(
        long_tail_locations["has_valid_coordinates"],
        "Low-volume city; route economics require batching.",
        "Low-volume city with missing/invalid coordinates; manual geocoding or client clarification needed.",
    )
    return summary, long_tail_locations


# ---------------------------------------------------------------------------
# Route clustering and tiering
# ---------------------------------------------------------------------------


def local_xy_km(lat: pd.Series, lon: pd.Series) -> np.ndarray:
    """Project lat/lon to approximate local kilometers for clustering."""

    mean_lat = float(lat.mean()) if len(lat) else 0.0
    x = lon.astype(float).to_numpy() * 111.320 * math.cos(math.radians(mean_lat))
    y = lat.astype(float).to_numpy() * 110.574
    return np.column_stack([x, y])


def cluster_with_sklearn(
    valid_df: pd.DataFrame, target_cluster_size: int, random_state: int
) -> Tuple[pd.Series, str]:
    """Cluster valid-coordinate POIs by city using local KMeans."""

    try:
        from sklearn.cluster import KMeans
    except Exception as exc:  # pragma: no cover - exercised when sklearn absent
        raise ImportError(str(exc)) from exc

    labels = pd.Series(index=valid_df.index, dtype="object")
    global_counter = 1

    # Clustering inside each city prevents one high-volume metro from pulling
    # points out of nearby small towns into impractical route groups.
    for city, group in valid_df.groupby("city_group", dropna=False):
        n = len(group)
        if n == 0:
            continue
        k = max(1, int(math.ceil(n / max(target_cluster_size, 1))))
        k = min(k, n)
        if k == 1:
            labels.loc[group.index] = f"SK_{global_counter:04d}"
            global_counter += 1
            continue
        coords = local_xy_km(group["latitude_clean"], group["longitude_clean"])
        model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        city_labels = model.fit_predict(coords)
        for local_label in sorted(set(city_labels)):
            mask = city_labels == local_label
            labels.loc[group.index[mask]] = f"SK_{global_counter:04d}"
            global_counter += 1

    return labels, "sklearn_kmeans"


def cluster_with_grid(valid_df: pd.DataFrame, radius_km: float, target_cluster_size: int) -> Tuple[pd.Series, str]:
    """Fallback route grouping using deterministic geographic grid cells."""

    labels = pd.Series(index=valid_df.index, dtype="object")
    groups: Dict[Tuple[str, int, int], List[int]] = defaultdict(list)

    for idx, row in valid_df.iterrows():
        lat = float(row["latitude_clean"])
        lon = float(row["longitude_clean"])
        city = slugify(row["city_group"])
        lat_step = max(radius_km / 110.574, 0.001)
        lon_step = max(radius_km / (111.320 * max(0.10, math.cos(math.radians(lat)))), 0.001)
        lat_cell = int(math.floor(lat / lat_step))
        lon_cell = int(math.floor(lon / lon_step))
        groups[(city, lat_cell, lon_cell)].append(idx)

    global_counter = 1
    for _, row_indices in sorted(groups.items(), key=lambda item: item[0]):
        # Large grid cells are split into deterministic chunks, keeping the
        # output practical for route assignment even without a clustering lib.
        row_indices = sorted(row_indices)
        chunk_size = max(1, int(target_cluster_size))
        for start in range(0, len(row_indices), chunk_size):
            chunk = row_indices[start : start + chunk_size]
            labels.loc[chunk] = f"GR_{global_counter:04d}"
            global_counter += 1

    return labels, "grid_fallback"


def assign_route_clusters(
    df: pd.DataFrame,
    cluster_engine_preference: str,
    target_cluster_size: int,
    cluster_radius_km: float,
    random_state: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """Assign route cluster IDs to POIs and summarize each cluster."""

    working = df.copy()
    working["route_cluster_id"] = "NO_COORDS"
    valid_df = working[working["has_valid_coordinates"]].copy()

    if valid_df.empty:
        route_clusters = pd.DataFrame(
            [
                {
                    "route_cluster_id": "NO_VALID_COORDS",
                    "city": "Unknown",
                    "district": "Unknown",
                    "poi_count": 0,
                    "route_tier": "E",
                    "tier_name": TIER_CONFIG["E"]["name"],
                    "centroid_latitude": np.nan,
                    "centroid_longitude": np.nan,
                    "bbox_diagonal_km": np.nan,
                    "bbox_area_km2": np.nan,
                    "poi_density_per_km2": np.nan,
                    "throughput_low": TIER_CONFIG["E"]["throughput_low"],
                    "throughput_base": TIER_CONFIG["E"]["throughput_base"],
                    "throughput_high": TIER_CONFIG["E"]["throughput_high"],
                    "collector_days_base": 0.0,
                    "route_note": "No valid coordinates available. Treat routing as manual triage.",
                }
            ]
        )
        return working, route_clusters, "none_no_valid_coordinates"

    labels: Optional[pd.Series] = None
    engine = ""
    if cluster_engine_preference in {"auto", "sklearn"}:
        try:
            labels, engine = cluster_with_sklearn(valid_df, target_cluster_size, random_state)
        except Exception:
            if cluster_engine_preference == "sklearn":
                raise

    if labels is None:
        labels, engine = cluster_with_grid(valid_df, cluster_radius_km, target_cluster_size)

    # Convert engine-specific labels into clean sequential route IDs.
    label_to_route: Dict[str, str] = {}
    for label in labels.dropna().astype(str).unique():
        label_to_route[label] = f"R{len(label_to_route) + 1:04d}"
    working.loc[labels.index, "route_cluster_id"] = labels.astype(str).map(label_to_route)

    route_clusters = summarize_route_clusters(working[working["has_valid_coordinates"]])

    # Missing-coordinate pseudo-clusters keep the model honest. They are not
    # route-optimized, but they still require manual rescue work.
    missing_df = working[~working["has_valid_coordinates"]]
    if not missing_df.empty:
        missing_summary = (
            missing_df.groupby("city_group", dropna=False)
            .agg(
                poi_count=("__row_id", "count"),
                district=("district_group", lambda s: most_common_value(s, "Unknown district")),
            )
            .reset_index()
            .sort_values(["poi_count", "city_group"], ascending=[False, True])
        )
        missing_rows = []
        next_idx = len(route_clusters) + 1
        for _, row in missing_summary.iterrows():
            missing_rows.append(
                {
                    "route_cluster_id": f"NC{next_idx:04d}",
                    "city": row["city_group"],
                    "district": row["district"],
                    "poi_count": int(row["poi_count"]),
                    "route_tier": "E",
                    "tier_name": TIER_CONFIG["E"]["name"],
                    "centroid_latitude": np.nan,
                    "centroid_longitude": np.nan,
                    "bbox_diagonal_km": np.nan,
                    "bbox_area_km2": np.nan,
                    "poi_density_per_km2": np.nan,
                    "throughput_low": TIER_CONFIG["E"]["throughput_low"],
                    "throughput_base": TIER_CONFIG["E"]["throughput_base"],
                    "throughput_high": TIER_CONFIG["E"]["throughput_high"],
                    "collector_days_base": safe_divide(
                        int(row["poi_count"]), TIER_CONFIG["E"]["throughput_base"]
                    ),
                    "route_note": "Missing or invalid coordinates. Requires geocoding/manual batching before dispatch.",
                }
            )
            working.loc[
                (~working["has_valid_coordinates"]) & (working["city_group"] == row["city_group"]),
                "route_cluster_id",
            ] = f"NC{next_idx:04d}"
            next_idx += 1
        route_clusters = pd.concat([route_clusters, pd.DataFrame(missing_rows)], ignore_index=True)

    # Add POI-level operational tier from the cluster assignment.
    tier_map = route_clusters.set_index("route_cluster_id")["route_tier"].to_dict()
    working["operational_tier"] = working["route_cluster_id"].map(tier_map).fillna("E")
    working["operational_tier_name"] = working["operational_tier"].map(lambda t: TIER_CONFIG[t]["name"])

    return working, route_clusters, engine


def most_common_value(series: pd.Series, fallback: str = "") -> str:
    """Most frequent non-empty value, with deterministic fallback."""

    clean = clean_series_as_string(series).dropna()
    if clean.empty:
        return fallback
    counts = clean.value_counts()
    return str(counts.index[0])


def summarize_route_clusters(valid_assigned_df: pd.DataFrame) -> pd.DataFrame:
    """Create route-level operational metrics and tier classification."""

    rows = []
    for cluster_id, group in valid_assigned_df.groupby("route_cluster_id", dropna=False):
        lat_min = float(group["latitude_clean"].min())
        lat_max = float(group["latitude_clean"].max())
        lon_min = float(group["longitude_clean"].min())
        lon_max = float(group["longitude_clean"].max())
        centroid_lat = float(group["latitude_clean"].mean())
        centroid_lon = float(group["longitude_clean"].mean())
        diagonal = haversine_km(lat_min, lon_min, lat_max, lon_max)
        area = approximate_bbox_area_km2(lat_min, lat_max, lon_min, lon_max)
        density = safe_divide(len(group), area)
        route_tier = route_operational_tier(
            poi_count=len(group),
            diagonal_km=diagonal,
            density=density,
            missing_address_ratio=float(group["address_clean"].isna().mean()),
            duplicate_ratio=float(group["potential_duplicate"].mean()),
        )

        rows.append(
            {
                "route_cluster_id": cluster_id,
                "city": most_common_value(group["city_group"], "Unknown city"),
                "district": most_common_value(group["district_group"], "Unknown district"),
                "poi_count": int(len(group)),
                "route_tier": route_tier,
                "tier_name": TIER_CONFIG[route_tier]["name"],
                "centroid_latitude": centroid_lat,
                "centroid_longitude": centroid_lon,
                "bbox_diagonal_km": diagonal,
                "bbox_area_km2": area,
                "poi_density_per_km2": density,
                "throughput_low": TIER_CONFIG[route_tier]["throughput_low"],
                "throughput_base": TIER_CONFIG[route_tier]["throughput_base"],
                "throughput_high": TIER_CONFIG[route_tier]["throughput_high"],
                "collector_days_base": safe_divide(len(group), TIER_CONFIG[route_tier]["throughput_base"]),
                "route_note": route_note(route_tier, diagonal, density),
            }
        )

    return pd.DataFrame(rows).sort_values(["route_tier", "poi_count"], ascending=[True, False]).reset_index(drop=True)


def route_operational_tier(
    poi_count: int,
    diagonal_km: float,
    density: float,
    missing_address_ratio: float,
    duplicate_ratio: float,
) -> str:
    """Classify a route cluster into Tier A-E."""

    if poi_count >= 50 and diagonal_km <= 4.0 and density >= 8.0:
        tier = "A"
    elif poi_count >= 30 and diagonal_km <= 8.0 and density >= 3.0:
        tier = "B"
    elif poi_count >= 18 and diagonal_km <= 18.0:
        tier = "C"
    elif poi_count >= 8 and diagonal_km <= 35.0:
        tier = "D"
    else:
        tier = "E"

    if missing_address_ratio > 0.35 or duplicate_ratio > 0.25:
        tier = downgrade_tier(tier, 1)
    return tier


def route_note(tier: str, diagonal_km: float, density: float) -> str:
    """Human-readable execution note for route cluster output."""

    if tier == "A":
        return "Walking cluster. Dispatch as dense route with strict photo/proof QA."
    if tier == "B":
        return "Urban route. Batch by neighborhood and monitor collector sequencing."
    if tier == "C":
        return "Secondary city route. Use local collector or one-day sweep with transport buffer."
    if tier == "D":
        return "Low-density route. Batch nearby towns and avoid single-purpose dispatch."
    return f"Long-tail/problematic route. Spread {diagonal_km:.1f} km, density {density:.2f}/km2; price or scope needs protection."


# ---------------------------------------------------------------------------
# Commercial and workforce model
# ---------------------------------------------------------------------------


def tier_assumption_table(args: argparse.Namespace) -> pd.DataFrame:
    """Return configurable commercial assumptions by tier."""

    rows = []
    for tier in TIER_ORDER:
        rows.append(
            {
                "tier": tier,
                "tier_name": TIER_CONFIG[tier]["name"],
                "throughput_low": TIER_CONFIG[tier]["throughput_low"],
                "throughput_base": TIER_CONFIG[tier]["throughput_base"],
                "throughput_high": TIER_CONFIG[tier]["throughput_high"],
                "collector_pay_per_accepted_poi": getattr(args, f"pay_tier_{tier.lower()}"),
                "transport_allowance_per_collector_day": getattr(args, f"transport_tier_{tier.lower()}"),
                "base_rejection_rate": getattr(args, f"rejection_tier_{tier.lower()}"),
            }
        )
    return pd.DataFrame(rows)


def build_scenario_model(
    route_clusters: pd.DataFrame,
    args: argparse.Namespace,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate best/base/worst cost and margin by tier."""

    if route_clusters.empty:
        return pd.DataFrame(), pd.DataFrame()

    tier_counts = (
        route_clusters.groupby("route_tier", dropna=False)
        .agg(poi_count=("poi_count", "sum"), route_count=("route_cluster_id", "count"))
        .reindex(TIER_ORDER)
        .fillna(0)
        .reset_index()
        .rename(columns={"route_tier": "tier"})
    )
    tier_counts["poi_count"] = tier_counts["poi_count"].astype(int)
    tier_counts["route_count"] = tier_counts["route_count"].astype(int)

    rows = []
    price_lcy = args.price_usd * args.fx
    for scenario_name, scenario in SCENARIOS.items():
        for _, row in tier_counts.iterrows():
            tier = str(row["tier"])
            poi_count = int(row["poi_count"])
            route_count = int(row["route_count"])
            config = TIER_CONFIG[tier]
            throughput = float(config[scenario["throughput_field"]])
            base_rejection = float(getattr(args, f"rejection_tier_{tier.lower()}"))
            scenario_rejection_override = getattr(args, f"scenario_rejection_{scenario_name}", None)
            if scenario_rejection_override is None:
                rejection = base_rejection * scenario["rejection_multiplier"]
            else:
                rejection = float(scenario_rejection_override)
            rejection = min(0.45, max(0.0, rejection))
            gross_attempts = poi_count / max(1.0 - rejection, 0.01)
            rejected_attempts = max(0.0, gross_attempts - poi_count)
            collector_days = safe_divide(gross_attempts, throughput)

            pay_per_accepted = float(getattr(args, f"pay_tier_{tier.lower()}"))
            transport_day = float(getattr(args, f"transport_tier_{tier.lower()}")) * scenario["transport_multiplier"]

            revenue_lcy = poi_count * price_lcy
            revenue_usd = poi_count * args.price_usd
            collector_payout = poi_count * pay_per_accepted
            rework_payout = rejected_attempts * pay_per_accepted * args.rework_pay_factor
            transport_allowance = collector_days * transport_day
            qa_cost = gross_attempts * args.qa_cost_per_poi * scenario["qa_multiplier"]
            management_overhead = revenue_lcy * args.management_overhead_pct / 100.0
            total_cost = collector_payout + rework_payout + transport_allowance + qa_cost + management_overhead
            gross_margin = revenue_lcy - total_cost
            margin_pct = safe_divide(gross_margin, revenue_lcy)

            rows.append(
                {
                    "scenario": scenario_name,
                    "tier": tier,
                    "tier_name": config["name"],
                    "route_count": route_count,
                    "target_accepted_pois": poi_count,
                    "throughput_per_collector_day": throughput,
                    "rejection_rate": rejection,
                    "gross_field_attempts": gross_attempts,
                    "estimated_collector_days": collector_days,
                    "revenue_usd": revenue_usd,
                    f"revenue_{args.currency.lower()}": revenue_lcy,
                    "collector_payout": collector_payout,
                    "rework_payout_buffer": rework_payout,
                    "transport_allowance": transport_allowance,
                    "qa_cost": qa_cost,
                    "management_overhead": management_overhead,
                    "total_cost": total_cost,
                    "gross_margin": gross_margin,
                    "gross_margin_pct": margin_pct,
                }
            )

    scenario_model = pd.DataFrame(rows)
    scenario_summary = (
        scenario_model.groupby("scenario", as_index=False)
        .agg(
            route_count=("route_count", "sum"),
            target_accepted_pois=("target_accepted_pois", "sum"),
            gross_field_attempts=("gross_field_attempts", "sum"),
            estimated_collector_days=("estimated_collector_days", "sum"),
            revenue_usd=("revenue_usd", "sum"),
            **{
                f"revenue_{args.currency.lower()}": (f"revenue_{args.currency.lower()}", "sum"),
            },
            collector_payout=("collector_payout", "sum"),
            rework_payout_buffer=("rework_payout_buffer", "sum"),
            transport_allowance=("transport_allowance", "sum"),
            qa_cost=("qa_cost", "sum"),
            management_overhead=("management_overhead", "sum"),
            total_cost=("total_cost", "sum"),
            gross_margin=("gross_margin", "sum"),
        )
    )
    revenue_col = f"revenue_{args.currency.lower()}"
    scenario_summary["gross_margin_pct"] = scenario_summary["gross_margin"] / scenario_summary[revenue_col].replace(0, np.nan)
    scenario_summary["gross_margin_pct"] = scenario_summary["gross_margin_pct"].fillna(0.0)

    # Keep scenario order intuitive in CSV/workbook/report.
    order = {"worst": 0, "base": 1, "best": 2}
    scenario_model["scenario_order"] = scenario_model["scenario"].map(order)
    scenario_model = scenario_model.sort_values(["scenario_order", "tier"]).drop(columns=["scenario_order"]).reset_index(drop=True)
    scenario_summary["scenario_order"] = scenario_summary["scenario"].map(order)
    scenario_summary = scenario_summary.sort_values("scenario_order").drop(columns=["scenario_order"]).reset_index(drop=True)
    return scenario_model, scenario_summary


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------


def fmt_int(value: Any) -> str:
    """Format integers for the executive report."""

    try:
        return f"{int(round(float(value))):,}"
    except Exception:
        return "0"


def fmt_float(value: Any, digits: int = 1) -> str:
    """Format floats for the executive report."""

    try:
        return f"{float(value):,.{digits}f}"
    except Exception:
        return "0.0"


def fmt_pct(value: Any, digits: int = 1) -> str:
    """Format ratios as percentages."""

    try:
        return f"{float(value) * 100:.{digits}f}%"
    except Exception:
        return "0.0%"


def markdown_table(df: pd.DataFrame, columns: Sequence[str], max_rows: int = 10) -> str:
    """Small markdown table helper that avoids an optional tabulate dependency."""

    if df.empty:
        return "_No data available._"
    view = df.loc[:, [col for col in columns if col in df.columns]].head(max_rows).copy()
    if view.empty:
        return "_No data available._"

    for col in view.columns:
        normalized_col = normalize_text(col)
        col_tokens = set(normalized_col.split())
        is_percentage = (
            normalized_col.endswith(" ratio")
            or normalized_col.endswith(" pct")
            or "share" in col_tokens
            or normalized_col in {"cumulative share", "share of total", "share of total pois"}
        )
        if is_percentage:
            view[col] = view[col].map(lambda x: fmt_pct(x))
        elif pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].map(lambda x: fmt_float(x, 1))
        elif pd.api.types.is_integer_dtype(view[col]):
            view[col] = view[col].map(lambda x: fmt_int(x))

    header = "| " + " | ".join(view.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(view.columns)) + " |"
    rows = ["| " + " | ".join(str(value) for value in row) + " |" for row in view.to_numpy()]
    return "\n".join([header, separator] + rows)


def build_execution_wave_recommendations(ctx: AnalysisContext) -> List[str]:
    """Generate recommended project waves from the actual distribution."""

    waves = []
    city_df = ctx.city_distribution
    if city_df.empty:
        return ["Wave 0: data rescue first. No usable city distribution was detected."]

    top10_share = concentration_share(ctx.concentration, 10)
    long_tail_pois = int(ctx.long_tail_summary.loc[ctx.long_tail_summary["count_bucket"].isin(["1-9", "10-19"]), "poi_count"].sum())
    total = len(ctx.working_df)
    long_tail_share = safe_divide(long_tail_pois, total)

    wave1_cities = city_df[city_df["operational_tier"].isin(["A", "B"])].head(20)
    waves.append(
        "Wave 1: launch dense city clusters first. "
        f"Prioritize {len(wave1_cities)} Tier A/B cities where collector onboarding, routing, and QA calibration can be stabilized quickly."
    )

    wave2_cities = city_df[city_df["operational_tier"].isin(["C"])].head(30)
    waves.append(
        "Wave 2: expand to secondary cities after the proof standard is stable. "
        f"Use local collectors or one-day sweeps for {len(wave2_cities)} Tier C cities."
    )

    waves.append(
        "Wave 3: batch Tier D/E long-tail locations only after route bundles are commercially protected. "
        f"The 1-19 POI city tail represents {fmt_pct(long_tail_share)} of volume and should not be dispatched as one-off visits."
    )

    if top10_share >= 0.60:
        waves.append(
            "Commercial note: concentration is favorable. Negotiate acceptance criteria and photo/Wi-Fi proof during the dense wave, then reprice the tail if needed."
        )
    else:
        waves.append(
            "Commercial note: distribution is broad. Keep a tail surcharge, minimum daily payout guardrail, or scope split in the client model."
        )
    return waves


def concentration_share(concentration: pd.DataFrame, top_n: int) -> float:
    """Read a top-N concentration ratio from the concentration table."""

    if concentration.empty:
        return 0.0
    match = concentration[concentration["top_n_cities"] == top_n]
    if match.empty:
        return 0.0
    return float(match.iloc[0]["share_of_total"])


def build_markdown_report(ctx: AnalysisContext) -> str:
    """Create the executive-style Markdown report requested by the user."""

    total_pois = len(ctx.working_df)
    valid_coord_ratio = float(ctx.working_df["has_valid_coordinates"].mean()) if total_pois else 0.0
    duplicate_ratio = float(ctx.working_df["potential_duplicate"].mean()) if total_pois else 0.0
    outside_bounds_ratio = 1.0 - float(ctx.working_df["inside_country_bounds"].mean()) if total_pois else 0.0

    base_summary = ctx.scenario_summary[ctx.scenario_summary["scenario"] == "base"]
    if not base_summary.empty:
        base = base_summary.iloc[0]
        base_days = float(base["estimated_collector_days"])
        base_margin = float(base["gross_margin"])
        base_margin_pct = float(base["gross_margin_pct"])
        base_revenue_usd = float(base["revenue_usd"])
    else:
        base_days = base_margin = base_margin_pct = base_revenue_usd = 0.0

    city_count = len(ctx.city_distribution)
    long_tail_1_9 = bucket_summary_value(ctx.long_tail_summary, "1-9", "city_count")
    long_tail_1_19_pois = int(
        ctx.long_tail_summary.loc[ctx.long_tail_summary["count_bucket"].isin(["1-9", "10-19"]), "poi_count"].sum()
    ) if not ctx.long_tail_summary.empty else 0

    region_label = " ".join(part for part in [ctx.args.region, ctx.args.country] if part)
    region_text = f" for {region_label}" if region_label else ""

    detected_block = "\n".join(
        f"- {key}: `{ctx.detected_columns.get(key) or 'not detected'}`" for key in KEY_COLUMNS
    )

    wave_recommendations = "\n".join(f"- {item}" for item in build_execution_wave_recommendations(ctx))
    client_questions = [
        "Can the client provide authoritative lat/lon for records with missing or invalid coordinates?",
        "Is Wi-Fi fingerprint collection required for all POIs or only selected categories/markets?",
        "What photo proof is mandatory: storefront, street context, signage close-up, timestamp/GPS overlay, or all of these?",
        "Are replacements allowed when a POI is permanently closed, duplicated, inaccessible, or unsafe to visit?",
        "Can long-tail towns be priced separately from dense urban clusters or split into a later phase?",
        "What is the final acceptance rule for unclear entrances, malls, multi-tenant buildings, and residential addresses?",
    ]

    copy_ready_message = textwrap.dedent(
        f"""
        We completed a field-ops feasibility readout for the POI file{region_text}. The file contains {fmt_int(total_pois)} POIs, with {fmt_pct(valid_coord_ratio)} usable coordinate coverage. The top 10 cities represent {fmt_pct(concentration_share(ctx.concentration, 10))} of the file, while {fmt_int(long_tail_1_19_pois)} POIs sit in cities with fewer than 20 records. Base-case execution is estimated at {fmt_float(base_days, 1)} collector-days, with projected revenue of ${fmt_float(base_revenue_usd, 2)} and gross margin of {fmt_float(base_margin, 0)} {ctx.args.currency} ({fmt_pct(base_margin_pct)}). Recommendation: launch dense Tier A/B routes first to calibrate QA and collector behavior, then batch or reprice Tier D/E long-tail routes after coordinate cleanup and client rules are confirmed.
        """
    ).strip()

    report = f"""# POI Field Operations Analysis Report

## Executive Summary

This file is best treated as a field-collection routing and QA problem, not a standard annotation queue. The key cost drivers are coordinate quality, city concentration, route density, collector travel time, rejection/rework, and the economics of long-tail towns.

- Total POIs: **{fmt_int(total_pois)}**
- Valid coordinate ratio: **{fmt_pct(valid_coord_ratio)}**
- Cities/towns detected: **{fmt_int(city_count)}**
- Cities with 1-9 POIs: **{fmt_int(long_tail_1_9)}**
- Top 10 city concentration: **{fmt_pct(concentration_share(ctx.concentration, 10))}**
- Base-case collector-days: **{fmt_float(base_days, 1)}**
- Base-case revenue: **${fmt_float(base_revenue_usd, 2)}**
- Base-case gross margin: **{fmt_float(base_margin, 0)} {ctx.args.currency} ({fmt_pct(base_margin_pct)})**
- Cluster engine used: **{ctx.cluster_engine}**

## Key Findings

- The POI file has **{fmt_pct(valid_coord_ratio)}** valid latitude/longitude coverage. Missing coordinates are automatically pushed into Tier E because they require geocoding, manual batching, or client clarification before dispatch.
- Potential duplicate signal is **{fmt_pct(duplicate_ratio)}**. These should be sampled before field launch because duplicates can inflate collector travel and rejection cost.
- Out-of-country or unknown-bound coordinate risk is **{fmt_pct(outside_bounds_ratio)}** using a loose country bounding-box check where supported.
- The long tail is operationally important: cities with fewer than 20 POIs contain **{fmt_int(long_tail_1_19_pois)}** POIs and should not be treated like dense metro routes.

## Detected Columns

{detected_block}

## Distribution Analysis

### Top Cities

{markdown_table(ctx.city_distribution, ["city", "poi_count", "share_of_total", "cumulative_share", "valid_coordinate_ratio", "operational_tier"], max_rows=15)}

### Top Districts

{markdown_table(ctx.district_distribution, ["district", "poi_count", "share_of_total", "cumulative_share", "valid_coordinate_ratio"], max_rows=15)}

### Category / Type Distribution

{markdown_table(ctx.category_distribution, ["category", "poi_count", "share_of_total", "cumulative_share"], max_rows=15)}

## City Concentration

{markdown_table(ctx.concentration, ["top_n_cities", "poi_count", "share_of_total"], max_rows=10)}

## Long-Tail Risk

{markdown_table(ctx.long_tail_summary, ["count_bucket", "city_count", "poi_count", "share_of_total_pois"], max_rows=10)}

Long-tail locations create a minimum-day and transport problem: a collector still needs onboarding, travel, proof capture, and QA even if a town has only one or two records. Tier D/E routes should be batched by nearby towns, repriced, or explicitly scoped as a separate wave.

## Routing Strategy

Route clusters were generated from latitude/longitude where available. Clusters are classified into:

- Tier A: 50-70 POIs per collector-day, dense urban / walking cluster.
- Tier B: 30-50 POIs per collector-day, normal urban cluster.
- Tier C: 20-35 POIs per collector-day, secondary city cluster.
- Tier D: 10-20 POIs per collector-day, small-town / low-density cluster.
- Tier E: 3-10 POIs per collector-day, rural / scattered / problematic data.

### Route Cluster Summary

{markdown_table(ctx.route_clusters, ["route_cluster_id", "city", "district", "poi_count", "route_tier", "bbox_diagonal_km", "poi_density_per_km2", "collector_days_base"], max_rows=20)}

## Workforce Model

Base-case workforce demand is **{fmt_float(base_days, 1)} collector-days**. Recommended staffing logic:

- Use trained city leads for Tier A/B launch markets and calibrate photo acceptance with daily QA feedback.
- Use local collectors for Tier C/D where travel cost can exceed actual POI collection time.
- Hold Tier E until coordinates, access rules, and replacement policy are clarified.
- Track collector productivity by accepted POIs per day, rejection rate, route completion rate, GPS/photo proof mismatch, and revisit rate.

## QA / Anti-Fraud Model

- Require timestamped storefront/exterior photos with GPS metadata where possible.
- Compare submitted GPS point to assigned coordinate; flag distance outliers for manual review.
- Require category-specific proof for ambiguous POIs such as malls, offices, multi-tenant buildings, kiosks, or home-based businesses.
- Use duplicate detection before dispatch to prevent paying for repeated visits.
- Sample high-throughput collectors more aggressively during the first wave; fast completion with weak GPS/photo proof is a fraud risk.

## Commercial / Margin Model

Assumptions:

- Price per accepted POI: **${fmt_float(ctx.args.price_usd, 2)}**
- FX rate: **{fmt_float(ctx.args.fx, 2)} {ctx.args.currency}/USD**
- QA cost per submitted attempt: **{fmt_float(ctx.args.qa_cost_per_poi, 2)} {ctx.args.currency}**
- Management overhead: **{fmt_float(ctx.args.management_overhead_pct, 1)}% of revenue**
- Rework payout factor on rejected attempts: **{fmt_float(ctx.args.rework_pay_factor, 2)}x collector pay**

### Scenario Summary

{markdown_table(ctx.scenario_summary, ["scenario", "target_accepted_pois", "gross_field_attempts", "estimated_collector_days", "revenue_usd", f"revenue_{ctx.args.currency.lower()}", "total_cost", "gross_margin", "gross_margin_pct"], max_rows=5)}

### Scenario by Tier

{markdown_table(ctx.scenario_model, ["scenario", "tier", "target_accepted_pois", "throughput_per_collector_day", "rejection_rate", "estimated_collector_days", "total_cost", "gross_margin", "gross_margin_pct"], max_rows=20)}

## Recommended Execution Waves

{wave_recommendations}

## Client Questions

{chr(10).join(f"- {question}" for question in client_questions)}

## Copy-Ready Message

{copy_ready_message}
"""

    return report


def bucket_summary_value(summary: pd.DataFrame, bucket: str, column: str) -> int:
    """Extract one integer from the long-tail summary table."""

    if summary.empty:
        return 0
    match = summary[summary["count_bucket"] == bucket]
    if match.empty:
        return 0
    return int(match.iloc[0][column])


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------


def write_csv_outputs(ctx: AnalysisContext) -> None:
    """Write required CSV outputs."""

    ctx.city_distribution.to_csv(ctx.output_dir / "city_distribution.csv", index=False)
    ctx.district_distribution.to_csv(ctx.output_dir / "district_distribution.csv", index=False)
    ctx.category_distribution.to_csv(ctx.output_dir / "category_distribution.csv", index=False)
    ctx.route_clusters.to_csv(ctx.output_dir / "route_clusters.csv", index=False)
    ctx.long_tail_locations.to_csv(ctx.output_dir / "long_tail_locations.csv", index=False)


def write_markdown_report(ctx: AnalysisContext) -> None:
    """Write executive Markdown report."""

    report = build_markdown_report(ctx)
    (ctx.output_dir / "poi_analysis_report.md").write_text(report, encoding="utf-8")


def write_execution_model(ctx: AnalysisContext) -> None:
    """Write an analyst-friendly Excel workbook with model tabs and formatting."""

    output_path = ctx.output_dir / "poi_execution_model.xlsx"
    assumptions = tier_assumption_table(ctx.args)

    # A row-level assignment sheet is useful for field ops. For very large files,
    # cap at Excel's row limit and record that fact in the summary instead of
    # failing late during workbook creation.
    max_excel_rows = 1_048_000
    assignments = ctx.working_df[
        [
            "__row_id",
            "poi_name_clean",
            "city_group",
            "district_group",
            "region_group",
            "category_group",
            "address_clean",
            "latitude_clean",
            "longitude_clean",
            "has_valid_coordinates",
            "inside_country_bounds",
            "potential_duplicate",
            "route_cluster_id",
            "operational_tier",
            "operational_tier_name",
        ]
    ].rename(
        columns={
            "__row_id": "source_row_id",
            "poi_name_clean": "poi_name",
            "city_group": "city",
            "district_group": "district",
            "region_group": "region",
            "category_group": "category",
            "address_clean": "address",
            "latitude_clean": "latitude",
            "longitude_clean": "longitude",
        }
    )
    assignment_note = ""
    if len(assignments) > max_excel_rows:
        assignment_note = f"POI Assignments sheet capped at {max_excel_rows:,} rows due to Excel limits."
        assignments = assignments.head(max_excel_rows)

    summary_rows = build_workbook_summary_rows(ctx, assignment_note)
    summary_df = pd.DataFrame(summary_rows, columns=["Metric", "Value"])

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Executive Summary", index=False)
        assumptions.to_excel(writer, sheet_name="Assumptions", index=False)
        ctx.scenario_summary.to_excel(writer, sheet_name="Scenario Summary", index=False)
        ctx.scenario_model.to_excel(writer, sheet_name="Scenario by Tier", index=False)
        ctx.city_distribution.to_excel(writer, sheet_name="City Distribution", index=False)
        ctx.district_distribution.to_excel(writer, sheet_name="District Distribution", index=False)
        ctx.category_distribution.to_excel(writer, sheet_name="Category Distribution", index=False)
        ctx.route_clusters.to_excel(writer, sheet_name="Route Clusters", index=False)
        ctx.long_tail_summary.to_excel(writer, sheet_name="Long Tail Summary", index=False)
        ctx.long_tail_locations.to_excel(writer, sheet_name="Long Tail Locations", index=False)
        ctx.missing_values.to_excel(writer, sheet_name="Missing Values", index=False)
        assignments.to_excel(writer, sheet_name="POI Assignments", index=False)

        apply_workbook_formatting(writer)


def build_workbook_summary_rows(ctx: AnalysisContext, assignment_note: str = "") -> List[Tuple[str, Any]]:
    """Executive Summary tab values."""

    total = len(ctx.working_df)
    base = ctx.scenario_summary[ctx.scenario_summary["scenario"] == "base"]
    base_row = base.iloc[0].to_dict() if not base.empty else {}
    rows: List[Tuple[str, Any]] = [
        ("Input rows / total POIs", total),
        ("Country", ctx.args.country or ""),
        ("Region", ctx.args.region or ""),
        ("Source type", ctx.source_type),
        ("Selected sheet", ctx.sheet_name or ""),
        ("Header row used (0-indexed)", ctx.header_row if ctx.header_row is not None else ""),
        ("Cluster engine", ctx.cluster_engine),
        ("Valid coordinate ratio", float(ctx.working_df["has_valid_coordinates"].mean()) if total else 0.0),
        ("Potential duplicate ratio", float(ctx.working_df["potential_duplicate"].mean()) if total else 0.0),
        ("Top 5 city concentration", concentration_share(ctx.concentration, 5)),
        ("Top 10 city concentration", concentration_share(ctx.concentration, 10)),
        ("Top 20 city concentration", concentration_share(ctx.concentration, 20)),
        ("Top 50 city concentration", concentration_share(ctx.concentration, 50)),
        ("Base collector-days", base_row.get("estimated_collector_days", 0.0)),
        ("Base revenue USD", base_row.get("revenue_usd", 0.0)),
        (f"Base revenue {ctx.args.currency}", base_row.get(f"revenue_{ctx.args.currency.lower()}", 0.0)),
        (f"Base gross margin {ctx.args.currency}", base_row.get("gross_margin", 0.0)),
        ("Base gross margin %", base_row.get("gross_margin_pct", 0.0)),
    ]

    for key in KEY_COLUMNS:
        rows.append((f"Detected column - {key}", ctx.detected_columns.get(key) or "not detected"))

    if assignment_note:
        rows.append(("Workbook note", assignment_note))

    return rows


def apply_workbook_formatting(writer: pd.ExcelWriter) -> None:
    """Apply practical Excel formatting: frozen panes, widths, filters, formats."""

    from openpyxl.chart import BarChart, Reference
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    workbook = writer.book
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)
    thin_side = Side(style="thin", color="D9E2F3")
    header_border = Border(bottom=thin_side)

    for sheet_name, worksheet in writer.sheets.items():
        worksheet.freeze_panes = "A2"
        if worksheet.max_row and worksheet.max_column:
            worksheet.auto_filter.ref = worksheet.dimensions

        for cell in worksheet[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = header_border
        worksheet.row_dimensions[1].height = 24

        # Widths are based on a bounded sample so a single very long address does
        # not create an unusable sheet. This keeps output readable for large
        # files while still surfacing the important columns.
        for col_idx in range(1, worksheet.max_column + 1):
            letter = get_column_letter(col_idx)
            header = str(worksheet.cell(row=1, column=col_idx).value or "")
            sample_limit = min(worksheet.max_row, 250)
            max_len = len(header)
            for row_idx in range(2, sample_limit + 1):
                value = worksheet.cell(row=row_idx, column=col_idx).value
                if value is not None:
                    max_len = max(max_len, len(str(value)))
            width = min(max(max_len + 2, 10), 42)
            if normalize_text(header) in {"address", "formatted address", "route note"}:
                width = 42
            elif normalize_text(header) in {"poi name", "city", "district", "region", "category"}:
                width = max(width, 22)
            worksheet.column_dimensions[letter].width = width

        # Number formatting is applied to a practical cap. Large row-level
        # assignment sheets remain fast to write, while summary/model tabs still
        # look polished and readable.
        format_limit = min(worksheet.max_row, 20000)
        for col_idx in range(1, worksheet.max_column + 1):
            header = normalize_text(worksheet.cell(row=1, column=col_idx).value)
            number_format = None
            if any(token in header for token in ["ratio", "pct", "share", "rate", "margin pct"]):
                number_format = "0.0%"
            elif any(token in header for token in ["latitude", "longitude", "density", "diagonal", "days", "attempts"]):
                number_format = "#,##0.0"
            elif any(
                token in header
                for token in [
                    "revenue",
                    "cost",
                    "payout",
                    "allowance",
                    "overhead",
                    "margin",
                    "price",
                    "pay",
                    "fx",
                ]
            ):
                number_format = "#,##0.00"
            elif any(token in header for token in ["count", "pois", "routes", "row id"]):
                number_format = "#,##0"

            if number_format:
                for row_idx in range(2, format_limit + 1):
                    worksheet.cell(row=row_idx, column=col_idx).number_format = number_format

        # Wrap text only where it helps, keeping numerical sheets compact.
        for row in worksheet.iter_rows(min_row=2, max_row=min(worksheet.max_row, 500), max_col=worksheet.max_column):
            for cell in row:
                cell.alignment = Alignment(vertical="top", wrap_text=False)

    # Add simple native Excel charts to make the workbook usable in stakeholder
    # reviews without requiring external visualization packages.
    if "City Distribution" in writer.sheets:
        worksheet = writer.sheets["City Distribution"]
        city_col = find_header_column(worksheet, "city")
        count_col = find_header_column(worksheet, "poi_count")
        if city_col and count_col and worksheet.max_row >= 2:
            max_row = min(worksheet.max_row, 11)
            chart = BarChart()
            chart.type = "bar"
            chart.title = "Top City POI Counts"
            chart.y_axis.title = "City"
            chart.x_axis.title = "POIs"
            chart.height = 8
            chart.width = 16
            data = Reference(worksheet, min_col=count_col, min_row=1, max_row=max_row)
            cats = Reference(worksheet, min_col=city_col, min_row=2, max_row=max_row)
            chart.add_data(data, titles_from_data=True)
            chart.set_categories(cats)
            worksheet.add_chart(chart, "L2")

    if "Scenario Summary" in writer.sheets:
        worksheet = writer.sheets["Scenario Summary"]
        scenario_col = find_header_column(worksheet, "scenario")
        days_col = find_header_column(worksheet, "estimated_collector_days")
        if scenario_col and days_col and worksheet.max_row >= 2:
            chart = BarChart()
            chart.title = "Collector-days by Scenario"
            chart.y_axis.title = "Collector-days"
            chart.x_axis.title = "Scenario"
            chart.height = 7
            chart.width = 14
            data = Reference(worksheet, min_col=days_col, min_row=1, max_row=worksheet.max_row)
            cats = Reference(worksheet, min_col=scenario_col, min_row=2, max_row=worksheet.max_row)
            chart.add_data(data, titles_from_data=True)
            chart.set_categories(cats)
            worksheet.add_chart(chart, "Q2")


def find_header_column(worksheet: Any, header_name: str) -> Optional[int]:
    """Find a 1-based worksheet column by normalized header name."""

    target = normalize_text(header_name)
    for col_idx in range(1, worksheet.max_column + 1):
        if normalize_text(worksheet.cell(row=1, column=col_idx).value) == target:
            return col_idx
    return None


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_analysis(args: argparse.Namespace) -> AnalysisContext:
    """Full analysis pipeline from input file to in-memory outputs."""

    input_path = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    loaded = load_input_file(input_path, sheet=args.sheet, country=args.country)
    raw_df = loaded.dataframe.copy()

    detected_columns, detection_notes = detect_columns(raw_df, country=args.country)
    raw_df["__row_id"] = np.arange(1, len(raw_df) + 1)
    working_df = build_working_dataframe(raw_df, detected_columns, country=args.country)

    total_pois = len(working_df)
    missing_values = missing_value_summary(working_df, detected_columns)
    city_distribution = summarize_distribution(working_df, "city_group", "city", total_pois)
    district_distribution = summarize_distribution(working_df, "district_group", "district", total_pois)
    category_distribution = summarize_distribution(working_df, "category_group", "category", total_pois)
    concentration = build_concentration_table(city_distribution, total_pois)
    long_tail_summary, long_tail_locations = build_long_tail_tables(working_df, city_distribution)

    working_df, route_clusters, cluster_engine = assign_route_clusters(
        working_df,
        cluster_engine_preference=args.cluster_engine,
        target_cluster_size=args.target_cluster_size,
        cluster_radius_km=args.cluster_radius_km,
        random_state=args.random_state,
    )

    # City tier can benefit from cluster-derived POI tiers. Keep the original
    # count/quality tier visible while exposing the dominant route tier as a
    # separate operational signal.
    if not city_distribution.empty and "operational_tier" in working_df.columns:
        dominant_route_tier = (
            working_df.groupby("city_group")["operational_tier"]
            .agg(lambda s: most_common_tier(s))
            .rename("dominant_route_tier")
            .reset_index()
        )
        city_distribution = city_distribution.merge(
            dominant_route_tier, left_on="city", right_on="city_group", how="left"
        ).drop(columns=["city_group"], errors="ignore")

    scenario_model, scenario_summary = build_scenario_model(route_clusters, args)

    return AnalysisContext(
        raw_df=raw_df,
        working_df=working_df,
        detected_columns=detected_columns,
        detection_notes=detection_notes,
        source_type=loaded.source_type,
        sheet_name=loaded.sheet_name,
        header_row=loaded.header_row,
        output_dir=output_dir,
        args=args,
        city_distribution=city_distribution,
        district_distribution=district_distribution,
        category_distribution=category_distribution,
        missing_values=missing_values,
        concentration=concentration,
        long_tail_summary=long_tail_summary,
        long_tail_locations=long_tail_locations,
        route_clusters=route_clusters,
        scenario_model=scenario_model,
        scenario_summary=scenario_summary,
        cluster_engine=cluster_engine,
    )


def worse_tier(first: str, second: str) -> str:
    """Return the more conservative tier."""

    first = first if first in TIER_RANK else "E"
    second = second if second in TIER_RANK else "E"
    return first if TIER_RANK[first] >= TIER_RANK[second] else second


def most_common_tier(series: pd.Series) -> str:
    """Most frequent route tier, with ties resolved conservatively."""

    clean = [tier for tier in series.dropna().astype(str) if tier in TIER_RANK]
    if not clean:
        return "E"
    counts = Counter(clean)
    max_count = max(counts.values())
    tied = [tier for tier, count in counts.items() if count == max_count]
    return sorted(tied, key=lambda tier: TIER_RANK[tier], reverse=True)[0]


def write_outputs(ctx: AnalysisContext) -> None:
    """Write all required output files."""

    write_csv_outputs(ctx)
    write_markdown_report(ctx)
    write_execution_model(ctx)


def positive_float(value: str) -> float:
    """Argparse type for non-negative floats."""

    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def ratio_float(value: str) -> float:
    """Argparse type for ratios supplied as 0.07 or 7%."""

    text = str(value).strip()
    if text.endswith("%"):
        parsed = float(text[:-1]) / 100.0
    else:
        parsed = float(text)
    if parsed < 0 or parsed > 1:
        raise argparse.ArgumentTypeError("ratio must be between 0 and 1, or a percent such as 7%")
    return parsed


def build_arg_parser() -> argparse.ArgumentParser:
    """CLI definition."""

    parser = argparse.ArgumentParser(
        description="Analyze a POI Excel file for field collection routing, QA risk, workforce, and margin.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", required=True, help="Path to POI Excel/CSV file.")
    parser.add_argument("--sheet", default=None, help="Optional Excel sheet name. If omitted, the script selects the best sheet.")
    parser.add_argument("--output-dir", default="outputs", help="Directory where output files will be written.")
    parser.add_argument("--country", default="", help="Country name for coordinate QA hints, e.g. Germany or Thailand.")
    parser.add_argument("--region", default="", help="Optional state/region label for the report.")

    parser.add_argument("--price-usd", type=positive_float, default=2.71, help="Client price per accepted POI in USD.")
    parser.add_argument("--fx", type=positive_float, default=36.0, help="Local currency units per USD.")
    parser.add_argument("--currency", default="THB", help="Local currency code used for cost/margin outputs.")
    parser.add_argument("--qa-cost-per-poi", type=positive_float, default=6.0, help="QA cost per submitted/gross attempt.")
    parser.add_argument(
        "--management-overhead-pct",
        type=positive_float,
        default=12.0,
        help="Management overhead as percent of revenue.",
    )
    parser.add_argument(
        "--rework-pay-factor",
        type=positive_float,
        default=0.50,
        help="Fraction of collector pay reserved for rejected/reworked attempts.",
    )

    parser.add_argument(
        "--cluster-engine",
        choices=["auto", "sklearn", "grid"],
        default="auto",
        help="Route clustering engine. Auto uses sklearn when available, otherwise grid fallback.",
    )
    parser.add_argument(
        "--target-cluster-size",
        type=int,
        default=60,
        help="Target POIs per generated route cluster before tier throughput is applied.",
    )
    parser.add_argument(
        "--cluster-radius-km",
        type=positive_float,
        default=2.5,
        help="Grid-cell radius used by fallback clustering.",
    )
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for sklearn clustering.")

    for tier in TIER_ORDER:
        lower = tier.lower()
        parser.add_argument(
            f"--pay-tier-{lower}",
            type=positive_float,
            default=TIER_CONFIG[tier]["default_pay"],
            help=f"Collector pay per accepted POI for Tier {tier}.",
        )
        parser.add_argument(
            f"--transport-tier-{lower}",
            type=positive_float,
            default=TIER_CONFIG[tier]["default_transport"],
            help=f"Transport allowance per collector-day for Tier {tier}.",
        )
        parser.add_argument(
            f"--rejection-tier-{lower}",
            type=ratio_float,
            default=TIER_CONFIG[tier]["default_rejection"],
            help=f"Base rejection rate for Tier {tier}. Accepts 0.07 or 7%%.",
        )

    return parser


def print_console_summary(ctx: AnalysisContext) -> None:
    """Compact terminal summary after the run completes."""

    total = len(ctx.working_df)
    valid_ratio = float(ctx.working_df["has_valid_coordinates"].mean()) if total else 0.0
    base = ctx.scenario_summary[ctx.scenario_summary["scenario"] == "base"]
    base_days = float(base.iloc[0]["estimated_collector_days"]) if not base.empty else 0.0
    base_margin_pct = float(base.iloc[0]["gross_margin_pct"]) if not base.empty else 0.0

    print("\nPOI optimizer completed.")
    print(f"Input rows analyzed: {total:,}")
    print(f"Valid coordinate ratio: {valid_ratio:.1%}")
    print(f"Route clusters: {len(ctx.route_clusters):,} ({ctx.cluster_engine})")
    print(f"Base collector-days: {base_days:,.1f}")
    print(f"Base gross margin: {base_margin_pct:.1%}")
    print(f"Outputs written to: {ctx.output_dir}")
    print("Required files:")
    for filename in [
        "poi_analysis_report.md",
        "city_distribution.csv",
        "district_distribution.csv",
        "category_distribution.csv",
        "route_clusters.csv",
        "long_tail_locations.csv",
        "poi_execution_model.xlsx",
    ]:
        print(f" - {ctx.output_dir / filename}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point."""

    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        ctx = run_analysis(args)
        write_outputs(ctx)
        print_console_summary(ctx)
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        if os.environ.get("POI_OPTIMIZER_DEBUG"):
            raise
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
