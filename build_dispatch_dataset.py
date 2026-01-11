#!/usr/bin/env python3
import argparse
import calendar
import csv
import datetime as dt
import json
import os
import random
from typing import Dict, Iterable, List, Tuple


DEFAULT_SEED = 202401
DEFAULT_PNODE = "PJM-RTO"
DEFAULT_TYPE = "ZONE"
DEFAULT_MAX_LOAD_MW = 400.0
DEFAULT_WIND_CAP_MW = 40.0
DEFAULT_THERMAL_MIN_RATIO = 0.6


def iter_selected_mondays(year: int, start_month: int, end_month: int) -> List[dt.date]:
    selected: List[dt.date] = []
    for month in range(start_month, end_month + 1):
        cal = calendar.Calendar(firstweekday=0)
        mondays = [
            d
            for d in cal.itermonthdates(year, month)
            if d.month == month and d.weekday() == 0
        ]
        selected.extend(mondays[:4])
    return selected


def build_load_profile() -> Tuple[List[float], List[float]]:
    industrial = [
        0.70, 0.68, 0.66, 0.65, 0.65, 0.66, 0.70, 0.75,
        0.78, 0.80, 0.82, 0.83, 0.84, 0.83, 0.82, 0.81,
        0.80, 0.78, 0.76, 0.74, 0.73, 0.72, 0.71, 0.70,
    ]
    commercial = [
        0.20, 0.18, 0.16, 0.15, 0.15, 0.18, 0.30, 0.45,
        0.60, 0.75, 0.85, 0.90, 0.92, 0.90, 0.88, 0.86,
        0.80, 0.70, 0.55, 0.40, 0.30, 0.25, 0.22, 0.20,
    ]
    residential = [
        0.35, 0.32, 0.30, 0.28, 0.30, 0.40, 0.55, 0.65,
        0.60, 0.55, 0.50, 0.48, 0.47, 0.50, 0.55, 0.60,
        0.70, 0.85, 0.95, 0.90, 0.75, 0.60, 0.45, 0.38,
    ]
    weighted = [
        0.6 * industrial[i] + 0.2 * commercial[i] + 0.2 * residential[i]
        for i in range(24)
    ]
    peak = max(weighted)
    normalized = [value / peak for value in weighted]
    return weighted, normalized


def build_daily_load(
    base_profile: List[float],
    max_load_mw: float,
    rng: random.Random,
) -> List[float]:
    scale = rng.uniform(0.98, 1.02)
    peak = max(base_profile)
    return [value / peak * max_load_mw * scale for value in base_profile]


def build_daily_wind(
    normalized_load: List[float],
    wind_cap_mw: float,
    rng: random.Random,
) -> List[float]:
    anti_peak = [0.2 + 0.8 * (1.0 - value) for value in normalized_load]
    day_scale = rng.uniform(0.95, 1.05)
    return [min(wind_cap_mw, max(0.0, value * wind_cap_mw * day_scale)) for value in anti_peak]


def build_forecast_wind(
    actual: List[float],
    wind_cap_mw: float,
    rng: random.Random,
) -> List[float]:
    forecast = []
    for value in actual:
        sign = -1.0 if rng.random() < 0.5 else 1.0
        magnitude = rng.uniform(0.05, 0.10)
        estimate = value * (1.0 + sign * magnitude)
        forecast.append(min(wind_cap_mw, max(0.0, estimate)))
    return forecast


def load_lmp_by_date(
    csv_path: str,
    dates: Iterable[dt.date],
    pnode_name: str,
    node_type: str,
) -> Dict[dt.date, Dict[int, float]]:
    date_set = set(dates)
    results: Dict[dt.date, Dict[int, float]] = {d: {} for d in date_set}
    with open(csv_path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row.get("pnode_name") != pnode_name:
                continue
            if node_type and row.get("type") != node_type:
                continue
            dt_text = row.get("datetime_beginning_ept")
            if not dt_text:
                continue
            ts = dt.datetime.fromisoformat(dt_text)
            if ts.date() not in date_set:
                continue
            lmp_text = row.get("total_lmp_rt")
            if not lmp_text:
                continue
            try:
                lmp_value = float(lmp_text)
            except ValueError:
                continue
            results[ts.date()][ts.hour] = lmp_value
    return results


def write_dataset(
    out_path: str,
    selected_dates: List[dt.date],
    lmp_by_date: Dict[dt.date, Dict[int, float]],
    max_load_mw: float,
    wind_cap_mw: float,
    seed: int,
) -> Tuple[int, List[str]]:
    rng = random.Random(seed)
    base_profile, normalized = build_load_profile()

    missing = []
    row_count = 0
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["exp_id", "date", "hour", "lmp", "load", "wind_actual", "wind_forecast"]
        )
        exp_id = 1
        for day in selected_dates:
            day_lmp = lmp_by_date.get(day, {})
            day_load = build_daily_load(base_profile, max_load_mw, rng)
            day_wind = build_daily_wind(normalized, wind_cap_mw, rng)
            day_forecast = build_forecast_wind(day_wind, wind_cap_mw, rng)
            for hour in range(24):
                lmp_value = day_lmp.get(hour)
                if lmp_value is None:
                    missing.append(f"{day.isoformat()} {hour:02d}:00")
                    lmp_value = 0.0
                writer.writerow(
                    [
                        exp_id,
                        day.isoformat(),
                        hour,
                        f"{lmp_value:.6f}",
                        f"{day_load[hour]:.3f}",
                        f"{day_wind[hour]:.3f}",
                        f"{day_forecast[hour]:.3f}",
                    ]
                )
                row_count += 1
            exp_id += 1
    return row_count, missing


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build dispatch experiment dataset from PJM rt_hrl_lmps CSV."
    )
    parser.add_argument(
        "--input",
        default=os.path.join("Open Power System Data", "rt_hrl_lmps_201901010000_201907010000.csv"),
        help="Input CSV from PJM Data Miner.",
    )
    parser.add_argument(
        "--out-dir",
        default=os.path.join("Open Power System Data", "analysis_output"),
        help="Output directory for dataset and config.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed.")
    parser.add_argument(
        "--pnode-name",
        default=DEFAULT_PNODE,
        help="PJM node name to use for LMP.",
    )
    parser.add_argument(
        "--node-type",
        default=DEFAULT_TYPE,
        help="PJM node type to use for LMP (empty for no filter).",
    )
    parser.add_argument(
        "--max-load-mw",
        type=float,
        default=DEFAULT_MAX_LOAD_MW,
        help="Maximum system load (MW).",
    )
    parser.add_argument(
        "--wind-cap-mw",
        type=float,
        default=DEFAULT_WIND_CAP_MW,
        help="Wind capacity (MW).",
    )
    parser.add_argument(
        "--thermal-min-ratio",
        type=float,
        default=DEFAULT_THERMAL_MIN_RATIO,
        help="Thermal minimum output ratio of max load (0-1).",
    )
    args = parser.parse_args()

    selected_dates = iter_selected_mondays(2019, 1, 6)
    lmp_by_date = load_lmp_by_date(
        args.input,
        selected_dates,
        args.pnode_name,
        args.node_type,
    )

    os.makedirs(args.out_dir, exist_ok=True)
    out_csv = os.path.join(args.out_dir, "dispatch_dataset_2019H1.csv")
    row_count, missing = write_dataset(
        out_csv,
        selected_dates,
        lmp_by_date,
        args.max_load_mw,
        args.wind_cap_mw,
        args.seed,
    )

    config = {
        "seed": args.seed,
        "input_csv": os.path.abspath(args.input),
        "pnode_name": args.pnode_name,
        "node_type": args.node_type,
        "selected_dates": [d.isoformat() for d in selected_dates],
        "max_load_mw": args.max_load_mw,
        "wind_cap_mw": args.wind_cap_mw,
        "thermal_min_ratio": args.thermal_min_ratio,
        "load_weights": {"industrial": 0.6, "commercial": 0.2, "residential": 0.2},
        "forecast_error_range": "±5% to ±10% per hour",
    }
    config_path = os.path.join(args.out_dir, "dispatch_dataset_2019H1_config.json")
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)

    summary_path = os.path.join(args.out_dir, "dispatch_dataset_2019H1_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as handle:
        handle.write(f"Rows written: {row_count}\n")
        handle.write(f"Experiment days: {len(selected_dates)}\n")
        handle.write(f"Missing LMP hours: {len(missing)}\n")
        if missing:
            handle.write("Missing list:\n")
            handle.write("\n".join(missing))
            handle.write("\n")

    print(f"Wrote dataset to {out_csv}")
    if missing:
        print(f"Warning: {len(missing)} missing LMP hours. See summary file.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
