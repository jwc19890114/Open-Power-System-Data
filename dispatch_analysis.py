#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
import statistics
from typing import Dict, Iterable, List, Tuple

from scipy.optimize import minimize


def load_inputs(csv_path: str, config_path: str) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    with open(config_path, "r", encoding="utf-8") as handle:
        cfg = json.load(handle)

    rows: List[Dict[str, object]] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(
                {
                    "exp_id": int(row["exp_id"]),
                    "date": row["date"],
                    "hour": int(row["hour"]),
                    "lmp": float(row["lmp"]),
                    "load": float(row["load"]),
                    "wind_actual": float(row["wind_actual"]),
                    "wind_forecast": float(row["wind_forecast"]),
                }
            )
    return rows, cfg


def read_csv_rows(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader)


def to_float(value: str, default: float | None = None) -> float | None:
    if value is None:
        return default
    text = str(value).strip()
    if text == "":
        return default
    try:
        return float(text)
    except ValueError:
        return default


def default_segments(num_segments: int) -> List[Tuple[int, int]]:
    if num_segments <= 0:
        raise ValueError("num_segments must be positive")
    seg_len = 24 // num_segments
    segments: List[Tuple[int, int]] = []
    for idx in range(num_segments):
        start = idx * seg_len
        end = (idx + 1) * seg_len - 1 if idx < num_segments - 1 else 23
        segments.append((start, end))
    return segments


def compute_p_ideal(p_d: List[float], segments: Iterable[Tuple[int, int]]) -> List[float]:
    if len(p_d) != 24:
        raise ValueError("Expected 24 hourly values for p_d")
    p_ideal = [0.0] * 24
    for start, end in segments:
        if start < 0 or end > 23 or start > end:
            raise ValueError("Invalid segment range")
        values = p_d[start : end + 1]
        avg = sum(values) / len(values)
        for hour in range(start, end + 1):
            p_ideal[hour] = avg
    return p_ideal


def default_dsap_params(cfg: Dict[str, object]) -> Dict[str, float]:
    return {
        "soc_min": 0.1,
        "soc_max": 0.9,
        "soc0": 0.5,
        "eta_c": 0.95,
        "eta_d": 0.95,
        "p_ch_max": 40.0,
        "p_dis_max": 40.0,
        "energy_mwh": 160.0,
        "cycle_tol": 0.05,
    }


def solve_dsap_peak_shaving(
    sorted_rows: List[Dict[str, object]],
    segments: Iterable[Tuple[int, int]],
    params: Dict[str, float],
    price_weight: float = 0.0,
) -> Tuple[List[float], List[float], List[float], List[float]]:
    load = [row["load"] for row in sorted_rows]
    wind_actual = [row["wind_actual"] for row in sorted_rows]
    prices = [row["lmp"] for row in sorted_rows]

    soc_min = params["soc_min"]
    soc_max = params["soc_max"]
    soc0 = params["soc0"]
    eta_c = params["eta_c"]
    eta_d = params["eta_d"]
    p_ch_max = params["p_ch_max"]
    p_dis_max = params["p_dis_max"]
    energy_mwh = params["energy_mwh"]
    cycle_tol = params["cycle_tol"]

    def split_vars(x: List[float]) -> Tuple[List[float], List[float]]:
        return x[:24], x[24:]

    def compute_soc(p_ch: List[float], p_dis: List[float]) -> List[float]:
        soc = [soc0]
        for t in range(24):
            next_soc = soc[-1] + (eta_c * p_ch[t] / energy_mwh) - (p_dis[t] / (eta_d * energy_mwh))
            soc.append(next_soc)
        return soc

    def objective(x: List[float]) -> float:
        p_ch, p_dis = split_vars(x)
        p_d = [load[t] - wind_actual[t] + p_ch[t] - p_dis[t] for t in range(24)]
        p_ideal = compute_p_ideal(p_d, segments)
        peak_shaving = sum((p_d[t] - p_ideal[t]) ** 2 for t in range(24))
        if price_weight:
            profit = sum(prices[t] * (p_dis[t] - p_ch[t]) for t in range(24))
            return peak_shaving - price_weight * profit
        return peak_shaving

    constraints = []
    for idx in range(25):
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda x, i=idx: compute_soc(*split_vars(x))[i] - soc_min,
            }
        )
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda x, i=idx: soc_max - compute_soc(*split_vars(x))[i],
            }
        )
    constraints.append(
        {
            "type": "ineq",
            "fun": lambda x: cycle_tol - (compute_soc(*split_vars(x))[-1] - soc0),
        }
    )
    constraints.append(
        {
            "type": "ineq",
            "fun": lambda x: cycle_tol - (soc0 - compute_soc(*split_vars(x))[-1]),
        }
    )

    bounds = [(0.0, p_ch_max)] * 24 + [(0.0, p_dis_max)] * 24
    x0 = [0.0] * 48

    result = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-6},
    )

    if not result.success or math.isnan(result.fun):
        p_ch = [0.0] * 24
        p_dis = [0.0] * 24
    else:
        p_ch, p_dis = split_vars(result.x.tolist())

    p_d = [load[t] - wind_actual[t] + p_ch[t] - p_dis[t] for t in range(24)]
    p_ideal = compute_p_ideal(p_d, segments)
    soc = compute_soc(p_ch, p_dis)[:-1]
    return p_ch, p_dis, soc, p_ideal


def solve_dispatch(
    df_day: List[Dict[str, object]],
    cfg: Dict[str, object],
    scenario_params: Dict[str, object],
) -> List[Dict[str, object]]:
    name = scenario_params.get("name", "baseline_no_dsap")
    capacity_mw = scenario_params.get("capacity_mw")
    price_weight = scenario_params.get("price_weight")

    segments = scenario_params.get("segments")
    if not segments:
        num_segments = int(scenario_params.get("num_segments", 4))
        segments = default_segments(num_segments)

    sorted_rows = sorted(df_day, key=lambda r: int(r["hour"]))
    if name == "baseline_no_dsap":
        p_d = [row["load"] - row["wind_actual"] for row in sorted_rows]
        p_ideal = compute_p_ideal(p_d, segments)
        p_ch = [0.0] * 24
        p_dis = [0.0] * 24
        soc = [None] * 24
    elif name.startswith("dsap_"):
        dsap_params = scenario_params.get("dsap_params") or default_dsap_params(cfg)
        p_ch, p_dis, soc, p_ideal = solve_dsap_peak_shaving(
            sorted_rows,
            segments,
            dsap_params,
            float(price_weight) if price_weight is not None else 0.0,
        )
        p_d = [
            row["load"] - row["wind_actual"] + p_ch[idx] - p_dis[idx]
            for idx, row in enumerate(sorted_rows)
        ]
    else:
        raise ValueError(f"Scenario not implemented yet: {name}")

    hourly_results: List[Dict[str, object]] = []
    for idx, (row, p_d_value, p_ideal_value) in enumerate(zip(sorted_rows, p_d, p_ideal)):
        hourly_results.append(
            {
                "exp_id": row["exp_id"],
                "date": row["date"],
                "hour": row["hour"],
                "lmp": row["lmp"],
                "load": row["load"],
                "wind_actual": row["wind_actual"],
                "wind_forecast": row["wind_forecast"],
                "P_d": p_d_value,
                "P_ideal": p_ideal_value,
                "P_ch": p_ch[idx],
                "P_dis": p_dis[idx],
                "SOC": soc[idx],
                "capacity_mw": capacity_mw,
                "price_weight": price_weight,
            }
        )
    return hourly_results


def compute_metrics(hourly_result: List[Dict[str, object]]) -> Dict[str, object]:
    p_d = [row["P_d"] for row in hourly_result]
    loads = [row["load"] for row in hourly_result]
    if len(p_d) != 24:
        raise ValueError("Expected 24 hourly rows for metrics")

    pv = max(p_d) - min(p_d)
    load_span = max(loads) - min(loads)
    pv_ratio = pv / load_span if load_span else 0.0

    curtail = 0.0
    profit = 0.0
    for row in hourly_result:
        curtail += max(0.0, row["wind_forecast"] - row["wind_actual"])
        profit += row["lmp"] * (row["P_dis"] - row["P_ch"])

    return {
        "date": hourly_result[0]["date"],
        "PV": pv,
        "PV_ratio": pv_ratio,
        "Curtail": curtail,
        "Profit": profit,
        "capacity_mw": hourly_result[0].get("capacity_mw"),
        "price_weight": hourly_result[0].get("price_weight"),
    }


def plot_day(hourly_result: List[Dict[str, object]], figs_dir: str, plot_spec: Dict[str, object]) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib is required for plotting") from exc

    os.makedirs(figs_dir, exist_ok=True)
    hours = [row["hour"] for row in hourly_result]
    load = [row["load"] for row in hourly_result]
    wind_actual = [row["wind_actual"] for row in hourly_result]
    p_d = [row["P_d"] for row in hourly_result]
    p_ideal = [row["P_ideal"] for row in hourly_result]

    fig_path = os.path.join(figs_dir, plot_spec.get("filename", "fig4_baseline.png"))
    plt.figure(figsize=(10, 5))
    plt.plot(hours, load, label="Load")
    plt.plot(hours, wind_actual, label="Wind Actual")
    plt.plot(hours, p_d, label="P_d no DSAP")
    plt.plot(hours, p_ideal, label="P_ideal")
    plt.xlabel("Hour")
    plt.ylabel("MW")
    plt.title(plot_spec.get("title", "Baseline (No DSAP)"))
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close()


def batch_run(
    all_days_df: List[Dict[str, object]],
    cfg: Dict[str, object],
    scenarios: Iterable[Dict[str, object]],
    selected_dates: Iterable[str],
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    hourly_rows: List[Dict[str, object]] = []
    day_metrics: List[Dict[str, object]] = []

    date_set = set(selected_dates)
    day_map: Dict[str, List[Dict[str, object]]] = {}
    for row in all_days_df:
        if row["date"] not in date_set:
            continue
        day_map.setdefault(row["date"], []).append(row)

    for date in sorted(day_map.keys()):
        day_rows = day_map[date]
        for scenario in scenarios:
            hourly = solve_dispatch(day_rows, cfg, scenario)
            metrics = compute_metrics(hourly)
            metrics["scenario"] = scenario["name"]
            for row in hourly:
                row["scenario"] = scenario["name"]
            hourly_rows.extend(hourly)
            day_metrics.append(metrics)
    return hourly_rows, day_metrics


def write_csv(path: str, rows: List[Dict[str, object]], fieldnames: List[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def summarize_metric(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"mean": float("nan"), "std": float("nan"), "p25": float("nan"), "p50": float("nan"), "p75": float("nan")}
    values_sorted = sorted(values)
    mean_val = statistics.mean(values_sorted)
    std_val = statistics.pstdev(values_sorted)

    def percentile(pct: float) -> float:
        if len(values_sorted) == 1:
            return values_sorted[0]
        k = (len(values_sorted) - 1) * pct
        f = math.floor(k)
        c = math.ceil(k)
        if f == c:
            return values_sorted[int(k)]
        return values_sorted[f] * (c - k) + values_sorted[c] * (k - f)

    return {
        "mean": mean_val,
        "std": std_val,
        "p25": percentile(0.25),
        "p50": percentile(0.50),
        "p75": percentile(0.75),
    }


def group_metrics(rows: List[Dict[str, str]], key: str) -> Dict[str, List[Dict[str, str]]]:
    grouped: Dict[str, List[Dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row.get(key, ""), []).append(row)
    return grouped


def write_summary_report(
    out_path: str,
    cfg: Dict[str, object],
    baseline_metrics: List[Dict[str, object]],
    dsap_metrics: List[Dict[str, object]],
    capacity_metrics_rows: List[Dict[str, str]],
    price_metrics_rows: List[Dict[str, str]],
) -> None:
    def metric_list(metrics: List[Dict[str, object]], key: str) -> List[float]:
        return [float(row[key]) for row in metrics if row.get(key) is not None]

    baseline_summary = {
        "PV": summarize_metric(metric_list(baseline_metrics, "PV")),
        "PV_ratio": summarize_metric(metric_list(baseline_metrics, "PV_ratio")),
        "Curtail": summarize_metric(metric_list(baseline_metrics, "Curtail")),
        "Profit": summarize_metric(metric_list(baseline_metrics, "Profit")),
    }
    dsap_summary = {
        "PV": summarize_metric(metric_list(dsap_metrics, "PV")),
        "PV_ratio": summarize_metric(metric_list(dsap_metrics, "PV_ratio")),
        "Curtail": summarize_metric(metric_list(dsap_metrics, "Curtail")),
        "Profit": summarize_metric(metric_list(dsap_metrics, "Profit")),
    }

    baseline_pv_ratio_mean = baseline_summary["PV_ratio"]["mean"]
    dsap_pv_ratio_mean = dsap_summary["PV_ratio"]["mean"]
    pv_ratio_improve = (
        (baseline_pv_ratio_mean - dsap_pv_ratio_mean) / baseline_pv_ratio_mean
        if baseline_pv_ratio_mean
        else float("nan")
    )

    grouped_capacity = group_metrics(capacity_metrics_rows, "capacity_mw")
    capacity_lines = []
    for cap in sorted(grouped_capacity.keys(), key=lambda v: float(v)):
        values = grouped_capacity[cap]
        pv_ratio_values = [to_float(row.get("PV_ratio"), 0.0) for row in values]
        profit_values = [to_float(row.get("Profit"), 0.0) for row in values]
        cap_summary = summarize_metric(pv_ratio_values)
        profit_summary = summarize_metric(profit_values)
        capacity_lines.append(
            f"- Capacity {cap} MW: PV_ratio mean {cap_summary['mean']:.4f}, Profit mean {profit_summary['mean']:.2f}"
        )

    grouped_price = group_metrics(price_metrics_rows, "price_weight")
    price_lines = []
    for weight in sorted(grouped_price.keys(), key=lambda v: float(v)):
        values = grouped_price[weight]
        pv_ratio_values = [to_float(row.get("PV_ratio"), 0.0) for row in values]
        profit_values = [to_float(row.get("Profit"), 0.0) for row in values]
        pv_summary = summarize_metric(pv_ratio_values)
        profit_summary = summarize_metric(profit_values)
        price_lines.append(
            f"- Weight y={weight}: PV_ratio mean {pv_summary['mean']:.4f}, Profit mean {profit_summary['mean']:.2f}"
        )

    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write("# Summary Report\n\n")
        handle.write("## Data Sources\n")
        handle.write(f"- Input CSV: {cfg.get('input_csv')}\n")
        handle.write(f"- Pnode: {cfg.get('pnode_name')} ({cfg.get('node_type')})\n")
        handle.write(f"- Selected dates: {len(cfg.get('selected_dates', []))} days\n")
        handle.write(f"- Max load: {cfg.get('max_load_mw')} MW, Wind cap: {cfg.get('wind_cap_mw')} MW\n\n")

        handle.write("## Baseline vs DSAP Peak Shaving (24 days)\n")
        handle.write(f"- Baseline PV_ratio mean: {baseline_pv_ratio_mean:.4f}\n")
        handle.write(f"- DSAP PV_ratio mean: {dsap_pv_ratio_mean:.4f}\n")
        handle.write(f"- PV_ratio improvement: {pv_ratio_improve:.2%}\n")
        handle.write(f"- Baseline Curtail mean: {baseline_summary['Curtail']['mean']:.2f}\n")
        handle.write(f"- DSAP Curtail mean: {dsap_summary['Curtail']['mean']:.2f}\n")
        handle.write(f"- DSAP Profit mean: {dsap_summary['Profit']['mean']:.2f}\n\n")

        handle.write("## Capacity Sweep (mean PV_ratio, Profit)\n")
        handle.write("\n".join(capacity_lines))
        handle.write("\n\n")

        handle.write("## Price Weight Sweep (mean PV_ratio, Profit)\n")
        handle.write("\n".join(price_lines))
        handle.write("\n")


def plot_fig4_baseline(baseline_rows: List[Dict[str, str]], out_path: str) -> None:
    import matplotlib.pyplot as plt

    hours = [int(row["hour"]) for row in baseline_rows]
    load = [float(row["load"]) for row in baseline_rows]
    wind_actual = [float(row["wind_actual"]) for row in baseline_rows]
    p_d = [float(row["P_d"]) for row in baseline_rows]
    p_ideal = [float(row["P_ideal"]) for row in baseline_rows]

    plt.figure(figsize=(10, 5))
    plt.plot(hours, load, label="Load")
    plt.plot(hours, wind_actual, label="Wind Actual")
    plt.plot(hours, p_d, label="P_d no DSAP")
    plt.plot(hours, p_ideal, label="P_ideal")
    plt.xlabel("Hour")
    plt.ylabel("MW")
    plt.title("Baseline (No DSAP)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_fig5_compare(baseline_rows: List[Dict[str, str]], dsap_rows: List[Dict[str, str]], out_path: str) -> None:
    import matplotlib.pyplot as plt

    hours = [int(row["hour"]) for row in baseline_rows]
    p_d_base = [float(row["P_d"]) for row in baseline_rows]
    p_d_dsap = [float(row["P_d"]) for row in dsap_rows]

    plt.figure(figsize=(10, 5))
    plt.plot(hours, p_d_base, label="P_d no DSAP")
    plt.plot(hours, p_d_dsap, label="P_d DSAP")
    plt.xlabel("Hour")
    plt.ylabel("MW")
    plt.title("DSAP vs Baseline")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_fig6_capacity(
    capacity_rows: List[Dict[str, str]],
    metrics_rows: List[Dict[str, str]],
    out_path: str,
    date: str,
) -> None:
    import matplotlib.pyplot as plt

    date_rows = [row for row in capacity_rows if row.get("date") == date]
    grouped = group_metrics(date_rows, "capacity_mw")
    capacities = sorted(grouped.keys(), key=lambda v: float(v))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for cap in capacities:
        rows = sorted(grouped[cap], key=lambda r: int(r["hour"]))
        hours = [int(row["hour"]) for row in rows]
        p_d = [float(row["P_d"]) for row in rows]
        axes[0].plot(hours, p_d, label=f"{cap} MW")
    axes[0].set_title(f"Capacity Sweep P_d ({date})")
    axes[0].set_xlabel("Hour")
    axes[0].set_ylabel("MW")
    axes[0].legend(fontsize=8)

    grouped_metrics = group_metrics(metrics_rows, "capacity_mw")
    pv_ratio_means = []
    for cap in capacities:
        values = grouped_metrics.get(cap, [])
        pv_values = [to_float(row.get("PV_ratio"), 0.0) for row in values]
        pv_ratio_means.append(statistics.mean(pv_values) if pv_values else 0.0)
    axes[1].bar(capacities, pv_ratio_means)
    axes[1].set_title("PV_ratio mean by Capacity")
    axes[1].set_xlabel("Capacity (MW)")
    axes[1].set_ylabel("PV_ratio")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_fig7_price_weights(
    price_rows: List[Dict[str, str]],
    out_path: str,
    date: str,
) -> None:
    import matplotlib.pyplot as plt

    date_rows = [row for row in price_rows if row.get("date") == date]
    grouped = group_metrics(date_rows, "price_weight")
    weights = sorted(grouped.keys(), key=lambda v: float(v))

    plt.figure(figsize=(10, 5))
    for weight in weights:
        rows = sorted(grouped[weight], key=lambda r: int(r["hour"]))
        hours = [int(row["hour"]) for row in rows]
        p_d = [float(row["P_d"]) for row in rows]
        plt.plot(hours, p_d, label=f"y={weight}")
    plt.title(f"Price Weight Sweep P_d ({date})")
    plt.xlabel("Hour")
    plt.ylabel("MW")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_fig8_tradeoff(
    metrics_rows: List[Dict[str, str]],
    out_path: str,
) -> None:
    import matplotlib.pyplot as plt

    grouped = group_metrics(metrics_rows, "price_weight")
    weights = sorted(grouped.keys(), key=lambda v: float(v))
    pv_means = []
    profit_means = []
    for weight in weights:
        values = grouped[weight]
        pv_values = [to_float(row.get("PV_ratio"), 0.0) for row in values]
        profit_values = [to_float(row.get("Profit"), 0.0) for row in values]
        pv_means.append(statistics.mean(pv_values) if pv_values else 0.0)
        profit_means.append(statistics.mean(profit_values) if profit_values else 0.0)

    plt.figure(figsize=(8, 5))
    plt.plot(pv_means, profit_means, marker="o")
    for idx, weight in enumerate(weights):
        plt.annotate(f"y={weight}", (pv_means[idx], profit_means[idx]))
    plt.xlabel("PV_ratio mean")
    plt.ylabel("Profit mean")
    plt.title("Price Weight Tradeoff")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def format_capacity_label(value: float) -> str:
    if float(value).is_integer():
        return f"{int(value)}"
    text = f"{value}".replace(".", "p")
    return text


def build_capacity_scenarios(
    base_params: Dict[str, float],
    capacities: Iterable[float],
    num_segments: int,
    energy_hours: float,
) -> List[Dict[str, object]]:
    scenarios: List[Dict[str, object]] = []
    for cap in capacities:
        params = dict(base_params)
        params["p_ch_max"] = float(cap)
        params["p_dis_max"] = float(cap)
        params["energy_mwh"] = float(cap) * energy_hours
        label = format_capacity_label(float(cap))
        scenarios.append(
            {
                "name": f"dsap_capacity_{label}",
                "num_segments": num_segments,
                "dsap_params": params,
                "capacity_mw": float(cap),
            }
        )
    return scenarios


def build_price_weight_scenarios(
    base_params: Dict[str, float],
    weights: Iterable[float],
    num_segments: int,
) -> List[Dict[str, object]]:
    scenarios: List[Dict[str, object]] = []
    for weight in weights:
        scenarios.append(
            {
                "name": f"dsap_price_weight_y{weight}",
                "num_segments": num_segments,
                "dsap_params": dict(base_params),
                "price_weight": float(weight),
            }
        )
    return scenarios


def main() -> int:
    parser = argparse.ArgumentParser(description="Run dispatch analysis scenarios.")
    parser.add_argument(
        "--dataset",
        default=os.path.join("analysis_output", "dispatch_dataset_2019H1.csv"),
        help="Path to dispatch dataset CSV.",
    )
    parser.add_argument(
        "--config",
        default=os.path.join("analysis_output", "dispatch_dataset_2019H1_config.json"),
        help="Path to config JSON.",
    )
    parser.add_argument(
        "--out-dir",
        default=os.path.join("analysis_output"),
        help="Directory for analysis outputs.",
    )
    parser.add_argument(
        "--date",
        default="2019-03-11",
        help="Experiment date to analyze (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--scenario",
        default="baseline_no_dsap",
        help="Scenario to run.",
    )
    parser.add_argument(
        "--run-capacity-sweep",
        action="store_true",
        help="Run capacity sweep over all selected dates.",
    )
    parser.add_argument(
        "--run-price-sweep",
        action="store_true",
        help="Run price-weight sweep over all selected dates.",
    )
    parser.add_argument(
        "--generate-plots",
        action="store_true",
        help="Generate Fig4-Fig8 plots from existing outputs.",
    )
    parser.add_argument(
        "--generate-report",
        action="store_true",
        help="Generate summary_report.md using batch metrics.",
    )
    parser.add_argument(
        "--num-segments",
        type=int,
        default=4,
        help="Number of segments for ideal load curve.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate baseline plot (Fig4 style).",
    )
    args = parser.parse_args()

    rows, cfg = load_inputs(args.dataset, args.config)
    os.makedirs(args.out_dir, exist_ok=True)

    if args.run_capacity_sweep or args.run_price_sweep:
        selected_dates = cfg.get("selected_dates", [])
        base_params = default_dsap_params(cfg)
        if args.run_capacity_sweep:
            capacities = [257.5, 515.0, 1030.0, 1545.0]
            scenarios = build_capacity_scenarios(base_params, capacities, args.num_segments, 4.0)
            hourly_rows, day_metrics = batch_run(rows, cfg, scenarios, selected_dates)
            hourly_path = os.path.join(args.out_dir, "step3_capacity_hourly.csv")
            metrics_path = os.path.join(args.out_dir, "step3_capacity_metrics.csv")
            write_csv(
                hourly_path,
                hourly_rows,
                [
                    "scenario",
                    "capacity_mw",
                    "price_weight",
                    "exp_id",
                    "date",
                    "hour",
                    "lmp",
                    "load",
                    "wind_actual",
                    "wind_forecast",
                    "P_d",
                    "P_ideal",
                    "P_ch",
                    "P_dis",
                    "SOC",
                ],
            )
            write_csv(
                metrics_path,
                day_metrics,
                ["scenario", "capacity_mw", "price_weight", "date", "PV", "PV_ratio", "Curtail", "Profit"],
            )
            print(f"Wrote hourly results to {hourly_path}")
            print(f"Wrote metrics to {metrics_path}")

        if args.run_price_sweep:
            weights = [1.0, 4.0, 8.0]
            scenarios = build_price_weight_scenarios(base_params, weights, args.num_segments)
            hourly_rows, day_metrics = batch_run(rows, cfg, scenarios, selected_dates)
            hourly_path = os.path.join(args.out_dir, "step4_price_hourly.csv")
            metrics_path = os.path.join(args.out_dir, "step4_price_metrics.csv")
            write_csv(
                hourly_path,
                hourly_rows,
                [
                    "scenario",
                    "capacity_mw",
                    "price_weight",
                    "exp_id",
                    "date",
                    "hour",
                    "lmp",
                    "load",
                    "wind_actual",
                    "wind_forecast",
                    "P_d",
                    "P_ideal",
                    "P_ch",
                    "P_dis",
                    "SOC",
                ],
            )
            write_csv(
                metrics_path,
                day_metrics,
                ["scenario", "capacity_mw", "price_weight", "date", "PV", "PV_ratio", "Curtail", "Profit"],
            )
            print(f"Wrote hourly results to {hourly_path}")
            print(f"Wrote metrics to {metrics_path}")
        return 0

    if args.generate_report:
        selected_dates = cfg.get("selected_dates", [])
        base_params = default_dsap_params(cfg)
        baseline_scenarios = [{"name": "baseline_no_dsap", "num_segments": args.num_segments}]
        dsap_scenarios = [{"name": "dsap_peak_shaving", "num_segments": args.num_segments, "dsap_params": base_params}]

        _, baseline_metrics = batch_run(rows, cfg, baseline_scenarios, selected_dates)
        _, dsap_metrics = batch_run(rows, cfg, dsap_scenarios, selected_dates)

        baseline_metrics_path = os.path.join(args.out_dir, "step1_baseline_metrics.csv")
        dsap_metrics_path = os.path.join(args.out_dir, "step2_dsap_metrics.csv")
        write_csv(
            baseline_metrics_path,
            baseline_metrics,
            ["scenario", "capacity_mw", "price_weight", "date", "PV", "PV_ratio", "Curtail", "Profit"],
        )
        write_csv(
            dsap_metrics_path,
            dsap_metrics,
            ["scenario", "capacity_mw", "price_weight", "date", "PV", "PV_ratio", "Curtail", "Profit"],
        )

        capacity_metrics_rows = read_csv_rows(os.path.join(args.out_dir, "step3_capacity_metrics.csv"))
        price_metrics_rows = read_csv_rows(os.path.join(args.out_dir, "step4_price_metrics.csv"))

        report_path = os.path.join(args.out_dir, "summary_report.md")
        write_summary_report(
            report_path,
            cfg,
            baseline_metrics,
            dsap_metrics,
            capacity_metrics_rows,
            price_metrics_rows,
        )
        print(f"Wrote summary report to {report_path}")
        return 0

    if args.generate_plots:
        figs_dir = os.path.join(args.out_dir, "figs")
        os.makedirs(figs_dir, exist_ok=True)

        baseline_rows = read_csv_rows(os.path.join(args.out_dir, f"step1_baseline_{args.date}_hourly.csv"))
        dsap_rows = read_csv_rows(os.path.join(args.out_dir, f"step2_dsap_{args.date}_hourly.csv"))
        plot_fig4_baseline(baseline_rows, os.path.join(figs_dir, f"fig4_baseline_{args.date}.png"))
        plot_fig5_compare(baseline_rows, dsap_rows, os.path.join(figs_dir, f"fig5_compare_{args.date}.png"))

        capacity_rows = read_csv_rows(os.path.join(args.out_dir, "step3_capacity_hourly.csv"))
        capacity_metrics_rows = read_csv_rows(os.path.join(args.out_dir, "step3_capacity_metrics.csv"))
        plot_fig6_capacity(
            capacity_rows,
            capacity_metrics_rows,
            os.path.join(figs_dir, f"fig6_capacity_{args.date}.png"),
            args.date,
        )

        price_rows = read_csv_rows(os.path.join(args.out_dir, "step4_price_hourly.csv"))
        price_metrics_rows = read_csv_rows(os.path.join(args.out_dir, "step4_price_metrics.csv"))
        plot_fig7_price_weights(
            price_rows,
            os.path.join(figs_dir, f"fig7_price_{args.date}.png"),
            args.date,
        )
        plot_fig8_tradeoff(
            price_metrics_rows,
            os.path.join(figs_dir, "fig8_tradeoff.png"),
        )
        print(f"Wrote plots to {figs_dir}")
        return 0

    scenarios = [{"name": args.scenario, "num_segments": args.num_segments}]
    hourly_rows, day_metrics = batch_run(rows, cfg, scenarios, [args.date])

    if args.scenario == "baseline_no_dsap":
        hourly_path = os.path.join(args.out_dir, f"step1_baseline_{args.date}_hourly.csv")
        metrics_path = os.path.join(args.out_dir, f"step1_baseline_{args.date}_metrics.csv")
    else:
        hourly_path = os.path.join(args.out_dir, f"step2_dsap_{args.date}_hourly.csv")
        metrics_path = os.path.join(args.out_dir, f"step2_dsap_{args.date}_metrics.csv")

    write_csv(
        hourly_path,
        hourly_rows,
        [
            "scenario",
            "capacity_mw",
            "price_weight",
            "exp_id",
            "date",
            "hour",
            "lmp",
            "load",
            "wind_actual",
            "wind_forecast",
            "P_d",
            "P_ideal",
            "P_ch",
            "P_dis",
            "SOC",
        ],
    )
    write_csv(
        metrics_path,
        day_metrics,
        ["scenario", "capacity_mw", "price_weight", "date", "PV", "PV_ratio", "Curtail", "Profit"],
    )

    if args.plot:
        day_rows = [row for row in hourly_rows if row["scenario"] == args.scenario]
        plot_day(
            day_rows,
            os.path.join(args.out_dir, "figs"),
            {
                "filename": f"fig4_{args.scenario}_{args.date}.png",
                "title": f"{args.scenario} {args.date}",
            },
        )

    print(f"Wrote hourly results to {hourly_path}")
    print(f"Wrote metrics to {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
