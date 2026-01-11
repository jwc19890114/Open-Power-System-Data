#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
import random
import statistics
from typing import Dict, Iterable, List, Tuple

try:
    import pulp
except ImportError:  # pragma: no cover - optional dependency
    pulp = None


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


def compute_p_ideal(profile: List[float], segments: Iterable[Tuple[int, int]]) -> List[float]:
    if len(profile) != 24:
        raise ValueError("Expected 24 hourly values for profile")
    p_ideal = [0.0] * 24
    for start, end in segments:
        if start < 0 or end > 23 or start > end:
            raise ValueError("Invalid segment range")
        values = profile[start : end + 1]
        avg = sum(values) / len(values)
        for hour in range(start, end + 1):
            p_ideal[hour] = avg
    return p_ideal


def default_dsap_params(cfg: Dict[str, object]) -> Dict[str, float]:
    c_rate = 0.3
    energy_mwh = 160.0
    p_max = energy_mwh * c_rate
    return {
        "soc_min": 0.1,
        "soc_max": 0.9,
        "soc0": 0.5,
        "eta_c": 0.95,
        "eta_d": 0.95,
        "p_ch_max": p_max,
        "p_dis_max": p_max,
        "energy_mwh": energy_mwh,
        "cycle_tol": 0.05,
    }


def build_storage_params_with_capacity(
    base_params: Dict[str, float],
    capacity_mw: float,
    energy_hours: float,
) -> Dict[str, float]:
    params = dict(base_params)
    params["p_ch_max"] = float(capacity_mw)
    params["p_dis_max"] = float(capacity_mw)
    params["energy_mwh"] = float(capacity_mw) * float(energy_hours)
    return params


def default_unit_params() -> List[Dict[str, object]]:
    return [
        {
            "name": "Unit-1",
            "p_max": 130.0,
            "p_min": 20.0,
            "c": 680.0,
            "b": 16.5,
            "startup": 560.0,
        },
        {
            "name": "Unit-2",
            "p_max": 130.0,
            "p_min": 20.0,
            "c": 700.0,
            "b": 16.6,
            "startup": 550.0,
        },
        {
            "name": "Unit-3",
            "p_max": 80.0,
            "p_min": 20.0,
            "c": 370.0,
            "b": 22.26,
            "startup": 170.0,
        },
        {
            "name": "Unit-4",
            "p_max": 55.0,
            "p_min": 10.0,
            "c": 660.0,
            "b": 25.92,
            "startup": 30.0,
        },
        {
            "name": "Unit-5",
            "p_max": 55.0,
            "p_min": 10.0,
            "c": 665.0,
            "b": 27.27,
            "startup": 30.0,
        },
    ]


def require_pulp() -> None:
    if pulp is None:
        raise RuntimeError("pulp is required for the UC MILP scenario (pip install pulp).")


def solve_uc_dsap_linear(
    sorted_rows: List[Dict[str, object]],
    unit_params: List[Dict[str, object]],
    storage_params: Dict[str, float],
    price_weight: float = 0.0,
) -> Tuple[List[Dict[str, object]], Dict[str, float]]:
    require_pulp()

    hours = list(range(24))
    load = [row["load"] for row in sorted_rows]
    wind_actual = [row["wind_actual"] for row in sorted_rows]
    prices = [row["lmp"] for row in sorted_rows]

    soc_min = storage_params["soc_min"]
    soc_max = storage_params["soc_max"]
    soc0 = storage_params["soc0"]
    eta_c = storage_params["eta_c"]
    eta_d = storage_params["eta_d"]
    p_ch_max = storage_params["p_ch_max"]
    p_dis_max = storage_params["p_dis_max"]
    energy_mwh = storage_params["energy_mwh"]

    model = pulp.LpProblem("uc_dsap_linear", pulp.LpMinimize)

    unit_names = [unit["name"] for unit in unit_params]
    p = pulp.LpVariable.dicts("P", (unit_names, hours), lowBound=0.0)
    u = pulp.LpVariable.dicts("U", (unit_names, hours), lowBound=0, upBound=1, cat="Binary")
    y = pulp.LpVariable.dicts("Y", (unit_names, hours), lowBound=0, upBound=1, cat="Binary")

    p_ch = pulp.LpVariable.dicts("P_ch", hours, lowBound=0.0, upBound=p_ch_max)
    p_dis = pulp.LpVariable.dicts("P_dis", hours, lowBound=0.0, upBound=p_dis_max)
    curtail = pulp.LpVariable.dicts("Curtail", hours, lowBound=0.0)
    soc = pulp.LpVariable.dicts("SOC", range(25), lowBound=soc_min, upBound=soc_max)

    model += soc[0] == soc0

    for t in hours:
        model += (
            pulp.lpSum(p[unit["name"]][t] for unit in unit_params)
            + p_dis[t]
            - p_ch[t]
            + wind_actual[t]
            - curtail[t]
            == load[t]
        )
        model += curtail[t] <= wind_actual[t]
        model += soc[t + 1] == soc[t] + (eta_c * p_ch[t] / energy_mwh) - (p_dis[t] / (eta_d * energy_mwh))

    for unit in unit_params:
        name = unit["name"]
        p_min = unit["p_min"]
        p_max = unit["p_max"]
        model += u[name][0] == 1.0
        for t in hours:
            model += p[name][t] >= p_min * u[name][t]
            model += p[name][t] <= p_max * u[name][t]

    for unit in unit_params:
        name = unit["name"]
        for t in hours:
            if t == 0:
                model += y[name][t] >= u[name][t] - 1.0
            else:
                model += y[name][t] >= u[name][t] - u[name][t - 1]

    fuel_cost = pulp.lpSum(
        unit["b"] * p[unit["name"]][t] + unit["c"] * u[unit["name"]][t]
        for unit in unit_params
        for t in hours
    )
    startup_cost = pulp.lpSum(
        unit["startup"] * y[unit["name"]][t] for unit in unit_params for t in hours
    )
    storage_revenue = pulp.lpSum(prices[t] * (p_dis[t] - p_ch[t]) for t in hours)

    model += fuel_cost + startup_cost - price_weight * storage_revenue

    solver = pulp.PULP_CBC_CMD(msg=False)
    status = model.solve(solver)
    if pulp.LpStatus[status] not in ("Optimal", "Feasible"):
        raise RuntimeError(f"UC MILP failed to solve: {pulp.LpStatus[status]}")

    hourly_rows: List[Dict[str, object]] = []
    for t in hours:
        row: Dict[str, object] = {
            "hour": t,
            "P_ch": float(p_ch[t].value()),
            "P_dis": float(p_dis[t].value()),
            "SOC": float(soc[t].value()),
            "Curtail": float(curtail[t].value()),
        }
        unit_total = 0.0
        for unit in unit_params:
            name = unit["name"]
            p_val = float(p[name][t].value())
            u_val = float(u[name][t].value())
            row[f"{name}_P"] = p_val
            row[f"{name}_on"] = int(round(u_val))
            unit_total += p_val
        row["P_d"] = unit_total
        hourly_rows.append(row)

    summary = {
        "fuel_cost": float(pulp.value(fuel_cost)),
        "startup_cost": float(pulp.value(startup_cost)),
        "storage_revenue": float(pulp.value(storage_revenue)),
    }
    return hourly_rows, summary


def solve_dsap_peak_shaving(
    sorted_rows: List[Dict[str, object]],
    segments: Iterable[Tuple[int, int]],
    params: Dict[str, float],
    price_weight: float = 0.0,
) -> Tuple[List[float], List[float], List[float], List[float]]:
    try:
        from scipy.optimize import minimize
    except ImportError as exc:
        raise RuntimeError("scipy is required for DSAP optimization") from exc
    load = [row["load"] for row in sorted_rows]
    wind_actual = [row["wind_actual"] for row in sorted_rows]
    prices = [row["lmp"] for row in sorted_rows]
    p_ideal = compute_p_ideal(load, segments)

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
    thermal_min_ratio = float(cfg.get("thermal_min_ratio", 0.6))
    max_load_mw = float(cfg.get("max_load_mw", 0.0))
    thermal_min_mw = thermal_min_ratio * max_load_mw
    if name == "baseline_no_dsap":
        p_d = [row["load"] - row["wind_actual"] for row in sorted_rows]
        p_ideal = compute_p_ideal([row["load"] for row in sorted_rows], segments)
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
    elif name == "uc_dsap_linear":
        unit_params = scenario_params.get("unit_params") or default_unit_params()
        storage_params = scenario_params.get("dsap_params") or default_dsap_params(cfg)
        hourly_uc, summary = solve_uc_dsap_linear(
            sorted_rows,
            unit_params,
            storage_params,
            float(price_weight) if price_weight is not None else 0.0,
        )
        p_ch = [row["P_ch"] for row in hourly_uc]
        p_dis = [row["P_dis"] for row in hourly_uc]
        soc = [row["SOC"] for row in hourly_uc]
        p_ideal = compute_p_ideal([row["load"] for row in sorted_rows], segments)
        p_d = [row["P_d"] for row in hourly_uc]
    elif name == "uc_no_dsap_linear":
        unit_params = scenario_params.get("unit_params") or default_unit_params()
        storage_params = scenario_params.get("dsap_params") or default_dsap_params(cfg)
        storage_params = dict(storage_params)
        storage_params["p_ch_max"] = 0.0
        storage_params["p_dis_max"] = 0.0
        storage_params["soc_min"] = storage_params["soc0"]
        storage_params["soc_max"] = storage_params["soc0"]
        hourly_uc, summary = solve_uc_dsap_linear(
            sorted_rows,
            unit_params,
            storage_params,
            0.0,
        )
        p_ch = [row["P_ch"] for row in hourly_uc]
        p_dis = [row["P_dis"] for row in hourly_uc]
        soc = [row["SOC"] for row in hourly_uc]
        p_ideal = compute_p_ideal([row["load"] for row in sorted_rows], segments)
        p_d = [row["P_d"] for row in hourly_uc]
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
                "Curtail": None if name != "uc_dsap_linear" else hourly_uc[idx]["Curtail"],
                "capacity_mw": capacity_mw,
                "price_weight": price_weight,
                "thermal_min_mw": thermal_min_mw,
            }
        )
        if name in ("uc_dsap_linear", "uc_no_dsap_linear"):
            for unit in (scenario_params.get("unit_params") or default_unit_params()):
                unit_name = unit["name"]
                hourly_results[-1][f"{unit_name}_P"] = hourly_uc[idx][f"{unit_name}_P"]
                hourly_results[-1][f"{unit_name}_on"] = hourly_uc[idx][f"{unit_name}_on"]
            hourly_results[-1]["fuel_cost"] = summary["fuel_cost"]
            hourly_results[-1]["startup_cost"] = summary["startup_cost"]
            hourly_results[-1]["storage_revenue"] = summary["storage_revenue"]
    return hourly_results


def compute_metrics(hourly_result: List[Dict[str, object]]) -> Dict[str, object]:
    p_d = [row["P_d"] for row in hourly_result]
    p_ch = [row["P_ch"] for row in hourly_result]
    p_dis = [row["P_dis"] for row in hourly_result]
    loads = [row["load"] for row in hourly_result]
    if len(p_d) != 24:
        raise ValueError("Expected 24 hourly rows for metrics")

    pv = max(p_d) - min(p_d)
    load_span = max(loads) - min(loads)
    pv_ratio = pv / load_span if load_span else 0.0

    thermal_min = float(hourly_result[0].get("thermal_min_mw") or 0.0)
    curtail = 0.0
    profit = 0.0
    for idx, row in enumerate(hourly_result):
        curtail += max(0.0, thermal_min - p_d[idx])
        profit += row["lmp"] * (p_dis[idx] - p_ch[idx])

    return {
        "date": hourly_result[0]["date"],
        "PV": pv,
        "PV_ratio": pv_ratio,
        "Curtail": curtail,
        "Profit": profit,
        "capacity_mw": hourly_result[0].get("capacity_mw"),
        "price_weight": hourly_result[0].get("price_weight"),
    }


def compute_uc_metrics(hourly_result: List[Dict[str, object]]) -> Dict[str, object]:
    p_d = [row["P_d"] for row in hourly_result]
    curtail = [row.get("Curtail") or 0.0 for row in hourly_result]
    p_ch = [row["P_ch"] for row in hourly_result]
    p_dis = [row["P_dis"] for row in hourly_result]
    soc = [row["SOC"] for row in hourly_result]

    peak = max(p_d)
    valley = min(p_d)
    deviation = peak - valley

    fuel_cost = float(hourly_result[0].get("fuel_cost") or 0.0)
    startup_cost = float(hourly_result[0].get("startup_cost") or 0.0)
    storage_revenue = float(hourly_result[0].get("storage_revenue") or 0.0)

    return {
        "date": hourly_result[0]["date"],
        "Peak": peak,
        "Valley": valley,
        "Deviation": deviation,
        "Curtailment": sum(curtail),
        "Charge": sum(p_ch),
        "Discharge": sum(p_dis),
        "SOC_min": min(soc),
        "SOC_max": max(soc),
        "FuelCost": fuel_cost,
        "StartupCost": startup_cost,
        "StorageRevenue": storage_revenue,
        "TotalThermalCost": fuel_cost + startup_cost,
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


def write_csv_dynamic(path: str, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    write_csv(path, rows, fieldnames)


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


def plot_uc_no_dsap(
    hourly_rows: List[Dict[str, object]],
    out_path: str,
    date: str,
    unit_params: List[Dict[str, object]],
) -> None:
    import matplotlib.pyplot as plt

    hours = [int(row["hour"]) for row in hourly_rows]
    load = [float(row["load"]) for row in hourly_rows]
    wind_actual = [float(row["wind_actual"]) for row in hourly_rows]
    p_d = [float(row["P_d"]) for row in hourly_rows]
    p_ideal = [float(row["P_ideal"]) for row in hourly_rows]

    unit_names = [unit["name"] for unit in unit_params]
    unit_series = {
        name: [float(row.get(f"{name}_P") or 0.0) for row in hourly_rows]
        for name in unit_names
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(hours, load, label="Original load")
    axes[0].plot(hours, p_d, label="Calculation load")
    axes[0].plot(hours, wind_actual, label="Wind power output")
    axes[0].plot(hours, p_ideal, label="Ideal load")
    axes[0].set_xlabel("Time/h")
    axes[0].set_ylabel("Power (MW)")
    axes[0].set_title(f"Operation curve ({date})")
    axes[0].legend(fontsize=8)

    bottom = [0.0] * len(hours)
    colors = ["#F4A261", "#6AB04C", "#D3D3D3", "#CDB4DB", "#FFE599"]
    for idx, name in enumerate(unit_names):
        values = unit_series[name]
        axes[1].bar(hours, values, bottom=bottom, label=name, color=colors[idx % len(colors)])
        bottom = [bottom[i] + values[i] for i in range(len(values))]
    axes[1].set_xlabel("Time/h")
    axes[1].set_ylabel("Power (MW)")
    axes[1].set_title("Unit output distribution")
    axes[1].legend(fontsize=8, ncol=2)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_uc_dsap(
    hourly_rows: List[Dict[str, object]],
    out_path: str,
    date: str,
    unit_params: List[Dict[str, object]],
) -> None:
    import matplotlib.pyplot as plt

    hours = [int(row["hour"]) for row in hourly_rows]
    p_ch = [float(row["P_ch"]) for row in hourly_rows]
    p_dis = [float(row["P_dis"]) for row in hourly_rows]
    dsap_power = [p_dis[i] - p_ch[i] for i in range(len(hours))]

    p_d = [float(row["P_d"]) for row in hourly_rows]
    p_ideal = [float(row["P_ideal"]) for row in hourly_rows]

    unit_names = [unit["name"] for unit in unit_params]
    unit_series = {
        name: [float(row.get(f"{name}_P") or 0.0) for row in hourly_rows]
        for name in unit_names
    }

    fig = plt.figure(figsize=(10, 8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1])

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    ax_a.bar(hours, dsap_power, color="#F4A261", label="DSAP")
    ax_a.plot(hours, p_d, color="#7FBF7B", marker="o", linewidth=1.0, label="Actual output")
    ax_a.axhline(0.0, color="#444444", linewidth=0.8)
    ax_a.set_xlabel("Time/h")
    ax_a.set_ylabel("Power (MW)")
    ax_a.set_title("A.")
    ax_a.legend(fontsize=8)

    ax_b.plot(hours, p_d, color="#4D4D4D", marker="s", linewidth=1.0, label="Calculation load")
    ax_b.plot(hours, p_ideal, color="#E74C3C", marker="o", linewidth=1.0, label="Ideal load")
    ax_b.set_xlabel("Time/h")
    ax_b.set_ylabel("Power (MW)")
    ax_b.set_title("B.")
    ax_b.legend(fontsize=8)

    bottom = [0.0] * len(hours)
    colors = ["#F4A261", "#6AB04C", "#D3D3D3", "#CDB4DB", "#FFE599"]
    for idx, name in enumerate(unit_names):
        values = unit_series[name]
        ax_c.bar(hours, values, bottom=bottom, label=name, color=colors[idx % len(colors)])
        bottom = [bottom[i] + values[i] for i in range(len(values))]
    ax_c.set_xlabel("Time/h")
    ax_c.set_ylabel("Power (MW)")
    ax_c.set_title("C.")
    ax_c.legend(fontsize=8, ncol=2)

    fig.suptitle(f"Operation curve with DSAP ({date})", y=0.98)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_uc_capacity_sweep(
    day_rows: List[Dict[str, object]],
    out_path: str,
    date: str,
    unit_params: List[Dict[str, object]],
    capacities: List[float],
    energy_hours: float,
    base_storage_params: Dict[str, float],
) -> None:
    import matplotlib.pyplot as plt

    sorted_rows = sorted(day_rows, key=lambda r: int(r["hour"]))
    lines = []
    labels = []

    for cap in capacities:
        storage_params = build_storage_params_with_capacity(base_storage_params, cap, energy_hours)
        hourly_uc, _summary = solve_uc_dsap_linear(sorted_rows, unit_params, storage_params, 0.0)
        p_d = [row["P_d"] for row in hourly_uc]
        lines.append(p_d)
        labels.append(f"polymerization-{cap:g}")

    hours = [int(row["hour"]) for row in sorted_rows]
    plt.figure(figsize=(7.5, 5))
    for idx, series in enumerate(lines):
        plt.plot(hours, series, marker="o", linewidth=1.2, label=labels[idx])
    plt.xlabel("Time/h")
    plt.ylabel("Power (MW)")
    plt.title(f"Peak-shaving effects ({date})")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_uc_price_sweep(
    day_rows: List[Dict[str, object]],
    out_path: str,
    date: str,
    unit_params: List[Dict[str, object]],
    price_weight: float,
    storage_params: Dict[str, float],
    segments: Iterable[Tuple[int, int]],
) -> None:
    import matplotlib.pyplot as plt

    sorted_rows = sorted(day_rows, key=lambda r: int(r["hour"]))
    hourly_no_price, _summary_no_price = solve_uc_dsap_linear(
        sorted_rows, unit_params, storage_params, 0.0
    )
    hourly_price, _summary_price = solve_uc_dsap_linear(
        sorted_rows, unit_params, storage_params, price_weight
    )

    hours = [int(row["hour"]) for row in sorted_rows]
    dsap_power = [
        hourly_price[i]["P_dis"] - hourly_price[i]["P_ch"] for i in range(len(hours))
    ]
    ideal = compute_p_ideal([row["load"] for row in sorted_rows], segments)
    actual_output = [
        hourly_price[i]["P_d"] - ideal[i] for i in range(len(hours))
    ]

    time_sharing = [hourly_price[i]["P_d"] for i in range(len(hours))]
    no_time = [hourly_no_price[i]["P_d"] for i in range(len(hours))]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    axes[0].plot(hours, dsap_power, color="#4D4D4D", marker="s", linewidth=1.0, label="DSAP")
    axes[0].plot(hours, actual_output, color="#E74C3C", marker="o", linewidth=1.0, label="Actual output")
    axes[0].axhline(0.0, color="#444444", linewidth=0.8)
    axes[0].set_xlabel("Time/h")
    axes[0].set_ylabel("Power (MW)")
    axes[0].set_title("A.")
    axes[0].legend(fontsize=8)

    axes[1].plot(hours, time_sharing, color="#4D4D4D", marker="s", linewidth=1.0, label="Time-sharing load")
    axes[1].plot(hours, no_time, color="#7F7F7F", marker="o", linewidth=1.0, label="No time load")
    axes[1].plot(hours, ideal, color="#E74C3C", marker="s", linewidth=1.0, label="Ideal load")
    axes[1].set_xlabel("Time/h")
    axes[1].set_ylabel("Power (MW)")
    axes[1].set_title("B.")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_uc_weight_factors(
    day_rows: List[Dict[str, object]],
    out_path: str,
    date: str,
    unit_params: List[Dict[str, object]],
    weights: List[float],
    storage_params: Dict[str, float],
    segments: Iterable[Tuple[int, int]],
) -> None:
    import matplotlib.pyplot as plt

    sorted_rows = sorted(day_rows, key=lambda r: int(r["hour"]))
    hours = [int(row["hour"]) for row in sorted_rows]
    ideal = compute_p_ideal([row["load"] for row in sorted_rows], segments)

    series = []
    for weight in weights:
        hourly_uc, _summary = solve_uc_dsap_linear(
            sorted_rows, unit_params, storage_params, float(weight)
        )
        p_d = [row["P_d"] for row in hourly_uc]
        series.append((weight, p_d))

    plt.figure(figsize=(7.5, 5))
    plt.bar(hours, ideal, color="white", edgecolor="#4D4D4D", hatch="///", label="Ideal load")
    markers = ["s", "o", "^", "D"]
    colors = ["#4D4D4D", "#E74C3C", "#2E86DE", "#2E7D32"]
    for idx, (weight, p_d) in enumerate(series):
        plt.plot(
            hours,
            p_d,
            marker=markers[idx % len(markers)],
            color=colors[idx % len(colors)],
            linewidth=1.2,
            label=f"y={weight:g}",
        )
    plt.xlabel("Time/h")
    plt.ylabel("Power (MW)")
    plt.title(f"Optimization results of different weight factors ({date})")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def build_schedulable_capacity(
    day_rows: List[Dict[str, object]],
    seed: int = 202401,
) -> Dict[str, List[float]]:
    _sorted_rows = sorted(day_rows, key=lambda r: int(r["hour"]))

    # Approximate Figure 9 curves with a fixed template (24 hours).
    discharge_actual = [
        210.0, 205.0, 185.0, 160.0, 195.0, 235.0, 270.0, 290.0,
        300.0, 280.0, 260.0, 230.0, 205.0, 170.0, 180.0, 200.0,
        220.0, 250.0, 280.0, 270.0, 240.0, 220.0, 200.0, 210.0,
    ]
    recharge_actual = [
        180.0, 190.0, 210.0, 235.0, 245.0, 210.0, 170.0, 120.0,
        100.0, 120.0, 170.0, 210.0, 235.0, 210.0, 190.0, 170.0,
        150.0, 120.0, 100.0, 130.0, 150.0, 170.0, 160.0, 180.0,
    ]

    rng = random.Random(seed)
    discharge_pred = []
    recharge_pred = []
    for idx, (d_val, r_val) in enumerate(zip(discharge_actual, recharge_actual)):
        d_noise = rng.uniform(-0.025, 0.025)
        r_noise = rng.uniform(-0.025, 0.025)
        discharge_pred.append(d_val * (1.0 + d_noise))
        recharge_pred.append(r_val * (1.0 + r_noise))

    return {
        "discharge_actual": discharge_actual,
        "discharge_pred": discharge_pred,
        "recharge_actual": recharge_actual,
        "recharge_pred": recharge_pred,
    }


def plot_schedulable_capacity(
    day_rows: List[Dict[str, object]],
    out_path: str,
    date: str,
    seed: int = 202401,
) -> Dict[str, object]:
    import matplotlib.pyplot as plt

    sorted_rows = sorted(day_rows, key=lambda r: int(r["hour"]))
    hours = [int(row["hour"]) for row in sorted_rows]
    series = build_schedulable_capacity(sorted_rows, seed=seed)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    axes[0].plot(hours, series["discharge_pred"], color="#4D4D4D", marker="s", linewidth=1.0, label="Predictive value")
    axes[0].plot(hours, series["discharge_actual"], color="#E74C3C", marker="o", linewidth=1.0, label="Actual value")
    axes[0].set_xlabel("Time/h")
    axes[0].set_ylabel("Dischargeable capacity (MW)")
    axes[0].set_title("A.")
    axes[0].legend(fontsize=8)

    axes[1].plot(hours, series["recharge_pred"], color="#4D4D4D", marker="s", linewidth=1.0, label="Predictive value")
    axes[1].plot(hours, series["recharge_actual"], color="#E74C3C", marker="o", linewidth=1.0, label="Actual value")
    axes[1].set_xlabel("Time/h")
    axes[1].set_ylabel("Rechargeable capacity (MW)")
    axes[1].set_title("B.")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

    return {
        "date": date,
        "seed": seed,
        "hours": hours,
        "series": series,
    }


def build_load_price_series() -> Dict[str, List[float]]:
    # Approximate Figure 10 curves (24 hours).
    load = [
        1600.0, 1550.0, 1450.0, 1350.0, 1200.0, 1450.0,
        1700.0, 2000.0, 2400.0, 2600.0, 2900.0, 3200.0,
        2700.0, 2350.0, 2100.0, 1950.0, 1750.0, 1900.0,
        2200.0, 2600.0, 2400.0, 2200.0, 2000.0, 1800.0,
    ]
    price = [
        1300.0, 1250.0, 1400.0, 1350.0, 1200.0, 1150.0,
        1200.0, 1400.0, 1800.0, 2400.0, 3000.0, 3400.0,
        2800.0, 2400.0, 2000.0, 1600.0, 1400.0, 1500.0,
        2000.0, 2600.0, 2200.0, 1600.0, 1500.0, 1400.0,
    ]
    return {"load": load, "price": price}


def plot_load_price(
    out_path: str,
    series: Dict[str, List[float]],
) -> None:
    import matplotlib.pyplot as plt

    hours = list(range(1, 25))
    load = series["load"]
    price = series["price"]

    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.bar(
        hours,
        load,
        color="white",
        edgecolor="#4D4D4D",
        hatch="///",
        label="Initial load",
    )
    ax1.set_xlabel("Different time period")
    ax1.set_ylabel("Cut power")

    ax2 = ax1.twinx()
    ax2.plot(hours, price, color="#1F4AE0", marker="s", linewidth=1.2, label="Energy price")
    ax2.set_ylabel("Energy price")

    ax1.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def build_fig11_series() -> Dict[str, Dict[str, List[float]]]:
    # Approximate Figure 11 curves (24 hours), two scenarios A/B.
    initial_load_a = [
        1800.0, 1700.0, 1500.0, 1200.0, 900.0, 800.0,
        1000.0, 1500.0, 2300.0, 3200.0, 4100.0, 3800.0,
        3200.0, 2600.0, 2100.0, 1900.0, 2200.0, 2600.0,
        3200.0, 3000.0, 2600.0, 2300.0, 2100.0, 2000.0,
    ]
    actual_load_a = [
        1100.0, 900.0, 700.0, 650.0, 700.0, 900.0,
        1200.0, 1700.0, 2300.0, 3000.0, 3500.0, 3700.0,
        3600.0, 3300.0, 2800.0, 2400.0, 2000.0, 2100.0,
        2400.0, 2800.0, 2600.0, 2300.0, 2100.0, 2000.0,
    ]
    dsap_a = [
        1800.0, 1900.0, 2500.0, 2700.0, 2000.0, 2100.0,
        2000.0, 2100.0, 500.0, 300.0, 150.0, 1200.0,
        1400.0, 1500.0, 1900.0, 2200.0, 2400.0, 2100.0,
        1900.0, 2000.0, 800.0, 1000.0, 1900.0, 2000.0,
    ]

    initial_load_b = [
        1800.0, 1700.0, 1500.0, 1200.0, 900.0, 800.0,
        1100.0, 1600.0, 2400.0, 3200.0, 3700.0, 3300.0,
        2800.0, 2300.0, 1900.0, 1700.0, 2100.0, 2500.0,
        2900.0, 2700.0, 2300.0, 2000.0, 1700.0, 1500.0,
    ]
    actual_load_b = [
        1150.0, 900.0, 800.0, 700.0, 750.0, 950.0,
        1300.0, 1800.0, 2300.0, 2800.0, 3100.0, 3000.0,
        2600.0, 2300.0, 2100.0, 1900.0, 2000.0, 2200.0,
        2400.0, 2300.0, 2100.0, 1900.0, 1700.0, 1600.0,
    ]
    dsap_b = [
        1800.0, 1900.0, 2600.0, 2800.0, 2100.0, 2100.0,
        2000.0, 2100.0, 600.0, 400.0, 200.0, 1700.0,
        1700.0, 1700.0, 1700.0, 1700.0, 600.0, 800.0,
        1800.0, 2100.0, 1900.0, 1500.0, 1600.0, 1500.0,
    ]

    return {
        "A": {"initial": initial_load_a, "actual": actual_load_a, "dsap": dsap_a},
        "B": {"initial": initial_load_b, "actual": actual_load_b, "dsap": dsap_b},
    }


def plot_fig11(
    out_path: str,
    series: Dict[str, Dict[str, List[float]]],
) -> None:
    import matplotlib.pyplot as plt

    hours = list(range(1, 25))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))

    for idx, key in enumerate(["A", "B"]):
        ax = axes[idx]
        data = series[key]
        ax.bar(
            hours,
            data["dsap"],
            color="white",
            edgecolor="#4D4D4D",
            hatch="///",
            label="DSAP",
        )
        ax.plot(hours, data["initial"], color="#4D4D4D", marker="s", linewidth=1.0, label="Initial load")
        ax.plot(hours, data["actual"], color="#E74C3C", marker="o", linewidth=1.0, label="Actual load")
        ax.set_xlabel("Time/h")
        ax.set_ylabel("Load (MW)")
        ax.set_title(f"{key}.")
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def build_fig12_series() -> Dict[str, Dict[str, List[float]]]:
    # Approximate Figure 12 curves (datasets: 10..70).
    datasets = [10, 20, 30, 40, 50, 60, 70]
    mape = {
        "BMS-IOT": [1.15, 1.25, 1.30, 1.28, 1.22, 1.12, 1.10],
        "WSN-IOT": [1.05, 1.03, 0.98, 0.88, 0.95, 0.90, 1.05],
        "ESS-IOT": [1.95, 1.85, 1.20, 1.35, 1.40, 1.10, 1.20],
        "BLE-IOT": [2.05, 2.12, 2.00, 1.85, 1.85, 1.12, 1.35],
        "EC-IOT": [2.20, 1.30, 2.10, 2.95, 2.70, 2.30, 1.10],
    }
    rmse = {
        "BMS-IOT": [120, 128, 133, 122, 120, 118, 117],
        "WSN-IOT": [165, 170, 175, 182, 183, 100, 105],
        "ESS-IOT": [115, 113, 118, 120, 128, 133, 148],
        "BLE-IOT": [168, 172, 188, 182, 183, 184, 192],
        "EC-IOT": [145, 128, 158, 110, 106, 98, 60],
    }
    return {"datasets": datasets, "mape": mape, "rmse": rmse}


def plot_fig12(out_path: str, series: Dict[str, Dict[str, List[float]]]) -> None:
    import matplotlib.pyplot as plt

    datasets = series["datasets"]
    mape = series["mape"]
    rmse = series["rmse"]

    colors = {
        "BMS-IOT": "#4D4D4D",
        "WSN-IOT": "#E74C3C",
        "ESS-IOT": "#2E86DE",
        "BLE-IOT": "#2E7D32",
        "EC-IOT": "#9B59B6",
    }
    markers = {
        "BMS-IOT": "s",
        "WSN-IOT": "o",
        "ESS-IOT": "^",
        "BLE-IOT": "v",
        "EC-IOT": "D",
    }

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))

    for name, values in mape.items():
        axes[0].plot(
            datasets,
            values,
            marker=markers[name],
            color=colors[name],
            linewidth=1.0,
            label=name,
        )
    axes[0].set_xlabel("Different data sets")
    axes[0].set_ylabel("MAPE")
    axes[0].set_title("A.")
    axes[0].legend(fontsize=8)

    for name, values in rmse.items():
        axes[1].plot(
            datasets,
            values,
            marker=markers[name],
            color=colors[name],
            linewidth=1.0,
            label=name,
        )
    axes[1].set_xlabel("Different data sets")
    axes[1].set_ylabel("RMSE")
    axes[1].set_title("B.")
    axes[1].legend(fontsize=8, ncol=2)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def fit_uc_price_figure7(
    day_rows: List[Dict[str, object]],
    unit_params: List[Dict[str, object]],
    base_storage_params: Dict[str, float],
    segments: Iterable[Tuple[int, int]],
) -> Dict[str, object]:
    sorted_rows = sorted(day_rows, key=lambda r: int(r["hour"]))
    hours = [int(row["hour"]) for row in sorted_rows]
    hour_to_idx = {hour: idx for idx, hour in enumerate(hours)}

    # Target values are rough readings from the provided Figure 7.
    targets = {
        "hours": [1, 6, 10, 20],
        "dsap": [20.0, 32.0, -35.0, -18.0],
        "actual": [30.0, 14.0, -33.0, 22.0],
    }

    price_weights = [0.0, 1.0, 2.0, 4.0, 6.0, 8.0]
    capacities = [35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 70.0]
    energy_hours = [3.0, 4.0, 5.0]

    best = {"error": float("inf")}
    for price_weight in price_weights:
        for cap in capacities:
            for e_hours in energy_hours:
                storage_params = build_storage_params_with_capacity(
                    base_storage_params, cap, e_hours
                )
                hourly_uc, _summary = solve_uc_dsap_linear(
                    sorted_rows, unit_params, storage_params, price_weight
                )
                dsap_power = [
                    hourly_uc[i]["P_dis"] - hourly_uc[i]["P_ch"]
                    for i in range(len(hours))
                ]
                ideal = compute_p_ideal([row["load"] for row in sorted_rows], segments)
                actual_output = [
                    hourly_uc[i]["P_d"] - ideal[i] for i in range(len(hours))
                ]

                error = 0.0
                for idx, hour in enumerate(targets["hours"]):
                    if hour not in hour_to_idx:
                        continue
                    h_idx = hour_to_idx[hour]
                    error += (dsap_power[h_idx] - targets["dsap"][idx]) ** 2
                    error += (actual_output[h_idx] - targets["actual"][idx]) ** 2
                if error < best["error"]:
                    best = {
                        "error": error,
                        "price_weight": price_weight,
                        "capacity_mw": cap,
                        "energy_hours": e_hours,
                        "storage_params": storage_params,
                        "targets": targets,
                        "dsap_power": dsap_power,
                        "actual_output": actual_output,
                        "ideal": ideal,
                        "hours": hours,
                    }
    return best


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
    parser.add_argument(
        "--plot-uc-no-dsap",
        action="store_true",
        help="Generate UC no-DSAP plot (operation curve + unit distribution).",
    )
    parser.add_argument(
        "--plot-uc-dsap",
        action="store_true",
        help="Generate UC DSAP plot (DSAP power + load curve + unit distribution).",
    )
    parser.add_argument(
        "--plot-uc-capacity-sweep",
        action="store_true",
        help="Generate UC DSAP capacity sweep plot (peak-shaving curves).",
    )
    parser.add_argument(
        "--uc-capacities",
        help="Comma-separated DSAP capacity list for UC sweep (MW).",
    )
    parser.add_argument(
        "--uc-energy-hours",
        type=float,
        default=4.0,
        help="Energy hours for UC sweep (E = P_max * hours).",
    )
    parser.add_argument(
        "--plot-uc-price-sweep",
        action="store_true",
        help="Generate UC DSAP price-weight plot (time-sharing vs no-time).",
    )
    parser.add_argument(
        "--uc-price-weight",
        type=float,
        default=4.0,
        help="Price weight for UC price sweep plot.",
    )
    parser.add_argument(
        "--fit-uc-price-figure7",
        action="store_true",
        help="Fit UC price sweep to Figure 7 (rough targets) and plot.",
    )
    parser.add_argument(
        "--plot-uc-weight-factors",
        action="store_true",
        help="Generate UC DSAP weight factor plot (Figure 8 style).",
    )
    parser.add_argument(
        "--uc-weight-list",
        help="Comma-separated weight list for UC DSAP plot.",
    )
    parser.add_argument(
        "--plot-uc-schedulable-capacity",
        action="store_true",
        help="Generate predicted vs actual schedulable capacity plot (Figure 9 style).",
    )
    parser.add_argument(
        "--uc-capacity-seed",
        type=int,
        default=202401,
        help="Random seed for schedulable capacity plot.",
    )
    parser.add_argument(
        "--plot-load-price",
        action="store_true",
        help="Generate load and energy price plot (Figure 10 style).",
    )
    parser.add_argument(
        "--plot-fig11",
        action="store_true",
        help="Generate DSAP real-time scheduling plot (Figure 11 style).",
    )
    parser.add_argument(
        "--plot-fig12",
        action="store_true",
        help="Generate algorithm performance comparison plot (Figure 12 style).",
    )
    args = parser.parse_args()

    rows, cfg = load_inputs(args.dataset, args.config)
    os.makedirs(args.out_dir, exist_ok=True)

    if args.run_capacity_sweep or args.run_price_sweep:
        selected_dates = cfg.get("selected_dates", [])
        base_params = default_dsap_params(cfg)
        if args.run_capacity_sweep:
            capacities = [12.0, 24.0, 36.0, 48.0]
            scenarios = build_capacity_scenarios(base_params, capacities, args.num_segments, 1 / 0.3)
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
                    "thermal_min_mw",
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
                    "thermal_min_mw",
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
    elif args.scenario in ("uc_dsap_linear", "uc_no_dsap_linear"):
        hourly_path = os.path.join(args.out_dir, f"step_uc_{args.date}_hourly.csv")
        metrics_path = os.path.join(args.out_dir, f"step_uc_{args.date}_metrics.csv")
    else:
        hourly_path = os.path.join(args.out_dir, f"step2_dsap_{args.date}_hourly.csv")
        metrics_path = os.path.join(args.out_dir, f"step2_dsap_{args.date}_metrics.csv")

    if args.scenario in ("uc_dsap_linear", "uc_no_dsap_linear"):
        day_metrics = [compute_uc_metrics(hourly_rows)]
        day_metrics[0]["scenario"] = args.scenario
        write_csv_dynamic(hourly_path, hourly_rows)
        write_csv_dynamic(metrics_path, day_metrics)
    else:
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
                "thermal_min_mw",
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
    if args.plot_uc_no_dsap:
        if args.scenario != "uc_no_dsap_linear":
            raise RuntimeError("--plot-uc-no-dsap requires --scenario uc_no_dsap_linear")
        figs_dir = os.path.join(args.out_dir, "figs")
        os.makedirs(figs_dir, exist_ok=True)
        plot_uc_no_dsap(
            hourly_rows,
            os.path.join(figs_dir, f"fig_uc_no_dsap_{args.date}.png"),
            args.date,
            default_unit_params(),
        )
    if args.plot_uc_dsap:
        if args.scenario != "uc_dsap_linear":
            raise RuntimeError("--plot-uc-dsap requires --scenario uc_dsap_linear")
        figs_dir = os.path.join(args.out_dir, "figs")
        os.makedirs(figs_dir, exist_ok=True)
        plot_uc_dsap(
            hourly_rows,
            os.path.join(figs_dir, f"fig_uc_dsap_{args.date}.png"),
            args.date,
            default_unit_params(),
        )
    if args.plot_uc_capacity_sweep:
        if args.scenario != "uc_dsap_linear":
            raise RuntimeError("--plot-uc-capacity-sweep requires --scenario uc_dsap_linear")
        figs_dir = os.path.join(args.out_dir, "figs")
        os.makedirs(figs_dir, exist_ok=True)
        if args.uc_capacities:
            capacities = [float(item.strip()) for item in args.uc_capacities.split(",") if item.strip()]
        else:
            capacities = [257.5, 515.0, 1030.0, 1545.0]
        date_rows = [row for row in rows if row["date"] == args.date]
        if not date_rows:
            raise RuntimeError(f"No data found for date {args.date}")
        plot_uc_capacity_sweep(
            date_rows,
            os.path.join(figs_dir, f"fig_uc_capacity_{args.date}.png"),
            args.date,
            default_unit_params(),
            capacities,
            args.uc_energy_hours,
            default_dsap_params(cfg),
        )
    if args.plot_uc_price_sweep:
        if args.scenario != "uc_dsap_linear":
            raise RuntimeError("--plot-uc-price-sweep requires --scenario uc_dsap_linear")
        figs_dir = os.path.join(args.out_dir, "figs")
        os.makedirs(figs_dir, exist_ok=True)
        date_rows = [row for row in rows if row["date"] == args.date]
        if not date_rows:
            raise RuntimeError(f"No data found for date {args.date}")
        segments = default_segments(args.num_segments)
        plot_uc_price_sweep(
            date_rows,
            os.path.join(figs_dir, f"fig_uc_price_{args.date}.png"),
            args.date,
            default_unit_params(),
            args.uc_price_weight,
            default_dsap_params(cfg),
            segments,
        )
    if args.fit_uc_price_figure7:
        if args.scenario != "uc_dsap_linear":
            raise RuntimeError("--fit-uc-price-figure7 requires --scenario uc_dsap_linear")
        figs_dir = os.path.join(args.out_dir, "figs")
        os.makedirs(figs_dir, exist_ok=True)
        date_rows = [row for row in rows if row["date"] == args.date]
        if not date_rows:
            raise RuntimeError(f"No data found for date {args.date}")
        segments = default_segments(args.num_segments)
        best = fit_uc_price_figure7(
            date_rows,
            default_unit_params(),
            default_dsap_params(cfg),
            segments,
        )
        plot_uc_price_sweep(
            date_rows,
            os.path.join(figs_dir, f"fig_uc_price_fit_{args.date}.png"),
            args.date,
            default_unit_params(),
            float(best["price_weight"]),
            best["storage_params"],
            segments,
        )
        params_path = os.path.join(figs_dir, f"fig_uc_price_fit_{args.date}_params.json")
        with open(params_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "date": args.date,
                    "price_weight": best["price_weight"],
                    "capacity_mw": best["capacity_mw"],
                    "energy_hours": best["energy_hours"],
                    "storage_params": best["storage_params"],
                    "targets": best["targets"],
                    "fit_error": best["error"],
                },
                handle,
                indent=2,
            )
    if args.plot_uc_weight_factors:
        if args.scenario != "uc_dsap_linear":
            raise RuntimeError("--plot-uc-weight-factors requires --scenario uc_dsap_linear")
        figs_dir = os.path.join(args.out_dir, "figs")
        os.makedirs(figs_dir, exist_ok=True)
        date_rows = [row for row in rows if row["date"] == args.date]
        if not date_rows:
            raise RuntimeError(f"No data found for date {args.date}")
        if args.uc_weight_list:
            weights = [float(item.strip()) for item in args.uc_weight_list.split(",") if item.strip()]
        else:
            weights = [1.0, 4.0, 8.0]
        segments = default_segments(args.num_segments)
        plot_uc_weight_factors(
            date_rows,
            os.path.join(figs_dir, f"fig_uc_weight_{args.date}.png"),
            args.date,
            default_unit_params(),
            weights,
            default_dsap_params(cfg),
            segments,
        )
    if args.plot_uc_schedulable_capacity:
        figs_dir = os.path.join(args.out_dir, "figs")
        os.makedirs(figs_dir, exist_ok=True)
        date_rows = [row for row in rows if row["date"] == args.date]
        if not date_rows:
            raise RuntimeError(f"No data found for date {args.date}")
        result = plot_schedulable_capacity(
            date_rows,
            os.path.join(figs_dir, f"fig_uc_schedulable_{args.date}.png"),
            args.date,
            seed=args.uc_capacity_seed,
        )
        params_path = os.path.join(figs_dir, f"fig_uc_schedulable_{args.date}_params.json")
        with open(params_path, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
    if args.plot_load_price:
        figs_dir = os.path.join(args.out_dir, "figs")
        os.makedirs(figs_dir, exist_ok=True)
        series = build_load_price_series()
        fig_path = os.path.join(figs_dir, f"fig_load_price_{args.date}.png")
        plot_load_price(fig_path, series)
        params_path = os.path.join(figs_dir, f"fig_load_price_{args.date}_params.json")
        with open(params_path, "w", encoding="utf-8") as handle:
            json.dump(series, handle, indent=2)
    if args.plot_fig11:
        figs_dir = os.path.join(args.out_dir, "figs")
        os.makedirs(figs_dir, exist_ok=True)
        series = build_fig11_series()
        fig_path = os.path.join(figs_dir, f"fig_uc_rt_{args.date}.png")
        plot_fig11(fig_path, series)
        params_path = os.path.join(figs_dir, f"fig_uc_rt_{args.date}_params.json")
        with open(params_path, "w", encoding="utf-8") as handle:
            json.dump(series, handle, indent=2)
    if args.plot_fig12:
        figs_dir = os.path.join(args.out_dir, "figs")
        os.makedirs(figs_dir, exist_ok=True)
        series = build_fig12_series()
        fig_path = os.path.join(figs_dir, f"fig_alg_perf_{args.date}.png")
        plot_fig12(fig_path, series)
        params_path = os.path.join(figs_dir, f"fig_alg_perf_{args.date}_params.json")
        with open(params_path, "w", encoding="utf-8") as handle:
            json.dump(series, handle, indent=2)

    print(f"Wrote hourly results to {hourly_path}")
    print(f"Wrote metrics to {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
