# 复现与结果摘要（Section 4 主线）

本文档汇总本仓库已完成的复现步骤、默认参数、输出结果与复现方式。

## 已完成内容
- **数据契约**：`analysis_output/dispatch_dataset_2019H1.csv` 含 `exp_id/date/hour/lmp/load/wind_actual/wind_forecast`；配置文件为 `analysis_output/dispatch_dataset_2019H1_config.json`。
- **统一基础计算**：已实现 `P_d`（有/无 DSAP）与 N 段邻均法 `P_ideal`（默认 N=4）。
- **场景 A（4.1.1 无 DSAP）**：单日基准输出与指标。
- **场景 B（4.1.2 有 DSAP 削峰）**：聚合储能模型 + 约束 + 目标函数，单日输出与指标。
- **场景 C（4.1.3 不同聚合容量）**：容量扫描 + 24 天游程批处理。
- **场景 D（4.1.4 引入电价权重）**：权重扫描 + 24 天游程批处理。
- **可视化与汇总**：已生成 Fig4–Fig8 风格图与汇总报告。

## 关键默认参数
- DSAP 参数：`SOC_min=0.1`、`SOC_max=0.9`、`SOC0=0.5`、`eta_c=eta_d=0.95`、`P_ch_max=P_dis_max=40 MW`、`E=160 MWh`、`cycle_tol=0.05`
- 容量扫描：`[257.5, 515, 1030, 1545] MW`，`E=4h * P_max`
- 权重扫描：`y=[1, 4, 8]`
- 理想曲线：N 段邻均法（默认 N=4）

## 结果输出（核心路径）
- 单日基准（无 DSAP）  
  - `analysis_output/step1_baseline_2019-03-11_hourly.csv`  
  - `analysis_output/step1_baseline_2019-03-11_metrics.csv`
- 单日 DSAP 削峰  
  - `analysis_output/step2_dsap_2019-03-11_hourly.csv`  
  - `analysis_output/step2_dsap_2019-03-11_metrics.csv`
- 24 天游程（容量扫描）  
  - `analysis_output/step3_capacity_hourly.csv`  
  - `analysis_output/step3_capacity_metrics.csv`
- 24 天游程（电价权重）  
  - `analysis_output/step4_price_hourly.csv`  
  - `analysis_output/step4_price_metrics.csv`
- 24 天游程基准与 DSAP 指标汇总  
  - `analysis_output/step1_baseline_metrics.csv`  
  - `analysis_output/step2_dsap_metrics.csv`
- 汇总报告  
  - `analysis_output/summary_report.md`
- 图表（Fig4–Fig8 风格）  
  - `analysis_output/figs/fig4_baseline_2019-03-11.png`  
  - `analysis_output/figs/fig5_compare_2019-03-11.png`  
  - `analysis_output/figs/fig6_capacity_2019-03-11.png`  
  - `analysis_output/figs/fig7_price_2019-03-11.png`  
  - `analysis_output/figs/fig8_tradeoff.png`

## 复现命令
单日基准与 DSAP：
```bash
python dispatch_analysis.py --scenario baseline_no_dsap --date 2019-03-11
python dispatch_analysis.py --scenario dsap_peak_shaving --date 2019-03-11
```

容量扫描与权重扫描（24 天游程）：
```bash
python dispatch_analysis.py --run-capacity-sweep
python dispatch_analysis.py --run-price-sweep
```

生成图与汇总报告：
```bash
python dispatch_analysis.py --generate-plots --date 2019-03-11
python dispatch_analysis.py --generate-report
```

## 已实现函数入口
脚本 `dispatch_analysis.py` 已包含以下结构化接口：
- `load_inputs(csv_path, config_path)`
- `solve_dispatch(df_day, cfg, scenario_params)`
- `compute_metrics(hourly_result)`
- `plot_day(hourly_result, figs_dir, plot_spec)`
- `batch_run(all_days_df, cfg, scenarios)`

## 未实现部分（可选扩展）
- 机组出力分配与启停约束（MILP）
- 4.2 集中竞价场景
- 4.3 算法性能对比
