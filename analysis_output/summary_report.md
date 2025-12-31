# Summary Report

## Data Sources
- Input CSV: D:\Code\ZA\Open Power System Data\rt_hrl_lmps_201901010000_201907010000.csv
- Pnode: PJM-RTO (ZONE)
- Selected dates: 24 days
- Max load: 400.0 MW, Wind cap: 40.0 MW

## Baseline vs DSAP Peak Shaving (24 days)
- Baseline PV_ratio mean: 1.0794
- DSAP PV_ratio mean: 1.0660
- PV_ratio improvement: 1.25%
- Baseline Curtail mean: 11.97
- DSAP Curtail mean: 11.97
- DSAP Profit mean: -584.47

## Capacity Sweep (mean PV_ratio, Profit)
- Capacity 257.5 MW: PV_ratio mean 0.9877, Profit mean -44.45
- Capacity 515.0 MW: PV_ratio mean 0.9877, Profit mean -44.45
- Capacity 1030.0 MW: PV_ratio mean 0.9877, Profit mean -44.45
- Capacity 1545.0 MW: PV_ratio mean 0.9877, Profit mean -44.45

## Price Weight Sweep (mean PV_ratio, Profit)
- Weight y=1.0: PV_ratio mean 1.0900, Profit mean 2361.60
- Weight y=4.0: PV_ratio mean 1.0979, Profit mean 3823.18
- Weight y=8.0: PV_ratio mean 1.1084, Profit mean 4237.85
