# PJM Data Miner 2 - rt_hrl_lmps

本目录包含用于下载 PJM Data Miner 2 实时小时 LMP（rt_hrl_lmps）
数据的小型 Python 脚本。脚本调用公开 API 并使用订阅密钥。

## 运行环境
- Python 3.8+（仅标准库）

## 配置
脚本会尝试从 Data Miner 设置端点读取订阅密钥，也支持手动提供。

可选环境变量：
- `PJM_SUBSCRIPTION_KEY`
- `PJM_BASE_URL`（默认：https://api.pjm.com/api/v1）

## 用法
按天分片下载（默认分片为 1 天）：
```bash
python "download_rt_hrl_lmps.py" --start "2019-01-01 00:00" --end "2019-02-01 00:00" --row-count 5000 --format csv
```

每周固定抽样（以周一为锚点，每周 1 天游程）：
```bash
python "download_rt_hrl_lmps.py" --start "2019-01-01 00:00" --end "2019-02-01 00:00" --weekly-sample --weekly-weekday mon --sample-span-days 1 --row-count 5000 --format csv
```

说明：
- 时间区间为 `[start, end)`（end 为开区间）。
- 使用 `--keep-parts` 可保留分片文件。
- 使用 `--format json` 输出 NDJSON。

## 文件说明
下载的数据和辅助文件已通过 `.gitignore` 排除，避免推送大量文件
或敏感文件（如 `settings.json`）。
