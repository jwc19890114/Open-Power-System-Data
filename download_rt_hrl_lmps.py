#!/usr/bin/env python3
import argparse
import csv
import datetime as dt
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Optional, Tuple


FEED_NAME = "rt_hrl_lmps"
SETTINGS_URL = "https://dataminer2.pjm.com/config/settings.json"
DEFAULT_BASE_URL = "https://api.pjm.com/api/v1"
DEFAULT_FIELDS = [
    "congestion_price_rt",
    "datetime_beginning_ept",
    "datetime_beginning_utc",
    "equipment",
    "marginal_loss_price_rt",
    "pnode_id",
    "pnode_name",
    "row_is_current",
    "system_energy_price_rt",
    "total_lmp_rt",
    "type",
    "version_nbr",
    "voltage",
    "zone",
]


def parse_datetime(value: str) -> dt.datetime:
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            parsed = dt.datetime.strptime(value, fmt)
            if fmt == "%Y-%m-%d":
                parsed = parsed.replace(hour=0, minute=0)
            return parsed
        except ValueError:
            continue
    raise ValueError("Expected YYYY-MM-DD or YYYY-MM-DD HH:MM")


def format_date_range(start: dt.datetime, end: dt.datetime) -> str:
    # Data Miner expects M/D/YYYY [HH:MM]toM/D/YYYY [HH:MM] (no spaces around "to").
    start_part = f"{start.month}/{start.day}/{start.year} {start:%H:%M}"
    end_part = f"{end.month}/{end.day}/{end.year} {end:%H:%M}"
    return f"{start_part}to{end_part}"


def fetch_settings() -> dict:
    with urllib.request.urlopen(SETTINGS_URL, timeout=30) as resp:
        return json.load(resp)


def resolve_config(args: argparse.Namespace) -> tuple[str, str]:
    base_url = args.base_url or os.getenv("PJM_BASE_URL")
    key = args.subscription_key or os.getenv("PJM_SUBSCRIPTION_KEY")
    if not base_url or not key:
        settings = fetch_settings()
        base_url = base_url or settings.get("baseUrl") or DEFAULT_BASE_URL
        key = key or settings.get("subscriptionKey")
    if not base_url or not key:
        raise RuntimeError("Missing base URL or subscription key.")
    return base_url.rstrip("/"), key


def request_json(url: str, headers: dict, retries: int = 3) -> dict:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code == 429 and attempt < retries - 1:
                retry_after = exc.headers.get("Retry-After")
                wait_s = float(retry_after) if retry_after else 2.0 * (attempt + 1)
                time.sleep(wait_s)
                continue
            raise RuntimeError(f"HTTP {exc.code}: {body[:500]}") from exc
        except urllib.error.URLError as exc:
            if attempt < retries - 1:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise RuntimeError(f"Request failed: {exc}") from exc
    raise RuntimeError("Request failed after retries.")


def fetch_metadata(base_url: str, headers: dict) -> dict:
    url = f"{base_url}/{FEED_NAME}/metadata"
    return request_json(url, headers=headers, retries=2)


def is_archive_request(
    start_dt: dt.datetime, end_dt: dt.datetime, metadata: dict
) -> Tuple[bool, Optional[dt.date]]:
    if not metadata or not metadata.get("enableArchiving"):
        return False, None
    cutoff_days = metadata.get("archiveCutoffDays")
    if not cutoff_days:
        return False, None
    today = dt.date.today()
    cutoff_date = today - dt.timedelta(days=int(cutoff_days))
    start_date = start_dt.date()
    end_date = end_dt.date()
    return (start_date < cutoff_date or end_date < cutoff_date), cutoff_date


def iter_pages(base_url: str, headers: dict, params: dict) -> tuple[list, int]:
    start_row = int(params.get("startRow", 1))
    row_count = int(params.get("rowCount", 1000))
    total_rows = None
    written = 0

    while True:
        params["startRow"] = start_row
        query = urllib.parse.urlencode(params, doseq=True)
        url = f"{base_url}/{FEED_NAME}?{query}"
        payload = request_json(url, headers=headers)
        items = payload.get("items", [])
        if total_rows is None:
            total_rows = int(payload.get("totalRows") or 0)
        if not items:
            break
        yield items, total_rows
        written += len(items)
        start_row += row_count
        if total_rows and start_row > total_rows:
            break


def iter_date_chunks(
    start_dt: dt.datetime, end_dt: dt.datetime, chunk_days: int
) -> tuple[dt.datetime, dt.datetime]:
    current = start_dt
    delta = dt.timedelta(days=chunk_days)
    while current < end_dt:
        chunk_end = current + delta
        if chunk_end > end_dt:
            chunk_end = end_dt
        yield current, chunk_end
        current = chunk_end


def iter_weekly_samples(
    start_dt: dt.datetime, end_dt: dt.datetime, span_days: int
) -> tuple[dt.datetime, dt.datetime]:
    current = start_dt
    span = dt.timedelta(days=span_days)
    step = dt.timedelta(days=7)
    while current < end_dt:
        chunk_end = current + span
        if chunk_end > end_dt:
            chunk_end = end_dt
        yield current, chunk_end
        current = current + step


def parse_weekday(value: str) -> int:
    text = value.strip().lower()
    if text.isdigit():
        weekday = int(text)
        if 0 <= weekday <= 6:
            return weekday
        raise ValueError("Weekday must be 0-6 (Mon=0).")
    mapping = {
        "mon": 0,
        "monday": 0,
        "tue": 1,
        "tues": 1,
        "tuesday": 1,
        "wed": 2,
        "wednesday": 2,
        "thu": 3,
        "thur": 3,
        "thurs": 3,
        "thursday": 3,
        "fri": 4,
        "friday": 4,
        "sat": 5,
        "saturday": 5,
        "sun": 6,
        "sunday": 6,
    }
    if text in mapping:
        return mapping[text]
    raise ValueError("Weekday must be mon/tue/.../sun or 0-6 (Mon=0).")


def align_to_weekday(start_dt: dt.datetime, weekday: int) -> dt.datetime:
    days_ahead = (weekday - start_dt.weekday()) % 7
    return start_dt + dt.timedelta(days=days_ahead)


def build_params(
    fields: list[str],
    date_range: str,
    row_count: int,
    include_all_versions: bool,
    use_archive: bool,
) -> dict:
    params = {
        "rowCount": row_count,
        "startRow": 1,
        "sort": "datetime_beginning_ept",
        "order": "Asc",
        "datetime_beginning_ept": date_range,
    }
    if not use_archive:
        params["fields"] = ",".join(fields)
    else:
        params.pop("sort", None)
        params.pop("order", None)
    if not include_all_versions:
        params["row_is_current"] = "1"
    return params


def write_csv(out_path: str, fields: list[str], pages) -> int:
    count = 0
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for items, _total in pages:
            for item in items:
                writer.writerow({field: item.get(field) for field in fields})
                count += 1
    return count


def write_ndjson(out_path: str, pages) -> int:
    count = 0
    with open(out_path, "w", encoding="utf-8") as handle:
        for items, _total in pages:
            for item in items:
                handle.write(json.dumps(item, ensure_ascii=True) + "\n")
                count += 1
    return count


def merge_csv_files(out_path: str, fields: list[str], part_files: list[str]) -> None:
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for part in part_files:
            if not os.path.exists(part) or os.path.getsize(part) == 0:
                continue
            with open(part, "r", encoding="utf-8") as part_handle:
                first_line = True
                for line in part_handle:
                    if first_line:
                        first_line = False
                        continue
                    handle.write(line)


def merge_ndjson_files(out_path: str, part_files: list[str]) -> None:
    with open(out_path, "w", encoding="utf-8") as handle:
        for part in part_files:
            if not os.path.exists(part) or os.path.getsize(part) == 0:
                continue
            with open(part, "r", encoding="utf-8") as part_handle:
                for line in part_handle:
                    handle.write(line)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download PJM Data Miner rt_hrl_lmps feed data."
    )
    parser.add_argument("--start", required=True, help="EPT start: YYYY-MM-DD or YYYY-MM-DD HH:MM")
    parser.add_argument("--end", required=True, help="EPT end: YYYY-MM-DD or YYYY-MM-DD HH:MM")
    parser.add_argument("--format", choices=["csv", "json"], default="csv")
    parser.add_argument("--out", help="Output file path")
    parser.add_argument("--row-count", type=int, default=5000, help="Rows per request")
    parser.add_argument("--fields", help="Comma-separated fields list")
    parser.add_argument("--include-all-versions", action="store_true", help="Skip row_is_current=1 filter")
    parser.add_argument("--chunk-days", type=int, default=1, help="Split downloads by N days")
    parser.add_argument("--weekly-sample", action="store_true", help="Sample one chunk every 7 days")
    parser.add_argument("--sample-span-days", type=int, default=1, help="Days per weekly sample chunk")
    parser.add_argument(
        "--weekly-weekday",
        help="Weekday for weekly sample: mon/tue/.../sun or 0-6 (Mon=0).",
    )
    parser.add_argument("--keep-parts", action="store_true", help="Keep per-day part files")
    parser.add_argument("--base-url", help="Override API base URL")
    parser.add_argument("--subscription-key", help="Override subscription key")

    args = parser.parse_args()

    try:
        start_dt = parse_datetime(args.start)
        end_dt = parse_datetime(args.end)
    except ValueError as exc:
        print(f"Invalid date: {exc}", file=sys.stderr)
        return 2

    if end_dt < start_dt:
        print("End must be after start.", file=sys.stderr)
        return 2
    if args.row_count < 1:
        print("row-count must be >= 1.", file=sys.stderr)
        return 2
    if args.chunk_days < 1:
        print("chunk-days must be >= 1.", file=sys.stderr)
        return 2
    if args.sample_span_days < 1:
        print("sample-span-days must be >= 1.", file=sys.stderr)
        return 2
    if args.weekly_sample and args.sample_span_days > 7:
        print("sample-span-days must be <= 7 when weekly-sample is enabled.", file=sys.stderr)
        return 2

    fields = DEFAULT_FIELDS
    if args.fields:
        fields = [field.strip() for field in args.fields.split(",") if field.strip()]

    base_url, key = resolve_config(args)

    headers = {"Ocp-Apim-Subscription-Key": key}
    metadata = fetch_metadata(base_url, headers)

    out_path = args.out
    if not out_path:
        suffix = "json" if args.format == "json" else "csv"
        out_path = f"{FEED_NAME}_{start_dt:%Y%m%d%H%M}_{end_dt:%Y%m%d%H%M}.{suffix}"

    base, ext = os.path.splitext(out_path)
    part_files = []
    total = 0
    if args.weekly_sample:
        if args.weekly_weekday:
            try:
                weekday = parse_weekday(args.weekly_weekday)
            except ValueError as exc:
                print(str(exc), file=sys.stderr)
                return 2
            start_anchor = align_to_weekday(start_dt, weekday)
            print("Weekly sample mode: using the requested weekday as the anchor.")
        else:
            start_anchor = start_dt
            print("Weekly sample mode: using start date as the anchor.")
        chunk_iter = iter_weekly_samples(start_anchor, end_dt, args.sample_span_days)
    else:
        chunk_iter = iter_date_chunks(start_dt, end_dt, args.chunk_days)

    for chunk_start, chunk_end in chunk_iter:
        date_range = format_date_range(chunk_start, chunk_end)
        use_archive, cutoff_date = is_archive_request(chunk_start, chunk_end, metadata)
        if use_archive and cutoff_date:
            print(f"Archive mode: cutoff date is {cutoff_date.isoformat()}")
        params = build_params(
            fields=fields,
            date_range=date_range,
            row_count=args.row_count,
            include_all_versions=args.include_all_versions,
            use_archive=use_archive,
        )

        part_path = f"{base}.part_{chunk_start:%Y%m%d}{ext}"
        part_files.append(part_path)
        print(f"Downloading {chunk_start:%Y-%m-%d} to {chunk_end:%Y-%m-%d} -> {part_path}")

        pages = iter_pages(base_url, headers, params)
        try:
            if args.format == "csv":
                total += write_csv(part_path, fields, pages)
            else:
                total += write_ndjson(part_path, pages)
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            return 1

    if args.format == "csv":
        merge_csv_files(out_path, fields, part_files)
    else:
        merge_ndjson_files(out_path, part_files)

    if not args.keep_parts:
        for part in part_files:
            if os.path.exists(part):
                os.remove(part)

    print(f"Wrote {total} rows to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
