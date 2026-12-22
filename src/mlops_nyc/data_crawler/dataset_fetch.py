#!/usr/bin/env python3
import argparse
import calendar
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from tqdm import tqdm

BASE = "https://d37ci6vzurychx.cloudfront.net/trip-data"
DATASET_PREFIX = {"yellow": "yellow_tripdata", "green": "green_tripdata"}
UA = {"User-Agent": "nyc-taxi-fetch/retry-1.0 (+study)"}

COOLDOWN_CODES = (403, 429, 500, 502, 503, 504)


def month_iter_desc(start_year, start_month, max_year_back=2010):
    y, m = start_year, start_month
    while y >= max_year_back:
        yield y, m
        m -= 1
        if m == 0:
            y -= 1
            m = 12


def human(n):
    for u in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024 or u == "TB":
            return f"{n:.2f} {u}"
        n /= 1024


def build_urls(sources, year, month):
    mm = f"{month:02d}"
    for src in sources:
        yield src, f"{BASE}/{DATASET_PREFIX[src]}_{year}-{mm}.parquet"


def cooldown(minutes=5.0):
    secs = int(minutes * 60 + random.uniform(5, 20))
    m, s = secs // 60, secs % 60
    print(
        f"⚠️  Hit rate-limit → waiting {m}m{s:02d}s before retrying the same file…",
        flush=True,
    )
    time.sleep(secs)


def head_size(url, timeout=20, cooldown_min=2.0, max_head_retries=3):
    tries = 0
    while True:
        try:
            r = requests.head(url, headers=UA, timeout=timeout, allow_redirects=True)
            code = r.status_code
            if code == 200:
                cl = r.headers.get("Content-Length")
                return (int(cl) if cl is not None else None), 200
            if code in COOLDOWN_CODES:
                tries += 1
                if tries > max_head_retries:
                    return None, code
                print(
                    f"  HEAD {code} → cooldown {cooldown_min} min before retrying HEAD",
                    flush=True,
                )
                cooldown(cooldown_min)
                continue
            return None, code
        except requests.RequestException:
            tries += 1
            if tries > max_head_retries:
                return None, None
            wait = min(120, (2**tries) + random.uniform(0.2, 0.8))
            print(
                f"  HEAD network error; waiting {wait:.1f}s before retrying HEAD",
                flush=True,
            )
            time.sleep(wait)


def download(
    url,
    dst_path,
    expected_size=None,
    chunk=1024 * 1024,
    timeout=60,
    cooldown_min=2.0,
    max_get_retries=8,
):
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.exists() and expected_size and dst_path.stat().st_size == expected_size:
        return expected_size

    tries = 0
    while True:
        try:
            with requests.get(url, headers=UA, stream=True, timeout=timeout) as r:
                code = r.status_code
                if code in COOLDOWN_CODES:
                    tries += 1
                    if tries > max_get_retries:
                        r.raise_for_status()
                    print(
                        f"  GET {code} → cooldown {cooldown_min} min before retrying the same file",
                        flush=True,
                    )
                    cooldown(cooldown_min)
                    continue

                r.raise_for_status()
                total = int(r.headers.get("Content-Length", "0")) or expected_size or 0
                with (
                    open(dst_path, "wb") as f,
                    tqdm(
                        total=total if total > 0 else None,
                        unit="B",
                        unit_scale=True,
                        desc=dst_path.name,
                        leave=False,
                    ) as pbar,
                ):
                    for chunk_bytes in r.iter_content(chunk_size=chunk):
                        if chunk_bytes:
                            f.write(chunk_bytes)
                            if total:
                                pbar.update(len(chunk_bytes))
            return dst_path.stat().st_size

        except requests.HTTPError as e:
            tries += 1
            code = getattr(e.response, "status_code", None)
            if code in COOLDOWN_CODES:
                print(
                    f"  HTTP {code} → cooldown {cooldown_min} min before retry",
                    flush=True,
                )
                cooldown(cooldown_min)
            else:
                wait = min(120, (2**tries) + random.uniform(0.2, 0.8))
                print(
                    f"  HTTP error ({code}); waiting {wait:.1f}s before retry",
                    flush=True,
                )
                time.sleep(wait)
            if tries > max_get_retries:
                raise
        except requests.RequestException as e:
            tries += 1
            wait = min(120, (2**tries) + random.uniform(0.2, 0.8))
            print(f"  network error: {e}; waiting {wait:.1f}s before retry", flush=True)
            time.sleep(wait)
            if tries > max_get_retries:
                raise


def main():
    ap = argparse.ArgumentParser(
        description="Fetch NYC Taxi trip Parquet newest->oldest until target size (retry same file)."
    )
    ap.add_argument(
        "--sources",
        nargs="+",
        default=["yellow", "green"],
        choices=list(DATASET_PREFIX.keys()),
    )
    ap.add_argument("--target-gb", type=float, default=10.0)
    ap.add_argument("--out", type=Path, default=Path("data/raw/nyc"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--start", type=str, default=None, help="YYYY-MM (default: this month, UTC)"
    )
    ap.add_argument(
        "--cooldown-min",
        type=float,
        default=3,
        help="Long cooldown duration on 403/429/5xx (minutes).",
    )
    ap.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="HTTP timeout for GET requests (seconds).",
    )
    args = ap.parse_args()

    if args.start:
        try:
            start_dt = datetime.strptime(args.start, "%Y-%m").replace(
                tzinfo=timezone.utc
            )
        except ValueError:
            print("Invalid --start format, use YYYY-MM", file=sys.stderr)
            sys.exit(2)
    else:
        start_dt = datetime.now(timezone.utc)

    target_bytes = int(getattr(args, "target_gb", args.target_gb) * (1024**3))
    total_bytes = 0
    manifest_lines = []
    found_any = False

    print(
        f"Sources: {args.sources} | Target: {args.target_gb} GB | Start: {start_dt.strftime('%Y-%m')}",
        flush=True,
    )
    for year, month in month_iter_desc(
        start_dt.year, start_dt.month, max_year_back=2010
    ):
        month_name = calendar.month_name[month]
        month_files, month_bytes = [], 0

        # HEAD each file (if 403/429/5xx: cooldown & retry HEAD; if retries exhausted -> skip)
        for src, url in build_urls(args.sources, year, month):
            size, code = head_size(url, cooldown_min=args.cooldown_min)
            if code == 200:
                month_files.append((src, url, size))
                month_bytes += size or 0
                found_any = True
            elif code == 404:
                continue
            else:
                print(f"  !! HEAD {code} -> skip {url}", flush=True)

        if not month_files:
            continue

        print(
            f"\n{year}-{month:02d} ({month_name})  ~ {human(month_bytes)} across {len(month_files)} file(s)",
            flush=True,
        )
        for src, url, size in month_files:
            fname = url.split("/")[-1]
            dst = args.out / src / f"{year}" / fname
            size_str = human(size) if size else "unknown"

            if args.dry_run:
                print(f"  [DRY] {fname:>28}  {size_str:>12}  <- {url}", flush=True)
                total_bytes += size or 0
                manifest_lines.append(f"{year}-{month:02d},{src},{url},{size or ''}")
                if total_bytes >= target_bytes:
                    break
                continue

            print(f"  ↓ {fname}  ({size_str})", flush=True)
            try:
                got = download(
                    url,
                    dst,
                    expected_size=size,
                    timeout=args.timeout,
                    cooldown_min=args.cooldown_min,
                )
                total_bytes += got
                manifest_lines.append(f"{year}-{month:02d},{src},{url},{got}")
            except Exception as e:
                print(f"  !! failed {fname}: {e}", file=sys.stderr)

            if total_bytes >= target_bytes:
                break
        if total_bytes >= target_bytes:
            break

    if not found_any:
        print(
            "No files found (domain may have changed or invalid sources selected).",
            file=sys.stderr,
        )
        sys.exit(1)

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "manifest.csv"
    with open(manifest, "w", encoding="utf-8") as f:
        f.write("month,source,url,bytes\n")
        f.writelines(line + "\n" for line in manifest_lines)

    print("\n====================")
    print(
        f"Total {'estimated' if args.dry_run else 'downloaded'}: {human(total_bytes)}  (target ~ {args.target_gb} GB)"
    )
    print(f"Manifest: {manifest}")
    print("Output directory structure: out/<source>/<year>/<file>.parquet")
    if args.dry_run:
        print(
            "DRY-RUN: no files were downloaded. Remove --dry-run to download for real."
        )


def download_data(
    data_dir: str,
    start_month: str | None = None,
    target_gb: float = 10.0,
    sources: list | None = None,
    cooldown_min: float = 3.0,
    timeout: int = 60,
) -> bool:
    """
    Wrapper function to download NYC taxi data programmatically

    Args:
        data_dir: Directory to save data
        start_month: Start month in YYYY-MM format (default: current month)
        target_gb: Target size in GB
        sources: List of sources (yellow, green)
        cooldown_min: Cooldown time in minutes
        timeout: HTTP timeout in seconds

    Returns:
        bool: True if successful, False otherwise
    """
    try:
        import sys
        from pathlib import Path

        # Set up arguments
        if sources is None:
            sources = ["yellow", "green"]

        if start_month is None:
            from datetime import datetime

            now = datetime.now()
            start_month = f"{now.year}-{now.month:02d}"

        # Create data directory
        Path(data_dir).mkdir(parents=True, exist_ok=True)

        # Build command line arguments
        args = (
            ["--sources"]
            + sources
            + [
                "--target-gb",
                str(target_gb),
                "--out",
                data_dir,
                "--start",
                start_month,
                "--cooldown-min",
                str(cooldown_min),
                "--timeout",
                str(timeout),
            ]
        )

        # Save original sys.argv
        original_argv = sys.argv.copy()

        try:
            # Set new sys.argv for main()
            sys.argv = ["nyc_taxi_fetch.py"] + args

            # Call main function
            main()

            # Check if data was downloaded
            data_path = Path(data_dir)
            if data_path.exists():
                parquet_files = list(data_path.rglob("*.parquet"))
                if len(parquet_files) > 0:
                    return True

            return False

        finally:
            # Restore original sys.argv
            sys.argv = original_argv

    except Exception as e:
        print(f"Error in download_data: {e}")
        return False


if __name__ == "__main__":
    main()
