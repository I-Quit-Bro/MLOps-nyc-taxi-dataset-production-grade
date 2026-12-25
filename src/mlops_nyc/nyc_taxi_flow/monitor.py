import argparse
import json
import sys

from dotenv import load_dotenv

load_dotenv()

from utils import get_paths, load_config


def check_health(year: int, dev: bool = False, cfg: dict | None = None) -> bool:
    """
    Return True (exit 0) if @champion is healthy on `year`, False (exit 1) if degraded.
    Reads the holdout evaluation metrics saved by promote.py.
    """
    if cfg is None:
        cfg = load_config(dev=dev)
    paths = get_paths(cfg)
    meta_path = paths["MODELS"] / "champion.json"

    if not meta_path.exists():
        print(f"No champion metadata found at {meta_path}")
        return False

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    cand_wape = meta.get("holdout_wape")
    if cand_wape is None:
        cand_wape = meta.get("holdout", {}).get("wape")
    if cand_wape is None:
        cand_wape = meta.get("metrics", {}).get("wape")

    naive_wape = meta.get("naive_15m_wape")

    print(f"[Monitor {year}] Champion WAPE: {cand_wape} | naive_15m WAPE: {naive_wape}")

    if cand_wape is not None and naive_wape is not None:
        healthy = float(cand_wape) < float(naive_wape)
    else:
        wape_threshold = float(cfg.get("monitor", {}).get("wape_alert_pct", 30.0))
        healthy = cand_wape is not None and float(cand_wape) < wape_threshold

    print(f"[Monitor {year}] Status: {'HEALTHY' if healthy else 'DEGRADED'}")
    return healthy


def main():
    parser = argparse.ArgumentParser(description="Monitor @champion model health")
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument(
        "--no-retrain", action="store_true", help="Passed by pipeline.py to avoid recursion"
    )
    args = parser.parse_args()

    cfg = load_config(dev=args.dev)
    healthy = check_health(year=args.year, dev=args.dev, cfg=cfg)
    sys.exit(0 if healthy else 1)


if __name__ == "__main__":
    main()
