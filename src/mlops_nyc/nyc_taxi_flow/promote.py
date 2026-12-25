import argparse
import json
from pathlib import Path

import mlflow
import pandas as pd

import train as train_mod
from train import compute_baseline, evaluate, train_until
from utils import (
    FEAT_MAP,
    connect_duckdb,
    get_available_months,
    get_paths,
    load_config,
    load_model_spec,
    part,
    setup_mlflow,
)

MODEL_NAME = "nyc_taxi_demand"


def get_alias_version(client, model_name: str, alias: str) -> str | None:
    try:
        return client.get_model_version_by_alias(model_name, alias).version
    except Exception:
        return None


def parse_args():
    parser = argparse.ArgumentParser(description="Promote champion model for NYC taxi demand.")
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Run using development configuration settings from config.yaml.",
    )
    return parser.parse_args()


def resolve_features(champ_run: str) -> str:
    # Fallback for older cv_*.csv files that don't have a `features` column
    for key in sorted(FEAT_MAP.keys(), key=len, reverse=True):
        if champ_run.endswith(key):
            return key
    return "base"


def select_champion(eval_dir: Path):
    cv_files = sorted(eval_dir.glob("cv_*.csv"))
    assert cv_files, f"No CV result files found in {eval_dir}. Run train.py first."

    all_cv = (
        pd.concat([pd.read_csv(p) for p in cv_files], ignore_index=True)
        .drop_duplicates(subset=["run", "test_year"], keep="last")
    )
    summary = (
        all_cv.groupby(["run", "config"])[["wape", "rmse", "mae", "r2"]]
        .mean()
        .sort_values("wape")
    )
    champ_run, champ_config = summary.index[0]

    # Prefer explicit `candidate` and `features` columns from newer cv_*.csv files
    winner_rows = all_cv[all_cv["run"] == champ_run]
    if "candidate" in winner_rows.columns and winner_rows["candidate"].notna().any():
        champ_candidate = str(winner_rows["candidate"].dropna().iloc[-1])
    else:
        champ_candidate = str(champ_config)

    if "features" in winner_rows.columns and winner_rows["features"].notna().any():
        champ_features_key = str(winner_rows["features"].dropna().iloc[-1])
    else:
        champ_features_key = resolve_features(champ_run)

    print(
        f"Selected candidate from CV: {champ_run} "
        f"(candidate={champ_candidate}, features={champ_features_key}, "
        f"mean WAPE={summary.iloc[0]['wape']:.2f}%)"
    )
    return champ_run, champ_candidate, champ_features_key, summary


def promote_to_champion(client, model_name: str, new_version: str):
    current = get_alias_version(client, model_name, "champion")
    if current and current != new_version:
        client.set_registered_model_alias(model_name, "previous_champion", current)
    client.set_registered_model_alias(model_name, "champion", new_version)
    print(f"Promoted {model_name} v{new_version} -> @champion (previous: v{current})")


def rollback_champion(
    model_name: str | None = None, target_alias: str = "previous_champion"
) -> bool:
    cfg = load_config()
    resolved_name = model_name or setup_mlflow(cfg)
    client = mlflow.MlflowClient()
    target_ver = get_alias_version(client, resolved_name, target_alias)
    if not target_ver:
        print(f"No model found at @{target_alias}.")
        return False

    client.set_registered_model_alias(resolved_name, "champion", target_ver)
    print(f"Rolled back @champion to @{target_alias} (v{target_ver})")
    return True


def should_promote(
    client,
    model_name: str,
    candidate_version: str,
    candidate_wape: float,
    naive_15m_wape: float,
) -> bool:
    # Gate 1: Strict baseline gate
    if candidate_wape >= naive_15m_wape:
        reason = (
            f"Failed baseline gate: WAPE {candidate_wape:.2f}% "
            f">= naive_15m {naive_15m_wape:.2f}%"
        )
        print(f"REJECTED v{candidate_version} — {reason}")
        client.set_model_version_tag(model_name, candidate_version, "status", "rejected")
        client.set_model_version_tag(
            model_name, candidate_version, "rejection_reason", reason
        )
        return False

    # Gate 2: Champion gate (skip if no @champion exists yet)
    try:
        champ_mv = client.get_model_version_by_alias(model_name, "champion")
        champ_run = client.get_run(champ_mv.run_id)
        champ_wape = champ_run.data.metrics.get("holdout_wape")
    except Exception:
        champ_mv = None
        champ_wape = None

    if champ_mv is not None and champ_wape is not None and candidate_wape >= champ_wape:
        reason = (
            f"Failed champion gate: WAPE {candidate_wape:.2f}% "
            f">= @champion v{champ_mv.version} ({champ_wape:.2f}%)"
        )
        print(f"REJECTED v{candidate_version} — {reason}")
        client.set_model_version_tag(model_name, candidate_version, "status", "rejected")
        client.set_model_version_tag(
            model_name, candidate_version, "rejection_reason", reason
        )
        return False

    # Passed both gates
    if champ_mv is not None and champ_mv.version != candidate_version:
        client.set_registered_model_alias(
            model_name, "previous_champion", champ_mv.version
        )
    client.set_registered_model_alias(model_name, "champion", candidate_version)
    client.set_model_version_tag(model_name, candidate_version, "status", "promoted")
    print(f"PROMOTED v{candidate_version} -> @champion (WAPE {candidate_wape:.2f}%)")
    return True


def log_and_register_model(
    flavor: str,
    model,
    champ_run: str,
    holdout: dict,
    cfg: dict | None = None,
    spec: dict | None = None,
    model_name: str = MODEL_NAME,
) -> tuple[mlflow.MlflowClient, str]:
    with mlflow.start_run(run_name=f"candidate_{champ_run}"):
        if cfg is not None:
            mlflow.log_params({"dev": bool(cfg.get("dev", False))})
        if spec is not None:
            mlflow.log_dict(spec, "model_spec.json")
        mlflow.log_metrics({f"holdout_{k}": v for k, v in holdout.items()})
        log_fn = {
            "lgb": mlflow.lightgbm.log_model,
            "xgb": mlflow.xgboost.log_model,
            "cat": mlflow.catboost.log_model,
        }[flavor]
        model_info = log_fn(model, artifact_path="model", registered_model_name=model_name)

    client = mlflow.MlflowClient()
    version = getattr(model_info, "registered_model_version", None)
    if version is None:
        version = str(
            max(
                int(v.version)
                for v in client.search_model_versions(f"name='{model_name}'")
            )
        )

    client.set_registered_model_alias(model_name, "candidate", str(version))
    print(f"Tagged {model_name} v{version} -> alias 'candidate'")
    return client, str(version)


def extract_naive_15m_wape(baselines: dict) -> float:
    if "naive_15m" in baselines and "wape" in baselines["naive_15m"]:
        return float(baselines["naive_15m"]["wape"])
    for name, metrics_dict in baselines.items():
        if "15m" in name and "wape" in metrics_dict:
            return float(metrics_dict["wape"])
    first_metrics = next(iter(baselines.values()))
    return float(first_metrics["wape"])


def main():
    args = parse_args()
    cfg = load_config(dev=args.dev)
    p_cfg = cfg["pipeline"]
    train_mod.MAX_TRAIN_ROWS = p_cfg["max_train_rows"]
    train_mod.MAX_VALID_ROWS = p_cfg["max_valid_rows"]
    train_mod.NUM_ROUNDS = p_cfg["num_rounds"]
    train_mod.EARLY_STOP = p_cfg["early_stop"]
    train_mod.ES_MONTHS = p_cfg.get("es_months", train_mod.ES_MONTHS)
    train_mod.SEED = p_cfg["seed"]
    train_mod.LOG_EVERY = p_cfg.get("log_every", train_mod.LOG_EVERY)

    model_name = setup_mlflow(cfg)
    paths = get_paths(cfg)
    con = connect_duckdb(paths["TMP"])
    months = get_available_months(paths["FE"])
    fe_files = [part(paths["FE"], y, m) for y, m in months]
    years = sorted({y for y, _ in months})
    holdout_year = years[-1]
    data_start = pd.Timestamp(*months[0], 1)

    champ_run, champ_candidate, champ_features_key, _ = select_champion(paths["EVAL"])
    champ_feats = FEAT_MAP[champ_features_key]
    use_tuned = "_tuned_" in champ_run
    spec = load_model_spec(champ_candidate, cfg, paths["MODELS"], use_tuned=use_tuned)

    # Train on all pre-holdout years and evaluate once on holdout_year
    flavor, candidate_model, best_rounds = train_until(
        con, fe_files, paths["PFE"], data_start, holdout_year, champ_candidate, champ_feats, spec=spec
    )
    cand_metrics = evaluate(
        con, fe_files, paths["PFE"], months, flavor, candidate_model, champ_feats, holdout_year
    )
    baselines = compute_baseline(con, fe_files, paths["PFE"], months, holdout_year)
    naive_15m_wape = extract_naive_15m_wape(baselines)

    report = pd.DataFrame({
        champ_run: cand_metrics,
        **baselines,
    }).T
    report.to_csv(paths["EVAL"] / f"holdout_{holdout_year}.csv")
    print(f"\nHoldout ({holdout_year}) Report:\n", report)

    client, candidate_version = log_and_register_model(
        flavor=flavor,
        model=candidate_model,
        champ_run=champ_run,
        holdout=cand_metrics,
        cfg=cfg,
        spec=spec,
        model_name=model_name,
    )

    promoted = should_promote(
        client=client,
        model_name=model_name,
        candidate_version=candidate_version,
        candidate_wape=float(cand_metrics["wape"]),
        naive_15m_wape=naive_15m_wape,
    )
    if not promoted:
        return

    model_file = {
        "lgb": "champion_lgb.txt",
        "xgb": "champion_xgb.json",
        "cat": "champion_cat.cbm",
    }[flavor]
    model_path = paths["MODELS"] / model_file
    candidate_model.save_model(str(model_path))
    meta_path = paths["MODELS"] / "champion.json"
    meta = {
        "run": champ_run,
        "candidate": champ_candidate,
        "flavor": flavor,
        "features": champ_feats,
        "features_key": champ_features_key,
        "rounds": best_rounds,
        "trained_before": f"{holdout_year}-01-01",
        "model_file": model_path.name,
        "spec_source": spec.get("source"),
        "holdout": cand_metrics,
        "holdout_wape": float(cand_metrics["wape"]),
        "naive_15m_wape": float(naive_15m_wape),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved champion model to {model_path} and metadata to {meta_path}")


if __name__ == "__main__":
    main()
