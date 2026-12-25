import argparse
import contextlib
import gc
import json
import os
import sys
import time
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb

from utils import (
    BASE_FEATS,
    FEAT_MAP,
    NO_WEATHER_FEATS,
    PROPHET_FEATS,
    connect_duckdb,
    get_available_months,
    get_paths,
    load_config,
    load_data,
    load_model_spec,
    metrics,
    month_ranges,
    part,
    predict,
    save_model_spec,
    setup_mlflow,
    to_catboost_df,
)

# =====================================================================
# TRAINING HYPERPARAMETERS (overridden by config.yaml in main)
# =====================================================================
MAX_TRAIN_ROWS = 3_000_000
MAX_VALID_ROWS = 1_500_000
NUM_ROUNDS = 2000
EARLY_STOP = 100
ES_MONTHS = 2
SEED = 42
LOG_EVERY = 50
CONFIGS: dict[str, tuple[str, dict]] = {}


# =====================================================================
# HELPERS: BASELINES, LOGGING
# =====================================================================
def compute_baseline(con, fe_files, pfe_dir: Path, months, year: int):
    ys, last_slot, last_week = [], [], []
    for s, e in month_ranges(months, year):
        X, y = load_data(con, fe_files, pfe_dir, s, e, ["lag_1", "lag_672"])
        ys.append(y)
        last_slot.append(X[:, 0])
        last_week.append(X[:, 1])
    y = np.concatenate(ys)
    return {
        "naive_15m": metrics(y, np.concatenate(last_slot)),
        "naive_week": metrics(y, np.concatenate(last_week)),
    }


def xgb_kwargs(feats):
    return dict(
        feature_names=list(feats),
        enable_categorical=True,
        feature_types=["c" if f == "PULocationID" else "float" for f in feats],
    )


@contextlib.contextmanager
def suppress_cpp_stderr():
    sys.stderr.flush()
    devnull = os.open(os.devnull, os.O_WRONLY)
    old_stderr = os.dup(2)
    os.dup2(devnull, 2)
    try:
        yield
    finally:
        os.dup2(old_stderr, 2)
        os.close(devnull)
        os.close(old_stderr)


def safe_run(run_name: str, nested: bool = False):
    try:
        return mlflow.start_run(run_name=run_name, nested=nested)
    except Exception as e:
        print(f"   [Warning] Could not start MLflow run '{run_name}': {e}")
        return contextlib.nullcontext(None)


def status(msg: str):
    print(f"\r   {msg:<75}", end="", flush=True)


# =====================================================================
# MODEL FIT / EVALUATE
# =====================================================================
def fit(flavor, params, feats, X, y, rounds, valid=None, history=None, yr=""):
    history = [] if history is None else history
    if flavor == "lgb":
        dtr = lgb.Dataset(
            X, label=y, feature_name=list(feats), categorical_feature=[], params={"max_bin": params["max_bin"]}
        )
        if valid:
            def progress(env):
                step = env.iteration + 1
                if step % LOG_EVERY == 0 or step == rounds:
                    score = env.evaluation_result_list[0][2]
                    history.append((step, score))
                    status(f"[{yr}] Tuning rounds: {step:>4}/{rounds} | valid RMSE: {score:.4f}")
            kw = dict(
                valid_sets=[lgb.Dataset(valid[0], label=valid[1], reference=dtr)],
                callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False), progress],
            )
        else:
            def counter(env):
                step = env.iteration + 1
                if step % LOG_EVERY == 0 or step == rounds:
                    status(f"[{yr}] Refitting: {step:>4}/{rounds}")
            kw = dict(callbacks=[counter])
        with suppress_cpp_stderr():
            bst = lgb.train(params, dtr, rounds, **kw)
        return bst, (bst.best_iteration if valid else rounds)

    if flavor == "cat":
        from catboost import CatBoostRegressor, Pool

        cat_cols = ["PULocationID"] if "PULocationID" in feats else []
        dtr = Pool(to_catboost_df(X, feats), label=y, cat_features=cat_cols)
        fit_kw = {}
        if valid:
            dva = Pool(to_catboost_df(valid[0], feats), label=valid[1], cat_features=cat_cols)
            fit_kw["eval_set"] = dva
            fit_kw["early_stopping_rounds"] = EARLY_STOP
        status(f"[{yr}] Fitting CatBoost ({rounds} max rounds)...")
        model = CatBoostRegressor(**params, iterations=rounds, allow_writing_files=False)
        model.fit(dtr, **fit_kw)
        best = (model.get_best_iteration() + 1) if valid else rounds
        return model, best

    dtr = xgb.QuantileDMatrix(X, label=y, max_bin=params["max_bin"], **xgb_kwargs(feats))
    kw = {}
    if valid:
        dva = xgb.QuantileDMatrix(valid[0], label=valid[1], ref=dtr, **xgb_kwargs(feats))

        class XgbProgress(xgb.callback.TrainingCallback):
            def after_iteration(self, model, epoch, evals_log):
                step = epoch + 1
                if step % LOG_EVERY == 0 or step == rounds:
                    score = evals_log["valid"]["rmse"][-1]
                    history.append((step, score))
                    status(f"[{yr}] Tuning rounds: {step:>4}/{rounds} | valid RMSE: {score:.4f}")
                return False

        kw = dict(
            evals=[(dva, "valid")],
            early_stopping_rounds=EARLY_STOP,
            verbose_eval=False,
            callbacks=[XgbProgress()],
        )
    bst = xgb.train(params, dtr, rounds, **kw)
    return bst, (bst.best_iteration + 1 if valid else rounds)


def train_until(
    con, fe_files, pfe_dir: Path, data_start, test_year: int, config_name: str, feats, history=None, spec: dict | None = None
):
    if spec is not None:
        flavor, params = spec["flavor"], spec["params"]
    else:
        flavor, params = CONFIGS[config_name]
    cutoff = pd.Timestamp(test_year, 1, 1)
    es_start = cutoff - pd.DateOffset(months=ES_MONTHS)

    status(f"[{test_year}] Loading train & validation splits...")
    X, y = load_data(con, fe_files, pfe_dir, data_start, es_start, feats, MAX_TRAIN_ROWS, test_year, seed=SEED)
    valid = load_data(con, fe_files, pfe_dir, es_start, cutoff, feats, MAX_VALID_ROWS, test_year, seed=SEED)
    _, best = fit(flavor, params, feats, X, y, NUM_ROUNDS, valid, history, yr=test_year)
    del X, y, valid
    gc.collect()

    status(f"[{test_year}] Loading full dataset for {best}-round refit...")
    X, y = load_data(con, fe_files, pfe_dir, data_start, cutoff, feats, MAX_TRAIN_ROWS, test_year, seed=SEED)
    bst, _ = fit(flavor, params, feats, X, y, best, yr=test_year)
    del X, y
    gc.collect()
    return flavor, bst, best


def evaluate(con, fe_files, pfe_dir: Path, months, flavor, bst, feats, year: int):
    ys, ps = [], []
    ranges = list(month_ranges(months, year))
    for idx, (s, e) in enumerate(ranges, 1):
        status(f"[{year}] Evaluating month {idx:>2}/{len(ranges)} ({s.strftime('%Y-%m')})...")
        X, y = load_data(con, fe_files, pfe_dir, s, e, feats, fold=year, seed=SEED)
        ys.append(y)
        ps.append(predict(flavor, bst, feats, X))
    status(f"[{year}] Computing metrics...")
    return metrics(np.concatenate(ys), np.concatenate(ps))


def cross_validate(
    con, fe_files, pfe_dir: Path, eval_dir: Path, months, data_start, cv_years,
    run_name: str, candidate: str, features_key: str, spec: dict,
):
    flavor, params = spec["flavor"], spec["params"]
    feats = FEAT_MAP[features_key]
    rows = []
    print(f"\n▶ {run_name}  (flavor={flavor}, features={features_key}, source={spec.get('source', 'config')})")
    with safe_run(run_name=run_name) as parent:
        if parent:
            try:
                mlflow.set_tags({"stage": "cv", "library": flavor, "candidate": candidate, "features": features_key})
                mlflow.log_params({
                    **params, "candidate": candidate, "features": features_key,
                    "n_features": len(feats), "max_train_rows": MAX_TRAIN_ROWS, "max_rounds": NUM_ROUNDS,
                })
            except Exception as e:
                print(f"   [Warning] Parent MLflow logging skipped: {e}")

        for yr in cv_years:
            with safe_run(run_name=f"{run_name}_{yr}", nested=True) as child:
                t0, history = time.time(), []
                flavor, bst, best = train_until(
                    con, fe_files, pfe_dir, data_start, yr, candidate, feats, history, spec=spec
                )
                res = evaluate(con, fe_files, pfe_dir, months, flavor, bst, feats, yr)
                minutes = (time.time() - t0) / 60
                rows.append({
                    "run": run_name,
                    "config": candidate,
                    "candidate": candidate,
                    "features": features_key,
                    "test_year": yr,
                    "rounds": best,
                    **res,
                })

                if child:
                    try:
                        now = int(time.time() * 1000)
                        curve = [mlflow.entities.Metric("valid_rmse", float(v), now, i) for i, v in history]
                        if curve:
                            mlflow.MlflowClient().log_batch(child.info.run_id, metrics=curve)
                        mlflow.log_params({"test_year": yr, "best_rounds": best})
                        mlflow.log_metrics({**res, "minutes": minutes})
                    except Exception as e:
                        print(f"   [Warning] MLflow logging skipped for {yr}: {e}")

            note = "  (hit round limit)" if best >= 0.98 * NUM_ROUNDS else ""
            print(f"\r   {yr}: WAPE {res['wape']:.2f}% | RMSE {res['rmse']:.3f} | R² {res['r2']:.3f} | "
                  f"{best} rounds | {minutes:.1f} min{note}")
            del bst
            gc.collect()

        df = pd.DataFrame(rows)
        out_csv = eval_dir / f"cv_{run_name}.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)
        if parent:
            try:
                mlflow.log_metrics({f"{k}_mean": float(df[k].mean()) for k in ["wape", "rmse", "mae", "r2"]})
                mlflow.log_artifact(str(out_csv))
            except Exception as e:
                print(f"   [Warning] Final MLflow artifact skipped: {e}")
    return df


# =====================================================================
# OPTUNA TUNING (UNIFIED SINGLE-JSON SPEC OUTPUT + MLFLOW ARTIFACT)
# =====================================================================
def tune_candidate(
    con, fe_files, pfe_dir: Path, models_dir: Path, data_start, tune_year: int,
    candidate: str, base_spec: dict, features_key: str, n_trials: int = 15,
) -> dict:
    import optuna
    from optuna.samplers import TPESampler

    flavor = base_spec["flavor"]
    base_params = dict(base_spec["params"])
    feats = FEAT_MAP[features_key]
    cutoff = pd.Timestamp(tune_year, 1, 1)
    es_start = cutoff - pd.DateOffset(months=ES_MONTHS)
    tune_rounds = min(NUM_ROUNDS, 1200)

    print(f"\nOptuna tuning '{candidate}' ({flavor}, features={features_key}) on {tune_year} "
          f"(rounds={tune_rounds}, trials={n_trials})...")
    X_tr, y_tr = load_data(con, fe_files, pfe_dir, data_start, es_start, feats, MAX_TRAIN_ROWS, tune_year, seed=SEED)
    X_va, y_va = load_data(con, fe_files, pfe_dir, es_start, cutoff, feats, MAX_VALID_ROWS, tune_year, seed=SEED)

    if flavor == "xgb":
        dtr = xgb.QuantileDMatrix(X_tr, label=y_tr, max_bin=256, **xgb_kwargs(feats))
        dva = xgb.QuantileDMatrix(X_va, label=y_va, ref=dtr, **xgb_kwargs(feats))
        del X_tr, y_tr
        gc.collect()

        def objective(trial):
            params = dict(
                objective=base_params.get("objective", "reg:tweedie"),
                device=base_params.get("device", "cuda"),
                tree_method=base_params.get("tree_method", "hist"),
                eval_metric=base_params.get("eval_metric", "rmse"),
                seed=SEED,
                max_bin=256,
                max_depth=trial.suggest_int("max_depth", 6, 10),
                min_child_weight=trial.suggest_float("min_child_weight", 1.0, 30.0, log=True),
                subsample=trial.suggest_float("subsample", 0.65, 0.95),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.60, 0.95),
                reg_lambda=trial.suggest_float("reg_lambda", 0.2, 15.0, log=True),
                reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
                learning_rate=trial.suggest_float("learning_rate", 0.02, 0.06, log=True),
            )
            if "tweedie" in params["objective"]:
                params["tweedie_variance_power"] = trial.suggest_float("tweedie_variance_power", 1.15, 1.65)
            bst = xgb.train(
                params, dtr, num_boost_round=tune_rounds,
                evals=[(dva, "valid")], early_stopping_rounds=EARLY_STOP, verbose_eval=False,
            )
            score = metrics(y_va, np.clip(bst.predict(dva), 0, None))["wape"]
            del bst
            gc.collect()
            return score

        study = optuna.create_study(direction="minimize", sampler=TPESampler(seed=SEED))
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        del dtr, dva, X_va, y_va
        gc.collect()

        raw_best = dict(study.best_params)
        best_params = dict(
            objective=base_params.get("objective", "reg:tweedie"),
            device=base_params.get("device", "cuda"),
            tree_method=base_params.get("tree_method", "hist"),
            eval_metric=base_params.get("eval_metric", "rmse"),
            max_bin=256,
            seed=SEED,
            **raw_best,
        )

    elif flavor == "cat":
        from catboost import CatBoostRegressor, Pool

        is_tweedie = str(base_params.get("loss_function", "")).lower().startswith("tweedie")
        cat_cols = ["PULocationID"] if "PULocationID" in feats else []
        dtr = Pool(to_catboost_df(X_tr, feats), label=y_tr, cat_features=cat_cols)
        dva = Pool(to_catboost_df(X_va, feats), label=y_va, cat_features=cat_cols)
        del X_tr, y_tr, X_va
        gc.collect()

        def objective(trial):
            loss_fn = (
                f"Tweedie:variance_power={trial.suggest_float('variance_power', 1.15, 1.65):.4f}"
                if is_tweedie
                else "Poisson"
            )
            params = dict(
                loss_function=loss_fn,
                eval_metric=base_params.get("eval_metric", "RMSE"),
                task_type=base_params.get("task_type", "GPU"),
                random_seed=SEED,
                verbose=0,
                depth=trial.suggest_int("depth", 6, 10),
                learning_rate=trial.suggest_float("learning_rate", 0.02, 0.08, log=True),
                l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 15.0, log=True),
            )
            model = CatBoostRegressor(**params, iterations=tune_rounds, allow_writing_files=False)
            model.fit(dtr, eval_set=dva, early_stopping_rounds=EARLY_STOP)
            score = metrics(y_va, np.clip(model.predict(dva), 0, None))["wape"]
            del model
            gc.collect()
            return score

        study = optuna.create_study(direction="minimize", sampler=TPESampler(seed=SEED))
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        del dtr, dva, y_va
        gc.collect()

        raw_best = dict(study.best_params)
        loss_fn = f"Tweedie:variance_power={raw_best['variance_power']:.4f}" if is_tweedie else "Poisson"
        best_params = dict(
            loss_function=loss_fn,
            eval_metric=base_params.get("eval_metric", "RMSE"),
            task_type=base_params.get("task_type", "GPU"),
            random_seed=SEED,
            verbose=0,
            depth=raw_best["depth"],
            learning_rate=raw_best["learning_rate"],
            l2_leaf_reg=raw_best["l2_leaf_reg"],
        )

    else:
        raise NotImplementedError(f"Optuna tuning is currently supported for 'xgb' and 'cat', not '{flavor}'.")

    spec_path = save_model_spec(
        models_dir=models_dir,
        candidate=candidate,
        flavor=flavor,
        features=features_key,
        params=best_params,
        optuna_raw_params=raw_best,
        tune_year=tune_year,
        best_valid_wape=study.best_value,
    )
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    spec["source"] = str(spec_path)

    with safe_run(run_name=f"optuna_{candidate}") as run:
        if run:
            try:
                mlflow.set_tags({"stage": "optuna", "candidate": candidate, "library": flavor, "features": features_key})
                mlflow.log_metric("best_valid_wape", float(study.best_value))
                mlflow.log_params({**raw_best, "n_trials": n_trials, "tune_year": tune_year})
                mlflow.log_dict(spec, "tuned_spec.json")
            except Exception as e:
                print(f"   [Warning] MLflow Optuna logging skipped: {e}")

    print(f"Best valid WAPE on {tune_year} ({candidate}): {study.best_value:.3f}%")
    return spec


def main():
    global CONFIGS, MAX_TRAIN_ROWS, MAX_VALID_ROWS, NUM_ROUNDS, EARLY_STOP, ES_MONTHS, SEED, LOG_EVERY

    parser = argparse.ArgumentParser(description="Train, tune & cross-validate NYC Taxi models")
    parser.add_argument("--candidate", type=str, default=None, help="Candidate key in config.yaml")
    parser.add_argument("--features", choices=list(FEAT_MAP.keys()), default=None, help="Override feature set key")
    parser.add_argument("--tune", action="store_true", help="Run Optuna tuning for --candidate and save tuned/<candidate>.json")
    parser.add_argument("--trials", type=int, default=None, help="Optuna trial count (defaults to config)")
    parser.add_argument("--no-tuned", action="store_true", help="Ignore tuned/<candidate>.json and use base config.yaml params")
    parser.add_argument("--run-all", action="store_true", help="Run all candidates defined in config.yaml")
    parser.add_argument("--dev", action="store_true", help="Fast smoke test using dev_override")
    args = parser.parse_args()

    cfg = load_config(dev=args.dev)
    p_cfg = cfg["pipeline"]
    MAX_TRAIN_ROWS = p_cfg["max_train_rows"]
    MAX_VALID_ROWS = p_cfg["max_valid_rows"]
    NUM_ROUNDS = p_cfg["num_rounds"]
    EARLY_STOP = p_cfg["early_stop"]
    ES_MONTHS = p_cfg.get("es_months", ES_MONTHS)
    SEED = p_cfg["seed"]
    LOG_EVERY = p_cfg.get("log_every", LOG_EVERY)
    CONFIGS = {k: (v["flavor"], v["params"]) for k, v in cfg["candidates"].items()}

    paths = get_paths(cfg)
    setup_mlflow(cfg)
    con = connect_duckdb(paths["TMP"])
    months = get_available_months(paths["FE"])
    fe_files = [part(paths["FE"], y, m) for y, m in months]
    years = sorted({y for y, _ in months})
    assert len(years) >= 3, f"Need at least 3 years (train, CV test, holdout); found {years}"
    cv_years = years[1:-1]
    data_start = pd.Timestamp(*months[0], 1)
    n_trials = args.trials if args.trials is not None else p_cfg.get("trials", 15)

    print(f"CV test years: {cv_years} | holdout: {years[-1]}")

    # 1. Tune a single candidate (defaults to pipeline.default_candidate)
    if args.tune:
        candidate = args.candidate or p_cfg["default_candidate"]
        base_spec = load_model_spec(candidate, cfg, paths["MODELS"], use_tuned=False)
        features_key = args.features or base_spec["features"]
        tuned_spec = tune_candidate(
            con, fe_files, paths["PFE"], paths["MODELS"], data_start, cv_years[-1],
            candidate, base_spec, features_key, n_trials,
        )
        cross_validate(
            con, fe_files, paths["PFE"], paths["EVAL"], months, data_start, cv_years,
            f"{candidate}_tuned_{features_key}", candidate, features_key, tuned_spec,
        )
        return

    # 2. Train/CV a single candidate (auto-loads tuned/<candidate>.json if present)
    if args.candidate:
        spec = load_model_spec(args.candidate, cfg, paths["MODELS"], use_tuned=not args.no_tuned)
        features_key = args.features or spec["features"]
        tag = "_tuned" if spec.get("source", "").endswith(".json") else ""
        run_name = f"{args.candidate}{tag}_{features_key}"
        cross_validate(
            con, fe_files, paths["PFE"], paths["EVAL"],
            months, data_start, cv_years, run_name, args.candidate, features_key, spec,
        )
        return

    # 3. Baselines
    base_rows = [
        {"model": k, "test_year": yr, **v}
        for yr in cv_years
        for k, v in compute_baseline(con, fe_files, paths["PFE"], months, yr).items()
    ]
    print("\nNaive Baselines (CV Mean):")
    print(pd.DataFrame(base_rows).groupby("model").mean(numeric_only=True))

    if args.run_all:
        for candidate in cfg["candidates"]:
            spec = load_model_spec(candidate, cfg, paths["MODELS"], use_tuned=not args.no_tuned)
            features_key = args.features or spec["features"]
            tag = "_tuned" if spec.get("source", "").endswith(".json") else ""
            cross_validate(
                con, fe_files, paths["PFE"], paths["EVAL"], months, data_start, cv_years,
                f"{candidate}{tag}_{features_key}", candidate, features_key, spec,
            )


if __name__ == "__main__":
    main()
