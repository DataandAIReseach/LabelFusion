"""All models in the low-data regimes 10, 20, ..., 100 % of the synthetic dataset, with 5-fold cross-validation.

Data: by default the synthetic BASELINE dataset, data/articles_all_commodities_baseline_seed7_n5000_<time>.json (5000 texts,
dataset_scripts/article_creation.ipynb). --datasets also takes struct_/var_/rho_ low/medium/high (data/articles/jsons) or all.

EVALUATION: per dataset a stratified 5-fold cross-validation (--cv-folds; stratified by label, identical texts stay in one
fold). Every fold is the test set once; the training regimes 10, 20, ..., 100 % are stratified, nested subsets of the other
folds. --seeds seeds folds and regimes (default one: 5768; several = repeated cross-validation).

Models (training and hyperparameters of testing/predict_all_full_model.py):
  llm                  GPT-5 nano alone, zero-shot (the same in every regime)
  logreg / xgboost     TF-IDF baselines
  roberta_mlp          roberta-large + MLP head, trained together (the LLM input is zeroed)
  fusion_mlp           the same + the LLM label as one-hot (LabelFusion)
  fusion_ts_mlp        the same + the time series embedding (frozen TimesFM, mean over the series)   (not with --no-ts)
  fusion_ts_cross_mlp  the same, but a trainable CrossTSTransformer over the series embeddings        (not with --no-ts/--no-ts-cross)

LLM labels: no LLM is called. They are read from the zero-shot caches in outputs/llm_cache/
(predict_all_train_<llm>_zero_shot_<json name>/, written by predict_all_full_model.py --make-llm-labels).

Time series: every dataset gets ITS OWN daily series, data/stock_prices/full_series/full_<dataset>.csv (inflation_price,
unemployment_price): the last --ts-window days up to the date of the text. The TimesFM embeddings are cached per file
CONTENT, so regenerated series are embedded again. A finished fold, however, is skipped -- after regenerating data use
--no-resume or --out-tag.

Writes to outputs/predict_tdw_low_data_regimes/ (<name> = <dataset>-cv5-<seed>; <cfg> = _finetuned if roberta learns, then _<--out-tag>)
    folds/<name><cfg>_fold<k>_{scores,predictions}.csv   written after each fold (finished folds are skipped on a rerun)
    <name><cfg>_regime_{scores,predictions}.csv          all folds of the dataset
    summary_cv5<cfg>.csv   per dataset, regime, model and text group: mean / std over the folds (and seeds) of accuracy,
                           macro-F1 and weighted-F1. Text groups: all, clean, filler, flipped, IN, OUT (windows of data_gen.ipynb)

    python testing/predict_tdw_low_data_regimes.py                                  # baseline, 10 ... 100 %, 5 folds
    python testing/predict_tdw_low_data_regimes.py --datasets all                   # baseline + the 9 struct / var / rho sets
    python testing/predict_tdw_low_data_regimes.py --percents 10 50 100 --roberta-model roberta-base   # quick look
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

# predict_all_full_model.py (models, training, embeddings, time series, LLM caches) lives in testing/ or testing/old/.
# It derives the project root from its own folder, so from testing/old/ its paths are set right here.
_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(_ROOT / "testing"), str(_ROOT / "testing" / "old"), str(_ROOT / "dataset_scripts"), str(_ROOT)]
import predict_all_full_model as fm  # noqa: E402

fm.REPO_ROOT = _ROOT
fm.DATA_DIR = _ROOT / "data"
fm.JSONS_DIR = fm.DATA_DIR / "articles" / "jsons"
fm.FULL_SERIES_DIR = fm.DATA_DIR / "stock_prices" / "full_series"
fm.LLM_CACHE_DIR = _ROOT / "outputs" / "llm_cache"
fm.OUT_DIR = _ROOT / "outputs" / "predict_all_full_model"      # embedding caches

OUT_DIR = fm.REPO_ROOT / "outputs" / "predict_tdw_low_data_regimes"
DATASETS = ["baseline"] + [f"{k}_{l}" for k in ("struct", "var", "rho") for l in ("low", "medium", "high")]
DEFAULT_SEED = 5768                      # fold assignment and regimes
TEXT, LABELS, LABEL_MAP = fm.TEXT, fm.LABELS, fm.json_dataset.LABEL_MAP
MODELS = fm.MODELS


def json_path(dataset: str) -> Path:
    if dataset == "baseline":                                        # in data/, with a time stamp: the newest one
        files = sorted(p for p in fm.DATA_DIR.glob("articles_all_commodities_baseline_*.json")
                       if not p.name.endswith("_failures.json"))
        return files[-1] if files else fm.DATA_DIR / "articles_all_commodities_baseline_<time>.json"
    return fm.JSONS_DIR / f"articles_inflation_unemployment_{dataset}_seed7_n5000.json"


# ---- training and scoring one regime ------------------------------------------------------------------------------------

def prepare(table: pd.DataFrame, args) -> dict:
    """Everything computed once per table: tokens or frozen embeddings, and the time series embeddings."""
    if args.finetune_roberta:
        enc, emb = fm.tokenize(table, args), None
    else:
        enc, emb = None, fm.embeddings(table, args)
    ts_series = fm.ts_embeddings(table, args) if args.ts else None       # (texts, series, 1280), frozen TimesFM
    return {"enc": enc, "emb": emb, "ts_series": ts_series, "ts": ts_series.mean(axis=1) if args.ts else None}


def model_names(args) -> tuple:
    use_cross = args.ts and args.ts_cross
    return MODELS + ((fm.TS_MODEL_NAME,) if args.ts else ()) + ((fm.TS_CROSS_MODEL_NAME,) if use_cross else ())


def train_all(table: pd.DataFrame, data: dict, tr: np.ndarray, te: np.ndarray, llm: np.ndarray, percent: int, args) -> dict:
    """Train every model on the rows tr and predict the rows te. llm = the LLM label of every row of the table."""
    y = table["label"].to_numpy()
    enc, emb = data["enc"], data["emb"]
    llm_1h, zeros = fm.onehot(llm), np.zeros((len(table), len(LABELS)), dtype=np.float32)
    preds = {"llm": llm[te]}
    texts_tr, texts_te = table[TEXT].iloc[tr], table[TEXT].iloc[te]
    preds["logreg"] = Pipeline([("tfidf", TfidfVectorizer()), ("lr", LogisticRegression(max_iter=1000))]).fit(
        texts_tr, y[tr]).predict(texts_te)
    preds["xgboost"] = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("xgb", XGBClassifier(objective="multi:softprob", num_class=len(LABELS), eval_metric="mlogloss",
                              random_state=args.seed, tree_method="hist", **fm.XGBOOST_PARAMS)),
    ]).fit(texts_tr, y[tr]).predict(texts_te)

    def fit_predict(llm_input, ts_input=None):
        seed = args.seed + percent
        if args.finetune_roberta:
            return fm.train_predict_finetuned(enc, tr, te, llm_input, y, args, seed, ts=ts_input)
        return fm.train_predict_mlp(emb[tr], llm_input[tr], y[tr], emb[te], llm_input[te], args, seed=seed,
                                    ts_tr=ts_input[tr] if ts_input is not None else None,
                                    ts_te=ts_input[te] if ts_input is not None else None)

    preds["roberta_mlp"] = fit_predict(zeros)
    preds["fusion_mlp"] = fit_predict(llm_1h)
    if args.ts:
        preds[fm.TS_MODEL_NAME] = fit_predict(llm_1h, data["ts"])
    if args.ts and args.ts_cross:
        preds[fm.TS_CROSS_MODEL_NAME] = fit_predict(llm_1h, data["ts_series"])
    return preds


def text_groups(table: pd.DataFrame, te: np.ndarray) -> dict:
    t = table.iloc[te]
    return {"all": np.ones(len(te), bool),
            "clean": ~(t["filler"] | t["label_flipped"]).to_numpy(),
            "filler": t["filler"].to_numpy(),
            "flipped": t["label_flipped"].to_numpy(),
            "IN": (t["IN"] == 1).to_numpy(),             # inside a window of data_gen.ipynb (changed variance / rho)
            "OUT": (t["IN"] == 0).to_numpy()}


# ---- one dataset: cross-validation --------------------------------------------------------------------------------------

def fold_done(path: Path, percents: list[int]) -> bool:
    return path.exists() and set(percents) <= set(pd.read_csv(path)["train_percent"])


def run_cv(dataset: str, seed: int, args, cfg: str) -> None:
    k = args.cv_folds
    name = f"{dataset}-cv{k}-{seed}"
    path = json_path(dataset)
    table = fm.json_dataset.read_articles_json(path).reset_index(drop=True)
    y = table["label"].to_numpy()

    folder = fm.llm_cache_folder(args.llm_model, path.stem)
    cache = {**fm.other_llm_caches(args.llm_model, folder), **fm.read_llm_cache(folder)}     # read only
    if (missing := ~table[TEXT].isin(cache)).any():
        raise SystemExit(f"{int(missing.sum())} of {len(table)} texts of {path.name} have no LLM label in {folder} -- create "
                         f"them with: python testing/predict_all_full_model.py --json {path} --make-llm-labels (paid)")
    llm = table[TEXT].map(cache).to_numpy()

    folds = list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(table, y, groups=table[TEXT]))
    fold_dir = OUT_DIR / "folds"
    fold_dir.mkdir(parents=True, exist_ok=True)
    stem = lambda f: fold_dir / f"{name}{cfg}_fold{f}"                                        # noqa: E731
    todo = [f for f in range(1, k + 1)
            if not (args.resume and fold_done(Path(f"{stem(f)}_scores.csv"), args.percents))]
    print(f"{dataset}: {len(table)} texts ({int(table['IN'].sum())} IN), {k} folds, to run: {todo or 'none (all done before)'}")

    data = None
    if todo:
        if args.ts:
            args.ts_src = fm.ts_sources(path, args)                      # this dataset's own full series
            args.ts_series = [n for n, _, _ in args.ts_src]
            digest = hashlib.md5(b"".join(p.read_bytes() for _, p, _ in args.ts_src)).hexdigest()[:10]
            print("time series: " + ", ".join(f"{n} ({p.name})" for n, p, _ in args.ts_src))
        else:
            digest = "no_ts"
        fm.OUT_DIR = OUT_DIR / "cache" / digest      # fm caches embeddings by names and dates only, not by series content
        data = prepare(table, args)
    models = model_names(args)

    for fold in todo:
        train_idx, te = folds[fold - 1]
        score_rows, prediction_rows = [], []
        groups = text_groups(table, te)
        print(f" fold {fold}/{k}: {len(train_idx)} training, {len(te)} test texts")
        for percent in args.percents:
            tr = fm.stratified_regime_indices(train_idx, y, percent, seed)
            t0 = time.time()
            preds = train_all(table, data, tr, te, llm, percent, args)
            info = {"dataset": dataset, "seed": seed, "fold": fold,
                    "train_percent": percent, "train_texts": len(tr)}
            for model in models:
                for group, mask in groups.items():
                    if mask.any():
                        score_rows.append({**info, "model": model, "texts": group, "test_texts": int(mask.sum()),
                                           **fm.scores(y[te][mask], preds[model][mask])})
                for row, idx in enumerate(te):
                    prediction_rows.append({"fold": fold, "train_percent": percent, "model": model,
                                            "obs_id": table["obs_id"].iloc[idx], TEXT: table[TEXT].iloc[idx],
                                            "date": table["date"].iloc[idx], "IN": table["IN"].iloc[idx], "label": y[idx],
                                            "true": LABEL_MAP[y[idx]], "prediction": LABEL_MAP[preds[model][row]]})
            print(f"  {percent:3d}% ({len(tr)} texts, {time.time() - t0:.0f}s): " +
                  "  ".join(f"{m} {fm.scores(y[te], preds[m])['f1_macro']:.3f}" for m in models))
            gc.collect()
        pd.DataFrame(prediction_rows).to_csv(f"{stem(fold)}_predictions.csv", index=False)
        pd.DataFrame(score_rows).to_csv(f"{stem(fold)}_scores.csv", index=False)     # last: marks the fold as done

    for kind_ in ("scores", "predictions"):
        pd.concat([pd.read_csv(f"{stem(f)}_{kind_}.csv") for f in range(1, k + 1)], ignore_index=True).to_csv(
            OUT_DIR / f"{name}{cfg}_regime_{kind_}.csv", index=False)
    print(f"  saved: {name}{cfg}_regime_{{predictions,scores}}.csv")


def write_summary(cfg: str, k: int) -> None:
    """Mean / std over folds (and seeds) of every finished dataset of this configuration."""
    own = re.compile(rf"(baseline|(var|rho|struct)_(low|medium|high))-cv{k}-\d+{re.escape(cfg)}_regime_scores\.csv")
    files = sorted(f for f in OUT_DIR.glob("*_regime_scores.csv") if own.fullmatch(f.name))
    if not files:
        return
    scores = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    summary = (scores.groupby(["dataset", "train_percent", "model", "texts"], sort=False)
               .agg(runs=("f1_macro", "size"), train_texts=("train_texts", "mean"),
                    f1_macro=("f1_macro", "mean"), f1_macro_std=("f1_macro", "std"),
                    f1_weighted=("f1_weighted", "mean"), f1_weighted_std=("f1_weighted", "std"),
                    accuracy=("accuracy", "mean"), accuracy_std=("accuracy", "std"))
               .reset_index())
    out = OUT_DIR / f"summary_cv{k}{cfg}.csv"
    summary.to_csv(out, index=False)
    print(f"\nSaved: {out} ({len(files)} files)")
    table = summary[summary["texts"] == "all"].copy()
    table["f1"] = table["f1_macro"].map("{:.3f}".format) + " +- " + table["f1_macro_std"].map("{:.3f}".format)
    print("=== macro-F1 on all test texts, mean +- std over the folds ===")
    print(table.pivot(index=["dataset", "train_percent"], columns="model", values="f1").to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--datasets", nargs="+", default=["baseline"], choices=DATASETS + ["all"],
                        help="synthetic datasets (default: baseline; all = baseline + struct / var / rho at all levels)")
    parser.add_argument("--cv-folds", type=int, default=5, help="stratified k-fold cross-validation (default: 5)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[DEFAULT_SEED],
                        help="seeds of folds and regimes (default: 5768; several = repeated cross-validation)")
    parser.add_argument("--percents", type=int, nargs="+", default=list(range(10, 101, 10)),
                        help="training regimes in percent of the training folds (default: 10 20 ... 100)")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True,
                        help="skip finished folds (--no-resume: run them again)")
    parser.add_argument("--out-tag", help="suffix of the output file names (so a variant run does not overwrite the main one)")
    parser.add_argument("--llm-model", default="gpt-5-nano", help="LLM name in the cache folder names")
    parser.add_argument("--seed", type=int, default=42, help="training seed (each regime uses seed + percent)")
    parser.add_argument("--roberta-model", default="roberta-large")
    parser.add_argument("--max-length", type=int, default=128, help="tokens per text for the encoder")
    parser.add_argument("--finetune-roberta", action=argparse.BooleanOptionalAction, default=True,
                        help="roberta-large learns together with the MLP head (default); --no-finetune-roberta: frozen embeddings")
    parser.add_argument("--roberta-lr", type=float, default=1e-5)
    parser.add_argument("--ft-batch-size", type=int, default=16)
    parser.add_argument("--ft-max-epochs", type=int, default=10)
    parser.add_argument("--ft-patience", type=int, default=3)
    parser.add_argument("--ft-warmup", type=float, default=0.1)
    parser.add_argument("--ts", action=argparse.BooleanOptionalAction, default=True, help="the time series models")
    parser.add_argument("--ts-cross", action=argparse.BooleanOptionalAction, default=True,
                        help="also fusion_ts_cross_mlp (trainable CrossTSTransformer over the series)")
    parser.add_argument("--ts-dir", type=Path, help="folder with <series>.csv (Date,value) instead of each dataset's own series")
    parser.add_argument("--ts-series", nargs="+", default=None,
                        help="with --ts-dir: series = file names in --ts-dir")
    parser.add_argument("--ts-window", type=int, default=60, help="last N days of the series up to the text's date")
    parser.add_argument("--ts-early", choices=("first", "error"), default="first")
    parser.add_argument("--ts-model", default=fm.TS_MODEL)
    parser.add_argument("--cross-hidden", type=int, default=64)
    parser.add_argument("--cross-layers", type=int, default=1)
    parser.add_argument("--cross-heads", type=int, default=4)
    parser.add_argument("--proj-dim", type=int, default=0)
    parser.add_argument("--ts-proj-dim", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=15)
    args = parser.parse_args()
    if args.cross_hidden % args.cross_heads:
        parser.error("--cross-hidden must be divisible by --cross-heads")
    if bad := [p for p in args.percents if not 1 <= p <= 100]:
        parser.error(f"--percents must be between 1 and 100: {bad}")
    if args.cv_folds < 2:
        parser.error("--cv-folds must be at least 2")
    if args.ts_dir is not None:
        if not args.ts_series:
            parser.error("--ts-dir needs --ts-series")
        args.ts_dir = args.ts_dir.resolve()

    datasets = DATASETS if "all" in args.datasets else args.datasets
    runs = [(d, s) for d in datasets for s in args.seeds]
    if missing := sorted({str(json_path(d)) for d, _ in runs if not json_path(d).exists()}):
        raise SystemExit("not found:\n  " + "\n  ".join(missing))
    if args.ts:                                      # check every series file before the long runs start
        for d, _ in runs:
            fm.ts_sources(json_path(d), args)
    cfg = ("_finetuned" if args.finetune_roberta else "") + (f"_{args.out_tag}" if args.out_tag else "")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"{args.cv_folds}-fold cross-validation: {len(runs)} run(s), regimes {args.percents}, output {OUT_DIR}")
    for i, (dataset, seed) in enumerate(runs, 1):
        print(f"\n{'=' * 30} [{i}/{len(runs)}] {dataset}, seed {seed} {'=' * 30}")
        run_cv(dataset, seed, args, cfg)
        gc.collect()
    write_summary(cfg, args.cv_folds)


if __name__ == "__main__":
    main()
