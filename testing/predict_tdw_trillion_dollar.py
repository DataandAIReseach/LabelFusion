"""The full model of predict_all_full_model.py on the Trillion Dollar Words data, in the training regimes 10, 20, ..., 100 %.

Data (data/old, the FOMC sentences of Shah et al. 2023, "Trillion Dollar Words"):
    test   data/old/test_data_dated/lab-manual-<variant>-test-<seed>.xlsx                 always the FULL test file
    train  data/old/training_data_dated_low_data_regimes/lab-manual-<variant>-train-<seed>_<p>.csv
           (nested regimes of the training file, made by dataset_scripts/make_low_data_regimes.py: 10 % is part of 20 % ...)
    variants combine, split-combine, mm, mm-split, pc, pc-split, sp, sp-split; seeds 5768, 78516, 944601 (24 test files)

EVALUATION: stratified 5-fold cross-validation (--cv-folds 5, the default). For every variant the training file and the test
file are put together again (the whole labelled set of the variant; the three seeds hold the same sentences, only split
differently), and that set is cut into 5 folds (stratified by label, identical sentences stay in one fold). Every fold is the
test set once; the regime p is a stratified p % subset of the other 4 folds (nested: 10 % is part of 20 % ...). --seeds seeds
the fold assignment (default one: 5768; several = repeated cross-validation).
--cv-folds 0: the old fixed split instead -- train on the regime files of the training file, score on the full test file,
for every seed (default all 3).

In every fold / test file and regime p the models are trained on the regime and scored on the test part:
  llm                  GPT-5 nano alone (cross-validation: zero-shot; fixed split: 2 examples per 10 % from the regime)
  logreg               TF-IDF + logistic regression
  xgboost              TF-IDF + XGBoost (fixed configuration)
  roberta_mlp          roberta-large + MLP head, trained together (the LLM input is zeroed)
  fusion_mlp           the same + the LLM label as one-hot (LabelFusion)
  fusion_ts_mlp        the same + the time series embedding (frozen TimesFM, mean over the series)   (not with --no-ts)
  fusion_ts_cross_mlp  the same, but a trainable CrossTSTransformer over the series embeddings        (not with --no-ts/--no-ts-cross)
The models, their training (90 % of the regime, early stopping on the other 10 %) and all hyperparameters are those of
testing/predict_all_full_model.py (its functions are used, not copied). --no-finetune-roberta: frozen, cached embeddings.

LLM labels: no LLM is called. They are read from the caches of testing/old/predict_all_files_llm*.py in outputs/llm_cache/old:
    predict_all_train_gpt-5-nano_zero_shot/                      zero-shot labels of the sentences
    predict_all_test_gpt-5-nano_<k>_shot_<test file>_<p>/        few-shot labels of a test file for regime p (--cv-folds 0 only)
Cross-validation uses the ZERO-SHOT labels for training and test sentences: the few-shot caches took their examples from the
old training files, which contain sentences of the new test folds (leakage). So its llm score is the same in every regime.

Time series: EVERY daily series of data/TSs_macro (found from the spacing of the dates, so a daily file added later is
taken too; today DFF_real DGS10_real DGS2_real NASDAQCOM_real, the monthly CPI / UNRATE / ... files are left out), the last
--ts-window observations up to the sentence's date (the sentences are dated 1996-2022, all four series cover that). All of
them go into the CrossTSTransformer of fusion_ts_cross_mlp (one TimesFM embedding per series); fusion_ts_mlp averages them.
--ts-series picks other ones.

Writes to outputs/predict_tdw_trillion_dollar/ (<cfg> = _finetuned if roberta learns, then _<--out-tag>)
  cross-validation:
    folds/lab-manual-<variant>-cv5-<seed><cfg>_fold<k>_{scores,predictions}.csv   written after each fold
    lab-manual-<variant>-cv5-<seed><cfg>_regime_{scores,predictions}.csv          all folds of the variant
    summary_cv5<cfg>.csv             per variant, regime and model: mean / std over the folds (and seeds)
  fixed split (--cv-folds 0):
    <test file><cfg>_regime_{scores,predictions}.csv, summary<cfg>.csv (mean / std over the seeds)
Finished folds (fixed split: test files) are skipped, so an interrupted job just starts again (--no-resume repeats them).

    python testing/predict_tdw_trillion_dollar.py                                   # 5-fold CV, all 8 variants, 10 ... 100 %
    python testing/predict_tdw_trillion_dollar.py --seeds 5768 78516 944601         # 3 x repeated 5-fold CV
    python testing/predict_tdw_trillion_dollar.py --variants pc --percents 10 50 100 --roberta-model roberta-base   # quick look
    python testing/predict_tdw_trillion_dollar.py --cv-folds 0                      # the old fixed train / test split
"""

from __future__ import annotations

import argparse
import gc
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

REPO_ROOT = fm.REPO_ROOT
TEST_DIR = REPO_ROOT / "data" / "old" / "test_data_dated"
REGIME_DIR = REPO_ROOT / "data" / "old" / "training_data_dated_low_data_regimes"
LLM_CACHE_DIR = REPO_ROOT / "outputs" / "llm_cache" / "old"
OUT_DIR = REPO_ROOT / "outputs" / "predict_tdw_trillion_dollar"
TS_DIR = REPO_ROOT / "data" / "TSs_macro"
MAX_DAILY_GAP = 4   # days: a series counts as daily if its median gap between observations is at most this (monthly: ~30)


def daily_series(folder: Path) -> list[str]:
    """Every daily series in `folder` (<name>.csv with Date,value): today DFF_real, DGS10_real, DGS2_real, NASDAQCOM_real;
    the monthly ones (CPI, UNRATE, ...) are left out."""
    names = []
    for path in sorted(folder.glob("*.csv")):
        dates = pd.to_datetime(pd.read_csv(path, usecols=["Date"])["Date"]).sort_values()
        if len(dates) > 1 and dates.diff().dt.days.median() <= MAX_DAILY_GAP:
            names.append(path.stem)
    return names


VARIANTS = ["combine", "split-combine", "mm", "mm-split", "pc", "pc-split", "sp", "sp-split"]
SEEDS = [5768, 78516, 944601]
POOL_SEED = SEEDS[0]    # cross-validation: the split whose train + test files are pooled (all hold the same sentences)
SHOTS_PER_10_PERCENT = 2
TEXT, LABELS, LABEL_MAP = fm.TEXT, fm.LABELS, fm.json_dataset.LABEL_MAP
MODELS = fm.MODELS


# ---- data ---------------------------------------------------------------------------------------------------------------

def read_table(path: Path) -> pd.DataFrame:
    """sentence, label, the one-hot columns and the date (YYYY-MM-DD), plus `key`: (sentence, label, date, n-th
    occurrence), which finds a regime row in the 100 % file (not every file has an index column)."""
    raw = pd.read_excel(path) if path.suffix == ".xlsx" else pd.read_csv(path)
    df = pd.DataFrame({TEXT: raw[TEXT].astype(str), "label": raw["label"].astype(int),
                       "date": pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")})
    occurrence = df.groupby([TEXT, "label", "date"]).cumcount()
    df["key"] = list(zip(df[TEXT], df["label"], df["date"], occurrence))
    for label_id, name in LABEL_MAP.items():
        df[name] = (df["label"] == label_id).astype(int)
    return df


def regime_path(test_name: str, percent: int) -> Path:
    return REGIME_DIR / f"{test_name.replace('-test-', '-train-')}_{percent}.csv"


def llm_cache(folder: Path) -> dict[str, int]:
    if not folder.is_dir():
        raise SystemExit(f"LLM cache not found: {folder} (copy outputs/llm_cache/old to the cluster)")
    return fm.read_llm_cache(folder)


def lookup(texts: pd.Series, cache: dict[str, int], what: str) -> np.ndarray:
    missing = ~texts.isin(cache)
    if missing.any():
        raise SystemExit(f"{int(missing.sum())} of {len(texts)} sentences have no LLM label in {what}")
    return texts.map(cache).to_numpy()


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


def collect(table, te, preds, models, info: dict, score_rows: list, prediction_rows: list) -> None:
    y = table["label"].to_numpy()
    for model in models:
        score_rows.append({**info, "model": model, **fm.scores(y[te], preds[model])})
        for row, idx in enumerate(te):
            prediction_rows.append({**{k: info[k] for k in ("fold", "train_percent") if k in info}, "model": model,
                                    TEXT: table[TEXT].iloc[idx], "date": table["date"].iloc[idx], "label": y[idx],
                                    "true": LABEL_MAP[y[idx]], "prediction": LABEL_MAP[preds[model][row]]})


def report(table, te, preds, models) -> str:
    y = table["label"].to_numpy()
    return "  ".join(f"{m} {fm.scores(y[te], preds[m])['f1_macro']:.3f}" for m in models)


# ---- cross-validation ---------------------------------------------------------------------------------------------------

def fold_done(path: Path, percents: list[int]) -> bool:
    return path.exists() and set(percents) <= set(pd.read_csv(path)["train_percent"])


def run_cv(variant: str, seed: int, args, zero_shot: dict[str, int], cfg: str) -> None:
    k = args.cv_folds
    name = f"lab-manual-{variant}-cv{k}-{seed}"
    # the whole labelled set of the variant, in an order that does not depend on how the files were split
    table = pd.concat([read_table(regime_path(f"lab-manual-{variant}-test-{POOL_SEED}", 100)),
                       read_table(TEST_DIR / f"lab-manual-{variant}-test-{POOL_SEED}.xlsx")], ignore_index=True)
    table = table.sort_values([TEXT, "label", "date"], kind="stable").reset_index(drop=True)
    y = table["label"].to_numpy()
    llm = lookup(table[TEXT], zero_shot, "the zero-shot cache")
    folds = list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(table, y, groups=table[TEXT]))
    fold_dir = OUT_DIR / "folds"
    fold_dir.mkdir(parents=True, exist_ok=True)
    stem = lambda f: fold_dir / f"{name}{cfg}_fold{f}"                                        # noqa: E731
    todo = [f for f in range(1, k + 1)
            if not (args.resume and fold_done(Path(f"{stem(f)}_scores.csv"), args.percents))]
    print(f"{name}: {len(table)} sentences, {k} folds, to run: {todo or 'none (all done before)'}")
    data = prepare(table, args) if todo else None
    models = model_names(args)

    for fold in todo:
        train_idx, te = folds[fold - 1]
        score_rows, prediction_rows = [], []
        print(f" fold {fold}/{k}: {len(train_idx)} training, {len(te)} test sentences")
        for percent in args.percents:
            tr = fm.stratified_regime_indices(train_idx, y, percent, seed)
            t0 = time.time()
            preds = train_all(table, data, tr, te, llm, percent, args)
            collect(table, te, preds, models, {"variant": variant, "seed": seed, "fold": fold, "train_percent": percent,
                                               "train_texts": len(tr), "test_texts": len(te)}, score_rows, prediction_rows)
            print(f"  {percent:3d}% ({len(tr)} sentences, {time.time() - t0:.0f}s): {report(table, te, preds, models)}")
            gc.collect()
        pd.DataFrame(prediction_rows).to_csv(f"{stem(fold)}_predictions.csv", index=False)
        pd.DataFrame(score_rows).to_csv(f"{stem(fold)}_scores.csv", index=False)     # last: marks the fold as done

    for kind in ("scores", "predictions"):
        pd.concat([pd.read_csv(f"{stem(f)}_{kind}.csv") for f in range(1, k + 1)], ignore_index=True).to_csv(
            OUT_DIR / f"{name}{cfg}_regime_{kind}.csv", index=False)
    print(f"  saved: {name}{cfg}_regime_{{predictions,scores}}.csv")


# ---- fixed split: one test file (--cv-folds 0) --------------------------------------------------------------------------

def run_test_file(test_name: str, args, zero_shot: dict[str, int], cfg: str) -> None:
    test = read_table(TEST_DIR / f"{test_name}.xlsx")
    full_train = read_table(regime_path(test_name, 100))
    # one table for all regimes: the 100 % training file (every regime is part of it) followed by the test file, so the
    # tokens / embeddings and the time series embeddings are computed once per test file
    table = pd.concat([full_train, test], ignore_index=True)
    te = np.arange(len(full_train), len(table))
    position = {key: k for k, key in enumerate(full_train["key"])}
    print(f"{test_name}: {len(test)} test sentences, training file {len(full_train)} sentences "
          f"(dates {table['date'].min()} .. {table['date'].max()})")

    train_llm = lookup(full_train[TEXT], zero_shot, "the zero-shot cache")
    data = prepare(table, args)
    models = model_names(args)

    prediction_rows, score_rows = [], []
    for percent in args.percents:
        regime = read_table(regime_path(test_name, percent))
        try:
            tr = np.array([position[key] for key in regime["key"]])
        except KeyError as err:
            raise SystemExit(f"{regime_path(test_name, percent).name}: a sentence is not in the 100 % file ({err})")
        shots = SHOTS_PER_10_PERCENT * percent // 10
        cache_name = f"predict_all_test_{args.llm_model}_{shots}_shot_{test_name}_{percent}"
        test_llm = lookup(test[TEXT], llm_cache(LLM_CACHE_DIR / cache_name), cache_name)
        llm = np.concatenate([train_llm, test_llm])            # zero-shot for the training rows, regime's few-shot for the test
        t0 = time.time()
        preds = train_all(table, data, tr, te, llm, percent, args)
        collect(table, te, preds, models, {"test_file": test_name, "train_percent": percent, "train_texts": len(tr),
                                           "llm_shots": shots}, score_rows, prediction_rows)
        print(f"  {percent:3d}% ({len(tr)} sentences, {shots} shots, {time.time() - t0:.0f}s): {report(table, te, preds, models)}")

    pd.DataFrame(prediction_rows).to_csv(OUT_DIR / f"{test_name}{cfg}_regime_predictions.csv", index=False)
    pd.DataFrame(score_rows).to_csv(OUT_DIR / f"{test_name}{cfg}_regime_scores.csv", index=False)
    print(f"  saved: {test_name}{cfg}_regime_{{predictions,scores}}.csv")


def write_summary(cfg: str, cv_folds: int) -> None:
    """Mean / std of every finished file of this configuration: over folds and seeds (CV) or over the seeds (fixed split)."""
    part = rf"cv{cv_folds}" if cv_folds else "test"
    own = re.compile(rf"lab-manual-.+-{part}-\d+{re.escape(cfg)}_regime_scores\.csv")   # exactly this cfg, not e.g. _finetuned_<tag>
    files = sorted(f for f in OUT_DIR.glob("lab-manual-*_regime_scores.csv") if own.fullmatch(f.name))
    if not files:
        return
    scores = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if not cv_folds:
        scores["variant"] = scores["test_file"].str.extract(r"lab-manual-(.+)-test-\d+$")[0]
    summary = (scores.groupby(["variant", "train_percent", "model"], sort=False)
               .agg(runs=("f1_macro", "size"), train_texts=("train_texts", "mean"),
                    f1_macro=("f1_macro", "mean"), f1_macro_std=("f1_macro", "std"),
                    f1_weighted=("f1_weighted", "mean"), f1_weighted_std=("f1_weighted", "std"),
                    accuracy=("accuracy", "mean"), accuracy_std=("accuracy", "std"))
               .reset_index())
    out = OUT_DIR / f"summary{f'_cv{cv_folds}' if cv_folds else ''}{cfg}.csv"
    summary.to_csv(out, index=False)
    print(f"\nSaved: {out} ({len(files)} files)")
    table = summary.pivot_table(index=["variant", "train_percent"], columns="model", values="f1_macro", sort=False)
    print(f"=== macro-F1, mean over the {'folds' if cv_folds else 'seeds'} ===")
    print(table.round(3).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS, help="data variants (default: all 8)")
    parser.add_argument("--cv-folds", type=int, default=5,
                        help="stratified k-fold cross-validation (default: 5); 0 = the fixed train / test files")
    parser.add_argument("--seeds", type=int, nargs="+",
                        help="cross-validation: seeds of the fold assignment (default: 5768); fixed split: the files' "
                             "split seeds (default: all 3)")
    parser.add_argument("--percents", type=int, nargs="+", default=list(range(10, 101, 10)),
                        help="training regimes in percent (default: 10 20 ... 100)")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True,
                        help="skip finished folds / test files (--no-resume: run them again)")
    parser.add_argument("--out-tag", help="suffix of the output file names (so a variant run does not overwrite the main one)")
    parser.add_argument("--llm-model", default="gpt-5-nano", help="LLM name in the cache folder names")
    parser.add_argument("--seed", type=int, default=42, help="training seed (each regime uses seed + percent)")
    parser.add_argument("--roberta-model", default="roberta-large")
    parser.add_argument("--max-length", type=int, default=128, help="tokens per sentence for the encoder")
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
    parser.add_argument("--ts-dir", type=Path, default=TS_DIR, help="folder with <series>.csv (columns Date,value)")
    parser.add_argument("--ts-series", nargs="+", default=None,
                        help="series = file names in --ts-dir (default: every DAILY series found there)")
    parser.add_argument("--ts-window", type=int, default=60, help="last N observations up to the sentence's date")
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
    if bad := [p for p in args.percents if p % 10 or not 10 <= p <= 100]:
        parser.error(f"--percents must be 10, 20, ..., 100 (the regime files): {bad}")
    if args.cv_folds == 1 or args.cv_folds < 0:
        parser.error("--cv-folds must be 0 or at least 2")
    args.seeds = args.seeds or ([POOL_SEED] if args.cv_folds else SEEDS)
    args.ts_dir = args.ts_dir.resolve()
    if args.ts and args.ts_series is None:
        args.ts_series = daily_series(args.ts_dir)
        if not args.ts_series:
            parser.error(f"no daily series in {args.ts_dir}")
    args.ts_series = args.ts_series or []
    if args.ts:
        print(f"time series ({len(args.ts_series)}, all into the CrossTSTransformer): {', '.join(args.ts_series)}")
    args.ts_src = [(s, args.ts_dir / f"{s}.csv", "value") for s in args.ts_series]   # what fm.ts_embeddings reads

    file_seeds = [POOL_SEED] if args.cv_folds else args.seeds          # CV reads one split of each variant and pools it
    test_names = [f"lab-manual-{v}-test-{s}" for v in args.variants for s in file_seeds]
    percents = {100} if args.cv_folds else {100, *args.percents}       # CV draws its own regimes
    missing = [str(p) for n in test_names for p in [TEST_DIR / f"{n}.xlsx", *(regime_path(n, q) for q in percents)]
               if not p.exists()]
    if args.ts:
        missing += [str(p) for _, p, _ in args.ts_src if not p.exists()]
    if missing:
        raise SystemExit("not found:\n  " + "\n  ".join(missing))
    cfg = ("_finetuned" if args.finetune_roberta else "") + (f"_{args.out_tag}" if args.out_tag else "")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    zero_shot = llm_cache(LLM_CACHE_DIR / f"predict_all_train_{args.llm_model}_zero_shot")
    if args.cv_folds:
        runs = [(v, s) for v in args.variants for s in args.seeds]
        print(f"{args.cv_folds}-fold cross-validation: {len(runs)} run(s), regimes {args.percents}, output {OUT_DIR}")
        for i, (variant, seed) in enumerate(runs, 1):
            print(f"\n{'=' * 30} [{i}/{len(runs)}] {variant}, seed {seed} {'=' * 30}")
            run_cv(variant, seed, args, zero_shot, cfg)
            gc.collect()
    else:
        print(f"{len(test_names)} test file(s), regimes {args.percents}, output {OUT_DIR} (*{cfg}_regime_*.csv)")
        for i, name in enumerate(test_names, 1):
            print(f"\n{'=' * 30} [{i}/{len(test_names)}] {name} {'=' * 30}")
            if args.resume and (OUT_DIR / f"{name}{cfg}_regime_scores.csv").exists():
                print("  done before (scores file exists) -- skipped; --no-resume runs it again")
                continue
            run_test_file(name, args, zero_shot, cfg)
            gc.collect()
    write_summary(cfg, args.cv_folds)


if __name__ == "__main__":
    main()
