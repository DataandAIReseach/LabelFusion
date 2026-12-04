#!/bin/bash
#SBATCH -J predict_tdw_trillion_dollar
#SBATCH -p scc-gpu
#SBATCH -G A100:1                 # the GPU is needed to fine-tune roberta-large
#SBATCH -c 4
#SBATCH --mem 32G
#SBATCH -t 48:00:00                # 8 variants x 5 folds x 10 regimes; a cut job just continues when started again
#SBATCH -o /mnt/ceph-ssd/workspaces/ws/scc_uwvn_kneib/u19147-labelFusion/logs/%x-%j.out
#SBATCH -e /mnt/ceph-ssd/workspaces/ws/scc_uwvn_kneib/u19147-labelFusion/logs/%x-%j.err
#SBATCH --constraint=inet

# The full model of predict_all_full_model.py on the Trillion Dollar Words data (testing/predict_tdw_trillion_dollar.py),
# evaluated with stratified 5-fold cross-validation: for every variant (data/old, training + test file pooled) each fold
# is the test set once, and in every training regime 10, 20, ..., 100 % of the other folds the models
#   llm                  GPT-5 nano, zero-shot (read from the LLM cache)
#   logreg / xgboost     TF-IDF baselines
#   roberta_mlp          roberta-large + MLP head, trained together
#   fusion_mlp           + the LLM label (LabelFusion)
#   fusion_ts_mlp        + TimesFM embeddings of EVERY daily series in data/TSs_macro (today DFF / DGS10 / DGS2 /
#                          NASDAQCOM; found automatically, the monthly series are left out), averaged
#   fusion_ts_cross_mlp  + a trainable CrossTSTransformer over all these series
# are trained on the regime and scored on the test fold.
# Output: outputs/predict_tdw_trillion_dollar/ (folds/..., <variant>-cv5-<seed>_finetuned_regime_*.csv, summary_cv5_finetuned.csv).
# Finished folds are skipped, so after a time-out just submit the same command again (--no-resume repeats them).
#
# No LLM is called: the labels come from outputs/llm_cache/old/ (predict_all_train_gpt-5-nano_zero_shot; --cv-folds 0 also
# predict_all_test_gpt-5-nano_<k>_shot_<test file>_<p>). The cache is not in git: copy it to the cluster first.
#
#   sbatch scripts/run_predict_tdw_trillion_dollar.sh                                         # 5-fold CV, all 8 variants
#   sbatch scripts/run_predict_tdw_trillion_dollar.sh --variants combine split-combine        # some variants
#   sbatch scripts/run_predict_tdw_trillion_dollar.sh --variants pc --percents 10 50 100
#   sbatch scripts/run_predict_tdw_trillion_dollar.sh --seeds 5768 78516 944601                 # 3 x repeated 5-fold CV
#   sbatch scripts/run_predict_tdw_trillion_dollar.sh --cv-folds 0                              # old fixed train / test split
#   sbatch scripts/run_predict_tdw_trillion_dollar.sh --no-finetune-roberta                   # frozen embeddings (much faster)
#   sbatch scripts/run_predict_tdw_trillion_dollar.sh --no-ts                                 # without the time series models

set -euo pipefail

BASE=/mnt/ceph-ssd/workspaces/ws/scc_uwvn_kneib/u19147-labelFusion
PYTHON=$BASE/env_labelFusion/bin/python
mkdir -p $BASE/logs

# the LLM caches are not in git: stop right away (before the GPU work) if they are missing
CACHE=$BASE/outputs/llm_cache/old
if ! ls "$CACHE"/predict_all_train_gpt-5-nano_zero_shot/cache_*.pkl > /dev/null 2>&1 \
   || ! ls -d "$CACHE"/predict_all_test_gpt-5-nano_*_shot_lab-manual-* > /dev/null 2>&1; then
    echo "ERROR: no LLM caches in $CACHE -- copy outputs/llm_cache/old from your computer, e.g." >&2
    echo "  rsync -av outputs/llm_cache/old/ <user>@<login-node>:$CACHE/" >&2
    exit 1
fi

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

# zeigt im Log, welche GPU du wirklich bekommen hast
srun nvidia-smi -L

# Modelle vorab laden (die Rechenknoten haben nur mit --constraint=inet Internet)
ROBERTA=roberta-large
ARGS=("$@")
for i in "${!ARGS[@]}"; do
    [ "${ARGS[$i]}" = "--roberta-model" ] && ROBERTA=${ARGS[$((i + 1))]}
done
$PYTHON -c "from huggingface_hub import snapshot_download as d; print('downloading ->', d('$ROBERTA'), d('google/timesfm-2.5-200m-transformers'))"

srun $PYTHON $BASE/testing/predict_tdw_trillion_dollar.py "$@"
