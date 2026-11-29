#!/bin/bash
#SBATCH -J predict_all_full_model
#SBATCH -p scc-gpu
#SBATCH -G A100:1                 # the GPU is needed to fine-tune roberta-large
#SBATCH -c 4
#SBATCH --mem 32G
#SBATCH -t 48:00:00                # about 55 min per dataset with fine-tuning, 10 datasets by default
#SBATCH -o /mnt/ceph-ssd/workspaces/ws/scc_uwvn_kneib/u19147-labelFusion/logs/%x-%j.out
#SBATCH -e /mnt/ceph-ssd/workspaces/ws/scc_uwvn_kneib/u19147-labelFusion/logs/%x-%j.err
#SBATCH --constraint=inet

# Full synthetic datasets (testing/predict_all_full_model.py): fixed stratified test set and
# 10, 20, ..., 100 percent training regimes, run one after the other over
#   the baseline JSON in data/ (articles_all_commodities_baseline_*.json) and
#   the 9 struct/var/rho JSONs in data/articles/jsons/
# with
#   llm                  the zero-shot GPT-5 nano label (read from the LLM caches)
#   logreg               TF-IDF + logistic regression
#   xgboost              TF-IDF + XGBoost with the fixed baseline configuration
#   roberta_mlp          MLP trained jointly with the roberta-large encoder
#   fusion_mlp           MLP trained jointly with roberta-large and fused with the LLM label (LabelFusion)
#   fusion_ts_mlp        fusion_mlp + TimesFM embeddings of the dataset's own inflation/unemployment series
#   fusion_ts_cross_mlp  fusion_mlp + cross-attention over the same series
# Time series: each JSON uses its own series in data/stock_prices/full_series/full_<dataset>.csv
# (--ts-dir data/TSs_noise gives the old, same-for-every-JSON noise series).
# Output: outputs/predict_all_full_model/
#   <JSON name>_<run time>_finetuned_regime_predictions.csv, ..._regime_scores.csv   per dataset
#   summary_<run time>_finetuned.csv                                                 all datasets in one table
# Pass --no-finetune-roberta to use frozen, cached embeddings instead (much faster).
#
# No LLM is called by default (--no-make-llm-labels): the labels are read from
#   outputs/llm_cache/predict_all_train_gpt-5-nano_zero_shot_<JSON name>/   (one folder per JSON)
# The LLM caches are not in git (.gitignore: /outputs/): copy these folders to the cluster first. --make-llm-labels
# creates missing labels via OpenRouter instead (paid; needs OPENROUTER_API_KEY in $BASE/.env).
#
#   sbatch scripts/run_predict_all_full_model.sh                                             # all 10 datasets
#   sbatch scripts/run_predict_all_full_model.sh --json data/articles/jsons/*_var_*.json     # some of them
#   sbatch scripts/run_predict_all_full_model.sh --limit 300 --roberta-model roberta-base    # smoke test
#   sbatch scripts/run_predict_all_full_model.sh --ts-dir data/TSs_noise                     # old noise series (control)
#   sbatch scripts/run_predict_all_full_model.sh --drop-meta-text                            # without texts with generator notes
#   sbatch scripts/run_predict_all_full_model.sh --proj-dim 64 --hidden 128 --patience 25    # other MLP settings
#   sbatch scripts/run_predict_all_full_model.sh --make-llm-labels                           # create missing LLM labels (paid API)

set -euo pipefail

BASE=/mnt/ceph-ssd/workspaces/ws/scc_uwvn_kneib/u19147-labelFusion
PYTHON=$BASE/env_labelFusion/bin/python
mkdir -p $BASE/logs

# the JSONs the Python script will use (same default: the baseline in data/, then all JSONs in data/articles/jsons/)
JSONS=() NAME="" LLM_MODEL=gpt-5-nano MAKE_ARGS=(--no-make-llm-labels) FINETUNE_ARGS=(--finetune-roberta)
ARGS=("$@")
for i in "${!ARGS[@]}"; do
    case "${ARGS[$i]}" in
        --json)
            for ((j = i + 1; j < ${#ARGS[@]}; j++)); do
                [[ ${ARGS[$j]} == --* ]] && break
                JSONS+=("${ARGS[$j]}")
            done ;;
        --name) NAME=${ARGS[$((i + 1))]} ;;          # only with a single JSON
        --llm-model) LLM_MODEL=${ARGS[$((i + 1))]} ;;
        --make-llm-labels|--no-make-llm-labels) MAKE_ARGS=() ;;
        --finetune-roberta|--no-finetune-roberta) FINETUNE_ARGS=() ;;
    esac
done
if [ ${#JSONS[@]} -eq 0 ]; then
    JSONS=($(ls $BASE/data/articles_all_commodities_baseline_*.json 2> /dev/null | grep -v '_failures\.json$' | tail -1)
           $(ls $BASE/data/articles/jsons/*.json 2> /dev/null))
    [ ${#JSONS[@]} -gt 0 ] || { echo "ERROR: no articles JSONs in $BASE/data/" >&2; exit 1; }
fi
echo "articles JSONs (${#JSONS[@]}):"; printf '  %s\n' "${JSONS[@]}"

# the LLM caches are not in git: without them (and without --make-llm-labels) the run would stop
if [ ${#MAKE_ARGS[@]} -gt 0 ]; then
    MISSING=0
    for J in "${JSONS[@]}"; do
        LLM_CACHE=$BASE/outputs/llm_cache/predict_all_train_${LLM_MODEL}_zero_shot_${NAME:-$(basename "$J" .json)}
        if ! ls "$LLM_CACHE"/cache_*.pkl > /dev/null 2>&1; then
            echo "ERROR: no LLM cache in $LLM_CACHE" >&2; MISSING=1
        fi
    done
    if [ $MISSING -eq 1 ]; then
        echo "Copy them from your computer, e.g." >&2
        echo "  rsync -av outputs/llm_cache/predict_all_train_${LLM_MODEL}_zero_shot_* <user>@<login-node>:$BASE/outputs/llm_cache/" >&2
        echo "or pass --make-llm-labels to create the labels via OpenRouter (paid)." >&2
        exit 1
    fi
fi

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

# zeigt im Log, welche GPU du wirklich bekommen hast
srun nvidia-smi -L

# Modell vorab laden (die Rechenknoten haben nur mit --constraint=inet Internet)
ROBERTA=roberta-large
for i in "${!ARGS[@]}"; do
    [ "${ARGS[$i]}" = "--roberta-model" ] && ROBERTA=${ARGS[$((i + 1))]}
done
$PYTHON -c "from huggingface_hub import snapshot_download; print('downloading', '$ROBERTA', '->', snapshot_download('$ROBERTA'))"

srun $PYTHON \
     $BASE/testing/predict_all_full_model.py \
     ${MAKE_ARGS[@]+"${MAKE_ARGS[@]}"} ${FINETUNE_ARGS[@]+"${FINETUNE_ARGS[@]}"} "${ARGS[@]}"
