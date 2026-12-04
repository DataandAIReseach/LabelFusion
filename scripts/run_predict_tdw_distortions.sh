#!/bin/bash
#SBATCH -J predict_tdw_distortions
#SBATCH -p scc-gpu
#SBATCH -G A100:1                 # the GPU is needed to fine-tune roberta-large
#SBATCH -c 4
#SBATCH --mem 32G
#SBATCH -t 48:00:00                # about 4.5 h per dataset; a cut job just continues when started again
#SBATCH -o /mnt/ceph-ssd/workspaces/ws/scc_uwvn_kneib/u19147-labelFusion/logs/%x-%j.out
#SBATCH -e /mnt/ceph-ssd/workspaces/ws/scc_uwvn_kneib/u19147-labelFusion/logs/%x-%j.err
#SBATCH --constraint=inet

# testing/predict_tdw_distortions.py: stratified 5-fold cross-validation on the synthetic datasets with different
# variances (var_low / medium / high), correlations (rho_low / medium / high) and structural breaks (struct_low /
# medium / high), training regimes 10, 20, ..., 100 %.
# Models: llm, logreg, xgboost, roberta_mlp, fusion_mlp, fusion_ts_mlp, fusion_ts_cross_mlp (cross-series transformer).
# Output: outputs/predict_tdw_distortions/ (summary_cv5_finetuned.csv: mean / std over the folds).
# Finished folds are skipped, so after a time-out just submit the same command again. After REGENERATING data use
# --no-resume or --out-tag, otherwise the old folds are kept.
# No LLM is called: the zero-shot labels are read from outputs/llm_cache/.
#
#   sbatch scripts/run_predict_tdw_distortions.sh                              # var, rho and struct, all levels (9 datasets)
#   sbatch scripts/run_predict_tdw_distortions.sh --kinds struct               # only the structural breaks
#   sbatch scripts/run_predict_tdw_distortions.sh --kinds rho --levels high    # one dataset

set -euo pipefail

BASE=/mnt/ceph-ssd/workspaces/ws/scc_uwvn_kneib/u19147-labelFusion
PYTHON=$BASE/env_labelFusion/bin/python
mkdir -p $BASE/logs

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

srun $PYTHON $BASE/testing/predict_tdw_distortions.py "$@"
