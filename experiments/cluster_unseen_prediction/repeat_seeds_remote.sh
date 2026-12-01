#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
run="$PWD"
worker=$1
trap 'result=$?; printf "%s\n" "$result" > "$run/${worker}_exit_status"; exit "$result"' EXIT
base=/workspace/user/Argus
catpred="$base/catpred_kcat_single_20261109"
unikp="$base/catpred_unikp_exp02_20261110_v1"
catapro="$base/catpred_catapro_exp02_20261110_v1"
dlkcat="$base/catpred_dlkcat_exp02_20261110_v1"
mpek="$base/catpred_mpek_exp02_20261110_v1"
shared="$base/catapro_feature_cache_20261109/catapro_5090"
data="$catpred/official/CatPred-DB/data/kcat"
python="$base/.venvs/downstream-cu128/bin/python"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$run/hf_cache" PYTHONPATH="$shared/deps:$mpek/deps"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
common=(--train "$data/kcat-random_trainval.csv" --test "$data/kcat-random_test.csv"
        --catpred-predictions "$unikp/catpred_per_test.csv")
case $worker in
  cpu)
    for seed in 1 2; do
      "$python" -u "$run/repeat_seed.py" unikp "$seed" --original-run "$unikp" "${common[@]}" \
        --adapter "$unikp/adapter" --protein "$shared/weights/prott5" --device cuda:0 \
        --protein-batch-size 8 --jobs 16 --output "$run/seed_$seed/unikp" \
        > "$run/seed_$seed/unikp.log" 2>&1
    done
    ;;
  gpu)
    for seed in 1 2; do
      "$python" -u "$run/repeat_seed.py" catapro "$seed" --original-run "$catapro" "${common[@]}" \
        --unikp-run "$unikp/fitted" --author-assets "$shared" --output "$run/seed_$seed/catapro" \
        > "$run/seed_$seed/catapro.log" 2>&1
      "$python" -u "$run/repeat_seed.py" dlkcat "$seed" --original-run "$dlkcat" "${common[@]}" \
        --author-assets "$dlkcat/author" --output "$run/seed_$seed/dlkcat" \
        > "$run/seed_$seed/dlkcat.log" 2>&1
      "$python" -u "$run/repeat_seed.py" mpek "$seed" --original-run "$mpek" "${common[@]}" \
        --km-train "$mpek/km-random_trainval.csv" --unikp-run "$unikp/fitted" \
        --prott5 "$shared/weights/prott5" --author-source "$mpek" \
        --molebert-weights "$mpek/Mole-BERT.pth" --output "$run/seed_$seed/mpek" \
        > "$run/seed_$seed/mpek.log" 2>&1
    done
    for seed in 1 2; do
      (
        cd "$catpred/CatPred-1.0.1"
        export CATPRED_CACHE_PATH="$catpred/esm_cache" TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
        unset CLEAR_CACHE PROTEIN_EMBED_USE_CPU PYTHONPATH
        /data/miniforge3/envs/catpred/bin/python -u train.py \
          --protein_records_path "$data/kcat_max_wt_singleSeqs_wpdbs_pdbrecords.json.gz" \
          --data_path "$data/kcat-random_trainval.csv" --separate_val_path "$data/kcat-random_val.csv" \
          --separate_test_path "$data/kcat-random_test.csv" --dataset_type regression \
          --smiles_columns reactant_smiles --target_columns log10kcat_max \
          --loss_function mve --seq_embed_dim 36 --seq_self_attn_nheads 6 --add_esm_feats \
          --extra_metrics mae mse r2 --batch_size 16 --epochs 30 --gpu 0 \
          --num_folds 1 --ensemble_size 1 --seed "$seed" --pytorch_seed "$seed" \
          --save_preds --save_dir "$run/seed_$seed/catpred"
        "$python" "$run/catpred_score.py" --train "$data/kcat-random_trainval.csv" \
          --test "$data/kcat-random_test.csv" --predictions "$run/seed_$seed/catpred/test_preds.csv" \
          --output "$run/seed_$seed/catpred_scored"
      ) > "$run/seed_$seed/catpred.log" 2>&1
    done
    ;;
  *)
    exit 2
    ;;
esac
