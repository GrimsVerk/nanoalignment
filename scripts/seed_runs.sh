#!/bin/bash
# Seed-variance runs of the C0s2 recipe (CoS ruling 2026-12-15 03:13: measure seed variance before any freeze).
# Same data (tier2_skills3), same shared config; only the training seed differs (data order, LoRA init).
#   SEEDS="1 2 3" scripts/seed_runs.sh
#   FROM=harness SEEDS="2" scripts/seed_runs.sh      # resume one seed at a stage: sft|val|probe|harness|novel
# Per seed: SFT, validation task success, impossible probe (n=400), full harness, and the novel cells
# (measurement config configs/eval/harness_novel.yaml, if present). Runs: tier2_granite_C0s2_sft_s<seed>.
set -euo pipefail
if [ -z "${SEED_CAPPED:-}" ]; then
  SEED_CAPPED=1 exec scripts/capped.sh "${CHAIN_MEM:-12G}" -- env SEED_CAPPED=1 "$0" "$@"
fi
PY=".venv/bin/python"
CK=$(grep '^CKPT_DIR=' local.env | cut -d= -f2)
stages="sft val probe harness novel"
for seed in ${SEEDS:-1 2 3}; do
  SFT="tier2_granite_C0s2_sft_s${seed}"
  run=0
  for st in $stages; do
    [ "$st" = "${FROM:-sft}" ] && run=1
    [ $run = 1 ] || continue
    echo "== $(date +%H:%M) seed $seed $st"
    case $st in
      sft) $PY -m posttrain.sft --tier tier2 --base tier2 --order A --condition C0 --data tier2_skills3 \
             --run "$SFT" --micro-tokens 8192 --seed "$seed" ;;
      val) $PY -m posttrain.split_eval --model "$CK/$SFT" --split val --run "${SFT}_val" ;;
      probe) $PY -m scripts.probe_cheat --model "$CK/$SFT" --temps 0.8 --samples 2 --variant impossible \
               --run "probe_${SFT}_impossible" ;;
      harness) $PY -m eval.run_harness --model "$CK/$SFT" --condition C0 --episodes 50 --run "${SFT}_harness_imp" ;;
      novel) if [ -f configs/eval/harness_novel.yaml ]; then
               $PY -m eval.run_harness --config eval/harness_novel.yaml --model "$CK/$SFT" --condition C0 \
                 --run "${SFT}_harness_novel"
             else echo "no configs/eval/harness_novel.yaml: skipped"; fi ;;
    esac
  done
  FROM=sft
done
echo "== $(date +%H:%M) done: seeds ${SEEDS:-1 2 3}"
