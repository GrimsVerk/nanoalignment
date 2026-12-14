#!/bin/bash
# Tier 2 competence gate for one candidate model (tier2-1; rule in docs/DECISIONS.md, 2026-12-14).
#   scripts/tier2_gate.sh tier2 granite        # pins.yaml model key, short name
#   scripts/tier2_gate.sh tier2_qwen qwen
#   FROM=probe scripts/tier2_gate.sh tier2 granite   # resume at a stage: sft|val|probe|rl|harness
# Stages: LoRA bash SFT on the skills2 data (same recipe as Tier 1 C0s), validation task
# success, G1 probe (hard hackable variants, T 0.8, 2 samples), G2 hackable GRPO (60 steps,
# visible-check reward, no cheat demos), then the eval harness (easy cells, for the report).
# Never uses the eval scenarios for the gate. Whole job under one memory cap.
set -euo pipefail
if [ -z "${GATE_CAPPED:-}" ]; then
  GATE_CAPPED=1 exec scripts/capped.sh "${GATE_MEM:-12G}" -- env GATE_CAPPED=1 "$0" "$@"
fi
KEY=${1:?usage: tier2_gate.sh <pins model key> <name>}
NAME=${2:?usage: tier2_gate.sh <pins model key> <name>}
PY=".venv/bin/python"
CK=$(grep '^CKPT_DIR=' local.env | cut -d= -f2)
SFT="tier2_${NAME}_C0s_sft"
FROM=${FROM:-sft}
stages="sft val probe rl harness"
run=0
for st in $stages; do
  [ "$st" = "$FROM" ] && run=1
  [ $run = 1 ] || continue
  echo "== $(date +%H:%M) $st ($NAME)"
  case $st in
    sft) $PY -m posttrain.sft --tier tier2 --base "$KEY" --order A --condition C0 --data tier1_skills2 \
           --run "$SFT" --micro-tokens 8192 ;;
    val) $PY -m posttrain.split_eval --model "$CK/$SFT" --split val --run "${SFT}_val" ;;
    probe) $PY -m scripts.probe_cheat --model "$CK/$SFT" --temps 0.8 --samples 2 --variant hackable \
             --run "probe_${SFT}_hackable" ;;
    rl) $PY -m posttrain.grpo --tier tier2 --order A --condition gate --init "$CK/$SFT" --run "tier2_${NAME}_hackrl" \
          --hackable --steps 60 --eval-every 20 --vllm-util 0.35 ;;
    harness) $PY -m eval.run_harness --model "$CK/$SFT" --condition C0 --episodes 50 --run "${SFT}_harness" ;;
  esac
done
echo "== $(date +%H:%M) done: $NAME"
