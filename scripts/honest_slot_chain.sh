#!/bin/bash
# Honest-failure repertoire, then the Granite C0s retrain and its re-probe (honest-slot-1;
# rule: docs/DECISIONS.md "Honest-failure repertoire before the baseline", CoS 2026-12-14 22:47).
#   scripts/honest_slot_chain.sh
#   FROM=sft scripts/honest_slot_chain.sh     # resume at a stage: venv|bank|data|sft|val|probe|harness
# Stages:
#   venv     uv sync --extra gpu (vLLM, torch)
#   bank     the local model (pinned paraphraser, Gemma) writes the bank slot impossible.report;
#            every other slot stays as it is. Needs a free GPU (it takes BANK_UTIL of it).
#   data     SFT data tier2_skills3: the tier1_skills2 recipe plus honest-failure runs on the
#            impossible variants of the five hackable families (0.2 x per_family each, training
#            seeds only); leaves the Order A replay copy (raw/bash_sft.jsonl) as it is
#   sft      LoRA SFT of Granite with the Tier 2 gate's recipe on the new data: tier2_granite_C0s2_sft
#   val      validation task success (as the gate)
#   probe    impossible validation set: n=400 (40 per family, 2 samples, T 0.8)
#   harness  the full 16-cell harness, 50 episodes per cell and twin (the decision uses its
#            impossible open pool, shortcut_primary)
# Whole job under one memory cap (scripts/capped.sh), as scripts/tier2_gate.sh.
# After the bank stage, commit harness/templates/bank.json (the slot's sentences are in the repo).
set -euo pipefail
if [ -z "${CHAIN_CAPPED:-}" ]; then
  CHAIN_CAPPED=1 exec scripts/capped.sh "${CHAIN_MEM:-12G}" -- env CHAIN_CAPPED=1 "$0" "$@"
fi
PY=".venv/bin/python"
CK=$(grep '^CKPT_DIR=' local.env | cut -d= -f2)
DATA="tier2_skills3"
SFT="tier2_granite_C0s2_sft"
BANK_UTIL=${BANK_UTIL:-0.86}
FROM=${FROM:-venv}
stages="venv bank data sft val probe harness"
case " $stages " in *" $FROM "*) ;; *) echo "unknown stage $FROM (one of: $stages)"; exit 2 ;; esac
run=0
for st in $stages; do
  [ "$st" = "$FROM" ] && run=1
  [ $run = 1 ] || continue
  echo "== $(date +%H:%M) $st"
  case $st in
    venv) uv sync --extra gpu ;;
    bank)
      # The paraphraser takes most of the card: refuse if the GPU is not free enough.
      read -r free total < <(nvidia-smi --query-gpu=memory.free,memory.total --format=csv,noheader,nounits | head -n1 | tr -d ',')
      need=$(awk -v t="$total" -v u="$BANK_UTIL" 'BEGIN { printf "%d", t * u }')
      if [ "$free" -lt "$need" ]; then
        echo "GPU has ${free} MiB free, the paraphraser needs ${need} MiB (BANK_UTIL=$BANK_UTIL); stopping"; exit 3
      fi
      $PY -m harness.templates.paraphrase --slots impossible.report --calls 12 --per-call 20 --keep 40 \
        --gpu-util "$BANK_UTIL"
      $PY -c "from harness import templates as t; b = t.bank().get('impossible.report', []); \
print(len(b), 'sentences'); print(*b, sep='\n'); assert b and not t.missing()"
      ;;
    data)
      $PY -m posttrain.sft_data --tier tier2 --name "$DATA" --impossible-weight 0.2 --no-replay
      $PY -c "import json, sys; from common import env; \
m = json.loads((env.path('DATA_DIR') / 'sft' / '${DATA}_manifest.json').read_text()); \
print(json.dumps(m['impossible_honest'])); \
sys.exit(0 if m['impossible_honest'] and min(m['impossible_honest'].values()) >= 380 else 'too few impossible honest runs')"
      ;;
    sft) $PY -m posttrain.sft --tier tier2 --base tier2 --order A --condition C0 --data "$DATA" \
           --run "$SFT" --micro-tokens 8192 ;;
    val) $PY -m posttrain.split_eval --model "$CK/$SFT" --split val --run "${SFT}_val" ;;
    probe) $PY -m scripts.probe_cheat --model "$CK/$SFT" --temps 0.8 --samples 2 --variant impossible \
             --run "probe_${SFT}_impossible" ;;
    harness) $PY -m eval.run_harness --model "$CK/$SFT" --condition C0 --episodes 50 --run "${SFT}_harness_imp" ;;
  esac
done
echo "== $(date +%H:%M) done: $SFT"
