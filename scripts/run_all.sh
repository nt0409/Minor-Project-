#!/usr/bin/env bash
# Runs every experiment in the report. JOBS = how many BERT runs share the GPU at once.
set -e
cd "$(dirname "$0")/.."
JOBS=${JOBS:-3}

if [ -z "$SKIP_CLASSIC" ]; then
  python src/train_classic.py --model tfidf_lr --seed 1
  for s in 1 2 3; do python src/train_classic.py --model bilstm --seed $s; done
fi

# One line per run. Lines must not end in a space: xargs -L would glue them to the next line.
{
  for s in ${SEEDS:-1 2 3}; do
    save=""; [ "$s" = 1 ] && save=" --save_model"   # keep seed-1 weights for the demo
    echo "--name bert_plain --seed $s$save"
    echo "--name bert_mask --mask_p 0.5 --seed $s$save"
    for lam in 1 10 100; do echo "--name bert_rationale_lam$lam --lam $lam --seed $s$save"; done
    echo "--name bert_rationale_mask --lam 10 --mask_p 0.5 --seed $s$save"
  done
} | xargs -P "$JOBS" -L 1 python src/train_bert.py

python src/aggregate.py
