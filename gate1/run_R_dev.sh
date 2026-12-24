#!/usr/bin/env bash
# Gate 1, passo 1 do pré-registro v2: braço R (só real, k = 5) nas 4 divisões x 3 sementes,
# SEM abrir o teste (sem --eval-test). As predições nos motoristas de desenvolvimento (preds_val.csv)
# servem para estimar o ruído/poder antes de gerar qualquer sintético.
# Uso (na 113, raiz do repo, env p2-video, dentro do tmux):  bash gate1/run_R_dev.sh
# Retomável: pula as pastas que já têm run.json.
set -uo pipefail
D=${D:-$HOME/Documentos/Daniel/data/driveandact}
CSV=$D/ann/activities_3s/a_column_driver/midlevel.chunks_90.csv
CACHE=$D/cache_a_column_driver
RUNS=${RUNS:-$HOME/Documentos/Daniel/data/gate1_runs}
mkdir -p "$RUNS"  # senão o tee do 1º treino não tem onde gravar o log
for f in 0 1 2 3; do
  for s in 0 1 2; do
    out=$RUNS/R_k5_f${f}_s${s}
    [ -f "$out/run.json" ] && { echo "pula $out"; continue; }
    rm -rf "$out"  # treino interrompido no meio: recomeça do zero (sem run.json não há resultado)
    echo "=== R k5 fold $f seed $s ($(date '+%F %T'))"
    python gate1/train.py --csv "$CSV" --cache "$CACHE" --fold $f --seed $s --k k5 --arm R --out "$out" \
      2>&1 | tee "$out.log"
  done
done
echo "fim $(date '+%F %T')"
