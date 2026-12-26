"""Gate 1: sorteios extras (emenda pré-A, 2026-12-26), sem tocar no splits.json pré-registrado.

Gera gate1/splits_ext.json com, para cada divisão:
  - k5 para as sementes 0..N-1 com a MESMA fórmula do splits.py (as sementes 0–2 saem idênticas ao splits.json,
    o que é conferido): permite rodar mais sementes;
  - k10 para as mesmas sementes, ANINHADO: os 5 episódios do k5 da semente + 5 sorteados entre os restantes
    (rng próprio "…-k10"), para que k = 10 só acrescente dado real ao k = 5.
Mesmas divisões, mesmos motoristas de desenvolvimento. Reproduzível; --force para sobrescrever.

uso: python gate1/splits_ext.py --csv <.../midlevel.chunks_90.csv> [--seeds 10]
"""
import argparse, csv, hashlib, json, pathlib, random, sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from splits import SEED, TARGETS, episodes  # noqa: E402  (mesma definição de episódio)

BASE = pathlib.Path(__file__).with_name("splits.json")
OUT = pathlib.Path(__file__).with_name("splits_ext.json")
K5, K10 = 5, 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if OUT.exists() and not a.force:
        raise SystemExit(f"{OUT} já existe: não sobrescrevo sem --force")
    raw = pathlib.Path(a.csv).read_bytes()
    base_raw = BASE.read_bytes(); base = json.loads(base_raw)
    if hashlib.sha256(raw).hexdigest() != base["csv_sha256"]:
        raise SystemExit("CSV diferente do usado no splits.json")
    ep = episodes(list(csv.DictReader(raw.decode().splitlines())))
    folds = []
    for fo in base["folds"]:
        f, train = fo["fold"], fo["train"]
        pool = {c: [e for d in train for e in ep.get(d, {}).get(c, [])] for c in TARGETS}
        k5, k10 = {}, {}
        for s in range(a.seeds):
            r = random.Random(f"{SEED}-fold{f}-seed{s}")
            k5[str(s)] = {c: sorted(r.sample(pool[c], K5)) for c in TARGETS}
            if str(s) in fo["k5"]:
                assert k5[str(s)] == fo["k5"][str(s)], (f, s)  # mesma fórmula do pré-registro
            r10 = random.Random(f"{SEED}-fold{f}-seed{s}-k10")
            k10[str(s)] = {c: sorted(k5[str(s)][c] + r10.sample(sorted(set(pool[c]) - set(k5[str(s)][c])), K10 - K5))
                           for c in TARGETS}
            for c in TARGETS:
                assert set(k5[str(s)][c]) <= set(k10[str(s)][c]) and len(set(k10[str(s)][c])) == K10
        folds.append({"fold": f, "k5": k5, "k10": k10})
    out = {"amendment": "pré-A 2026-12-26 (estudo de receita)", "base_sha256": hashlib.sha256(base_raw).hexdigest(),
           "csv_sha256": base["csv_sha256"], "seeds": a.seeds, "folds": folds}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"ok: {a.seeds} sementes × 4 divisões (k5, k10 aninhado); sementes 0–2 de k5 conferidas com splits.json")


if __name__ == "__main__":
    main()
