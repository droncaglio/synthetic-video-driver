"""Gate 1 (trilha A, Drive&Act): sorteio pré-registrado de motoristas e episódios.

Gera gate1/splits.json UMA vez, antes de qualquer treino (pré-registro v2, 2026-12-22):
  - 3 motoristas de desenvolvimento (nunca testados): trio sem o motorista 9 com >= 5 episódios
    de cada classe-alvo somados; validação fixa de todas as divisões;
  - os outros 12 em 4 divisões de teste de 3 (treino = os outros 9 do conjunto de teste);
  - para cada divisão e semente {0,1,2}: os k = 5 episódios reais por classe-alvo usados no treino
    (o mesmo sorteio em todos os braços).
Episódio = (file_id, annotation_id). Rodar de novo com o mesmo CSV reproduz o arquivo; --force para sobrescrever.

uso: python gate1/splits.py --csv <.../a_column_driver/midlevel.chunks_90.csv>
"""
import argparse, collections, csv, hashlib, itertools, json, pathlib, random

TARGETS = ("drinking", "talking_on_phone", "interacting_with_phone")
SEED, SEEDS, K, EXCLUDE_DEV = 20261222, (0, 1, 2), 5, {"9"}  # 9 não tem ligação
OUT = pathlib.Path(__file__).with_name("splits.json")


def episodes(rows):
    """{driver: {classe-alvo: [episódio "file_id#annotation_id", ...]}} ordenado."""
    ep = collections.defaultdict(lambda: collections.defaultdict(set))
    for r in rows:
        if r["activity"] in TARGETS:
            ep[r["participant_id"]][r["activity"]].add(f'{r["file_id"]}#{r["annotation_id"]}')
    return {d: {c: sorted(ep[d][c]) for c in TARGETS} for d in ep}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if OUT.exists() and not a.force:
        raise SystemExit(f"{OUT} já existe (pré-registro): não sobrescrevo sem --force")
    raw = pathlib.Path(a.csv).read_bytes()
    rows = list(csv.DictReader(raw.decode().splitlines()))
    drivers = sorted({r["participant_id"] for r in rows}, key=int)
    owner = {}
    for r in rows:  # um vídeo pertence a um só motorista (senão treino e teste dividiriam vídeo)
        assert owner.setdefault(r["file_id"], r["participant_id"]) == r["participant_id"], r["file_id"]
    ep = episodes(rows)
    n = lambda ds, c: sum(len(ep.get(d, {}).get(c, [])) for d in ds)

    rng = random.Random(SEED)
    trios = [t for t in itertools.combinations([d for d in drivers if d not in EXCLUDE_DEV], 3)
             if all(n(t, c) >= K for c in TARGETS)]
    dev = sorted(rng.choice(trios), key=int)
    pool = [d for d in drivers if d not in dev]
    assert len(drivers) == 15 and len(pool) == 12, (len(drivers), len(pool))
    rng.shuffle(pool)
    folds = []
    for f in range(4):
        test = sorted(pool[3 * f:3 * f + 3], key=int)
        train = sorted((d for d in pool if d not in test), key=int)
        k5 = {}
        for s in SEEDS:
            r = random.Random(f"{SEED}-fold{f}-seed{s}")
            k5[str(s)] = {c: sorted(r.sample([e for d in train for e in ep.get(d, {}).get(c, [])], K)) for c in TARGETS}
        folds.append({"fold": f, "test": test, "train": train,
                      "train_episodes": {c: n(train, c) for c in TARGETS}, "k5": k5})
    out = {"preregistration": "v2 2026-12-22", "seed": SEED, "k": K, "targets": TARGETS,
           "episode_key": "file_id#annotation_id",
           "csv_sha256": hashlib.sha256(raw).hexdigest(), "n_trios_elegiveis": len(trios),
           "dev": dev, "dev_episodes": {c: n(dev, c) for c in TARGETS},
           "test_pool": sorted(pool, key=int), "folds": folds}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print("dev", dev, out["dev_episodes"], "| trios elegíveis", len(trios))
    for fo in folds:
        print("fold", fo["fold"], "teste", fo["test"], "episódios no treino", fo["train_episodes"])


if __name__ == "__main__":
    main()
