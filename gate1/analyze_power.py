"""Gate 1, passo de poder do pré-registro v2: ruído R×R nos motoristas de desenvolvimento.

Lê <runs>/R_k5_f{fold}_s{seed}/preds_val.csv (predições da melhor época nos motoristas de desenvolvimento)
e calcula, sem tocar no teste:
  - macro-F1 agregado de cada treino (mesma definição do train.py: F1 das 3 classes-alvo, FP de todas as classes);
  - macro-F1 por motorista de desenvolvimento;
  - regra pré-registrada: DP das diferenças por motorista entre duas réplicas de R (outra semente = outro
    sorteio de k e outra inicialização) -> efeito mínimo detectável ≈ c × DP, com c do t pareado
    (n = 12, poder 80%, α = 0,05 bilateral); se passar de 0,03 o estudo é declarado estimativo.

Ressalvas (vão junto do número): os motoristas de desenvolvimento também escolhem a época (seleção otimista);
são só 3 motoristas; réplicas com sorteios de k diferentes superestimam o ruído de A − R (que é pareado no sorteio).
Uso: python -I gate1/analyze_power.py --runs <pasta gate1_runs> [--out resumo.json]
"""
import argparse
import csv
import itertools
import json
import statistics as st
from pathlib import Path

TARGETS = ["drinking", "talking_on_phone", "interacting_with_phone"]
FOLDS, SEEDS, N_TEST, THRESH = range(4), range(3), 12, 0.03


def f1s(rows):
    """F1 de cada classe-alvo (mesma regra do train.macro_f1: tp = 0 -> 0)."""
    out = []
    for c in range(len(TARGETS)):
        tp = sum(1 for y, p in rows if p == c and y == c)
        fp = sum(1 for y, p in rows if p == c and y != c)
        fn = sum(1 for y, p in rows if p != c and y == c)
        out.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return out


def mde_factor(n=N_TEST, alpha=0.05, power=0.8):
    """Efeito mínimo / DP das diferenças no t pareado (t não central). Exige scipy: a aproximação normal
    daria 0,81 em vez de 0,89 e subestimaria o efeito mínimo."""
    from scipy import optimize, stats
    tc = stats.t.ppf(1 - alpha / 2, n - 1)
    f = lambda d: (1 - stats.nct.cdf(tc, n - 1, d * n ** 0.5)) - power
    return optimize.brentq(f, 0.1, 3.0), "t não central (scipy)"


def load(run_dir):
    with open(run_dir / "preds_val.csv", newline="") as fh:
        rows = [(r["key"], r["driver"], int(r["y"]), int(r["pred"])) for r in csv.DictReader(fh)]
    if not rows:
        raise SystemExit(f"{run_dir}: preds_val.csv vazio")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--arm", default="R")
    ap.add_argument("--k", default="k5")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    per_run, drivers, ref = {}, None, None
    for f, s in itertools.product(FOLDS, SEEDS):
        d = a.runs / f"{a.arm}_{a.k}_f{f}_s{s}"
        if not (d / "run.json").exists():
            raise SystemExit(f"falta {d}/run.json (treino incompleto)")
        cfg = json.loads((d / "run.json").read_text())["config"]
        want = {"fold": f, "seed": s, "arm": a.arm, "k": a.k, "smoke": 0, "eval_test": False}
        got = {k: cfg.get(k) for k in want}
        if got != want:
            raise SystemExit(f"{d}: config {got} não bate com {want}")
        full = load(d)
        sig = sorted((k, dk, y) for k, dk, y, _ in full)  # mesmos chunks, motoristas e rótulos em todo treino
        if ref is None:
            ref = sig
        elif sig != ref:
            raise SystemExit(f"{d}: conjunto de validação diferente dos outros treinos")
        rows = [(dk, y, p) for _, dk, y, p in full]
        drv = sorted({r[0] for r in rows}, key=int)
        drivers = drivers or drv
        pooled = f1s([(y, p) for _, y, p in rows])
        by_drv = {k: st.mean(f1s([(y, p) for dk, y, p in rows if dk == k])) for k in drivers}
        logged = json.loads((d / "run.json").read_text())["val_macro_f1"]
        if abs(st.mean(pooled) - logged) > 1e-6:
            raise SystemExit(f"{d}: macro-F1 recalculado {st.mean(pooled):.6f} ≠ run.json {logged:.6f}")
        per_run[(f, s)] = {"pooled": st.mean(pooled), "per_class": pooled, "by_driver": by_drv}

    # Regra pré-registrada: diferença entre duas réplicas de R por motorista. Réplicas = pares de sementes
    # dentro da mesma divisão (mesmo conjunto de motoristas de treino); 4 divisões × 3 pares × 3 motoristas.
    diffs = [per_run[(f, s1)]["by_driver"][k] - per_run[(f, s2)]["by_driver"][k]
             for f in FOLDS for s1, s2 in itertools.combinations(SEEDS, 2) for k in drivers]
    sd = st.stdev(diffs)
    c, how = mde_factor()
    mde = c * sd
    # Leitura complementar (não pré-registrada): DP por motorista entre sementes da mesma divisão, na escala de
    # UM treino (multiplicar por √2 para comparar com o DP das diferenças).
    within = {k: st.mean(st.variance([per_run[(f, s)]["by_driver"][k] for s in SEEDS]) for f in FOLDS) for k in drivers}

    pooled_all = [v["pooled"] for v in per_run.values()]
    res = {
        "n_runs": len(per_run), "dev_drivers": drivers,
        "pooled_macro_f1": {"mean": st.mean(pooled_all), "sd": st.stdev(pooled_all),
                            "min": min(pooled_all), "max": max(pooled_all)},
        "per_class_mean": dict(zip(TARGETS, [st.mean(v["per_class"][i] for v in per_run.values()) for i in range(3)])),
        "by_driver_mean": {k: st.mean(v["by_driver"][k] for v in per_run.values()) for k in drivers},
        "rr_diffs": {"n": len(diffs), "mean": st.mean(diffs), "sd": sd},
        "within_fold_sd_by_driver": {k: v ** 0.5 for k, v in within.items()},
        "mde_factor": c, "mde_factor_method": how, "mde": mde, "threshold": THRESH,
        "verdict": "estimativo" if mde > THRESH else "confirmatório possível (sem garantia de poder)",
        "best_epochs": {f"f{f}_s{s}": json.loads((a.runs / f"{a.arm}_{a.k}_f{f}_s{s}" / "run.json").read_text())["best_epoch"]
                        for f, s in per_run},
        "runs": {f"f{f}_s{s}": {"pooled": v["pooled"], "per_class": v["per_class"], "by_driver": v["by_driver"]}
                 for (f, s), v in per_run.items()},
    }
    print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=1, ensure_ascii=False))
    if a.out:
        a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
