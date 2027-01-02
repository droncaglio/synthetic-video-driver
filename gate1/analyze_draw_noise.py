"""Gate 1: quanto do ruído de R vem do SORTEIO dos k episódios e quanto da INICIALIZAÇÃO (2027-01-02).

Compara duas pastas com a mesma receita e os mesmos sorteios (mesmas --seed), mudando só --init-seed:
  --a  <runs>/V0    (init = semente)         --b  <runs>/V0i1  (init = semente + 100)
Regra de leitura fixada antes de rodar (vault: p2-gate1-plano, "Experimento do sorteio"):
  - σ_init = DP do macro-F1 agregado (3 motoristas de desenvolvimento) entre inicializações com o MESMO sorteio
    (de (a − b)² / 2 nos 12 pares divisão × sorteio, 12 g.l.);
  - σ_total = DP entre sementes dentro da divisão (sorteio + inicialização; média das variâncias de a e de b);
  - parcela do sorteio NO RUÍDO DE R (não de A − R) = 1 − σ_init² / σ_total²;
  - A − R é pareado no sorteio → EP de treino ≈ √2 · σ_init / (2 · √n); n = ⌈(√2 · σ_init / 0,03)²⌉, teto 10;
    se o EP com esse n ≤ 0,015 → k = 5 viável (robusto se valer também no limite superior do IC de σ_init);
    senão → nem 10 sementes bastam em k = 5 → discutir k = 10 (que reduz também o ruído dentro do sorteio:
    em V4 o ruído TOTAL foi 0,024) ou ensemble; decisão do Daniel;
  - σ_init é TODO o ruído dentro do sorteio (init da cabeça, ordem dos lotes, aumento, não determinismo do cuDNN);
    é limite inferior do EP de A − R: a interação sorteio × braço não é medida aqui (medida depois, pela variação
    das diferenças A − R por sorteio no experimento principal);
  - análogo pré-registrado por motorista, pareado no sorteio: 0,889 × DP das diferenças por motorista (a − b).
Uso: python -I gate1/analyze_draw_noise.py --a <dir> --b <dir> [--seeds 3 --seed-start 3] [--out x.json] [--quiet]
"""
import argparse, json, math, statistics as st
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent))
from analyze_power import f1s, load, mde_factor  # noqa: E402  (mesma definição de métrica)

FOLDS, TARGET_SE, CAP = range(4), 0.015, 10


def runs(d, k, seeds):
    out = {}
    for f in FOLDS:
        for s in seeds:
            r = d / f"R_{k}_f{f}_s{s}"
            if not (r / "run.json").exists():
                raise SystemExit(f"falta {r}/run.json")
            j = json.loads((r / "run.json").read_text())
            rows = load(r)
            drv = sorted({x[1] for x in rows}, key=int)
            f1_chk = st.mean(f1s([(y, p) for _, _, y, p in rows]))
            if abs(f1_chk - j["val_macro_f1"]) > 1e-6:
                raise SystemExit(f"{r}: macro-F1 recalculado {f1_chk:.6f} ≠ run.json {j['val_macro_f1']:.6f}")
            out[(f, s)] = {"cfg": j["config"], "val_sig": sorted((x[0], x[1], x[2]) for x in rows),
                           "pooled": st.mean(f1s([(y, p) for _, _, y, p in rows])),
                           "by_driver": {dk: st.mean(f1s([(y, p) for _, d2, y, p in rows if d2 == dk])) for dk in drv}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, type=Path); ap.add_argument("--b", required=True, type=Path)
    ap.add_argument("--k", default="k5")
    ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--seed-start", type=int, default=3)
    ap.add_argument("--out", type=Path); ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    seeds = range(a.seed_start, a.seed_start + a.seeds)
    A, B = runs(a.a, a.k, seeds), runs(a.b, a.k, seeds)

    same = ("fold", "seed", "k", "arm", "lr", "epochs", "warmup", "patience", "batch", "wd", "select", "ema",
            "steps", "warmup_steps", "balanced", "balance", "freeze_bn", "backbone_lr_mult", "smoke", "eval_test",
            "train", "draw_sha256", "hub", "splits")
    for key in A:
        ca, cb = A[key]["cfg"], B[key]["cfg"]
        diff = [x for x in same if ca.get(x) != cb.get(x)]
        if diff:
            raise SystemExit(f"{key}: a e b diferem além da inicialização: {diff}")
        if ca.get("init_seed") == cb.get("init_seed"):
            raise SystemExit(f"{key}: a e b têm a mesma init_seed ({ca.get('init_seed')})")
        if ca.get("smoke") or ca.get("eval_test"):
            raise SystemExit(f"{key}: treino de smoke ou com teste aberto")
        if A[key]["val_sig"] != B[key]["val_sig"]:
            raise SystemExit(f"{key}: conjuntos de validação diferentes")

    pairs = [A[k]["pooled"] - B[k]["pooled"] for k in A]
    var_init = st.mean(d * d / 2 for d in pairs)
    df = len(pairs)
    var_total = st.mean(st.mean(st.variance([X[(f, s)]["pooled"] for s in seeds]) for f in FOLDS) for X in (A, B))
    sd_init, sd_total = var_init ** 0.5, var_total ** 0.5
    from scipy import stats  # obrigatório (também usado em mde_factor)
    ci = (sd_init * (df / stats.chi2.ppf(0.975, df)) ** 0.5, sd_init * (df / stats.chi2.ppf(0.025, df)) ** 0.5)
    share = max(0.0, 1 - var_init / var_total) if var_total > 0 else float("nan")
    n_of = lambda sd: min(CAP, max(1, math.ceil((math.sqrt(2) * sd / 0.03) ** 2)))
    se_of = lambda sd, n: math.sqrt(2) * sd / (2 * math.sqrt(n))  # média de 4 divisões × n sementes, pesos iguais
    n = n_of(sd_init); se = se_of(sd_init, n)
    n_hi = n_of(ci[1]); se_hi = se_of(ci[1], n_hi)
    drv = sorted(next(iter(A.values()))["by_driver"], key=int)
    dd = [A[k]["by_driver"][x] - B[k]["by_driver"][x] for k in A for x in drv]
    c, _ = mde_factor()
    mde_same = c * st.stdev(dd)
    if se <= TARGET_SE:
        verdict = "k = 5 viável" + (" (robusto no limite superior do IC)" if se_hi <= TARGET_SE else
                                    " (FRÁGIL: no limite superior do IC não chega a 0,015)")
    else:
        verdict = "nem 10 sementes bastam em k = 5: discutir k = 10 ou ensemble (decisão do Daniel)"
    res = {"sd_init": sd_init, "sd_init_ci95": ci, "df_init": df, "sd_total_between_seeds": sd_total,
           "seeds_needed_at_ci_upper": n_hi, "train_se_at_ci_upper": se_hi,
           "pair_diffs": {f"f{f}_s{s}": A[(f, s)]["pooled"] - B[(f, s)]["pooled"] for f, s in A},
           "draw_share_of_variance": share, "seeds_needed": n, "train_se_at_n": se, "target_se": TARGET_SE,
           "mde_per_driver_same_draw": mde_same, "mean_pooled_a": st.mean(v["pooled"] for v in A.values()),
           "mean_pooled_b": st.mean(v["pooled"] for v in B.values()), "verdict": verdict,
           "pairs": {f"f{f}_s{s}": {"a": A[(f, s)]["pooled"], "b": B[(f, s)]["pooled"]} for f, s in A}}
    big = max(abs(d) for d in pairs)
    line = (f"σ_dentro-do-sorteio {sd_init:.3f} (IC {ci[0]:.3f}–{ci[1]:.3f}; maior |a−b| {big:.3f}) vs σ_entre-sementes "
            f"{sd_total:.3f} → sorteio ≈ {100 * share:.0f}% do ruído de R (não de A−R) | n = {n} sementes → EP {se:.3f} "
            f"(no limite sup. do IC: n = {n_hi}, EP {se_hi:.3f}) | efeito mínimo por motorista, mesmo sorteio "
            f"(informativo) {mde_same:.3f} | {verdict}")
    res["summary_line"] = line
    print(line if a.quiet else json.dumps({k: v for k, v in res.items() if k != "pairs"}, indent=1, ensure_ascii=False))
    if a.out:
        a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
