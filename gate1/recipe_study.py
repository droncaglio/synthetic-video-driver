"""Gate 1: estudo de estabilização da receita (emenda pré-A, 2026-12-26), com Telegram.

Só o braço R, só os motoristas de desenvolvimento: o TESTE NÃO É ABERTO (train.py sem --eval-test) e nenhum
sintético entra. Cada variante = 4 divisões × N sementes; ao fim de cada variante roda analyze_power.py e manda a
linha-resumo (ruído R×R, efeito mínimo). Critério de escolha fixado antes, no vault (p2-gate1-plano, emenda pré-A).

NÃO rodar duas instâncias na mesma pasta ao mesmo tempo (não há trava). Perda não finita encerra o treino.
Fila retomável: pula treinos com run.json; treino interrompido recomeça do zero; treino que falha é refeito uma vez
com a mesma semente (pré-registro) e, se falhar de novo, a fila segue e avisa.
Telegram (só texto, nenhum quadro sai da máquina): início, cada treino concluído, falhas, resumo por variante,
pulso a cada --heartbeat_h horas e resumo final. Sem .env, roda mudo. O progresso também aparece no terminal.

Uso (raiz do repo, env p2-video, dentro do tmux):
  python gate1/recipe_study.py --list
  python gate1/recipe_study.py --smoke            # ~10 min: 1 treino curtinho por variante, em <runs>_smoke
  python gate1/recipe_study.py                    # tudo (V2, V5, V3, V4), 2 treinos em paralelo na GPU
  python gate1/recipe_study.py --variants V0,V0i1 --seed-start 3   # remedição de V0 + ruído do sorteio (2027-01-02)
"""
import argparse, json, os, pathlib, shutil, subprocess, sys, threading, time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.notifications.telegram import TelegramNotifier  # noqa: E402

# Ordem = prioridade. V0 (receita original) já rodou em gate1_runs/R_k5_f*_s* (2026-12-23).
# Critério de escolha e ordem fixados antes de rodar (vault: p2-gate1-plano, "Emenda pré-A"). V1 (só pesos finais
# com lr 5e-4) foi descartada na revisão: épocas fixas sem média não reduziram o ruído nas curvas de V0.
BASE = ["--steps", "7400", "--warmup-steps", "740", "--select", "last", "--lr", "1e-4", "--ema", "0.999"]
VARIANTS = {
    # Experimento de ruído do sorteio (2027-01-02): receita original com sorteios novos (sementes 3–5) e, para cada
    # sorteio, uma 2ª inicialização (init = semente + 100). V0 = remedição da vencedora; V0i1 = mesmo sorteio, outra init.
    "V0": dict(k="k5", args=[], desc="receita original (padrões do train.py), init = semente"),
    "V0i1": dict(k="k5", args=[], init_offset=100, desc="receita original, MESMO sorteio, init = semente + 100"),
    "V2": dict(k="k5", args=BASE, desc="7400 passos fixos, cosseno até zero, lr 1e-4, EMA 0,999, pesos finais"),
    "V5": dict(k="k5", args=BASE + ["--balanced"], desc="V2 + lotes balanceados (1 positivo por classe), CE sem peso"),
    "V3": dict(k="k5", args=BASE + ["--backbone-lr-mult", "0.1", "--freeze-bn"],
               desc="V2 + backbone com lr 10× menor + BatchNorm congelado"),
    "V4": dict(k="k10", args=BASE, desc="receita V2 com k = 10 (aninhado no k = 5); informativo, não concorre"),
}

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.expanduser("~/Documentos/Daniel/data/driveandact"))
ap.add_argument("--runs", default=os.path.expanduser("~/Documentos/Daniel/data/gate1_runs/recipe"))
ap.add_argument("--variants", default=",".join(VARIANTS))
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--seed-start", type=int, default=0, help="1ª semente (3 = remedição com sorteios novos de splits_ext.json)")
ap.add_argument("--parallel", type=int, default=2, help="treinos simultâneos na GPU")
ap.add_argument("--workers", type=int, default=6, help="workers do DataLoader por treino")
ap.add_argument("--batch", type=int, default=16, help="lote (receita = 16; menor só para teste local)")
ap.add_argument("--heartbeat_h", type=float, default=6.0)
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--list", action="store_true")
a = ap.parse_args()

PY = sys.executable
D = pathlib.Path(a.data)
CSV = D / "ann/activities_3s/a_column_driver/midlevel.chunks_90.csv"
CACHE = D / "cache_a_column_driver"
RUNS = pathlib.Path(a.runs + ("_smoke" if a.smoke else ""))
names = [v.strip() for v in a.variants.split(",") if v.strip()]
for v in names:
    if v not in VARIANTS:
        raise SystemExit(f"variante desconhecida: {v} (conhecidas: {', '.join(VARIANTS)})")
folds, seeds = ([0], [0]) if a.smoke else (range(4), range(a.seed_start, a.seed_start + a.seeds))
JOBS = [(v, f, s) for v in names for f in folds for s in seeds]


def out_dir(v, f, s):
    return RUNS / v / f"R_{VARIANTS[v]['k']}_f{f}_s{s}"


def esc(x):
    return str(x).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def fmt_h(sec):
    h, m = int(sec // 3600), int(sec % 3600 // 60)
    return f"{h}h{m:02d}m" if h else f"{m}min"


def tail(path, n=12):
    try:
        return "\n".join(pathlib.Path(path).read_text(errors="replace").splitlines()[-n:])[-2500:]
    except Exception:
        return "(sem log)"


def gpu_status():
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,memory.used,memory.total",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout.strip()
        t, u, mu, mt = [x.strip() for x in q.split(",")]
        return f"GPU {t}°C, {u}% uso, {int(mu) // 1024}/{int(mt) // 1024} GB"
    except Exception as e:
        return f"GPU: nvidia-smi falhou ({type(e).__name__})"


def say(msg, tg_msg=None):
    print(time.strftime("%F %T"), msg, flush=True)
    if tg_msg is not None:
        tg.send_message(tg_msg)


def run_job(v, f, s):
    """Roda um treino (1 retentativa). Devolve (ok, macro-F1 dev, segundos)."""
    out = out_dir(v, f, s)
    log = out.with_suffix(".log")
    for attempt in (1, 2):
        shutil.rmtree(out, ignore_errors=True)  # sem run.json = incompleto: recomeça do zero
        cmd = [PY, "gate1/train.py", "--csv", CSV, "--cache", CACHE, "--fold", f, "--seed", s, "--k", VARIANTS[v]["k"],
               "--arm", "R", "--out", out, "--workers", a.workers, "--batch", a.batch, *VARIANTS[v]["args"]]
        if VARIANTS[v].get("init_offset"):
            cmd += ["--init-seed", s + VARIANTS[v]["init_offset"]]
        if a.smoke:
            cmd += ["--smoke", "64"]
        t0 = time.time()
        with open(log, "a") as fh:
            fh.write(f"\n$ {' '.join(map(str, cmd))}  (tentativa {attempt})\n"); fh.flush()
            rc = subprocess.run(list(map(str, cmd)), cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
        if rc == 0 and (out / "run.json").exists():
            return True, json.loads((out / "run.json").read_text())["val_macro_f1"], time.time() - t0
        say(f"falhou {v} f{f} s{s} (tentativa {attempt}, código {rc})",
            f"⚠️ <b>Treino falhou</b> <code>{v} f{f} s{s}</code> (tentativa {attempt}, código {rc})\n"
            f"<pre>{esc(tail(log))}</pre>")
    return False, None, 0.0


def power_json(v):
    return RUNS / v / f"power_s{a.seed_start}-{a.seed_start + a.seeds - 1}.json"


def analyze(v, runs=None, k=None, seeds=None, seed_start=None, out=None):
    if a.smoke:
        return "(smoke: sem análise)"
    cmd = [PY, "-I", "gate1/analyze_power.py", "--runs", runs or RUNS / v, "--k", k or VARIANTS[v]["k"],
           "--seeds", str(seeds or a.seeds), "--seed-start", str(a.seed_start if seed_start is None else seed_start),
           "--quiet"]
    if out is not False:
        cmd += ["--out", out or power_json(v)]
    p = subprocess.run(list(map(str, cmd)), cwd=ROOT, capture_output=True, text=True)
    if p.returncode == 0 and p.stdout.strip():
        return p.stdout.strip()
    err = p.stderr.strip().splitlines()
    return f"análise falhou: {err[-1] if err else p.returncode}"


tg = TelegramNotifier.from_env()
state = {"t0": time.time(), "done": 0, "failed": [], "running": set(), "times": []}
lock = threading.Lock()


def heartbeat():
    while True:
        time.sleep(a.heartbeat_h * 3600)
        with lock:
            run = ", ".join(sorted(state["running"])) or "-"
            done = state["done"]
        tg.send_message(f"💓 <b>Pulso do estudo de receita</b> ({fmt_h(time.time() - state['t0'])})\n"
                        f"{done}/{len(JOBS)} treinos prontos; rodando: <code>{esc(run)}</code>\n{gpu_status()}")


def worker(queue, results):
    while True:
        with lock:
            if not queue:
                return
            v, f, s = queue.pop(0)
            tag = f"{v} f{f} s{s}"
            state["running"].add(tag)
        say(f"início {tag}")
        ok, f1, sec = run_job(v, f, s)
        with lock:
            state["running"].discard(tag); state["done"] += 1
            results[(v, f, s)] = ok
            if ok:
                state["times"].append(sec)
            else:
                state["failed"].append(tag)
            done = state["done"]
            eta = (sum(state["times"]) / len(state["times"]) * (len(JOBS) - done) / a.parallel) if state["times"] else 0
            variant_done = all((v, ff, ss) in results for ff in folds for ss in seeds)
        if ok:
            say(f"fim {tag}: macro-F1 dev {f1:.3f} ({fmt_h(sec)}) [{done}/{len(JOBS)}]",
                f"✅ <code>{tag}</code>: macro-F1 dev {f1:.3f} ({fmt_h(sec)}) [{done}/{len(JOBS)}, faltam ~{fmt_h(eta)}]")
        if variant_done:
            if all(results[(v, ff, ss)] for ff in folds for ss in seeds):
                line = analyze(v)
                say(f"variante {v} completa: {line}",
                    f"📊 <b>Variante {v} completa</b> — {esc(VARIANTS[v]['desc'])}\n{esc(line)}")
            else:
                say(f"variante {v} incompleta (falhas)", f"❌ <b>Variante {v}</b> ficou incompleta (ver falhas)")


def main():
    if a.list:
        for v, c in VARIANTS.items():
            print(f"{v}: k={c['k']} | {c['desc']} | {' '.join(c['args'])}")
        print(f"{len(JOBS)} treinos na fila para {names} ({len(folds)} divisões × {len(seeds)} sementes)")
        return
    for p in (CSV, CACHE / "index.json"):
        if not p.exists():
            raise SystemExit(f"não encontrei {p}")
    RUNS.mkdir(parents=True, exist_ok=True)
    queue = [j for j in JOBS if not (out_dir(*j) / "run.json").exists()]
    results = {j: True for j in JOBS if j not in queue}
    state["done"] = len(results)
    for v in names:
        (RUNS / v).mkdir(exist_ok=True)
    tg.send_separator()
    say(f"estudo de receita: {len(queue)} treinos a rodar ({len(JOBS) - len(queue)} já prontos), {a.parallel} em paralelo",
        f"🚀 <b>{'SMOKE ' if a.smoke else ''}Estudo de receita (Gate 1, só R, sem teste)</b>\n"
        f"Variantes: {esc(', '.join(names))}\n{len(queue)} treinos a rodar ({len(JOBS) - len(queue)} já prontos), "
        f"{a.parallel} em paralelo\nSaída: <code>{esc(RUNS)}</code>")
    threading.Thread(target=heartbeat, daemon=True).start()
    ths = [threading.Thread(target=worker, args=(queue, results)) for _ in range(max(1, a.parallel))]
    for t in ths:
        t.start(); time.sleep(5)  # escalona o início (download/hub e cache de disco)
    for t in ths:
        t.join()
    for v in names:  # variantes completadas num processo anterior (queda/retomada) ainda sem análise
        if not a.smoke and not power_json(v).exists() and all(results.get((v, f, s)) for f in folds for s in seeds):
            say(f"variante {v}: {analyze(v)}")
    lines = [f"{v}: {esc(json.loads(power_json(v).read_text())['summary_line'] if power_json(v).exists() else '(sem análise)')}"
             for v in names]
    # V0 = receita original, rodada antes em <runs>/.. (gate1_runs/R_k5_f*_s*): calculada agora, não digitada
    draw = ""
    if not a.smoke and {"V0", "V0i1"} <= set(names):
        p = subprocess.run([PY, "-I", "gate1/analyze_draw_noise.py", "--a", str(RUNS / "V0"), "--b", str(RUNS / "V0i1"),
                            "--seeds", str(a.seeds), "--seed-start", str(a.seed_start),
                            "--out", str(RUNS / "draw_noise.json"), "--quiet"], cwd=ROOT, capture_output=True, text=True)
        draw = p.stdout.strip() or f"análise do sorteio falhou: {(p.stderr.strip().splitlines() or ['?'])[-1]}"
        say(f"ruído do sorteio: {draw}")
    v0 = (analyze("V0", runs=RUNS.parent, k="k5", seeds=3, seed_start=0, out=False)
          if (RUNS.parent / "R_k5_f0_s0" / "run.json").exists() else "(não encontrada)")
    fail = f"\n❌ Falharam: {esc(', '.join(state['failed']))}" if state["failed"] else ""
    say("fim do estudo de receita\n" + "\n".join(lines),
        f"🏁 <b>{'SMOKE ' if a.smoke else ''}Estudo de receita terminou</b> em {fmt_h(time.time() - state['t0'])}\n"
        f"V0 de referência (rodada de 2026-12-23, sementes 0–2): {esc(v0)}\n" + "\n".join(lines) + (f"\n🎲 {esc(draw)}" if draw else "") + fail)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        tg.send_message(f"❌ <b>Estudo de receita caiu</b>: <code>{esc(type(e).__name__)}: {esc(str(e)[:300])}</code>")
        raise
