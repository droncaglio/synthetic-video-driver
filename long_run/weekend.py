"""Fila longa de geração na GPU (pensada para ~2 dias sem supervisão), com notificações no Telegram.

Roda as etapas em ordem de prioridade; cada etapa chama os scripts já validados (gate0/run_gen.py,
gate05/edit_anchors.py), que são retomáveis (pulam o que já existe). Se uma etapa falhar, avisa no
Telegram com o fim do log e segue para a próxima: uma falha não derruba o fim de semana.

Telegram: início/fim de cada etapa, progresso a cada ~20% dos clips (com ETA), erros, pulso a cada
6 h (GPU, disco, etapa atual) e resumo final. SÓ TEXTO: nenhuma imagem sai da máquina (rostos reais).
Credenciais: .env na raiz do repo (TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID); sem .env, roda mudo.

Uso (na raiz do repo, env p2-video, dentro do tmux):
  python long_run/weekend.py --smoke      # ~15 min: 1 clip curto por tipo de etapa, em <data>/smoke
  python long_run/weekend.py              # a fila completa
  python long_run/weekend.py --list       # mostra as etapas e quantos jobs cada uma tem
  python long_run/weekend.py --from 3     # recomeça a partir da etapa 3 (1-based)
"""
import argparse, json, os, pathlib, shutil, subprocess, sys, threading, time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.notifications.telegram import TelegramNotifier  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.expanduser("~/Documentos/Daniel/data/coamo_gate0"))
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--list", action="store_true")
ap.add_argument("--from", dest="start", type=int, default=1)
ap.add_argument("--heartbeat_h", type=float, default=6.0)
a = ap.parse_args()

D = pathlib.Path(a.data)
PY = sys.executable
LOGS = ROOT / "long_run" / "logs"; LOGS.mkdir(parents=True, exist_ok=True)
tg = TelegramNotifier.from_env()

# Ordem = prioridade (o mais valioso primeiro, caso algo pare no meio).
# Saídas em pastas onde os gêmeos neutros já existem -> os neutros são pulados (mesma seed e negativo).
STAGES = [
    dict(name="ids8_sono", kind="wan", anchors="anchors_g05/ids", classes="yawning,microsleep", out="out_g05", seeds="0",
         desc="8 identidades × bocejo v3 + microssono"),
    dict(name="semcinto_acoes", kind="wan", anchors="anchors_g05/nobelt", classes="smoking,phone_call,eating,drinking",
         out="out_g05", seeds="0", desc="6 âncoras sem cinto × fumar/celular/comer/beber"),
    dict(name="orig_bocejo_v3", kind="wan", anchors="anchors", classes="yawning", out="out_v3", seeds="0",
         link_neutrals_from="out_v2", desc="6 âncoras originais × bocejo v3 (neutro reaproveitado da v2)"),
    dict(name="qwen_ids_4ancoras", kind="qwen", only="a_12h24,a_12h40,a_12h49,a_12h57",
         edits="id_woman40,id_woman30,id_man60,id_man25", copy_to="anchors_g05/ids2",
         desc="Qwen: 4 identidades nas outras 4 âncoras (16 imagens)"),
    dict(name="ids16_acoes", kind="wan", anchors="anchors_g05/ids2", classes="smoking,phone_call,eating,drinking",
         out="out_g05", seeds="0", desc="16 identidades novas × 4 ações + neutro"),
    dict(name="ids8_seed1", kind="wan", anchors="anchors_g05/ids", classes="smoking,phone_call,eating,drinking",
         out="out_g05", seeds="1", desc="8 identidades × 4 ações + neutro, seed 1 (variabilidade)"),
]


def sh(cmd, log_path):
    """Roda um comando com saída para arquivo de log; devolve o código de saída."""
    with open(log_path, "a") as f:
        f.write(f"\n$ {' '.join(map(str, cmd))}\n"); f.flush()
        return subprocess.run(list(map(str, cmd)), cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode


def tail(path, n=15):
    try:
        return "\n".join(pathlib.Path(path).read_text(errors="replace").splitlines()[-n:])[-3000:]
    except Exception:
        return "(sem log)"


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def gpu_status():
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,memory.used,memory.total",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout.strip()
        t, u, mu, mt = [x.strip() for x in q.split(",")]
        return f"GPU {t}°C, {u}% uso, {int(mu) // 1024}/{int(mt) // 1024} GB"
    except Exception as e:
        return f"GPU: nvidia-smi falhou ({type(e).__name__})"


def disk_free():
    return f"disco livre: {shutil.disk_usage(D).free / 2**30:.0f} GB"


def fmt_h(sec):
    h, m = int(sec // 3600), int(sec % 3600 // 60)
    return f"{h}h{m:02d}m" if h else f"{m}min"


def read_log(logfile, ids):
    """Últimos registros do log.jsonl do run_gen para os ids desta etapa."""
    recs = {}
    if logfile.exists():
        for line in logfile.read_text().splitlines():
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("id") in ids:
                recs[r["id"]] = r
    return recs


state = {"stage": "-", "t0": time.time(), "done": 0, "errors": 0}
summary = []


def heartbeat():
    while True:
        time.sleep(a.heartbeat_h * 3600)
        tg.send_message(f"💓 <b>Pulso</b> ({fmt_h(time.time() - state['t0'])} rodando)\n"
                        f"Etapa: <code>{esc(state['stage'])}</code>\n{gpu_status()}\n{disk_free()}")


def run_wan(st, n_label, log_path, smoke):
    anchors = D / st["anchors"]
    if not anchors.exists() or not any(anchors.glob("*.png")):
        raise RuntimeError(f"sem âncoras em {anchors}")
    out = D / st["out"]
    jobs = D / f"jobs_{st['name']}.jsonl"
    if sh([PY, "gate0/make_jobs.py", "--anchors", anchors, "--out", jobs, "--classes", st["classes"],
           "--seeds", st["seeds"]], log_path):
        raise RuntimeError("make_jobs falhou")
    if st.get("link_neutrals_from"):  # reaproveita o gêmeo neutro já gerado (mesmo prompt e negativo)
        (out / "wan5b").mkdir(parents=True, exist_ok=True)
        for src in (D / st["link_neutrals_from"] / "wan5b").glob("*__neutral__neu__*.mp4"):
            dst = out / "wan5b" / src.name
            if not dst.exists():
                dst.symlink_to(src.resolve())
    all_ids = [json.loads(l)["id"] for l in open(jobs)]
    if smoke:
        all_ids = all_ids[:1]
    todo = [i for i in all_ids if not (out / "wan5b" / f"{i}.mp4").exists()]
    tg.send_message(f"▶️ <b>Etapa {n_label}</b>: {esc(st['desc'])}\n{len(todo)} clips a gerar "
                    f"(de {len(all_ids)}; o resto já existe)\nprevisão ~{fmt_h(len(todo) * 815)}")
    if not todo:
        return 0, 0
    cmd = [PY, "gate0/run_gen.py", "--model", "wan5b", "--jobs", jobs, "--out", out]
    if smoke:
        cmd += ["--limit", "1", "--steps", "2"]
    logfile = out / "wan5b" / "log.jsonl"
    before = {k: v.get("seconds") for k, v in read_log(logfile, set(todo)).items()}
    proc = subprocess.Popen(list(map(str, cmd)), cwd=ROOT, stdout=open(log_path, "a"), stderr=subprocess.STDOUT)
    step = max(1, len(todo) // 5); last_report = 0; t0 = time.time()
    while proc.poll() is None:
        time.sleep(60)
        recs = {k: v for k, v in read_log(logfile, set(todo)).items() if before.get(k) != v.get("seconds")}
        done = len(recs); errs = sum("error" in r for r in recs.values())
        if done - last_report >= step:
            last_report = done
            per = (time.time() - t0) / max(done, 1)
            tg.send_message(f"⏳ <code>{esc(st['name'])}</code>: {done}/{len(todo)} clips"
                            f"{f', {errs} com erro' if errs else ''}\n~{per / 60:.1f} min/clip, "
                            f"faltam ~{fmt_h(per * (len(todo) - done))}")
    recs = {k: v for k, v in read_log(logfile, set(todo)).items() if before.get(k) != v.get("seconds")}
    errs = [r for r in recs.values() if "error" in r]
    if errs:
        tg.send_message(f"⚠️ <code>{esc(st['name'])}</code>: {len(errs)} clip(s) com erro. Primeiro:\n"
                        f"<code>{esc(errs[0]['id'])}</code>\n<pre>{esc(errs[0]['error'][:600])}</pre>")
    if proc.returncode:
        raise RuntimeError(f"run_gen saiu com código {proc.returncode}")
    return len(recs) - len(errs), len(errs)


def run_qwen(st, n_label, log_path, smoke):
    edits_out = D / ("smoke_edits" if smoke else "edits")
    only, edits = st["only"], st["edits"]
    if smoke:
        only, edits = only.split(",")[0], edits.split(",")[0]
    n = len(only.split(",")) * len(edits.split(","))
    tg.send_message(f"▶️ <b>Etapa {n_label}</b>: {esc(st['desc'])}\nprevisão ~{fmt_h(n * 515)}")
    cmd = [PY, "gate05/edit_anchors.py", "--model", "qwen", "--anchors", D / "anchors", "--out", edits_out,
           "--only", only, "--edits", edits] + (["--steps", "2"] if smoke else [])
    if sh(cmd, log_path):
        raise RuntimeError("edit_anchors falhou")
    dst = D / (("smoke_" + st["copy_to"].replace("/", "_")) if smoke else st["copy_to"]); dst.mkdir(parents=True, exist_ok=True)
    copied = 0
    for anc in only.split(","):
        for e in edits.split(","):
            src = edits_out / "qwen" / f"{anc}__{e}__s0.png"
            if src.exists():
                shutil.copy(src, dst / f"{anc}-{e.removeprefix('id_')}.png"); copied += 1
    if copied < n:
        raise RuntimeError(f"só {copied}/{n} edições saíram (ver edits/qwen/log.jsonl)")
    return copied, 0


def main():
    if a.list:
        for i, st in enumerate(STAGES, 1):
            print(f"{i}. {st['name']:18s} {st['desc']}")
        return
    stages = STAGES
    if a.smoke:  # 1 etapa de cada tipo, 2 passos de difusão, em pastas separadas
        D_smoke = D / "smoke"; D_smoke.mkdir(exist_ok=True)
        stages = [dict(STAGES[0], out="smoke/out", name="smoke_wan"),
                  dict(STAGES[3], name="smoke_qwen")]
    tg.send_separator()
    tg.send_message(f"🚀 <b>{'SMOKE ' if a.smoke else ''}Fila longa P2 iniciada</b>\n"
                    + "\n".join(f"{i}. {esc(s['desc'])}" for i, s in enumerate(stages, 1) if i >= a.start)
                    + f"\n{gpu_status()}\n{disk_free()}")
    if not a.smoke:
        threading.Thread(target=heartbeat, daemon=True).start()
    for i, st in enumerate(stages, 1):
        if i < a.start:
            continue
        n_label = f"{i}/{len(stages)}"
        state["stage"] = f"{n_label} {st['name']}"
        log_path = LOGS / f"{time.strftime('%Y%m%d_%H%M')}_{st['name']}.log"
        t0 = time.time()
        try:
            ok, err = (run_wan if st["kind"] == "wan" else run_qwen)(st, n_label, log_path, a.smoke)
            summary.append(f"✅ {st['name']}: {ok} ok, {err} erro(s), {fmt_h(time.time() - t0)}")
            tg.send_message(f"✅ <b>Etapa {n_label} concluída</b>: <code>{esc(st['name'])}</code>\n"
                            f"{ok} ok, {err} erro(s) em {fmt_h(time.time() - t0)}")
        except Exception as e:
            summary.append(f"❌ {st['name']}: {type(e).__name__}: {e}")
            tg.send_message(f"❌ <b>Etapa {n_label} falhou</b>: <code>{esc(st['name'])}</code>\n"
                            f"<code>{esc(type(e).__name__)}: {esc(str(e)[:300])}</code>\n"
                            f"<pre>{esc(tail(log_path))}</pre>\nSigo para a próxima etapa.")
    tg.send_message(f"🏁 <b>{'SMOKE ' if a.smoke else ''}Fila longa terminou</b> em {fmt_h(time.time() - state['t0'])}\n"
                    + "\n".join(esc(s) for s in summary) + f"\n{gpu_status()}\n{disk_free()}")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
