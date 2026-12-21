"""Mineração de positivos REAIS no Canal1 (motorista, IR): celular, bebida, comida, cigarro.

1. Usa a varredura (scan_hd.py) para abrir só os trechos com rosto no banco.
2. Amostra 1 quadro a cada 5 s em 1280x720 e passa o OWLv2 (Apache-2.0, vocabulário aberto) na GPU.
3. Junta detecções próximas em eventos, corta um clipe de 12 s de cada um e monta uma página de
   revisão local (revisar.html) para uma pessoa dar o veredito.

O detector PROPÕE, não rotula: em IR ele acha bem "objeto na mão", mas troca o nome (garrafa vira
celular) e confunde unha/reflexo com cigarro. O rótulo é sempre o da revisão humana.
Bocejo e microssono não têm objeto e ficam fora desta passada.

Retomável por vídeo. Telegram: início, a cada 5% e fim, SÓ números. Clipes e quadros ficam locais.
Uso: python long_run/mine_positives.py --smoke        # 2 vídeos com casos conhecidos, pasta separada
     python long_run/mine_positives.py                # tudo
     python long_run/mine_positives.py --only-events  # refaz eventos/clipes/página, sem GPU
"""
import argparse, csv, html, json, os, pathlib, queue, subprocess, sys, threading, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL = "google/owlv2-base-patch16-ensemble"
PROMPTS = {  # frase -> grupo
    "a cell phone": "celular", "a hand holding a phone": "celular",
    "a cup": "bebida", "a bottle": "bebida", "a drinking glass": "bebida",
    "a sandwich": "comida", "a snack": "comida",
    "a radio microphone": "radio", "a cigarette": "cigarro",
}
# Distratores: disputam a caixa com as classes acima e são descartados quando ganham.
# Sem eles a aliança do motorista vira "cigarro" com nota 0,7 e a mão no rosto vira "celular".
DISTRACT = ["a ring", "a finger", "a hand", "a shirt button", "a wristwatch", "an ear", "eyeglasses",
            "a seat belt", "a steering wheel", "a car seat", "text"]
W, H, EVERY = 1280, 720, 5
KEEP = 0.08                       # tudo acima disto fica no JSON (permite mudar o corte sem GPU)
MIN_OBJ, MIN_CIG = 0.18, 0.30     # corte para virar evento
MAX_AREA = 0.12                   # caixa maior que isto é corpo/banco, não objeto
SMOKE = ("20260526090000_", "20260527070000_")  # 6213: celular na mão; bebendo
SENT = object()

ap = argparse.ArgumentParser()
data = os.path.expanduser("~/Documentos/Daniel/data/coamo_gate0")
ap.add_argument("--root", default=os.path.expanduser("~/HD_3.6TB/pegoretti/coleta_coamo"))
ap.add_argument("--scan", default=f"{data}/scan")
ap.add_argument("--out", default=None, help="padrão: <data>/mining (ou mining_smoke com --smoke)")
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--readers", type=int, default=4)
ap.add_argument("--top", type=int, default=60, help="máximo de clipes por grupo e caminhão (cigarro: metade)")
ap.add_argument("--match", default="", help="só vídeos cujo nome contém este texto")
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--only-events", action="store_true")
a = ap.parse_args()
OUT = pathlib.Path(a.out or f"{data}/{'mining_smoke' if a.smoke else 'mining'}")

try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except ImportError:
    FFMPEG = "ffmpeg"


def videos():
    """Canal1 com rosto, alternando caminhões (resultado parcial já cobre os três)."""
    by_v = defaultdict(list)
    for js in sorted((pathlib.Path(a.scan) / "json").glob("*/*Canal1*.json")):
        d = json.loads(js.read_text())
        ts = {int(r[0]) + k for r in d["rows"] if r[2] > 0 for k in range(-10, 11, EVERY)}
        ts = {t for t in ts if t >= 0}
        if not ts or a.match not in js.name or (a.smoke and not any(f"Regular_{s}" in js.name for s in SMOKE)):
            continue
        by_v[d["summary"]["vehicle"]].append({"key": js.stem, "vehicle": d["summary"]["vehicle"],
                                              "file": d["summary"]["file"], "ts": ts})
    out = []
    while any(by_v.values()):
        out += [xs.pop(0) for xs in by_v.values() if xs]
    return out


def det_path(v):
    return OUT / "det" / v["vehicle"] / f"{v['key']}.json"


def frame_path(key, t):
    return OUT / "frames" / key / f"{t:05d}.jpg"


def read_video(v, q, stop):
    """Thread leitora: decodifica quadros-chave e enfileira só os instantes com rosto."""
    n, err, proc = 0, None, None
    try:
        # stderr em arquivo: com PIPE, um vídeo corrompido encheria o buffer e travaria o ffmpeg
        log = OUT / "logs" / f"{v['key']}.log"
        with open(log, "wb") as ferr:
            proc = subprocess.Popen(
                [FFMPEG, "-hide_banner", "-loglevel", "error", "-threads", "2", "-skip_frame", "nokey",
                 "-i", str(pathlib.Path(a.root) / v["file"]), "-vf", f"fps=1/{EVERY},scale={W}:{H}",
                 "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE, stderr=ferr)
            i = 0
            while not stop.is_set():
                buf = proc.stdout.read(W * H)
                if len(buf) < W * H:
                    break
                if i * EVERY in v["ts"]:
                    q.put((v, i * EVERY, np.frombuffer(buf, np.uint8).reshape(H, W))); n += 1
                i += 1
        if stop.is_set():
            proc.kill()
        proc.wait()
        err = log.read_text(errors="replace")[-300:].strip() or None
        if not err:
            log.unlink()
    except Exception as e:
        err = repr(e)
    q.put((v, SENT, (n, err)))


class Detector:
    def __init__(self):
        import torch
        from transformers import AutoTokenizer, Owlv2ForObjectDetection
        self.t = torch
        self.m = Owlv2ForObjectDetection.from_pretrained(MODEL, torch_dtype=torch.float16).cuda().eval()
        tok = AutoTokenizer.from_pretrained(MODEL)
        self.txt = tok(list(PROMPTS) + DISTRACT, padding="max_length", max_length=16, return_tensors="pt").to("cuda")
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device="cuda").view(1, 3, 1, 1)
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device="cuda").view(1, 3, 1, 1)

    def __call__(self, frames):
        t = self.t
        with t.inference_mode():
            x = t.from_numpy(np.stack(frames)).cuda().float()[:, None] / 255
            x = t.nn.functional.pad(x, (0, 0, 0, W - H), value=0.5)  # quadrado, como no processador oficial
            x = t.nn.functional.interpolate(x, (960, 960), mode="bilinear", antialias=True)
            x = ((x - self.mean) / self.std).half()
            n = len(frames)
            o = self.m(pixel_values=x, input_ids=self.txt.input_ids.repeat(n, 1),
                       attention_mask=self.txt.attention_mask.repeat(n, 1))
            s, l = o.logits.float().sigmoid().max(-1)
            s, l, b = s.cpu().numpy(), l.cpu().numpy(), o.pred_boxes.float().cpu().numpy() * W
        res = []
        for k in range(n):
            keep = []
            for j in np.argsort(-s[k]):
                if s[k, j] < KEEP:
                    break
                cx, cy, w, h = b[k, j]
                if l[k, j] >= len(PROMPTS) or w * h > MAX_AREA * W * H:
                    continue
                box = [int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)]
                if all(iou(box, d[2]) < 0.5 or d[1] != int(l[k, j]) for d in keep):
                    keep.append([round(float(s[k, j]), 3), int(l[k, j]), box])
            res.append(keep[:8])
        return res


def iou(p, r):
    iw = min(p[2], r[2]) - max(p[0], r[0]); ih = min(p[3], r[3]) - max(p[1], r[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
    return iw * ih / (area(p) + area(r) - iw * ih)


def detect_all(vids, tg):
    todo = [v for v in vids if not det_path(v).exists()]
    total = sum(len(v["ts"]) for v in todo)
    print(f"{len(vids)} vídeos com rosto, {len(todo)} a fazer, ~{total * EVERY / 3600:.0f} h de vídeo", flush=True)
    if not todo:
        return 0
    det = Detector()
    tg.send_message(f"⛏️ <b>Mineração iniciada</b>\n{len(todo)} vídeos do Canal1, ~{total * EVERY / 3600:.0f} h "
                    f"com rosto, 1 quadro a cada {EVERY} s")
    q, stop = queue.Queue(maxsize=a.batch * 8), threading.Event()
    pool = ThreadPoolExecutor(a.readers)
    for v in todo:
        pool.submit(read_video, v, q, stop)
    rows, batch, ended, fails, streak, seen, hits = defaultdict(list), [], 0, 0, 0, 0, 0
    t0, next_pct, last = time.time(), 5, 0

    def flush():
        nonlocal hits
        if batch:
            for (v, t, im), d in zip(batch, det([f for _, _, f in batch])):
                rows[v["key"]].append([t, d])
                if any(x[0] >= (MIN_CIG if group(x[1]) == "cigarro" else MIN_OBJ) for x in d):
                    hits += 1
                    fp = frame_path(v["key"], t); fp.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(fp), im, [cv2.IMWRITE_JPEG_QUALITY, 88])
            batch.clear()

    try:
        while ended < len(todo):
            v, t, x = q.get()
            if t is not SENT:
                batch.append((v, t, x)); seen += 1
                if len(batch) == a.batch:
                    flush()
                continue
            flush(); ended += 1
            n, err = x
            if n == 0:  # nada lido: não grava, para tentar de novo na próxima execução
                fails += 1; streak += 1
                print(f"SEM QUADROS {v['key']}: {err}", flush=True)
                if streak >= 5:
                    raise RuntimeError("5 vídeos seguidos sem quadros: o HD ainda está montado?")
            else:
                streak = 0
                p = det_path(v); p.parent.mkdir(parents=True, exist_ok=True)
                tmp = p.with_suffix(".part")
                tmp.write_text(json.dumps({"vehicle": v["vehicle"], "file": v["file"], "prompts": list(PROMPTS),
                                           "erro": err, "rows": rows.pop(v["key"], [])}))
                tmp.rename(p)
            el = time.time() - t0; frac = max(seen / total, 1e-9); eta = el / frac - el
            line = (f"{ended}/{len(todo)} vídeos, {seen} quadros ({100 * frac:.0f}%), {seen / el:.0f} quadros/s, "
                    f"{hits} quadros candidatos, faltam ~{max(eta, 0) / 3600:.1f} h")
            if time.time() - last > 20 or ended == len(todo):
                print(line, flush=True); last = time.time()
            if 100 * frac >= next_pct:
                next_pct = (int(100 * frac) // 5 + 1) * 5
                tg.send_message(f"⛏️ Mineração: {line}")
    finally:
        stop.set()
        pool.shutdown(wait=False, cancel_futures=True)
        while True:  # destrava leitores presos em q.put
            try:
                q.get(timeout=1)
            except queue.Empty:
                break
    return fails


def group(label):
    return list(PROMPTS.values())[label]


def events_of(d):
    """Detecções do vídeo -> eventos. Remove objeto parado (sempre no mesmo lugar = parte da cabine)."""
    rows = d["rows"]
    cell = lambda b: ((b[0] + b[2]) // 80, (b[1] + b[3]) // 80)  # centro em células de 40 px
    cand, where = [], defaultdict(set)
    for t, dets in rows:
        for s, l, b in dets:
            if s >= (MIN_CIG if group(l) == "cigarro" else MIN_OBJ):
                cand.append((t, s, group(l), b)); where[cell(b)].add(t)
    fixed = {c for c, ts in where.items() if len(ts) >= 12 and len(ts) > 0.10 * len(rows)}
    evs = []
    for kind in ("objeto", "cigarro"):
        cur = None
        for t, s, g, b in sorted(c for c in cand if (c[2] == "cigarro") == (kind == "cigarro")):
            if cell(b) in fixed:
                continue
            if cur is None or t - cur["fim"] > 15:
                cur = {"vehicle": d["vehicle"], "file": d["file"], "ini": t, "score": 0, "votos": defaultdict(float),
                       "ts": set()}
                evs.append(cur)
            cur["fim"] = t; cur["ts"].add(t); cur["votos"][g] = max(cur["votos"][g], s)
            if s > cur["score"]:
                cur.update(score=s, t=t, box=b)
    for e in evs:
        e["grupo"] = max(e["votos"], key=e["votos"].get)
        e["palpites"] = " ".join(f"{k}:{v:.2f}" for k, v in sorted(e["votos"].items(), key=lambda x: -x[1]))
        e["quadros"] = len(e.pop("ts")); del e["votos"]
    return evs


def cut(e):
    dst = OUT / "clips" / f"{e['id']}.mp4"
    src = pathlib.Path(a.root) / e["file"]
    if not dst.exists():
        tmp = dst.with_suffix(".part.mp4")
        r = subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-ss", str(max(0, e["t"] - 6)), "-i", str(src),
                            "-t", "12", "-an", "-vf", f"scale={W}:{H}", "-c:v", "libx264", "-preset", "veryfast",
                            "-crf", "20", "-pix_fmt", "yuv420p", "-threads", "2", str(tmp)], capture_output=True)
        if r.returncode or not tmp.exists() or tmp.stat().st_size < 10_000:
            return False
        tmp.rename(dst)
    cap = cv2.VideoCapture(str(dst)); fps = cap.get(cv2.CAP_PROP_FPS) or 30; tiles = []
    mid = min(6, e["t"])
    for dt in (-3, 0, 3):
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int((mid + dt) * fps))); ok, im = cap.read()
        im = im if ok else np.zeros((H, W, 3), np.uint8)
        if dt == 0:  # o quadro exato da detecção (o do clipe pode estar ~2 s deslocado)
            det_im = cv2.imread(str(frame_path(e["key"], e["t"])))
            im = det_im if det_im is not None else im
            x1, y1, x2, y2 = e["box"]; cv2.rectangle(im, (x1, y1), (x2, y2), (0, 255, 255), 3)
        tiles.append(cv2.resize(im, (320, 180)))
    strip = np.hstack(tiles)
    cv2.putText(strip, f"{e['id']} {e['palpites']}", (6, 172), 0, .5, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(OUT / "strips" / f"{e['id']}.jpg"), strip)
    return True


PAGE = """<!doctype html><meta charset=utf-8><title>Revisão da mineração</title>
<style>body{font:15px sans-serif;background:#111;color:#eee;margin:16px}video{width:min(100%%,1000px)}
button{font-size:15px;margin:3px;padding:8px}.on{background:#fd0}#i{color:#aaa}</style>
<div id=n></div><video id=v controls autoplay muted loop></video><div id=i></div><div id=b></div>
<p>Teclas: número = veredito, ← → = navegar. Fica salvo neste navegador.
<button onclick=exp()>Baixar vereditos.csv</button></p>
<script>const E=%s,C=["celular_ligacao","celular_mexendo","bebendo","comendo","fumando","radio","mao_no_rosto","outro","nada"];
const K="mineracao:"+location.pathname;let R=JSON.parse(localStorage[K]||"{}"),k=Math.max(0,E.findIndex(e=>!R[e.id]));
const $=x=>document.getElementById(x);
function show(){const e=E[k];$("n").textContent=`${k+1}/${E.length}, revisados ${Object.keys(R).length}`;
$("v").src="clips/"+e.id+".mp4";$("i").textContent=`${e.id} | detector: ${e.palpites} | ${e.file} em ${e.t}s`;
$("b").innerHTML=C.map((c,i)=>`<button class="${R[e.id]==c?"on":""}" onclick="set(${i})">${i+1} ${c}</button>`).join("")}
function go(d){k=Math.min(E.length-1,Math.max(0,k+d));show()}
function set(i){R[E[k].id]=C[i];localStorage[K]=JSON.stringify(R);k<E.length-1?go(1):show()}
function exp(){const t="id,veredito\\n"+E.filter(e=>R[e.id]).map(e=>e.id+","+R[e.id]).join("\\n");
const l=document.createElement("a");l.href=URL.createObjectURL(new Blob([t]));l.download="vereditos.csv";l.click()}
onkeydown=e=>{if(e.key=="ArrowRight")go(1);else if(e.key=="ArrowLeft")go(-1);else if(e.key>=1&&e.key<=C.length)set(e.key-1)};
show()</script>"""


def build_events(vids):
    evs = []
    for v in vids:
        if det_path(v).exists():
            for e in events_of(json.loads(det_path(v).read_text())):
                e["key"] = v["key"]
                e["id"] = f"{v['vehicle']}_{v['key'].split('Regular_')[-1].split('_')[0]}_{e['t']:05d}_{e['grupo']}"
                evs.append(e)
    evs.sort(key=lambda e: -e["score"])
    count, sel = defaultdict(int), []
    for e in evs:
        c = (e["grupo"], e["vehicle"]); count[c] += 1
        if count[c] <= (a.top // 2 if e["grupo"] == "cigarro" else a.top):
            sel.append(e)
    for d in ("clips", "strips"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    print(f"{len(evs)} eventos, cortando {len(sel)} clipes", flush=True)
    with ThreadPoolExecutor(a.readers) as ex:
        ok = list(ex.map(cut, sel))
    good = [e for e, o in zip(sel, ok) if o]
    cols = ["id", "vehicle", "grupo", "score", "palpites", "quadros", "ini", "fim", "t", "file"]
    with open(OUT / "eventos.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore"); w.writeheader(); w.writerows(evs)
    js = json.dumps([{c: e[c] for c in ("id", "palpites", "file", "t")} for e in good]).replace("</", "<\\/")
    (OUT / "revisar.html").write_text(PAGE % js)
    for g in sorted({e["grupo"] for e in good}):
        ss = [cv2.imread(str(OUT / "strips" / f"{e['id']}.jpg")) for e in good if e["grupo"] == g]
        for n in range(0, len(ss), 24):
            part = ss[n:n + 24]; part += [np.zeros_like(part[0])] * (-len(part) % 2)
            cv2.imwrite(str(OUT / f"folha_{g}_{n // 24 + 1:02d}.jpg"),
                        np.vstack([np.hstack(part[k:k + 2]) for k in range(0, len(part), 2)]))
    return count, len(good), len(sel) - len(good)


def main():
    from src.notifications.telegram import TelegramNotifier
    tg = TelegramNotifier.from_env()
    t0 = time.time()
    try:
        vids = videos()
        if not vids:
            raise RuntimeError(f"nenhum vídeo Canal1 com rosto em {a.scan}/json")
        if not (pathlib.Path(a.root) / vids[0]["file"]).exists():
            raise RuntimeError(f"HD não encontrado em {a.root}. Montar: "
                               "sudo mount -t ntfs3 -o ro,force /dev/sdb2 /media/hd_3tb")
        (OUT / "logs").mkdir(parents=True, exist_ok=True)
        fails = 0 if a.only_events else detect_all(vids, tg)
        count, good, bad = build_events(vids)
    except BaseException as e:
        tg.send_message(f"❌ <b>Mineração parou</b>: {html.escape(str(e) or type(e).__name__)[:300]}\n"
                        "Rodar o mesmo comando retoma de onde parou.")
        raise
    by_g = defaultdict(list)
    for (g, v), n in sorted(count.items()):
        by_g[g].append(f"{v}: {n}")
    msg = "\n".join(f"{g}: " + ", ".join(x) for g, x in by_g.items()) or "nenhum evento"
    msg += f"\n{good} clipes para revisar" + (f", {bad} cortes falharam" if bad else "") + \
           (f", {fails} vídeos sem leitura" if fails else "")
    tg.send_message(f"🏁 <b>Mineração terminou</b> em {(time.time() - t0) / 3600:.1f} h\n"
                    f"Candidatos (palpite do detector, falta revisar):\n{msg}")
    print(msg, f"\nAbrir: {OUT / 'revisar.html'}", flush=True)


if __name__ == "__main__":
    main()
