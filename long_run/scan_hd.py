"""Varredura do HD da Coamo (CPU): o que tem em cada hora de vídeo, sem olhar à mão.

Para cada vídeo, lê ~1 quadro a cada 10 s decodificando só quadros-chave (rápido) e mede:
  - brilho médio (ignição desligada = tela preta),
  - presença de rosto (detector YuNet do OpenCV; motorista no banco),
  - movimento (diferença para o quadro anterior).
Salva por vídeo um JSON (série temporal) e uma miniatura por minuto (320x180, cinza), tudo LOCAL.
Serve para: achar horas com motorista dirigindo (âncoras dos caminhões 4965/5256, teste real do
Gate 1, base de falsos alarmes por hora) e minerar trechos antes de gerar.

Retomável (pula vídeos já varridos). Telegram: início, a cada ~5% e fim, SÓ números (sem imagens).
Uso: python long_run/scan_hd.py [--root ~/HD_3.6TB/pegoretti/coleta_coamo] [--out <data>/scan] [--workers 6]
     python long_run/scan_hd.py --limit 2       # teste rápido
O HD precisa estar montado (somente leitura): sudo mount -t ntfs3 -o ro,force /dev/sdb2 /media/hd_3tb
"""
import argparse, json, os, pathlib, re, subprocess, sys, time, urllib.request
from multiprocessing import Pool

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VID_EXT = {".mp4", ".avi", ".mkv", ".mov", ".h264", ".264", ".ts", ".asf", ".dav"}
W, H, EVERY = 320, 180, 10  # resolução de análise e intervalo entre quadros (s)
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.path.expanduser("~/HD_3.6TB/pegoretti/coleta_coamo"))
ap.add_argument("--out", default=os.path.expanduser("~/Documentos/Daniel/data/coamo_gate0/scan"))
ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
OUT = pathlib.Path(a.out)


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


FFMPEG = ffmpeg_exe()
YUNET = OUT / "face_detection_yunet_2023mar.onnx"


def rel_key(p):
    r = p.relative_to(a.root)
    return r.parts[0] if len(r.parts) > 1 else "?", str(r.with_suffix("")).replace(os.sep, "__")


def scan_one(p):
    p = pathlib.Path(p)
    vehicle, key = rel_key(p)
    js = OUT / "json" / vehicle / f"{key}.json"
    if js.exists():
        return json.loads(js.read_text())["summary"]
    thumbs = OUT / "thumbs" / vehicle / key
    thumbs.mkdir(parents=True, exist_ok=True)
    det = None
    if YUNET.exists():
        try:
            det = cv2.FaceDetectorYN.create(str(YUNET), "", (W, H), 0.6)
        except Exception:
            det = None
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-threads", "2", "-skip_frame", "nokey", "-i", str(p),
           "-vf", f"fps=1/{EVERY},scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    rows, prev, i = [], None, 0
    while True:
        buf = proc.stdout.read(W * H)
        if len(buf) < W * H:
            break
        g = np.frombuffer(buf, np.uint8).reshape(H, W)
        t = i * EVERY
        face = 0.0
        if det is not None and g.mean() > 8:
            _, faces = det.detect(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
            if faces is not None and len(faces):
                face = float(faces[:, -1].max())
        diff = float(np.abs(g.astype(np.int16) - prev).mean()) if prev is not None else 0.0
        rows.append([t, round(float(g.mean()), 1), round(face, 2), round(diff, 2)])
        if t % 60 == 0:
            cv2.imwrite(str(thumbs / f"{t // 60:03d}.jpg"), g, [cv2.IMWRITE_JPEG_QUALITY, 80])
        prev = g.astype(np.int16); i += 1
    err = proc.stderr.read().decode(errors="replace")[-500:]
    proc.wait()
    arr = np.array(rows) if rows else np.zeros((0, 4))
    on = arr[:, 1] > 15 if len(arr) else np.array([])
    summary = {
        "vehicle": vehicle, "file": str(p.relative_to(a.root)), "minutes": round(len(arr) * EVERY / 60, 1),
        "frac_ligado": round(float(on.mean()), 3) if len(arr) else 0.0,
        "frac_rosto": round(float((arr[:, 2] > 0).mean()), 3) if len(arr) and det is not None else None,
        "seg_scan": round(time.time() - t0, 1), "erro": err.strip() or None,
    }
    js.parent.mkdir(parents=True, exist_ok=True)
    js.write_text(json.dumps({"summary": summary, "cols": ["t_s", "brilho", "rosto", "mov"], "rows": rows}))
    return summary


def main():
    from src.notifications.telegram import TelegramNotifier
    tg = TelegramNotifier.from_env()
    root = pathlib.Path(a.root)
    if not root.exists() or not any(root.iterdir()):
        msg = f"HD não encontrado ou vazio em {root}. Montar: sudo mount -t ntfs3 -o ro,force /dev/sdb2 /media/hd_3tb"
        tg.send_message(f"❌ <b>Varredura do HD</b>: {msg}"); raise SystemExit(msg)
    OUT.mkdir(parents=True, exist_ok=True)
    if not YUNET.exists():
        try:
            urllib.request.urlretrieve(YUNET_URL, YUNET)
        except Exception as e:
            print(f"aviso: sem detector de rosto ({e}); sigo só com brilho/movimento", flush=True)
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in VID_EXT and p.is_file())
    if a.limit:
        files = files[: a.limit]
    gb = sum(p.stat().st_size for p in files) / 2**30
    by_v = {}
    for p in files:
        by_v[rel_key(p)[0]] = by_v.get(rel_key(p)[0], 0) + 1
    tg.send_message(f"🔎 <b>Varredura do HD iniciada</b>\n{len(files)} vídeos, {gb:.0f} GB, {a.workers} processos\n"
                    + ", ".join(f"{k}: {v}" for k, v in sorted(by_v.items()))
                    + f"\ndetector de rosto: {'sim' if YUNET.exists() else 'não'}")
    t0 = time.time(); done = []; next_pct = 5
    with Pool(a.workers) as pool:
        for s in pool.imap_unordered(scan_one, files):
            done.append(s)
            pct = 100 * len(done) / len(files)
            if pct >= next_pct or len(done) == len(files):
                next_pct = (int(pct) // 5 + 1) * 5
                el = time.time() - t0; eta = el / len(done) * (len(files) - len(done))
                h_on = sum(x["minutes"] * x["frac_ligado"] for x in done) / 60
                errs = sum(1 for x in done if x["erro"])
                tg.send_message(f"🔎 Varredura: {len(done)}/{len(files)} ({pct:.0f}%)\n"
                                f"horas com imagem (ignição ligada): {h_on:.0f} h"
                                f"{f', {errs} vídeo(s) com erro de leitura' if errs else ''}\n"
                                f"faltam ~{eta / 3600:.1f} h")
    lines = []
    for v in sorted(by_v):
        xs = [x for x in done if x["vehicle"] == v]
        tot = sum(x["minutes"] for x in xs) / 60
        on = sum(x["minutes"] * x["frac_ligado"] for x in xs) / 60
        face = [x["frac_rosto"] for x in xs if x["frac_rosto"] is not None]
        lines.append(f"{v}: {len(xs)} vídeos, {tot:.0f} h, {on:.0f} h ligado"
                     + (f", rosto em {100 * np.mean(face):.0f}% dos quadros" if face else ""))
    (OUT / "summary.json").write_text(json.dumps(done, indent=1))
    tg.send_message(f"🏁 <b>Varredura do HD terminou</b> em {(time.time() - t0) / 3600:.1f} h\n" + "\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
