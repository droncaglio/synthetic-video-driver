"""Gate 1: cadeia única de vídeo (pré-registro v2: "mesma cadeia para todo vídeo").

Todo vídeo que entra no reconhecedor (real de treino/validação/teste e sintético) passa por
encode(): 256x320 (retrato), 30 fps, cinza, H.264 CRF 18, yuv420p, sem áudio. Uma recodificação só.
  - Drive&Act a_column_driver: 1280x1024 vem deitado -> transpose=2 (cabeça para cima) -> 1024x1280 -> 256x320.
  - Sintético (futuro): já em retrato; só escala/recorta para 0,8 e reamostra para 30 fps.

uso (Drive&Act):  python gate1/prep_video.py --src <.../video/a_column_driver> --dst <.../prep/a_column_driver> [--jobs 4]
"""
import argparse, concurrent.futures as cf, pathlib, shutil, subprocess

W, H, FPS, CRF = 256, 320, 30, 18
FFMPEG = shutil.which("ffmpeg") or "ffmpeg"


def encode(src, dst, rotate=False):
    """Recodifica src -> dst na cadeia única. rotate=True para o Drive&Act (vídeo deitado)."""
    dst = pathlib.Path(dst); dst.parent.mkdir(parents=True, exist_ok=True)
    vf = ("transpose=2," if rotate else "") + \
        f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},fps={FPS},format=gray,format=yuv420p"
    tmp = dst.with_suffix(".part.mp4")
    r = subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(src), "-an", "-vf", vf,
                        "-c:v", "libx264", "-preset", "medium", "-crf", str(CRF), "-pix_fmt", "yuv420p",
                        "-threads", "2", str(tmp)], capture_output=True, text=True)
    if r.returncode or not tmp.exists():
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg falhou em {src}: {r.stderr[-400:]}")
    tmp.rename(dst)
    return dst


def nframes(p):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                          "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(p)],
                         capture_output=True, text=True).stdout.strip()
    return int(out or 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    src, dst = pathlib.Path(a.src), pathlib.Path(a.dst)
    vids = sorted(src.glob("vp*/*.mp4"))
    todo = [(v, dst / v.relative_to(src)) for v in vids if not (dst / v.relative_to(src)).exists()]
    print(f"{len(vids)} vídeos, {len(todo)} a fazer")

    def one(job):
        v, o = job
        encode(v, o, rotate=True)
        a_, b_ = nframes(v), nframes(o)
        if a_ != b_:  # quadro i do CSV precisa ser o quadro i do vídeo processado
            o.unlink()
            raise RuntimeError(f"{v.name}: {a_} quadros na origem, {b_} na saída")
        return f"{v.relative_to(src)} {b_} quadros"

    with cf.ThreadPoolExecutor(a.jobs) as ex:
        for msg in ex.map(one, todo):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
