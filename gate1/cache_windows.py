"""Gate 1: extrai a janela (16 quadros, passo 5, centrada) de TODO chunk anotado para um memmap uint8.

Lê os vídeos já na cadeia única (gate1/prep_video.py, 256x320 cinza) em ordem sequencial (sem seek),
reduz para 224x280 (área) e grava cache/<file>.npy com shape (n_chunks_do_arquivo, 16, 280, 224)
e cache/index.json com {chunk_key: [arquivo, linha]}. Retomável por arquivo.

uso: python gate1/cache_windows.py --csv <midlevel.chunks_90.csv> --videos <prep/a_column_driver> --out <cache>
"""
import argparse, collections, hashlib, json, pathlib, sys

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from data import H, W, load_chunks, window  # noqa: E402
from prep_video import CRF, FPS, H as PH, W as PW, nframes as frame_count  # noqa: E402  mesma contagem do prep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    by_file = collections.defaultdict(list)
    for c in load_chunks(a.csv):
        by_file[c["file"]].append(c)
    index = {}
    for i, (f, chs) in enumerate(sorted(by_file.items()), 1):
        dst = out / (f.replace("/", "__") + ".npy")
        src = pathlib.Path(a.videos) / f"{f}.mp4"
        n = frame_count(src)
        wins = [window(c["start"], c["end"], n) for c in chs]
        for j, c in enumerate(chs):
            index[c["key"]] = [dst.name, j]
        if dst.exists():
            print(f"[{i}/{len(by_file)}] {f}: já existe", flush=True); continue
        need = collections.defaultdict(list)  # quadro -> [(linha, posição na janela)]
        for j, w in enumerate(wins):
            for t, fr in enumerate(w):
                need[fr].append((j, t))
        tmp = dst.with_suffix(".part.npy")
        arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(chs), 16, H, W))
        cap, fr, last = cv2.VideoCapture(str(src)), 0, max(need)
        while fr <= last:
            ok, im = cap.read()
            if not ok:
                raise RuntimeError(f"{src}: acabou no quadro {fr}, precisava até {last}")
            if fr in need:
                g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (W, H), interpolation=cv2.INTER_AREA)
                for j, t in need[fr]:
                    arr[j, t] = g
            fr += 1
        cap.release(); arr.flush(); del arr
        tmp.rename(dst)
        print(f"[{i}/{len(by_file)}] {f}: {len(chs)} chunks, {n} quadros", flush=True)
    (out / "index.json").write_text(json.dumps(index))
    meta = {"csv_sha256": hashlib.sha256(pathlib.Path(a.csv).read_bytes()).hexdigest(),
            "prep": {"w": PW, "h": PH, "fps": FPS, "crf": CRF, "gray": True, "rotate": "transpose=2"},
            "window": {"t": 16, "stride": 5, "h": H, "w": W}}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print("index:", len(index), "chunks")


if __name__ == "__main__":
    main()
