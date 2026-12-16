"""Monta folhas de revisão do Gate 0: para cada (âncora, classe), positivo em cima do gêmeo neutro,
4 quadros de cada; e mede a saturação média (o IR deve continuar monocromático).

Uso: python gate0/review.py --dir OUT/<model>
"""
import argparse, collections, json, pathlib
import cv2, numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); a = ap.parse_args()
d = pathlib.Path(a.dir); sheets = d / "sheets"; sheets.mkdir(exist_ok=True)

def frames(p, n=4, w=320):
    cap = cv2.VideoCapture(str(p)); N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fs, sat = [], []
    for k in np.linspace(0, N - 1, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k)); ok, f = cap.read()
        if not ok: continue
        sat.append(cv2.cvtColor(f, cv2.COLOR_BGR2HSV)[..., 1].mean())
        fs.append(cv2.resize(f, (w, int(f.shape[0] * w / f.shape[1]))))
    return fs, float(np.mean(sat)) if sat else None

groups, neutral = collections.defaultdict(dict), {}
for p in d.glob("*.mp4"):
    anc, cls, twin, seed = p.stem.split("__")
    if twin == "neu": neutral[(anc, seed)] = p
    else: groups[(anc, cls, seed)]["pos"] = p
for (anc, cls, seed), g in groups.items():
    if (anc, seed) in neutral: g["neu"] = neutral[(anc, seed)]
stats = []
for (anc, cls, seed), g in sorted(groups.items()):
    rows = []
    for twin in ("pos", "neu"):
        if twin in g:
            fs, s = frames(g[twin]); rows.append(np.hstack(fs)); stats.append({"anchor": anc, "cls": cls, "twin": twin, "seed": seed, "saturation": s})
    if rows:
        w = max(r.shape[1] for r in rows)
        rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows]
        cv2.imwrite(str(sheets / f"{anc}__{cls}__{seed}.jpg"), np.vstack(rows))
json.dump(stats, open(d / "saturation.json", "w"), indent=1)
print(f"{len(groups)} folhas em {sheets}; saturação média = {np.mean([s['saturation'] for s in stats if s['saturation'] is not None]):.1f} (0 = monocromático)")
