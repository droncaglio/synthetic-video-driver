"""Gate 0.5: harmoniza a âncora editada com a original (brilho e ruído), para a edição não virar atalho.

Os modelos de edição devolvem a imagem ~2x mais clara e com 2-3x mais ruído fino que o quadro IR
real (medido no klein em 2026-12-17). Aqui: (1) casa o histograma de brilho com o da âncora
original; (2) suaviza com gaussiano até o ruído de alta frequência ficar no nível do original.

Uso: python gate05/harmonize.py --anchors DIR --dir OUT/<model>   (grava em OUT/<model>_harm/)
"""
import argparse, json, pathlib
import cv2, numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--anchors", required=True); ap.add_argument("--dir", required=True)
a = ap.parse_args(); d = pathlib.Path(a.dir); out = d.parent / f"{d.name}_harm"; out.mkdir(exist_ok=True)

def noise(g):
    g = g.astype(np.float32); return float(np.std(g - cv2.GaussianBlur(g, (0, 0), 1.5)))

def match_hist(src, ref):
    s_vals, s_idx, s_cnt = np.unique(src.ravel(), return_inverse=True, return_counts=True)
    r_vals, r_cnt = np.unique(ref.ravel(), return_counts=True)
    s_cdf = np.cumsum(s_cnt) / src.size; r_cdf = np.cumsum(r_cnt) / ref.size
    return np.interp(s_cdf, r_cdf, r_vals)[s_idx].reshape(src.shape).astype(np.uint8)

stats = []
for p in sorted(d.glob("*__*__s*.png")):
    anc = p.stem.split("__")[0]
    o = cv2.imread(str(pathlib.Path(a.anchors) / f"{anc}.png"), 0); e = cv2.imread(str(p), 0)
    h = match_hist(e, o); target = noise(o); sigma = 0.0
    while noise(h) > target * 1.1 and sigma < 3:  # suaviza aos poucos até o ruído casar
        sigma += 0.25; h = match_hist(cv2.GaussianBlur(e, (0, 0), sigma), o)
    cv2.imwrite(str(out / p.name), h)
    stats.append({"file": p.name, "mean_orig": round(float(o.mean()), 1), "mean_edit": round(float(e.mean()), 1),
                  "mean_harm": round(float(h.mean()), 1), "noise_orig": round(target, 2),
                  "noise_edit": round(noise(e), 2), "noise_harm": round(noise(h), 2), "sigma": sigma})
json.dump(stats, open(out / "harmonize.json", "w"), indent=1)
for s in stats: print(s)
