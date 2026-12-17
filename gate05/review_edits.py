"""Folha de revisão do Gate 0.5: por âncora, original + cada edição lado a lado, e métricas
de preservação: correlação com o original fora da região do motorista (fundo/volante deve ficar
igual) e dentro dela (identidade deve mudar), + saturação da edição antes de virar cinza não é
medida (a saída já é salva em cinza; o que importa é o visual IR, julgar na folha).

Uso: python gate05/review_edits.py --anchors DIR --dir OUT/<model>
"""
import argparse, collections, json, pathlib
import cv2, numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--anchors", required=True); ap.add_argument("--dir", required=True)
a = ap.parse_args(); d = pathlib.Path(a.dir); (d / "sheets").mkdir(exist_ok=True)
# região do motorista (aprox., câmera da Coamo 1280x720): cabeça+tronco no centro-esquerda
DX0, DY0, DX1, DY1 = 250, 0, 900, 560
g = collections.defaultdict(list)
for p in sorted(d.glob("*__*__s*.png")):
    anc, k, s = p.stem.split("__"); g[anc].append((k, p))
stats = []
for anc, items in g.items():
    o = cv2.imread(str(pathlib.Path(a.anchors) / f"{anc}.png"), 0).astype(np.float32)
    out_mask = np.ones_like(o, bool); out_mask[DY0:DY1, DX0:DX1] = False
    tiles = [("original", o)]
    for k, p in items:
        e = cv2.imread(str(p), 0).astype(np.float32)
        c_out = float(np.corrcoef(o[out_mask], e[out_mask])[0, 1])
        c_in = float(np.corrcoef(o[DY0:DY1, DX0:DX1].ravel(), e[DY0:DY1, DX0:DX1].ravel())[0, 1])
        stats.append({"anchor": anc, "edit": k, "corr_fora_motorista": round(c_out, 3), "corr_motorista": round(c_in, 3)})
        tiles.append((f"{k} fora={c_out:.2f} mot={c_in:.2f}", e))
    ims = []
    for name, im in tiles:
        im = cv2.cvtColor(cv2.resize(im, (426, 240)).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        cv2.putText(im, name, (4, 14), 0, 0.4, (0, 255, 255), 1); ims.append(im)
    while len(ims) % 4: ims.append(np.zeros_like(ims[0]))
    cv2.imwrite(str(d / "sheets" / f"{anc}.jpg"), np.vstack([np.hstack(ims[i:i + 4]) for i in range(0, len(ims), 4)]))
json.dump(stats, open(d / "metrics.json", "w"), indent=1)
for s in stats: print(s)
