"""Gate 1: treina um braço (X3D-M) numa divisão/semente e salva predições por chunk.

Receita fixa (pré-registro v2, receita do Fernando): X3D-M Kinetics (torch.hub pytorchvideo), AdamW lr 5e-4,
wd 0,01, lote 16, warmup 5 épocas + cosseno, até 100 épocas, paciência 15 no macro-F1 da validação
(motoristas de desenvolvimento), perda ponderada pela frequência do treino, normalização Kinetics.
Entrada: janela 16x280x224 cinza (replicada em 3 canais). Empate na validação: fica a época mais antiga.

O TESTE só é avaliado com --eval-test (de propósito: o poder é medido antes, só nos de desenvolvimento).
Sintéticos (braços A/B/C/E) entram depois via --synth <lista.json>; por ora só R.

uso: python gate1/train.py --csv ... --cache ... --fold 0 --seed 0 --k k5 --out runs/R_k5_f0_s0
"""
import argparse, csv, hashlib, json, math, pathlib, random, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from data import CLASSES, TARGETS, load_chunks, load_splits, summary, train_set  # noqa: E402

MEAN, STD = 0.45, 0.225  # Kinetics (pytorchvideo), igual nos 3 canais
HUB = "facebookresearch/pytorchvideo:2ac6ed361309cb25144636ad82dd8bd6a4970e0c"  # versão fixada
BALANCE = "CE ponderada pelo inverso da frequência do treino (sem oversampling)"


def macro_f1(y, p):
    """F1 de cada classe-alvo (FP vindos de todas as classes) e a média das 3."""
    y, p = np.asarray(y), np.asarray(p)
    f = []
    for c in range(len(TARGETS)):
        tp = int(((p == c) & (y == c)).sum()); fp = int(((p == c) & (y != c)).sum()); fn = int(((p != c) & (y == c)).sum())
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f)), f


class Windows(torch.utils.data.Dataset):
    def __init__(self, chunks, cache, train):
        self.c, self.train = chunks, train
        idx = json.loads((pathlib.Path(cache) / "index.json").read_text())
        self.loc = [idx[c["key"]] for c in chunks]
        self.cache, self.mm = pathlib.Path(cache), {}

    def __len__(self):
        return len(self.c)

    def arr(self, name):
        if name not in self.mm:
            self.mm[name] = np.load(self.cache / name, mmap_mode="r")
        return self.mm[name]

    def __getitem__(self, i):
        name, row = self.loc[i]
        x = torch.from_numpy(np.array(self.arr(name)[row])).float().div_(255)  # (16, H, W)
        if self.train:
            x = augment(x)
        return x.half(), self.c[i]["cls"], i  # 1 canal; normaliza e replica em 3 canais na GPU (to_input)


def to_input(x, dev):
    x = x.to(dev, non_blocking=True).float()
    return ((x - MEAN) / STD).unsqueeze(1).expand(-1, 3, -1, -1, -1)  # (B, 3, 16, H, W)


def augment(x):
    """Recorte com escala [0,8; 1] mantendo a proporção, espelho, brilho/contraste ±20%. Mesma em todos os braços."""
    t, h, w = x.shape
    s = random.uniform(0.8, 1.0); hh, ww = int(h * s), int(w * s)
    y0, x0 = random.randint(0, h - hh), random.randint(0, w - ww)
    x = F.interpolate(x[None, :, y0:y0 + hh, x0:x0 + ww], size=(h, w), mode="bilinear", align_corners=False)[0]
    if random.random() < 0.5:
        x = x.flip(-1)
    x = (x - x.mean()) * random.uniform(0.8, 1.2) + x.mean() + random.uniform(-0.1, 0.1)
    return x.clamp_(0, 1)


def build_model(n_cls=4):
    m = torch.hub.load(HUB, "x3d_m", pretrained=True, trust_repo=True, verbose=False)
    m.blocks[5].pool.pool = nn.AdaptiveAvgPool3d(1)  # quadro 280x224 em vez de 224x224
    m.blocks[5].proj = nn.Linear(m.blocks[5].proj.in_features, n_cls)
    return m


@torch.no_grad()
def predict(model, loader, dev):
    model.eval(); out = []
    for x, y, i in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            lg = model(to_input(x, dev)).float()
        out += list(zip(i.tolist(), y.tolist(), lg.argmax(1).tolist(), lg.cpu().tolist()))
    return sorted(out)


def save_preds(path, chunks, preds):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["key", "driver", "y", "pred"] + [f"logit_{c}" for c in CLASSES])
        for i, y, p, lg in preds:
            w.writerow([chunks[i]["key"], chunks[i]["driver"], y, p] + [f"{v:.4f}" for v in lg])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True); ap.add_argument("--cache", required=True)
    ap.add_argument("--splits", default=str(pathlib.Path(__file__).with_name("splits.json")))
    ap.add_argument("--fold", type=int, required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--k", choices=["k5", "k0", "all"], default="k5")
    ap.add_argument("--arm", default="R")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=5); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eval-test", action="store_true", help="avalia o teste com o melhor checkpoint (só quando liberado)")
    ap.add_argument("--smoke", type=int, default=0, help="limita treino/val a N chunks e 2 épocas (teste do código)")
    a = ap.parse_args()

    if a.eval_test and a.smoke:
        raise SystemExit("--eval-test não combina com --smoke (consumiria a abertura do teste)")
    out = pathlib.Path(a.out)
    if (out / "run.json").exists() or (out / "preds_test.csv").exists():
        raise SystemExit(f"{out} já tem um treino/teste: use outra pasta (nada é sobrescrito)")
    out.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = False  # reprodutibilidade aproximada (deterministic total deixaria a conv3d lenta)
    sp = load_splits(a.splits); fo = sp["folds"][a.fold]
    sha = hashlib.sha256(pathlib.Path(a.csv).read_bytes()).hexdigest()
    meta = json.loads((pathlib.Path(a.cache) / "meta.json").read_text())
    if sha != sp["csv_sha256"] or sha != meta["csv_sha256"]:
        raise SystemExit("CSV diferente do usado no sorteio pré-registrado ou no cache")
    chunks = load_chunks(a.csv)
    keep = [e for c in TARGETS for e in fo["k5"][str(a.seed)][c]]
    tr = train_set(chunks, fo["train"], keep, a.k)
    va = [c for c in chunks if c["driver"] in set(sp["dev"])]
    te = [c for c in chunks if c["driver"] in set(fo["test"])]
    if a.smoke:
        rs = random.Random(0)
        tr = [c for c in tr if c["cls"] < 3] + rs.sample([c for c in tr if c["cls"] == 3], a.smoke)
        va = rs.sample(va, min(a.smoke, len(va))); te = rs.sample(te, min(a.smoke, len(te))); a.epochs = 2
    cfg = {**vars(a), "balance": BALANCE, "hub": HUB, "cache_meta": meta, "train": summary(tr), "val": summary(va), "test_drivers": fo["test"], "dev": sp["dev"]}
    print(json.dumps({k: cfg[k] for k in ("arm", "k", "fold", "seed", "train", "val")}, ensure_ascii=False), flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mk = lambda chs, train: torch.utils.data.DataLoader(
        Windows(chs, a.cache, train), batch_size=a.batch, shuffle=train, drop_last=train, num_workers=a.workers,
        pin_memory=True, persistent_workers=a.workers > 0,
        generator=torch.Generator().manual_seed(a.seed) if train else None)
    dl_tr, dl_va = mk(tr, True), mk(va, False)

    n = np.bincount([c["cls"] for c in tr], minlength=4).astype(float)
    wts = torch.tensor(np.where(n > 0, n.sum() / (4 * np.maximum(n, 1)), 0.0), dtype=torch.float32, device=dev)
    model = build_model().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps_ep = len(dl_tr); total, warm = a.epochs * steps_ep, a.warmup * steps_ep
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    best, best_ep, hist, bad = -1.0, -1, [], 0
    for ep in range(a.epochs):
        model.train(); t0, tot, nb = time.time(), 0.0, 0
        for x, y, _ in dl_tr:
            x, y = to_input(x, dev), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss = F.cross_entropy(model(x).float(), y, weight=wts)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot += loss.item(); nb += 1
        pv = predict(model, dl_va, dev)
        f1, per = macro_f1([q[1] for q in pv], [q[2] for q in pv])
        hist.append({"epoch": ep, "loss": tot / max(1, nb), "val_macro_f1": f1, "val_f1": per, "sec": round(time.time() - t0)})
        print(json.dumps(hist[-1]), flush=True)
        if f1 > best:  # estritamente maior: empate mantém a época mais antiga
            best, best_ep, bad = f1, ep, 0
            torch.save(model.state_dict(), out / "best.pt"); save_preds(out / "preds_val.csv", va, pv)
        else:
            bad += 1
            if bad >= a.patience:
                break
    res = {"config": cfg, "best_epoch": best_ep, "val_macro_f1": best, "history": hist}
    if a.eval_test:
        model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
        pt = predict(model, mk(te, False), dev); save_preds(out / "preds_test.csv", te, pt)
        res["test_macro_f1"], res["test_f1"] = macro_f1([q[1] for q in pt], [q[2] for q in pt])
    (out / "run.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("melhor época", best_ep, "val macro-F1", round(best, 4), flush=True)


if __name__ == "__main__":
    main()
