"""Gate 1: treina um braço (X3D-M) numa divisão/semente e salva predições por chunk.

Receita fixa (pré-registro v2, receita do Fernando): X3D-M Kinetics (torch.hub pytorchvideo), AdamW lr 5e-4,
wd 0,01, lote 16, warmup 5 épocas + cosseno, até 100 épocas, paciência 15 no macro-F1 da validação
(motoristas de desenvolvimento), perda ponderada pela frequência do treino, normalização Kinetics.
Entrada: janela 16x280x224 cinza (replicada em 3 canais). Empate na validação: fica a época mais antiga.

O TESTE só é avaliado com --eval-test (de propósito: o poder é medido antes, só nos de desenvolvimento).
Sintéticos (braços A/B/C/E) entram depois via --synth <lista.json>; por ora só R.

Opções do estudo de receita (emenda pré-A, 2026-12-26; padrões = receita v2 original):
  --steps N            nº fixo de atualizações (igual em todos os braços), com --warmup-steps; cosseno até zero;
  --select last        usa os pesos finais, sem escolher época nos motoristas de desenvolvimento;
  --balanced           lotes com 1 positivo de cada classe-alvo + resto outro, CE sem peso;
  --freeze-bn          BatchNorm com estatísticas congeladas (modo eval) durante o treino;
  --ema D              avalia a média exponencial dos pesos (decaimento D por passo; 0 = desligado);
  --backbone-lr-mult M lr do backbone = M × lr da cabeça (1 = igual);
  --init-seed S        separa a semente da inicialização (e ordem dos lotes/aumento) da do sorteio dos k (--seed);
  --k k10 / sementes > 2  sorteios extras em splits_ext.json (gerado por splits_ext.py; k5 de 0–2 idêntico ao splits.json).

uso: python gate1/train.py --csv ... --cache ... --fold 0 --seed 0 --k k5 --out runs/R_k5_f0_s0
"""
import argparse, copy, csv, hashlib, json, math, pathlib, random, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from data import CLASSES, TARGETS, load_chunks, load_splits, summary, train_set  # noqa: E402

MEAN, STD = 0.45, 0.225  # Kinetics (pytorchvideo), igual nos 3 canais
HUB = "facebookresearch/pytorchvideo:2ac6ed361309cb25144636ad82dd8bd6a4970e0c"  # versão fixada
BALANCE = "CE ponderada pelo inverso da frequência do treino (sem oversampling)"
BALANCE_BAL = "lotes balanceados: 1 positivo de cada classe-alvo (sorteado com reposição) + resto outro; CE sem peso"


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


@torch.no_grad()
def ema_update(ema, model, d):
    """Média exponencial de parâmetros e buffers de ponto flutuante; inteiros (ex.: contadores do BN) são copiados."""
    for e, m in zip(ema.state_dict().values(), model.state_dict().values()):
        if e.dtype.is_floating_point:
            e.mul_(d).add_(m.detach(), alpha=1 - d)
        else:
            e.copy_(m)


class BalancedBatches(torch.utils.data.Sampler):
    """Cada lote: 1 índice de cada classe-alvo presente (com reposição) + o resto de `outro` (permutação sem
    reposição, renovada quando acaba). Nº de lotes por época = o mesmo do embaralhamento comum."""

    def __init__(self, labels, batch, n_batches, seed):
        self.pos = [[i for i, y in enumerate(labels) if y == c] for c in range(len(TARGETS))]
        self.pos = [p for p in self.pos if p]
        self.neg = [i for i, y in enumerate(labels) if y == len(TARGETS)]
        if len(self.pos) >= batch or not self.neg:
            raise SystemExit("lote balanceado impossível com estes dados")
        self.batch, self.n, self.rng, self.queue = batch, max(1, n_batches), np.random.default_rng(seed), []

    def __len__(self):
        return self.n

    def __iter__(self):
        for _ in range(self.n):
            b = [int(self.rng.choice(p)) for p in self.pos]
            while len(b) < self.batch:
                if not self.queue:
                    self.queue = list(self.rng.permutation(self.neg))
                b.append(int(self.queue.pop()))
            yield b


def set_bn_eval(model):
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


def draws(splits_path, fold, k, seed):
    """Episódios-alvo sorteados: splits.json (k5, sementes 0–2) ou splits_ext.json (k10, sementes extras)."""
    base = load_splits(splits_path)["folds"][fold]
    if k == "k5" and str(seed) in base["k5"]:
        return base["k5"][str(seed)]
    ext_path = pathlib.Path(splits_path).with_name("splits_ext.json")
    if not ext_path.exists():
        raise SystemExit(f"{ext_path} não existe: rode gate1/splits_ext.py (necessário para {k}, semente {seed})")
    ext = json.loads(ext_path.read_text())
    if ext["base_sha256"] != hashlib.sha256(pathlib.Path(splits_path).read_bytes()).hexdigest():
        raise SystemExit("splits_ext.json não foi gerado a partir deste splits.json")
    try:
        return ext["folds"][fold][k][str(seed)]
    except KeyError:
        raise SystemExit(f"sem sorteio {k} semente {seed} na divisão {fold} em splits_ext.json")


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
    ap.add_argument("--init-seed", type=int, default=None,
                    help="semente da inicialização/embaralhamento/aumento (padrão = --seed); --seed continua escolhendo o sorteio dos k")
    ap.add_argument("--k", choices=["k5", "k10", "k0", "all"], default="k5")
    ap.add_argument("--arm", default="R")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=5); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--select", choices=["best", "last"], default="best",
                    help="best = melhor época nos de desenvolvimento (paciência); last = pesos finais após --epochs")
    ap.add_argument("--ema", type=float, default=0.0, help="decaimento da EMA dos pesos por passo (0 = sem EMA)")
    ap.add_argument("--backbone-lr-mult", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=0, help="nº fixo de atualizações (0 = --epochs × passos por época)")
    ap.add_argument("--warmup-steps", type=int, default=740, help="warmup em passos quando --steps é usado")
    ap.add_argument("--balanced", action="store_true",
                    help="lotes com 1 positivo de cada classe-alvo + resto outro, CE sem peso (em vez da CE ponderada)")
    ap.add_argument("--freeze-bn", action="store_true", help="BatchNorm em modo eval no treino (estatísticas congeladas)")
    ap.add_argument("--eval-test", action="store_true", help="avalia o teste com o melhor checkpoint (só quando liberado)")
    ap.add_argument("--smoke", type=int, default=0, help="limita treino/val a N chunks e 2 épocas (teste do código)")
    a = ap.parse_args()

    if not 0.0 <= a.ema < 1.0:
        raise SystemExit("--ema deve estar em [0, 1)")
    if a.steps and a.select != "last":
        raise SystemExit("--steps exige --select last (a paciência interromperia antes de N atualizações)")
    if a.smoke:
        a.steps = 0
    if a.eval_test and a.smoke:
        raise SystemExit("--eval-test não combina com --smoke (consumiria a abertura do teste)")
    out = pathlib.Path(a.out)
    if (out / "run.json").exists() or (out / "preds_test.csv").exists():
        raise SystemExit(f"{out} já tem um treino/teste: use outra pasta (nada é sobrescrito)")
    out.mkdir(parents=True, exist_ok=True)
    if a.init_seed is None:
        a.init_seed = a.seed  # padrão = receita original: a mesma semente sorteia os k e inicializa
    random.seed(a.init_seed); np.random.seed(a.init_seed); torch.manual_seed(a.init_seed)
    torch.backends.cudnn.benchmark = False  # reprodutibilidade aproximada (deterministic total deixaria a conv3d lenta)
    sp = load_splits(a.splits); fo = sp["folds"][a.fold]
    sha = hashlib.sha256(pathlib.Path(a.csv).read_bytes()).hexdigest()
    meta = json.loads((pathlib.Path(a.cache) / "meta.json").read_text())
    if sha != sp["csv_sha256"] or sha != meta["csv_sha256"]:
        raise SystemExit("CSV diferente do usado no sorteio pré-registrado ou no cache")
    chunks = load_chunks(a.csv)
    keep = [] if a.k in ("k0", "all") else [e for c in TARGETS for e in draws(a.splits, a.fold, a.k, a.seed)[c]]
    tr = train_set(chunks, fo["train"], keep, a.k)
    va = [c for c in chunks if c["driver"] in set(sp["dev"])]
    te = [c for c in chunks if c["driver"] in set(fo["test"])]
    if a.smoke:
        rs = random.Random(0)
        tr = [c for c in tr if c["cls"] < 3] + rs.sample([c for c in tr if c["cls"] == 3], a.smoke)
        va = rs.sample(va, min(a.smoke, len(va))); te = rs.sample(te, min(a.smoke, len(te))); a.epochs = 2
    draw_sha = hashlib.sha256(json.dumps(sorted(keep)).encode()).hexdigest()  # episódios-alvo sorteados
    cfg = {**vars(a), "draw_sha256": draw_sha, "balance": BALANCE_BAL if a.balanced else BALANCE, "hub": HUB, "cache_meta": meta, "train": summary(tr), "val": summary(va), "test_drivers": fo["test"], "dev": sp["dev"]}
    print(json.dumps({k: cfg[k] for k in ("arm", "k", "fold", "seed", "train", "val")}, ensure_ascii=False), flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    common = dict(num_workers=a.workers, pin_memory=True, persistent_workers=a.workers > 0)
    ds_tr = Windows(tr, a.cache, True)
    if a.balanced:
        dl_tr = torch.utils.data.DataLoader(ds_tr, batch_sampler=BalancedBatches(
            [c["cls"] for c in tr], a.batch, len(tr) // a.batch, a.init_seed), **common)
    else:
        dl_tr = torch.utils.data.DataLoader(ds_tr, batch_size=a.batch, shuffle=True, drop_last=True,
                                            generator=torch.Generator().manual_seed(a.init_seed), **common)
    dl_va = torch.utils.data.DataLoader(Windows(va, a.cache, False), batch_size=a.batch, shuffle=False, **common)
    mk_eval = lambda chs: torch.utils.data.DataLoader(Windows(chs, a.cache, False), batch_size=a.batch, shuffle=False, **common)

    n = np.bincount([c["cls"] for c in tr], minlength=4).astype(float)
    wts = None if a.balanced else torch.tensor(np.where(n > 0, n.sum() / (4 * np.maximum(n, 1)), 0.0),
                                               dtype=torch.float32, device=dev)
    model = build_model().to(dev)
    head = list(model.blocks[5].proj.parameters()); hid = {id(p) for p in head}
    groups = [{"params": [p for p in model.parameters() if id(p) not in hid], "lr": a.lr * a.backbone_lr_mult},
              {"params": head, "lr": a.lr}]
    opt = torch.optim.AdamW(groups, weight_decay=a.wd)
    ema = copy.deepcopy(model).eval() if a.ema > 0 else None
    for p in (ema.parameters() if ema else []):
        p.requires_grad_(False)
    evm = ema or model  # modelo avaliado (e salvo)
    steps_ep = len(dl_tr)
    total = a.steps if a.steps else a.epochs * steps_ep  # --steps fixa o nº de atualizações (igual entre braços)
    warm = a.warmup_steps if a.steps else a.warmup * steps_ep
    n_ep = math.ceil(total / steps_ep)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))

    best, best_ep, hist, bad, step, raw = -1.0, -1, [], 0, 0, None
    for ep in range(n_ep):
        model.train()
        if a.freeze_bn:
            set_bn_eval(model)
        t0, tot, nb = time.time(), 0.0, 0
        for x, y, _ in dl_tr:
            x, y = to_input(x, dev), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss = F.cross_entropy(model(x).float(), y, weight=wts)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            if ema is not None:
                ema_update(ema, model, a.ema)
            tot += loss.item(); nb += 1; step += 1
            if step >= total:
                break
        if not math.isfinite(tot):
            raise SystemExit(f"perda não finita na época {ep}")
        pv = predict(evm, dl_va, dev)
        f1, per = macro_f1([q[1] for q in pv], [q[2] for q in pv])
        hist.append({"epoch": ep, "step": step, "loss": tot / max(1, nb), "val_macro_f1": f1, "val_f1": per,
                     "sec": round(time.time() - t0)})
        print(json.dumps(hist[-1]), flush=True)
        if a.select == "last":
            if ep == n_ep - 1:  # pesos finais, sem olhar a validação para escolher
                best, best_ep = f1, ep
                torch.save(evm.state_dict(), out / "best.pt"); save_preds(out / "preds_val.csv", va, pv)
                if ema is not None:  # ablação grátis da EMA: pesos crus do mesmo treino
                    pr = predict(model, dl_va, dev); save_preds(out / "preds_val_raw.csv", va, pr)
                    raw = macro_f1([q[1] for q in pr], [q[2] for q in pr])
        elif f1 > best:  # estritamente maior: empate mantém a época mais antiga
            best, best_ep, bad = f1, ep, 0
            torch.save(evm.state_dict(), out / "best.pt"); save_preds(out / "preds_val.csv", va, pv)
        else:
            bad += 1
            if bad >= a.patience:
                break
    res = {"config": cfg, "best_epoch": best_ep, "val_macro_f1": best, "history": hist, "total_steps": step}
    if raw is not None:
        res["val_macro_f1_raw"], res["val_f1_raw"] = raw
    if a.eval_test:
        evm.load_state_dict(torch.load(out / "best.pt", map_location=dev))
        pt = predict(evm, mk_eval(te), dev); save_preds(out / "preds_test.csv", te, pt)
        res["test_macro_f1"], res["test_f1"] = macro_f1([q[1] for q in pt], [q[2] for q in pt])
    (out / "run.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("melhor época", best_ep, "val macro-F1", round(best, 4), flush=True)


if __name__ == "__main__":
    main()
