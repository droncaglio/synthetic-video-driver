"""Gate 1: chunks do Drive&Act, janelas e conjuntos por divisão/semente (pré-registro v2).

Definições (fixas no pré-registro):
  - episódio = (file_id, annotation_id); chunk = linha do midlevel.chunks_90.csv;
  - janela = 16 quadros com passo 5 (76 quadros), centrada no centro do chunk e completada com quadros
    vizinhos do vídeo (índices fora do vídeo são presos à borda); rótulo = o do chunk;
  - classes: 0 drinking, 1 talking_on_phone, 2 interacting_with_phone, 3 outro (todo o resto);
  - treino com k: episódios-alvo não sorteados saem do treino, e janelas de `outro` que encostam neles também.
"""
import collections, csv, json, pathlib

TARGETS = ("drinking", "talking_on_phone", "interacting_with_phone")
CLASSES = TARGETS + ("outro",)
T, STRIDE = 16, 5
SPAN = STRIDE * (T - 1) + 1  # 76 quadros
H, W = 280, 224              # entrada do modelo (retrato, quadro inteiro, proporção 0,8)


def label_of(activity):
    return TARGETS.index(activity) if activity in TARGETS else 3


def window(start, end, n):
    """Índices dos 16 quadros da janela centrada em [start, end), presos a [0, n-1]."""
    c = (start + end) // 2
    first = c - (SPAN - 1) // 2
    return [min(max(first + STRIDE * j, 0), n - 1) for j in range(T)]


def load_chunks(csv_path):
    """Lista de dicts: driver, file, ep, start, end, cls, key (id único do chunk)."""
    out = []
    for r in csv.DictReader(open(csv_path)):
        out.append({"driver": r["participant_id"], "file": r["file_id"], "ep": f'{r["file_id"]}#{r["annotation_id"]}',
                    "start": int(r["frame_start"]), "end": int(r["frame_end"]), "cls": label_of(r["activity"]),
                    "activity": r["activity"], "key": f'{r["file_id"]}#{r["annotation_id"]}#{r["chunk_id"]}'})
    assert len({c["key"] for c in out}) == len(out), "chave de chunk repetida"
    return out


def episode_ranges(chunks):
    """{ep: (file, start, end, cls)} juntando os chunks do episódio."""
    rg = {}
    for c in chunks:
        f, s, e, k = rg.get(c["ep"], (c["file"], c["start"], c["end"], c["cls"]))
        rg[c["ep"]] = (f, min(s, c["start"]), max(e, c["end"]), k)
    return rg


def train_set(chunks, drivers, keep_eps, k_mode):
    """Chunks de treino de uma divisão/semente.
    k_mode: 'k5'/'k10' (só os episódios-alvo em keep_eps), 'k0' (nenhum alvo real), 'all' (todos)."""
    drivers = set(drivers)
    mine = [c for c in chunks if c["driver"] in drivers]
    if k_mode == "all":
        return mine
    if k_mode not in ("k5", "k10", "k0"):
        raise ValueError(k_mode)
    keep = set(keep_eps) if k_mode in ("k5", "k10") else set()
    dropped = collections.defaultdict(list)  # file -> [(start, end)] dos episódios-alvo fora do treino
    for ep, (f, s, e, k) in episode_ranges(mine).items():
        if k < 3 and ep not in keep:
            dropped[f].append((s, e))
    out = []
    for c in mine:
        if c["cls"] < 3:
            if c["ep"] in keep:
                out.append(c)
            continue
        w = window(c["start"], c["end"], 10 ** 9)
        lo, hi = w[0], w[-1]
        if any(lo < e and s <= hi for s, e in dropped[c["file"]]):
            continue  # a janela de `outro` encosta num alvo não sorteado
        out.append(c)
    return out


def load_splits(path):
    return json.loads(pathlib.Path(path).read_text())


def summary(chs):
    n = collections.Counter(c["cls"] for c in chs)
    return {CLASSES[i]: n[i] for i in range(4)}
