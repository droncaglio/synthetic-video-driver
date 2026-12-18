"""Gera a lista de jobs do Gate 0 (âncora x seed x {neutro + uma por classe}) em JSONL.

Uso: python gate0/make_jobs.py --anchors DIR --out jobs.jsonl [--seeds 0] [--classes smoking,yawning]
"""
import argparse, json, pathlib
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--anchors", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--prompts", default=str(pathlib.Path(__file__).with_name("prompts.yaml")))
ap.add_argument("--seeds", default="0")
ap.add_argument("--classes", default="", help="vazio = todas; 'none' = só o neutro (ex.: âncoras sem cinto)")
a = ap.parse_args()

P = yaml.safe_load(open(a.prompts))
classes = [] if a.classes == "none" else [c for c in P["classes"] if not a.classes or c in a.classes.split(",")]
anchors = sorted(pathlib.Path(a.anchors).glob("*.png"))
with open(a.out, "w") as f:
    for anc in anchors:
        for seed in [int(s) for s in a.seeds.split(",")]:
            # o gêmeo neutro é um só por (âncora, seed): mesmo frame, seed e prompt neutro
            for c, twin, action in [("neutral", "neu", P["neutral"])] + [(c, "pos", P["classes"][c]) for c in classes]:
                f.write(json.dumps({
                    "id": f"{anc.stem}__{c}__{twin}__s{seed}",
                    "anchor": str(anc.resolve()), "cls": c, "twin": twin, "seed": seed,
                    "prompt": f"{P['style']} {action}", "negative": P["negative"],
                }) + "\n")
print(f"{len(anchors)} âncoras x ({len(classes)} classes + 1 neutro) x {len(a.seeds.split(','))} seeds -> {a.out}")
