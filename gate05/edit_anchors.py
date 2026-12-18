"""Gate 0.5: edita as âncoras (identidade sintética, cinto) com modelos abertos de edição de imagem.

Modelos (licença Apache-2.0 conferida no HF em 2026-12-17):
  klein  black-forest-labs/FLUX.2-klein-4B   (4B destilado, 4 passos, cabe folgado em 24 GB)
  qwen   Qwen/Qwen-Image-Edit-2511           (20B, mais forte; com offload na CPU, mais lento)

Saída: OUT/<model>/<anchor>__<edit>__s<seed>.png (cinza, 1280x720) + log.jsonl. Retomável.
As PNGs editadas servem de --anchors para gate0/make_jobs.py (mesmo I2V do Gate 0).
Uso: python gate05/edit_anchors.py --model klein --anchors DIR --out OUT [--only a_12h26,a_12h49] [--edits id_woman40,no_belt]
"""
import argparse, inspect, json, os, pathlib, time, traceback

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch, yaml
from diffusers.utils import load_image

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["klein", "qwen"], required=True)
ap.add_argument("--anchors", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--edits_file", default=str(pathlib.Path(__file__).with_name("edits.yaml")))
ap.add_argument("--only", default="", help="âncoras (stem) separadas por vírgula")
ap.add_argument("--edits", default="", help="edições separadas por vírgula")
ap.add_argument("--seeds", default="0")
ap.add_argument("--steps", type=int, default=0, help="0 = padrão do modelo")
ap.add_argument("--offload", choices=["auto", "model", "sequential"], default="auto",
                help="auto: klein=model (cabe inteiro), qwen=sequential (20B não cabe em 24 GB)")
a = ap.parse_args()

E = yaml.safe_load(open(a.edits_file))
edits = {k: v for k, v in E["edits"].items() if not a.edits or k in a.edits.split(",")}
anchors = [p for p in sorted(pathlib.Path(a.anchors).glob("*.png")) if not a.only or p.stem in a.only.split(",")]
out = pathlib.Path(a.out) / a.model; out.mkdir(parents=True, exist_ok=True)
jobs = [(p, k, int(s)) for p in anchors for k in edits for s in a.seeds.split(",")]
todo = [j for j in jobs if not (out / f"{j[0].stem}__{j[1]}__s{j[2]}.png").exists()]
print(f"{len(jobs)} edições, {len(todo)} a fazer -> {out}", flush=True)
if not todo: raise SystemExit(0)

t = time.time()
if a.model == "klein":
    from diffusers import Flux2KleinPipeline
    pipe = Flux2KleinPipeline.from_pretrained("black-forest-labs/FLUX.2-klein-4B", torch_dtype=torch.bfloat16)
    kw = dict(num_inference_steps=a.steps or 4, guidance_scale=1.0)
else:
    from diffusers import QwenImageEditPlusPipeline
    pipe = QwenImageEditPlusPipeline.from_pretrained("Qwen/Qwen-Image-Edit-2511", torch_dtype=torch.bfloat16)
    kw = dict(num_inference_steps=a.steps or 40, true_cfg_scale=4.0, guidance_scale=1.0, negative_prompt=" ")
off = a.offload if a.offload != "auto" else ("model" if a.model == "klein" else "sequential")
# model: move cada componente inteiro p/ GPU (transformer do Qwen = ~40 GB em bf16 -> OOM em 24 GB)
# sequential: camada a camada; lento, mas cabe
getattr(pipe, "enable_model_cpu_offload" if off == "model" else "enable_sequential_cpu_offload")()
print(f"offload: {off}", flush=True)
print(f"modelo carregado em {time.time() - t:.0f}s", flush=True)
params = set(inspect.signature(pipe.__call__).parameters)
dropped = [k for k in kw if k not in params]
kw = {k: v for k, v in kw.items() if k in params}
if dropped: print("parâmetros ignorados (não existem nesta versão):", dropped, flush=True)

log = open(out / "log.jsonl", "a")
fails = 0
for anc, k, seed in todo:
    png = out / f"{anc.stem}__{k}__s{seed}.png"
    rec = {"anchor": anc.stem, "edit": k, "seed": seed, "model": a.model, **{x: kw[x] for x in kw if x != "negative_prompt"}}
    torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    try:
        img = load_image(str(anc)).convert("RGB")  # 1280x720
        prompt = f"{edits[k]} {E['keep']}"
        call = dict(prompt=prompt, generator=torch.Generator("cpu").manual_seed(seed), **kw)
        call["image"] = [img] if a.model == "qwen" else img
        if "height" in params: call.update(height=720, width=1280)
        res = pipe(**call).images[0].convert("L").resize((1280, 720))
        tmp = png.with_suffix(".part.png"); res.save(tmp); tmp.rename(png)
    except Exception as e:
        rec["error"] = repr(e)[:2000]
        rec["where"] = "".join(traceback.format_tb(e.__traceback__)[-3:])[-1500:]
    rec["seconds"] = round(time.time() - t0, 1)
    rec["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    log.write(json.dumps(rec) + "\n"); log.flush(); torch.cuda.empty_cache()
    print(f"{png.name}: {rec['seconds']}s {rec['peak_vram_gb']} GB {'ERRO ' + rec['error'][:200] if 'error' in rec else 'ok'}", flush=True)
    fails = fails + 1 if "error" in rec else 0
    if fails >= 2:  # depois de um OOM o pipeline fica em estado inconsistente: falha em cascata
        raise SystemExit("2 erros seguidos: abortando (veja log.jsonl, campo 'where')")
