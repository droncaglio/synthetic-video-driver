"""Roda os jobs do Gate 0 num modelo I2V (via diffusers) e registra tempo e pico de VRAM por clip.

Modelos:
  wan5b      Wan2.2 TI2V-5B (Apache-2.0), 1280x704, 121 quadros @24fps.
  kandinsky  Kandinsky 6.0 Lite 3B (MIT), 864x480, 121 quadros @24fps.

Retomável: pula jobs cujo mp4 já existe. Saída: OUT/<model>/<id>.mp4 + OUT/<model>/log.jsonl
Uso: python gate0/run_gen.py --model wan5b --jobs jobs.jsonl --out OUT [--limit 2] [--steps 50]
"""
import argparse, json, os, pathlib, time, traceback

# reduz fragmentação: o OOM do Kandinsky na 1ª rodada foi com ~1.7 GB pedidos e pouco livre
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from diffusers.utils import export_to_video, load_image

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["wan5b", "kandinsky"], required=True)
ap.add_argument("--jobs", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--steps", type=int, default=50)
a = ap.parse_args()

out = pathlib.Path(a.out) / a.model
out.mkdir(parents=True, exist_ok=True)
jobs = [json.loads(l) for l in open(a.jobs)]
if a.limit:
    jobs = jobs[: a.limit]
todo = [j for j in jobs if not (out / f"{j['id']}.mp4").exists()]
print(f"{len(jobs)} jobs, {len(todo)} a fazer -> {out}", flush=True)
if not todo:
    raise SystemExit(0)

t_load = time.time()
if a.model == "wan5b":
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
    mid = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    vae = AutoencoderKLWan.from_pretrained(mid, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanImageToVideoPipeline.from_pretrained(mid, vae=vae, torch_dtype=torch.bfloat16)
    H, W, FPS = 704, 1280, 24
else:
    from diffusers import Kandinsky6TI2VAPipeline
    pipe = Kandinsky6TI2VAPipeline.from_pretrained(
        "kandinskylab/Kandinsky-6.0-Lite-5s-Diffusers", torch_dtype=torch.bfloat16)
    H, W, FPS = 480, 864, 24
pipe.enable_model_cpu_offload()
# decodificar 121 quadros de uma vez estoura 24 GB no Kandinsky: VAE em tiles/fatias quando suportado
for fn in ("enable_tiling", "enable_slicing"):
    if hasattr(pipe.vae, fn):
        getattr(pipe.vae, fn)(); print(f"vae.{fn}() ligado", flush=True)
print(f"modelo carregado em {time.time() - t_load:.0f}s", flush=True)

log = open(out / "log.jsonl", "a")
for j in todo:
    mp4 = out / f"{j['id']}.mp4"
    rec = {**j, "model": a.model, "height": H, "width": W, "steps": a.steps}
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    try:
        img = load_image(j["anchor"]).resize((W, H))
        o = pipe(prompt=j["prompt"], negative_prompt=j["negative"], image=img,
                 height=H, width=W, num_frames=121, num_inference_steps=a.steps,
                 guidance_scale=5.0, generator=torch.Generator("cpu").manual_seed(j["seed"]))
        tmp = mp4.with_suffix(".part.mp4")  # só vira .mp4 se a exportação terminar: falha não deixa arquivo
        export_to_video(o.frames[0], str(tmp), fps=FPS)
        tmp.rename(mp4)
    except Exception as e:  # registra e segue: a taxa de falha também é resultado do Gate 0
        rec["error"] = repr(e)[:2000]
        rec["where"] = "".join(traceback.format_tb(e.__traceback__)[-3:])[-1500:]
    rec["seconds"] = round(time.time() - t0, 1)
    rec["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    log.write(json.dumps(rec) + "\n"); log.flush()
    torch.cuda.empty_cache()
    print(f"{j['id']}: {rec['seconds']}s, {rec['peak_vram_gb']} GB {'ERRO ' + rec['error'][:200] if 'error' in rec else 'ok'}", flush=True)
