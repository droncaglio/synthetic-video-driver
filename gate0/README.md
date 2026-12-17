# Gate 0 — geração rápida a partir de frames reais da cabine

Objetivo: ver, sem treinar nada, se modelos abertos de imagem→vídeo geram os comportamentos raros
a partir de um frame IR real, mantendo o visual IR, e quanto custa por clip numa RTX 4500 Ada (24 GB; máquinas 108 e 113).
Cada classe positiva é gerada junto com um **gêmeo neutro** (mesmo frame e seed, prompt neutro),
base da ideia de pares contrafactuais do Paper 2.

Modelos (via `diffusers` 0.43): Wan2.2 TI2V-5B (Apache-2.0) e Kandinsky 6.0 Lite 3B (MIT).

**Dados ficam fora do repo.** Os frames âncora (com o texto queimado na imagem apagado) e os
clips gerados nunca entram no git.

```bash
bash gate0/setup_ada.sh                       # uma vez: ambiente p2-video + pesos
conda activate p2-video
python gate0/make_jobs.py --anchors <anchors> --out <data>/jobs.jsonl --classes smoking,phone_call,yawning,microsleep
python gate0/run_gen.py --model wan5b --jobs <data>/jobs.jsonl --out <data>/out --limit 2   # teste mínimo
python gate0/run_gen.py --model wan5b --jobs <data>/jobs.jsonl --out <data>/out             # lote (retomável)
python gate0/run_gen.py --model kandinsky --jobs <data>/jobs.jsonl --out <data>/out
python gate0/review.py --dir <data>/out/wan5b                                              # folhas de revisão
```

O que medir: em quantos clips a ação aparece de fato (revisão humana nas folhas), quanto o
gêmeo neutro se afasta do frame, saturação (IR deve ficar ~0), segundos e VRAM por clip
(`log.jsonl`).
