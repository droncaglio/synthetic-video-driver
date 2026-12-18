# Gate 0.5 — editar a âncora antes do vídeo

Objetivo: antes de gerar vídeo, mudar **só uma coisa** no quadro real e manter o resto idêntico:
- **identidade** do motorista (pessoas **sintéticas**: a Coamo tem poucos motoristas e o
  reconhecedor pode decorar o rosto). Nunca usar foto de pessoa real.
- **cinto**: sem cinto e cinto mal usado (por baixo do braço). Cinto é estado, não ação: editar
  a âncora é o caminho, e o par com/sem cinto é o contrafactual mais limpo da ideia 1.

Modelos (Apache-2.0, conferido no HF): FLUX.2-klein-4B (rápido) e Qwen-Image-Edit-2511 (forte).

```bash
conda activate p2-video
bash gate05/download.sh                                   # uma vez (~82 GB: klein 24 + Qwen 58)
python gate05/edit_anchors.py --model klein --anchors <data>/anchors --out <data>/edits
python gate05/edit_anchors.py --model qwen  --anchors <data>/anchors --out <data>/edits --only a_12h26,a_12h49
python gate05/review_edits.py --anchors <data>/anchors --dir <data>/edits/klein
python gate05/harmonize.py --anchors <data>/anchors --dir <data>/edits/klein   # -> edits/klein_harm
```

**Harmonizar é obrigatório:** os editores devolvem a imagem ~2x mais clara e com 2-3x mais ruído fino
que o IR real (atalho fácil para o classificador). `harmonize.py` casa histograma e nível de ruído
com a âncora original. As âncoras para o I2V saem de `*_harm/`.

O que julgar: o visual IR se manteve? fundo, volante e enquadramento iguais (correlação fora do
motorista ~1)? a identidade mudou de fato (correlação no motorista bem menor)? o cinto sumiu sem
deixar marca? Edições aprovadas viram âncoras do Gate 0 (`gate0/make_jobs.py --anchors`).
