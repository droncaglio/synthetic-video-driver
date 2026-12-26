# Gate 1 — trilha A (Drive&Act, dados públicos)

O sintético ajuda um reconhecedor X3D-M com poucos exemplos reais? Desenho, métrica, critério de sucesso e regra
de resultado negativo estão **pré-registrados** (v2, 2026-12-22) antes de qualquer treino. Resumo:

- câmera NIR `a_column_driver`, anotação `midlevel` em trechos de 3 s; classes `drinking`, `talking_on_phone`,
  `interacting_with_phone` e `outro`;
- 3 motoristas de desenvolvimento (5, 7, 8), nunca testados: validação de todas as divisões;
- 12 de teste em 4 divisões de 3; treino com **k = 5 episódios reais** por classe-alvo (sorteio por semente);
- braços R (só real), A (+ positivos sintéticos), B (+ neutros), C (+ gêmeos neutros), E (pré-treino sintético);
- métrica: macro-F1 das 3 classes-alvo no teste; contraste principal A − R; só a 1ª abertura do teste é confirmatória.

| Arquivo | O que faz |
|---|---|
| `splits.py` → `splits.json` | sorteio pré-registrado (desenvolvimento, divisões, episódios k por semente); recusa sobrescrever |
| `prep_video.py` | cadeia única de vídeo: gira, 256×320 cinza, 30 fps, H.264 CRF 18 (real e, depois, sintético) |
| `cache_windows.py` | extrai a janela de 16 quadros (passo 5, centrada) de todo trecho para memmap (~10 GB) |
| `data.py` | definições: episódio, janela, rótulos, conjunto de treino por k |
| `train.py` | treina um braço numa divisão/semente; o teste só com `--eval-test`, uma vez por pasta |
| `run_R_dev.sh` | passo 1: R nas 4 divisões × 3 sementes, sem abrir o teste |
| `analyze_power.py` | ruído R×R nos motoristas de desenvolvimento → efeito mínimo detectável (regra do pré-registro) |
| `splits_ext.py` | sorteios extras sem tocar no `splits.json`: sementes 3–9 e k = 10 aninhado no k = 5 |
| `recipe_study.py` | emenda pré-A: estudo de estabilização da receita (só R, sem teste), com Telegram |

## Na 113

```bash
# 1) do WSL: copiar anotações e vídeos já convertidos (~430 MB)
rsync -avP ~/mestrado/data/driveandact/ann ~/mestrado/data/driveandact/prep senai@192.168.65.113:Documentos/Daniel/data/driveandact/

# 2) na 113 (uma vez): dependências do X3D no env do P2
conda activate p2-video && pip install fvcore iopath av
cd ~/Documentos/Daniel/synthetic-video-driver && git pull

# 3) cache das janelas (~10 GB, alguns minutos)
D=~/Documentos/Daniel/data/driveandact
python gate1/cache_windows.py --csv $D/ann/activities_3s/a_column_driver/midlevel.chunks_90.csv \
  --videos $D/prep/a_column_driver --out $D/cache_a_column_driver

# 4) passo 1 do pré-registro (dentro do tmux): 12 treinos de R, sem teste
bash gate1/run_R_dev.sh
```

O 1º treino baixa o código do pytorchvideo (versão fixada) e os pesos Kinetics do X3D-M (~30 MB).

## Estudo de receita (emenda pré-A, 2026-12-26)

Variantes e critério de escolha estão fixados no vault (`p2-gate1-plano`, "Emenda pré-A") e em `VARIANTS`.

```bash
# na 113, raiz do repo, env p2-video (uma vez): checar scipy, usado na análise
python -I -c "import scipy" || pip install scipy
python gate1/recipe_study.py --list
python gate1/recipe_study.py --smoke      # ~10 min, 1 treino curto por variante (confere GPU e Telegram)
# valendo, dentro do tmux (~36 treinos de ~45 min, 2 em paralelo):
python gate1/recipe_study.py
# depois de escolhida a vencedora (ex.: V5), remedição com sementes novas:
python gate1/recipe_study.py --variants V5 --seed-start 3
```

Retomável (rodar o mesmo comando de novo). Não rodar duas instâncias ao mesmo tempo na mesma pasta.
Resultados em `~/Documentos/Daniel/data/gate1_runs/recipe/<variante>/` (+ `power_s*.json` por variante).
