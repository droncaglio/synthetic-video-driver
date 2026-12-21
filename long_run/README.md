# long_run — rodadas longas sem supervisão (com Telegram)

Duas frentes que rodam juntas na máquina (pensado para ~2 dias):

| Script | Recurso | O quê |
|---|---|---|
| `weekend.py` | GPU | Fila de geração por prioridade (etapas em `STAGES`), usando os scripts validados do Gate 0/0.5. Retomável. |
| `scan_hd.py` | CPU | Varredura do HD da Coamo: brilho, rosto e movimento a cada 10 s + miniatura por minuto, por vídeo. Retomável. |
| `mine_positives.py` | GPU + CPU | Mineração de positivos reais no Canal1 (celular, bebida, comida, cigarro) com OWLv2; usa a saída do `scan_hd.py`. Retomável. |

Telegram (mesmo padrão dos outros repos, `src/notifications/telegram.py`): `.env` na raiz com
`TELEGRAM_BOT_TOKEN` e `TELEGRAM_CHAT_ID`. **Só texto** é enviado: nenhum quadro sai da máquina.

```bash
conda activate p2-video
python long_run/weekend.py --smoke          # ~15 min: 1 clip curto + 1 edição curta, em <data>/smoke
python long_run/scan_hd.py --limit 2        # 2 vídeos do HD
# valendo (cada um numa janela do tmux):
python long_run/weekend.py
python long_run/scan_hd.py
```

`weekend.py --list` mostra as etapas; `--from N` recomeça da etapa N. Logs em `long_run/logs/`.

## Mineração de positivos reais

```bash
python long_run/mine_positives.py --smoke        # 2 vídeos com casos conhecidos, em <data>/mining_smoke
python long_run/mine_positives.py                # tudo, em <data>/mining
python long_run/mine_positives.py --only-events --top 120   # refaz a seleção de clipes sem GPU
```

Saída: `revisar.html` (abre no navegador, junto da pasta `clips/`; veredito por tecla e botão que baixa
`vereditos.csv`), `eventos.csv` (todos os eventos), `folha_*.jpg` (resumo) e `det/` (todas as detecções).

O detector **propõe, não rotula**: o rótulo é o da revisão humana. No teste local (504 quadros reais de
uma hora + 48 clipes sintéticos) achou o único episódio real de bebida com nota 0,55 (falsos ≤ 0,36) e
36/36 clipes sintéticos de celular/bebida/cigarro, mas confunde aliança e unha com cigarro. A mineração
não mede recall: o que o detector não propõe não aparece na revisão.
