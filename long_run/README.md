# long_run — rodadas longas sem supervisão (com Telegram)

Duas frentes que rodam juntas na máquina (pensado para ~2 dias):

| Script | Recurso | O quê |
|---|---|---|
| `weekend.py` | GPU | Fila de geração por prioridade (etapas em `STAGES`), usando os scripts validados do Gate 0/0.5. Retomável. |
| `scan_hd.py` | CPU | Varredura do HD da Coamo: brilho, rosto e movimento a cada 10 s + miniatura por minuto, por vídeo. Retomável. |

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
