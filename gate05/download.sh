#!/usr/bin/env bash
# Gate 0.5: baixa os modelos de edição (Apache-2.0). Rodar dentro do env p2-video.
set -e
hf download black-forest-labs/FLUX.2-klein-4B
hf download Qwen/Qwen-Image-Edit-2511
du -sh ~/.cache/huggingface/hub/models--black-forest-labs--FLUX.2-klein-4B ~/.cache/huggingface/hub/models--Qwen--Qwen-Image-Edit-2511
df -h ~
