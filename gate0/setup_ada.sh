#!/usr/bin/env bash
# Prepara a máquina (108 ou 113, RTX 4500 Ada) para o Gate 0: ambiente conda p2-video + download dos pesos.
# Uso (na raiz do repo, na máquina): bash gate0/setup_ada.sh
set -euo pipefail
ENV=p2-video
source "$(conda info --base)/etc/profile.d/conda.sh"
if ! conda env list | grep -q "^$ENV "; then
  # conda-forge evita o aceite de termos de uso dos canais padrão da Anaconda (conda >= 25)
  conda create -y -n "$ENV" -c conda-forge --override-channels python=3.11
fi
conda activate "$ENV"
pip install --upgrade pip
pip install "torch>=2.6" torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r gate0/requirements.txt
python -c "import torch, diffusers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| diffusers', diffusers.__version__)"
python -c "from diffusers import WanImageToVideoPipeline, Kandinsky6TI2VAPipeline; print('pipelines ok')"
df -h ~ | tail -1
hf download Wan-AI/Wan2.2-TI2V-5B-Diffusers --exclude "assets/*" --exclude "examples/*"
hf download kandinskylab/Kandinsky-6.0-Lite-5s-Diffusers --exclude "assets/*"
du -sh ~/.cache/huggingface/hub/models--Wan-AI--Wan2.2-TI2V-5B-Diffusers ~/.cache/huggingface/hub/models--kandinskylab--Kandinsky-6.0-Lite-5s-Diffusers
