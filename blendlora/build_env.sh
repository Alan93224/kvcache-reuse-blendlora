#!/bin/bash
# HF env for kvreuse.py / BlendLoRA (separate from CacheBlend's vllm_blend env).
set -ex
export MAMBA_ROOT_PREFIX=/opt/blendlora/mamba
MM=/opt/cacheblend_repro/bin/micromamba
E=/opt/blendlora/env
[ -d $E ] || $MM create -y -p $E -c conda-forge python=3.10 pip
export PATH=$E/bin:$PATH PIP_CACHE_DIR=/opt/blendlora/pipcache
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install "transformers==4.48.3" "datasets>=2.21,<4" tiktoken regex safetensors accelerate "numpy<2" rouge-score rouge jieba huggingface_hub sentencepiece
python - <<PY
import torch,transformers;print(torch.__version__,torch.version.cuda,torch.cuda.get_arch_list(),torch.cuda.is_available(),torch.cuda.get_device_name(0),torch.cuda.get_device_capability(0))
x=torch.randn(512,512,device="cuda",dtype=torch.float16);print("fp16 mm ok",(x@x).float().abs().mean().item())
print("bf16 supported:",torch.cuda.is_bf16_supported())
import torch.nn.functional as F
q=torch.randn(1,8,128,64,device="cuda",dtype=torch.float16);print("sdpa ok",F.scaled_dot_product_attention(q,q,q,is_causal=True).shape)
print(transformers.__version__)
PY
