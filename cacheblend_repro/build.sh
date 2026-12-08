#!/bin/bash
set -ex
E=/opt/cacheblend_repro/env
export PATH=$E/bin:$PATH CUDA_HOME=$E PIP_CACHE_DIR=/opt/cacheblend_repro/pipcache
export TORCH_CUDA_ARCH_LIST="7.0" MAX_JOBS=16
pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cu121
pip install xformers==0.0.25 --index-url https://download.pytorch.org/whl/cu121
python -c "import torch;print(torch.__version__,torch.version.cuda,torch.cuda.is_available(),torch.cuda.get_device_name(0))"
cd /root/cacheblend_repro/CacheBlend/vllm_blend
pip install -r requirements-build.txt
pip install -e . --no-build-isolation
cd .. && pip install -r requirements.txt
python -c "import vllm,torch,xformers;print(vllm.__version__,torch.__version__,xformers.__version__)"
echo BUILD_DONE
