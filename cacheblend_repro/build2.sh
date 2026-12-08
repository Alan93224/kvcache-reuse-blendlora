#!/bin/bash
set -ex
E=/opt/cacheblend_repro/env
export PATH=$E/bin:$PATH CUDA_HOME=$E PIP_CACHE_DIR=/opt/cacheblend_repro/pipcache
export CC=$E/bin/x86_64-conda-linux-gnu-gcc CXX=$E/bin/x86_64-conda-linux-gnu-g++ CUDAHOSTCXX=$E/bin/x86_64-conda-linux-gnu-g++
export TORCH_CUDA_ARCH_LIST="7.0" MAX_JOBS=16
pip install "cmake>=3.21,<4" "numpy<2"
cd /root/cacheblend_repro/CacheBlend/vllm_blend
rm -rf build
pip install -e . --no-build-isolation
cd .. && pip install -r requirements.txt
pip install "numpy<2"
python -c "import vllm,torch,xformers,transformers,numpy;print(vllm.__version__,torch.__version__,xformers.__version__,transformers.__version__,numpy.__version__)"
echo BUILD_DONE
