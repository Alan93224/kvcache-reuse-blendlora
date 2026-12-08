# CacheBlend 復現紀錄

- 論文：CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion（EuroSys '25, arXiv 2405.16444）
- 原始碼：https://github.com/YaoJiayi/CacheBlend（commit `55ad026`）
- 模型：mistralai/Mistral-7B-Instruct-v0.2（只下載 safetensors / json / tokenizer）
- 日期：2026-12-04 ~ 12-05

---

## 1. 環境

| 項目 | 值 |
|---|---|
| 伺服器 | 實驗室 GPU 伺服器（Docker container，Ubuntu 24.04.4） |
| GPU | Tesla V100-PCIE-32GB ×1（compute capability 7.0） |
| Driver / 支援的 CUDA | 535.309.01 / 12.2 |
| 系統 CUDA toolkit | 只有 `/usr/local/cuda-13.3`（CUDA 13 已不支援 sm_70，不能用） |
| 本次使用的 CUDA toolkit | 12.1.105（用 micromamba 裝在 env 裡，nvidia/label/cuda-12.1.1 channel） |
| 編譯器 | conda-forge gcc / g++ 11.4.0（系統的 gcc 13 不被 nvcc 12.1 支援） |
| Python | 3.9.23（micromamba env） |
| torch | 2.2.1+cu121 |
| xformers | 0.0.25 |
| vllm | 0.4.1（repo 內的 `vllm_blend`，`pip install -e .` 從原始碼編譯，只編 sm_70） |
| transformers | 4.57.6 |
| numpy | 1.26.4（必須 <2，torch 2.2.1 不相容 numpy 2） |
| CPU / RAM | 72 cores / 503 GB |

### 檔案位置

`/root` 是持久化的 cephfs，但只剩約 23GB，所以分兩處放：

| 路徑 | 內容 | 是否持久 |
|---|---|---|
| `/root/cacheblend_repro/CacheBlend/` | repo（有修改，見下方） | ✅ |
| `/root/cacheblend_repro/models/Mistral-7B-Instruct-v0.2/` | 模型（14GB），`config.json.orig` 是原始 config 備份 | ✅ |
| `/root/cacheblend_repro/logs/` | 所有 log | ✅ |
| `/root/cacheblend_repro/build.sh`, `build2.sh` | 安裝 / 編譯腳本 | ✅ |
| `/root/cacheblend_repro/run_all.sh` | 跑全部實驗的腳本 | ✅ |
| `/opt/cacheblend_repro/env`（symlink 為 `/root/cacheblend_repro/env`） | micromamba env（Python + CUDA 12.1 + gcc11 + torch + vllm） | ❌ overlay，container 重建會消失 |
| `/opt/cacheblend_repro/bin/micromamba` | micromamba 執行檔 | ❌ |

⚠️ 目前 `/root` 剩約 8.5GB（94%）。

---

## 2. 安裝步驟（可照著重做）

```bash
# 2.1 micromamba + Python 3.9 + CUDA 12.1 toolkit（log: logs/01_mamba_env.log）
mkdir -p /opt/cacheblend_repro && cd /opt/cacheblend_repro
curl -sSL https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj bin/micromamba
export MAMBA_ROOT_PREFIX=/opt/cacheblend_repro/mamba
./bin/micromamba create -y -p /opt/cacheblend_repro/env \
  -c nvidia/label/cuda-12.1.1 -c conda-forge python=3.9 cuda-toolkit=12.1 ninja
./bin/micromamba install -y -p /opt/cacheblend_repro/env -c conda-forge gcc_linux-64=11 gxx_linux-64=11

# 2.2 clone + 刪 NCCL 那一行
cd /root/cacheblend_repro && git clone https://github.com/YaoJiayi/CacheBlend.git
sed -i '/vllm-nccl-cu12/d' CacheBlend/vllm_blend/requirements-cuda.txt

# 2.3 torch / xformers / vllm_blend（build.sh + build2.sh；log: logs/02_build.log, logs/04_build2.log）
E=/opt/cacheblend_repro/env
export PATH=$E/bin:$PATH CUDA_HOME=$E
export CC=$E/bin/x86_64-conda-linux-gnu-gcc CXX=$E/bin/x86_64-conda-linux-gnu-g++ CUDAHOSTCXX=$CXX
export TORCH_CUDA_ARCH_LIST="7.0" MAX_JOBS=16
pip install torch==2.2.1 xformers==0.0.25 --index-url https://download.pytorch.org/whl/cu121
pip install "cmake>=3.21,<4" "numpy<2" ninja packaging setuptools wheel
cd CacheBlend/vllm_blend && pip install -e . --no-build-isolation
cd .. && pip install -r requirements.txt && pip install "numpy<2"

# 2.4 下載模型（token 只用環境變數傳，不寫檔）
HF_TOKEN=... hf download mistralai/Mistral-7B-Instruct-v0.2 \
  --include "*.safetensors" "*.json" "tokenizer*" \
  --local-dir /root/cacheblend_repro/models/Mistral-7B-Instruct-v0.2

# 2.5 config.json 加 head_dim
python -c "import json;p='/root/cacheblend_repro/models/Mistral-7B-Instruct-v0.2/config.json';c=json.load(open(p));c['head_dim']=128;json.dump(c,open(p,'w'),indent=2)"
```

### 執行

```bash
cd /root/cacheblend_repro/CacheBlend
export PATH=/opt/cacheblend_repro/env/bin:$PATH DTYPE=half GPU_UTIL=0.85
python example/blend.py
python example/blend_musique.py      # RECOMP=0.10 python ... 可改 recomp_ratio
python example/blend_wikimqa.py
python example/blend_samsum.py
```
或直接 `nohup /root/cacheblend_repro/run_all.sh > logs/run_all.log 2>&1 &`。

---

## 3. 遇到的問題與解法

| # | 症狀 | 原因 | 解法 | 證據 log |
|---|---|---|---|---|
| 1 | （預防）安裝卡在 NCCL | `vllm-nccl-cu12` 套件 | 刪掉 `requirements-cuda.txt` 那一行 | — |
| 2 | 編譯失敗：`#error -- unsupported GNU version! gcc versions later than 12 are not supported!` | 系統 gcc 13，nvcc 12.1 只支援到 12 | env 內裝 gcc/g++ 11，設 `CC/CXX/CUDAHOSTCXX` | `02_build.log` |
| 3 | （預防）cmake 4.x、numpy 2.x | pip 預設裝到太新的版本；log 有 `Failed to initialize NumPy: _ARRAY_API not found` | 鎖 `cmake<4`、`numpy<2` | `02_build.log` |
| 4 | `ValueError: Bfloat16 is only supported on GPUs with compute capability of at least 8.0` | V100 不支援 bf16，模型預設 bf16 | `dtype="half"` | `10_blend_default.log` |
| 5 | `TypeError: unsupported operand type(s) for *: 'int' and 'NoneType'`（cache_engine.py:93） | transformers 4.57 的 MistralConfig `head_dim` 預設為 None | config.json 加 `"head_dim": 128`（repo issue #27） | `11_blend_half.log` |
| 6 | `ValueError: No available memory for the cache blocks`（`# GPU blocks: 0`） | 0.5×32GB=16GB，扣掉 14.5GB 權重和 profiling 後不夠 | `gpu_memory_utilization=0.85` → 4122 個 GPU blocks | `12_blend_half_headdim_u0.5.log`, `13_blend.log` |

你事前推測的兩點（V100 要用 dtype=half；0.5 不夠、要約 0.85）都實測確認。知乎提到的兩個坑（NCCL 那一行、head_dim）也都有遇到：head_dim 實際觸發了，NCCL 那一行是事先刪掉的，所以沒有驗證不刪會怎樣。另外確認了 GPU 是 V100 32GB、driver 最高支援 CUDA 12.2，也確認 vLLM 自動選了 xformers backend。

---

## 4. 對 repo 的修改

`cd /root/cacheblend_repro/CacheBlend && git diff` 可以看到全部改動：

1. `vllm_blend/requirements-cuda.txt`：刪掉 `vllm-nccl-cu12`。
2. `example/blend*.py`（4 個檔）：
   - 模型路徑改成 `MODEL_PATH` 環境變數，預設是本機路徑
   - `gpu_memory_utilization` 改讀 `GPU_UTIL`（預設 0.5，實際跑用 0.85）
   - 加 `dtype=os.environ.get("DTYPE","auto")`（實際跑用 half）
3. `example/blend_musique.py`：可用 `RECOMP` 環境變數覆蓋 `cache_fuse_metadata['recomp_ratio']`。
   - 為什麼不改 `llama.py`：`xformers.py:209` 是在執行時讀 `cache_fuse_metadata["recomp_ratio"]`，`llama.py` 只是設初始值 0.16。從腳本改效果相同，也不必改原始碼。
   - 注意：原本的 `blend_wikimqa.py` 和 `blend_samsum.py` 自己在迴圈裡設 `recomp_ratio = 0.18`，只有 musique 用預設 0.16。

---

## 5. 結果

TTFT 計算方式和原 repo 相同：`first_token_time - first_scheduled_time`。
- blend：各 chunk 的 KV 事先算好、放在 GPU 記憶體，只計最後融合那次 generate。
- full：整段 prompt 完整 prefill。
- 全部 temperature=0，所以結果可重現。

### 5.1 blend.py（inputs/1..10.json，10 題）
TTFT blend 約 0.17–0.19s，full 約 0.70–0.84s。10 題中有 7 題兩者答案完全一樣，3 題不同。（log: `13_blend.log`）

### 5.2 三個資料集

| 資料集 | 題數 | 指標 | TTFT blend | TTFT full | 加速 | 品質 blend | 品質 full |
|---|---|---|---|---|---|---|---|
| musique | 150 | F1 | 0.367s | 1.539s | 4.19× | 0.284 | 0.280 |
| wikimqa | 200 | F1 | 0.399s | 1.562s | 3.91× | 0.234 | 0.239 |
| samsum | 200 | Rouge-L | 0.219s | 0.709s | 3.23× | 0.390 | 0.391 |

### 5.3 和知乎復現（GPU 不明）比較

| 資料集 | 知乎 TTFT blend / full（加速） | 本次 TTFT（加速） | 知乎品質 blend / full | 本次品質 |
|---|---|---|---|---|
| musique | 0.196 / 0.796（4.06×） | 0.367 / 1.539（4.19×） | 0.284 / 0.281 | 0.284 / 0.280 |
| wikimqa | 0.231 / 0.869（3.76×） | 0.399 / 1.562（3.91×） | 0.234 / 0.238 | 0.234 / 0.239 |
| samsum | 0.134 / 0.440（3.28×） | 0.219 / 0.709（3.23×） | 0.394 / 0.394 | 0.390 / 0.391 |

觀察：
- **品質幾乎一致**：musique、wikimqa 差異 ≤0.001；samsum 兩邊都比知乎低約 0.004，但 blend 和 full 之間的差距同樣很小（0.001）。整體來看，演算法行為已正確復現。
- **絕對 TTFT 約是知乎的 1.6–1.9 倍**，推測是硬體差異：知乎可能用 A100 這類較新的卡，V100 的 fp16 算力和記憶體頻寬都比較低。
- **加速倍數幾乎一樣**（約 4×），表示 CacheBlend 相對 full prefill 的優勢在 V100 上同樣成立。

注意：blend.py 單獨跑時 TTFT 約 0.18 / 0.78s，但資料集腳本的平均是 0.37 / 1.54s。這是因為資料集的 context 比較長（每題多段 passages），不是效能退化。

### 5.4 recomp_ratio 掃描（musique，150 題）

| recomp_ratio | TTFT blend | TTFT full | F1 blend | F1 full |
|---|---|---|---|---|
| 0.05 | 0.202 | 1.538 | 0.237 | 0.280 |
| 0.10 | 0.278 | 1.539 | 0.291 | 0.280 |
| 0.16（預設，= 5.2 的結果） | 0.367 | 1.539 | 0.284 | 0.280 |
| 0.20 | 0.433 | 1.538 | 0.264 | 0.280 |
| 0.30 | 0.597 | 1.539 | 0.264 | 0.280 |

（log: `logs/30_musique_r*.log`；full prefill 不受 recomp_ratio 影響，F1 每次都是 0.280，可作為對照組）

觀察：
- **TTFT 隨 recomp_ratio 近乎線性增加**：0.05 → 0.30 時 TTFT 從 0.20s 增加到 0.60s，大約每多 1% 重算多 16ms。不過即使到 0.30，也還是 full 的 39%。這也證明 `RECOMP` 覆寫確實生效。
- **F1 不是單調上升**：0.05 明顯掉了（0.237，比 full 低 0.043）；0.10 和 0.16 最好（0.291 / 0.284，略高於 full）；0.20 和 0.30 反而降到 0.264。
- 解讀：重算比例太低（5%）會讓品質明顯下降，這和論文的趨勢一致。不過超過 0.16 之後 F1 沒有繼續往 full 靠近。只有 150 題、F1 是 0–1 的離散值，題間變異大，所以約 ±0.02–0.03 的差異很可能只是雜訊，不代表比例越高越差。要下結論需要更多題目或多次取樣。
- **實務上的甜蜜點約在 0.10–0.16**：TTFT 是 full 的 18–24%（4–5.5 倍加速），F1 不輸 full prefill。這和 repo 預設 0.16、論文建議 15% 左右相符。

---

## 6. Log 對照

| log | 內容 |
|---|---|
| `01_mamba_env.log` | 建 env |
| `02_build.log` | 第一次編譯（gcc 13 失敗） |
| `03_gcc11.log` | 裝 gcc 11 |
| `04_build2.log` | 第二次編譯（成功） |
| `05_download.log` | 下載模型 |
| `10_blend_default.log` | 原始設定 → bf16 錯誤 |
| `11_blend_half.log` | fp16 → head_dim 錯誤 |
| `12_blend_half_headdim_u0.5.log` | 加 head_dim，util 0.5 → 沒有 KV blocks |
| `13_blend.log` | util 0.85 → blend.py 成功 |
| `20_{musique,wikimqa,samsum}.log` | 三個資料集 |
| `30_musique_r*.log` | recomp_ratio 掃描 |
| `run_all.log` | run_all.sh 進度 |
