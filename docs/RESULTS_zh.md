# CacheBlend 復現與改良：BlendLoRA（整理版報告）

硬體：單張 Tesla V100-PCIE-32GB（不支援 bf16，全部使用 fp16）。
原始的實驗筆記（逐日紀錄）：`blendlora/REPORT.md`、`cacheblend_repro/REPRO.md`。

## 0. 摘要

| 項目 | 結論 |
|---|---|
| CacheBlend 復現 | Mistral-7B、3 個資料集：品質和 full prefill 相同，TTFT 快 3.2–4.2 倍（論文：2.2–3.3 倍） |
| 新資料集 | 條件是 full 要明顯比 concat 好（才有改良空間）；試了 6 個，選定 **IIRC**（full 35.6 / concat 26.6） |
| 改良 | **BlendLoRA**：配合 CacheBlend 流程訓練的 q_proj LoRA。IIRC 上 CacheBlend 從 29.2 → **35.0 ± 1.7**（3 seeds，均顯著），與 full 差異不顯著，推論時間不變 |

---

## 1. CacheBlend 復現

設定：官方 repo（commit `55ad026`）的 `vllm_blend`（vLLM 0.4.1），Mistral-7B-Instruct-v0.2，fp16。
為了在 V100 上跑起來做的修改見 `cacheblend_repro/cacheblend.patch`（dtype 改 half、`gpu_memory_utilization` 0.85、config 補 `head_dim`、刪 NCCL 依賴）。

| 資料集 (n) | 指標 | CacheBlend / full | TTFT CacheBlend / full | 加速 |
|---|---|---|---|---|
| MuSiQue (150) | F1 | .284 / .280 | 0.367 s / 1.539 s | 4.2× |
| 2WikiMQA (200) | F1 | .234 / .239 | 0.399 s / 1.562 s | 3.9× |
| SAMSum (200) | Rouge-L | .390 / .391 | 0.219 s / 0.709 s | 3.2× |

- 論文摘要：TTFT 降低 2.2–3.3 倍、品質不變。我們的品質一致、加速倍數略高（不同硬體、不同 batch 設定）。
- 和網路上的另一份復現（知乎）相比，三個資料集的品質差異都在 0.004 以內，加速倍數也相同；絕對 TTFT 慢 1.6–1.9 倍，推測是 V100 較舊。
- 重算比例掃描（MuSiQue）：

| 重算比例 | 0.05 | 0.10 | 0.16 | 0.20 | 0.30 |
|---|---|---|---|---|---|
| TTFT (s) | .202 | .278 | .367 | .433 | .597 |
| F1 | .237 | .291 | .284 | .264 | .264 |

TTFT 隨比例線性增加；5% 時品質明顯下降，10–16% 最好，與論文建議的 15% 左右一致。

## 2. 統一引擎

舊版 vLLM 不支援 Llama-3.2 的 RoPE scaling，所以另外寫了 HF 版引擎 `blendlora/kvreuse.py`，同一個模型上可以跑 full / concat / CacheBlend（`blend:r`）。
驗證：`full` 和 HF 原生 forward 的 logits 完全相同；`blend:1.0` 等於 `full`；在 Mistral-7B 上和原版 vllm_blend 的品質吻合（MuSiQue .274 vs .284、SAMSum .386 vs .390）。

之後的實驗都在 Llama-3.2-1B-Instruct 上，用這個引擎跑。

## 3. 新資料集

**條件**：CacheBlend 論文沒用過（2Wiki / MuSiQue / SAMSum / MultiNews），而且 **full 要明顯比 concat 好**。如果分開編碼本來就不吃虧，任何「補回 cross-attention」的方法都看不出效果。

| 資料集 | full | concat | CacheBlend 15% | 有空間？ |
|---|---|---|---|---|
| MultiHopRAG（K=10，500 題） | 46.8 | 50.4 | 50.4 | 否 |
| WikiHop 選擇題 | 38.5 | 37.5 | 37.5 | 否 |
| WikiHop 開放式 | 31.1 | 35.2 | 32.8 | 否 |
| ConcurrentQA | 32.2 | 31.4 | 38.0 | 否 |
| Quoref（切段） | 51.7 | 50.8 | 50.8 | 否 |
| **IIRC（500 題）** | **35.6** | **26.6** | **29.2** | **是** |

觀察：新聞、郵件、單篇文章切段這類「每段意思完整」的資料，分開編碼幾乎不吃虧。需要跨文件連結實體、而且有相似實體干擾的資料（IIRC）才有空間。

**IIRC 建構**（`build_iirc.py`）：問題寫在一篇 Wikipedia 文章上，答案在它連結的其他文章裡。每題 = 主文 + 標註的連結片段 + BM25 干擾片段，共 10 段；只保留 span 答案；test = 官方 dev 500 題，train = 官方 train 3000 題。指標 best_subspan_em，一律截到回答前 32 token 計分。

## 4. 改良：嘗試過程

| # | 想法 | 參考 | 結果 |
|---|---|---|---|
| 1 | 不訓練，直接縮放文件段的 K / V（溫度、係數） | APE、CARVE | 失敗：最後一個 token 的 KL 從 1.1 降到 0.4，但準確率反而比 concat 低 |
| 2 | 挑更好的重算 token（完美選擇器上限實驗：KV 偏差、問題 attention） | CacheWeave、EPIC | 上限也只比 CacheBlend 高 1–2 分（不顯著）：「挑哪些 token」不是瓶頸 |
| 3 | q_proj LoRA，KL 蒸餾 full → concat | Attuner | 有效：IIRC concat 26.6 → 35.1；但只是取代 CacheBlend，不是改良它 |
| 4 | 3 的 LoRA 直接加上 CacheBlend | — | 30.4，反而比只用 LoRA 差：訓練時看到的是 concat cache，推論時是部分重算的 cache |
| **5** | **BlendLoRA：訓練時讓學生直接走 CacheBlend 流程** | Attuner + CacheWeave | **成功**（第 5 節） |

## 5. BlendLoRA

### 方法

- **老師**：原模型、full attention。
- **學生**：同一個模型加 q_proj LoRA（rank 16，約 1.05M 參數，0.08%），走**可微分的 CacheBlend**：
  1. 各段文件獨立編碼，得到每層的 KV cache（LoRA 開著，梯度可以流回這裡）；
  2. 第 0、1 層所有 token 重算；第 1 層依 ‖V_重算 − V_cache‖² 挑出 r 比例的 token（挑選不傳梯度）；
  3. 第 2 層以後只重算挑到的 token 和問題，其他 token 用 cache。
- **Loss**：問題到答案每個位置 KL(老師 ‖ 學生)，不需要標準答案。
- **訓練**：IIRC train 3000 筆，lr 2e-4，單張 V100 14 分鐘。訓練完把 LoRA 合併回 q_proj，推論程式不用改。
- **驗證**：LoRA 關掉時，學生和引擎的 CacheBlend 最多差 0.02–0.05 logit，5/5 題第一個 token 相同。

程式：`blendlora/train_qlora.py`（`STUDENT=blend:0.15`）。

### 結果（IIRC，500 題）

| 方法 | 重算 | acc | vs CacheBlend | vs full |
|---|---|---|---|---|
| full | 100% | 35.6 | | |
| concat | 0% | 26.6 | | |
| CacheBlend | 15% | 29.2 | | p=.005 |
| CacheBlend | 5% | 29.6 | | p=.008 |
| **BlendLoRA（3 seeds）** | **15%** | **35.0 ± 1.7** | p=.0003 / .040 / .005 | 均不顯著 |
| **BlendLoRA（用 5% 訓練）** | **5%** | **35.2** | p=.010（vs 5%）、p=.005（vs 15%） | p=.92 |
| BlendLoRA（用 15% 訓練，5% 推論） | 5% | 34.6 | p=.014 | 不顯著 |

p 值：逐題配對的符號檢定。seed 0 / 1 / 2 = 36.8 / 33.4 / 34.8。

- 同樣重算 15%，BlendLoRA 比原版 CacheBlend 高 5.8 分（3 seeds 平均），補回 CacheBlend 和 full 差距的約 91%。
- 只重算 5% 就比原版 CacheBlend 重算 15% 好。長 prompt 下 5% 比 15% 快約 1.5 倍（cb_musique 5754 tokens：60.6 vs 92.1 ms；SAMSum 9870 tokens：139.8 vs 218.8 ms）。
- 對重算比例不敏感：用 15% 訓練、5% 推論仍有 34.6。
- 配合 CacheBlend 訓練是關鍵：同樣的 LoRA 用 concat 訓練再加 CacheBlend 只有 30.4。

### TTFT（單獨量測，GPU 無其他任務，37 題中位數，758 tokens）

| | full | concat | CacheBlend 5% | CacheBlend 15% |
|---|---|---|---|---|
| 原模型 | 32.6 ms | 18.9 | 19.0 | 19.2 |
| BlendLoRA | 32.6 | 17.9 | 18.8 | 19.4 |

LoRA 合併後推論沒有額外成本。

## 6. 參考文獻

- CacheBlend — Yao et al., *CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion*, EuroSys 2025, arXiv:2405.16444
- Attuner — Chen et al., *ATTUNER: Recomputation-Free Agentic Context KV Reuse*, arXiv:2609.36722
- CacheWeave — Pan et al., *CacheWeave: Learning to Recompute for Efficient Position-Independent KV Caching*, arXiv:2611.01735
- APE — Yang et al., *APE: Faster and Longer Context-Augmented Generation via Adaptive Parallel Encoding*, ICLR 2025, arXiv:2502.05431
- CARVE — Chen et al., *CARVE: Efficient Cache-Fused RAG with Task-Aware Recomputation and KV-Scaling*, arXiv:2612.01288
- EPIC — Hu et al., *EPIC: Efficient Position-Independent Caching for Serving Large Language Models*, arXiv:2410.15332
- LoRA — Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022
- IIRC — Ferguson et al., *IIRC: A Dataset of Incomplete Information Reading Comprehension Questions*, EMNLP 2020
