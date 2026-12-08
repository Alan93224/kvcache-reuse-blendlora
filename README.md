# CacheBlend 復現與 BlendLoRA 改良

深度學習期末專案。內容包括：

- 復現 **CacheBlend**（EuroSys '25）；
- 建立一個 KV cache 重用「真的會掉分」的新測試集 **IIRC**；
- 提出 **BlendLoRA** 改良 CacheBlend：在 CacheBlend 部分重算的流程裡，用自蒸餾訓練一個只加在 `q_proj` 的 LoRA。

整理版報告：[`docs/RESULTS_zh.md`](docs/RESULTS_zh.md)。逐日實驗筆記：`blendlora/REPORT.md`、`cacheblend_repro/REPRO.md`。

## 主要結果

**CacheBlend 復現**（Mistral-7B-Instruct-v0.2，V100，fp16）

| 資料集 | 品質 CacheBlend / full | TTFT CacheBlend / full |
|---|---|---|
| MuSiQue（F1） | .284 / .280 | 0.37 s / 1.54 s（4.2 倍） |
| 2WikiMQA（F1） | .234 / .239 | 0.40 s / 1.56 s（3.9 倍） |
| SAMSum（Rouge-L） | .390 / .391 | 0.22 s / 0.71 s（3.2 倍） |

**BlendLoRA 在 IIRC 上的結果**（Llama-3.2-1B-Instruct，500 題，best-subspan EM）

| 方法 | 重算比例 | 準確率 |
|---|---|---|
| Full prefill | 100% | 35.6 |
| 直接拼接（不重算） | 0% | 26.6 |
| CacheBlend | 15% | 29.2 |
| **CacheBlend + BlendLoRA**（3 個 seed） | 15% | **35.0 ± 1.7** |
| **CacheBlend + BlendLoRA** | 5% | **35.2** |

BlendLoRA 只訓練 0.08% 的參數，在一張 V100 上訓練 14 分鐘，不需要標準答案。訓練完把 LoRA 合併回權重，所以推論時間不變（758 tokens：19.2 ms 對 19.4 ms）。

## BlendLoRA：要解決什麼問題、怎麼做

### CacheBlend 原本的問題

RAG 檢索到的每篇文件，KV cache 可以先算好重複使用。但每段 cache 是**單獨計算的，看不到其他文件**，直接拼起來就會失去文件之間的 attention。CacheBlend 的補救方式是只重算一小部分 token：第 0、1 層對所有 token 重算，在第 1 層依重算後的 V 和 cache 裡的 V 差多少（‖V_new − V_cached‖²）排序，從第 2 層開始只重算前 r%（約 15%）的 token 和問題。

這樣做之後還剩兩個問題：

1. **其餘約 85% 的 token 用的還是舊的 KV。** 這些 token 的 K、V 從來沒有被更新成看過其他文件的版本，而模型也從來沒被訓練過讀這種「少數新、多數舊」的混合 cache。
2. **挑更好的 token 也解決不了。** 我們做了上限實驗：用 full prefill 的真實 KV 偏差、或 full prefill 下問題的 attention 來挑 token 的完美選擇器，也只比 CacheBlend 的 ‖ΔV‖² 規則多 1～2 分，而且不顯著。所以瓶頸是**模型怎麼讀這個部分修補過的 cache**，不是挑哪些 token 重算。

在 IIRC 這種分開編碼真的會掉分的資料上，CacheBlend 只補回一小部分：full prefill 35.6、直接拼接 26.6、CacheBlend（15%）29.2。

### 參考的做法：Attuner

Attuner（Chen et al., arXiv:2609.36722）讓模型不用任何重算就能讀**直接拼接**的 cache：

- **只在 query projection（`q_proj`）加 LoRA**：存好的 K、V 完全不用動，模型只改變「怎麼去查詢」它們；
- 用**自蒸餾**訓練：老師是同一個凍結的模型、跑 full prefill；學生是加了 LoRA、讀重用 cache 的模型；loss 是兩者輸出分布的 KL(老師 ‖ 學生)。不需要標準答案。

### 為什麼直接套 Attuner 改良不了 CacheBlend

照 Attuner 的方式，用直接拼接的 cache 訓練 LoRA，再拿去跑 CacheBlend，IIRC 只有 **30.4**，跟 CacheBlend 的 29.2 差不多。原因是訓練時它只看過「完全沒有重算」的 cache，但 CacheBlend 給它的是「第 0、1 層和 15% 的 token 是新的、其餘是舊的」的 cache。**訓練和推論看到的 cache 不一樣。**

### BlendLoRA 改了什麼

**學生直接跑 CacheBlend。** 我們把 CacheBlend 的 prefill 寫成可以反向傳播的版本（`blendlora/train_qlora.py` 的 `run_kv` 和 `run_blend`，用 `STUDENT=blend:<r>` 開啟）：

1. 每段文件單獨編碼（也就是 CacheBlend 存起來的 cache），LoRA 開著，每層的 K/V **保留在計算圖裡**，所以梯度也會回到「cache 是怎麼算出來的」這一步。
2. 第 0、1 層對所有 token 重算；在第 1 層依 ‖V_new − V_cached‖² 排序，保留前 r%。**挑選這一步不傳梯度**（在 `no_grad` 下做 top-k），和推論時的 CacheBlend 完全一樣。
3. 第 2 層以後只重算被挑到的 token 和問題，其他 token 透過 cache 裡的 K/V 被看到。
4. 在問題和答案的每個位置算 KL(老師 ‖ 學生)。標準答案只是接在後面，讓 loss 也涵蓋生成階段的位置，答案的 token 本身不會被當成訓練目標。

驗證：LoRA 關掉時，這個學生和我們推論引擎的 CacheBlend 最多只差 0.02～0.05 logit，5 題測試題的第一個 token 都相同。

**沒有改的部分：** 模型架構（訓練完 LoRA 合併回 `q_proj`，權重形狀和原本一樣）、CacheBlend 演算法、挑 token 的規則、重算比例。推論時，BlendLoRA 就是「在 `q_proj` 權重更新過的模型上跑原本的 CacheBlend」。

**和 Attuner 的差別：** LoRA 加的位置（`q_proj`）和蒸餾的 loss 都一樣，差在學生用的 cache。Attuner 蒸餾到「完全不重算的拼接 cache」，BlendLoRA 蒸餾到「CacheBlend 部分重算後的 cache」，所以 LoRA 學的是**配合**重算，而不是取代重算。

### 訓練設定

| 項目 | 設定 |
|---|---|
| 基底模型 | Llama-3.2-1B-Instruct，fp16 |
| LoRA | 16 層的 `q_proj` 全部加上，rank 16，alpha 32（105 萬參數，0.08%） |
| 資料 | IIRC 訓練集（每題 10 段文件）：2,960 題訓練、最後 40 題留作 dev KL；共 3,000 步（約 1 個 epoch） |
| 優化器 | AdamW，lr 2e-4，不加 weight decay，前 20 步線性 warmup，之後 cosine 下降 |
| Batch | 每步 1 題，梯度累積 8 |
| 穩定性 | 梯度裁剪 1.0、固定 loss scale 1024、梯度出現非有限值的步驟直接跳過 |
| 記憶體 | 每層做 gradient checkpointing |
| 學生的重算比例 | 15%（另有 5% 的版本） |
| 時間 | 一張 V100 32 GB 上 14 分鐘；dev KL 0.189 → 0.064 |

### 詳細結果（IIRC，500 題）

| 方法 | 重算比例 | 準確率 | 和 CacheBlend 比（符號檢定） | 和 full prefill 比 |
|---|---|---|---|---|
| CacheBlend | 15% | 29.2 | | p = .005 |
| CacheBlend + 用拼接 cache 訓練的 LoRA（Attuner 式） | 15% | 30.4 | 不顯著 | p = .016 |
| **CacheBlend + BlendLoRA**，seed 0 / 1 / 2 | 15% | 36.8 / 33.4 / 34.8 | p = .0003 / .040 / .005 | 不顯著 |
| CacheBlend | 5% | 29.6 | | p = .008 |
| **CacheBlend + BlendLoRA**（用 5% 訓練） | 5% | 35.2 | p = .010 | 不顯著 |
| CacheBlend + BlendLoRA（用 15% 訓練、5% 推論） | 5% | 34.6 | p = .014 | 不顯著 |

BlendLoRA 補回 CacheBlend 和 full prefill 之間約 91% 的差距；而且搭配 BlendLoRA 只重算 5%，就已經贏過原版 CacheBlend 重算 15%（p = .005）。這在長 prompt 上會影響速度：5.7k tokens 時，CacheBlend 重算 5% 要 61 ms，重算 15% 要 92 ms。

## 目錄結構

```
cacheblend_repro/   CacheBlend 復現：建置腳本、cacheblend.patch（相對於上游 55ad026）、log
blendlora/
  kvreuse.py        HF 版引擎：同一個模型上跑 full / 直接拼接 / CacheBlend（blend:r）
  train_qlora.py    LoRA 自蒸餾；STUDENT=blend:<r> 就是 BlendLoRA
  stagec_eval.py    統一評測；eval_utils.py 是共用的資料讀取和計分
  build_iirc.py     IIRC 測試集建構（另有 build_mhrag / wikihop / cqa / quoref）
  ttft_bench.py     單獨量測 TTFT
  *_ana.py          顯著性檢定；*.sh、jobs_*.txt 是 GPU 任務佇列
  results/          所有實驗的摘要 + IIRC 每一題的輸出
  logs/
docs/RESULTS_zh.md  整理版報告
```

腳本假設伺服器上的路徑（`/root/blendlora`，模型和資料都在底下），換環境執行前要先改路徑。
模型、資料集和上游的 [CacheBlend](https://github.com/YaoJiayi/CacheBlend) repo 沒有放進來。

## 重跑 BlendLoRA

```bash
python build_iirc.py                                     # -> data/iirc/iirc_{train,test}.jsonl
STUDENT=blend:0.15 python train_qlora.py models/Llama1B-blendlora-iirc 3000 16 2e-4 8 data/iirc/iirc_train.jsonl
python stagec_eval.py --dataset iirc --model_path models/Llama1B-blendlora-iirc \
       --chunk_bos 1 --methods blend:0.15 --out results/I_blendlora_iirc
python blendlora_ana2.py                                 # 截到前 32 token 計分 + 符號檢定
```

環境：Python 3.10、torch 2.5.1+cu121、transformers 4.48.3（`build_env.sh`）。

## 其他改良嘗試（程式碼有放，但不是最終結果）

在 BlendLoRA 之前試過幾個其他想法。程式碼都在 `blendlora/`（各功能已整合進 `kvreuse.py` / `train_qlora.py`），細節見 `blendlora/REPORT.md`。

| 嘗試 | 程式碼 | 結果 |
|---|---|---|
| **免訓練的 KV 縮放**：文件段的 K 乘溫度、V 乘係數，全層共用或逐層各自設定（APE / CARVE 式） | `kl_sweep.py`、`layer_search.py`、`jobs_S.txt` | 失敗：最後一個 token 和 full 的 KL 從 1.1 降到 0.4，但準確率比直接拼接還低（MuSiQue 2.4 對 6.4）。第 10 節 |
| **CacheBlend 挑更好的 token**：完美選擇器（真實 KV 偏差、full prefill 下問題的 attention），以及可實際部署的版本（`qpic`，在拼接 cache 上用問題的 attention 挑） | `check_qfull.py`、`analyze_qfull.py`、`ttft_bench.py`、`jobs_O*.txt`、`jobs_Q.txt` | 連完美選擇器都只比 CacheBlend 多 1～2 分（不顯著），所以「挑哪些 token 重算」不是瓶頸；`qpic` 在 1B 模型上也沒有比 CacheBlend 快。第 6～9 節 |
| **q_proj LoRA，full → 直接拼接的蒸餾**（Attuner 式；`train_qlora.py` 預設的 `STUDENT`） | `train_qlora.py`、`iirc_queue*.sh`、`iirc_seeds.sh`、`jobs_L.txt`、`jobs_H.txt` | 有效（IIRC 直接拼接 26.6 → 35.1），但這是取代 CacheBlend 而不是改良它；再加上 CacheBlend 反而掉到 30.4。這個訓練／推論不一致的問題就是 BlendLoRA 的出發點。第 11～12 節 |
| **其他新資料集**：MultiHopRAG（含 LoRA 消融：rank、資料量、seed、CE loss、q/k/v 都加）、WikiHop、ConcurrentQA、Quoref | `build_mhrag.py`、`build_wikihop.py`、`build_cqa.py`、`build_quoref.py`、`overnight*.sh` | 這些資料集上 full attention 都沒有比直接拼接好，重用 cache 的方法沒有東西可以補回，所以改選 IIRC。第 12 節 |

## 參考文獻

- CacheBlend：Yao et al., *CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion*, EuroSys 2025, arXiv:2405.16444
- Attuner：Chen et al., *ATTUNER: Recomputation-Free Agentic Context KV Reuse*, arXiv:2609.36722
- CacheWeave：Pan et al., *CacheWeave: Learning to Recompute for Efficient Position-Independent KV Caching*, arXiv:2611.01735
- APE：Yang et al., *APE: Faster and Longer Context-Augmented Generation via Adaptive Parallel Encoding*, ICLR 2025, arXiv:2502.05431
- CARVE：Chen et al., *CARVE: Efficient Cache-Fused RAG with Task-Aware Recomputation and KV-Scaling*, arXiv:2612.01288
- EPIC：Hu et al., *EPIC: Efficient Position-Independent Caching for Serving Large Language Models*, arXiv:2410.15332
- LoRA：Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022
- IIRC：Ferguson et al., *IIRC: A Dataset of Incomplete Information Reading Comprehension Questions*, EMNLP 2020
