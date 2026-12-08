# DL 期末專案：CacheBlend 復現與 BlendLoRA 改良（實驗筆記）

日期：2026-12-06～12-08　機器：Tesla V100-PCIE-32GB（driver 535 / CUDA 12.2），無 bf16 硬體 → 全部 fp16

| 階段 | 內容 | 狀態 |
|---|---|---|
| 0 | CacheBlend 原版復現（vllm_blend + Mistral-7B） | 完成，見 `cacheblend_repro/REPRO.md` |
| B | 讓 CacheBlend 跑在 Llama-3.2-1B 上；新資料集調查 | 完成（vllm_blend 不支援 Llama-3.2 → 自寫 HF 引擎並驗證） |
| C | 同模型、同資料、同 prompt、同 metric 比較 full / concat / CacheBlend | 完成 |
| 改良的嘗試 | 選 token 上限實驗、KV 縮放、q_proj LoRA 蒸餾 | 第 6–11 節 |
| 新資料集 | MultiHopRAG 沒有空間；篩選 5 個後選定 IIRC | 第 12 節 |
| 改良 | **BlendLoRA**：配合 CacheBlend 流程訓練的 q_proj LoRA | 第 13 節 |

---

## 1. 環境與目錄

```
/root/blendlora/
  kvreuse.py         KV 重用引擎：full / concat / blend:r（以及上限實驗用的選法）
  eval_utils.py      資料讀取與計分（best_subspan_em、F1、Rouge-L）
  stagec_eval.py     統一評測
  train_qlora.py     q_proj LoRA 自蒸餾；STUDENT=blend:<r> 為 BlendLoRA
  test_engine.py     引擎正確性測試
  xval_mistral.py    引擎 vs 原版 vllm_blend 的交叉驗證（Mistral-7B）
  run_jobs.sh jobs_*.txt *_queue*.sh   GPU 任務佇列
  results/  logs/  stageB/
  env models data    （重建環境用 build_env.sh）
```

- env：Python 3.10、torch 2.5.1+cu121、transformers 4.48.3
- 模型：`Llama-3.2-1B-Instruct`、`Mistral-7B-Instruct-v0.2`（CacheBlend 原設定）

---

## 2. 階段 0：CacheBlend 原版復現（摘要）

vllm_blend 0.4.1 + Mistral-7B-Instruct-v0.2，fp16，recompute ratio 0.18（MuSiQue 用 0.16）。

| 資料集 | 指標 | blend / full | TTFT (s) blend / full | 加速 |
|---|---|---|---|---|
| MuSiQue (150) | F1 | .284 / .280 | .367 / 1.539 | 4.2× |
| 2WikiMQA (200) | F1 | .234 / .239 | .399 / 1.562 | 3.9× |
| SAMSum (200) | Rouge-L | .390 / .391 | .219 / .709 | 3.2× |

品質與網路上的復現結果（知乎）一致；絕對 TTFT 因 V100 比論文慢 1.6–1.9×。
MuSiQue ratio 掃描（ratio: TTFT / F1）：0.05 .202/.237、0.10 .278/.291、0.16 .367/.284、0.20 .433/.264、0.30 .597/.264（n=150，0.10 以上的差異在雜訊範圍內）。

---

## 3. 階段 B：統一引擎

### 3.1 為什麼不用原版 vllm_blend
vllm_blend（vllm 0.4.1）載入 Llama-3.2-1B 失敗：先是 `KeyError 'type'`（rope_scaling 欄位名不同），補上之後是 `ValueError: Unknown RoPE scaling type llama3`。舊版 vllm 不支援 llama3 RoPE scaling（log：`logs/40_*.log`、`logs/41_*.log`）。要移植得改 vllm 的 rotary kernel，代價太高，所以改寫成 HF 引擎。

### 3.2 kvreuse.py 設計
所有方法都可以看成「在每段各自的 KV cache 上，哪些 token 在哪一層要重算」：
- piece 分三種：`prefix`（真的前綴，KV 精確）、`doc`（可重用段落，單獨編碼，可選擇前面加 BOS 當 attention sink 再丟掉，KV 以「去掉 RoPE」的形式存，組裝時再旋轉到全域位置）、`fresh`（問題、生成提示，線上計算）。
- `full`：全部重算（上界）。`concat`：直接拼接，只算 fresh。
- `blend:r`：CacheBlend。第 0 層全部重算；第 1 層重算全部 K/V，選出 `||V_new − V_cached||²` 最大的 r 比例 token；之後每層只重算被選中的 token 和 fresh token（等同 vllm_blend `check_layers=[1]`、xformers.py:209 的選法）。
- 線上計算一律用「全域位置」的 causal mask。

### 3.3 正確性驗證（`test_engine.py`、`xval_mistral.py`）
| 測試 | 結果 |
|---|---|
| engine `full` vs HF 原生 forward | max\|Δlogit\| = 0.0，argmax 相同 |
| `blend:1.0` vs `full` | max\|Δlogit\| = 0.0 |
| 引擎 blend vs 原版 vllm_blend（Mistral-7B，CacheBlend 原設定） | 見下表 |

| 資料集 | 原版 vllm_blend blend / full | 我們的引擎 blend / full |
|---|---|---|
| MuSiQue F1（r=0.16） | .284 / .280 | .274 / .280 |
| MuSiQue F1（r=0.05） | .237 | .251 |
| 2WikiMQA F1（r=0.18） | .234 / .239 | .241 / .264 |
| SAMSum RL（r=0.18） | .390 / .391 | .386 / .390 |

full 幾乎一樣；blend 在 MuSiQue、SAMSum 吻合，2Wiki 我們的 blend 比 full 低 2.3 pt（原版低 0.5 pt），差異可能來自 fp16 下 kernel 不同（xformers vs SDPA）導致選出的 token 略有不同。整體可以認定引擎實作了同一個演算法。

### 3.4 新資料集調查（給專案第 3 項用，`logs/60_new_datasets_stats.log`）
| 資料集 | 語言 | context tokens（mean / p90） | 天然分段 | 適合度 |
|---|---|---|---|---|
| MultiHopRAG | en | 文章 2487 / 3987；每題 2.38 篇證據 | 有（609 篇文章語料） | ★★★ 真實 RAG、多跳、可控制檢索段數 |
| DuReader | zh | 12701 / 16991 | 有（~20 篇） | ★★ 中文、長 |
| multifieldqa_en/zh、qasper | en/zh | 5–7k | 無（單篇文件） | ★ 需人工切段，不像 RAG |
| qmsum、gov_report、vcsum、narrativeqa | — | 10–30k | 無 | ✗ 太長、單文件 |

建議第 3 項先試 **MultiHopRAG**（結果見第 12 節）。

---

## 4. 階段 C：統一比較（Llama-3.2-1B-Instruct，同資料 / 同 prompt / 同 metric）

TTFT = 組裝 cache（RoPE 重新旋轉）＋線上計算到第一個 token logits，KV 已在 GPU（與 CacheBlend repo 相同口徑）；段落的離線編碼時間不計。recompute frac = 線上計算的 token 比例。

### 4.1 CacheBlend 的子集（cb_musique n=150、cb_wikimqa n=200）
| 方法 | MuSiQue acc / F1 | 2Wiki acc / F1 | TTFT (ms) | recompute |
|---|---|---|---|---|
| full | 12.7 / .075 | 31.5 / .085 | ~630 | 1.00 |
| concat | 11.3 / .081 | 29.0 / .111 | ~93 | 0.004 |
| blend:0.05 | 11.3 / .080 | 30.0 / .102 | ~199 | 0.17 |
| blend:0.15 | 16.7 / .086 | 33.5 / .102 | ~287 | 0.26 |

### 4.2 MuSiQue 500 題
| 方法 | acc | F1 | TTFT (ms) |
|---|---|---|---|
| full | 13.6 | .054 | 321 |
| concat | 6.4 | .045 | 72 |
| blend:0.05 | 9.2 | .054 | 116 |
| blend:0.15 | 9.0 | .057 | 145 |

### 4.3 SAMSum（n=200，Rouge-L）
| 方法 | RL | TTFT (ms) |
|---|---|---|
| full / concat / blend:0.05 / blend:0.15 | .062 / .112 / .108 / .086 | 1239 / 132 / 380 / 562 |

（SAMSum 的 few-shot 範例被打包成 ≤40 個 segment。）

### 4.4 Attention sink（BOS）消融，cb_musique
| 方法 | 每段前加 BOS | 不加 BOS |
|---|---|---|
| concat | 11.3 | 4.7 |
| blend:0.15 | 16.7 | 17.3 |

### 4.5 結論
1. **速度**：CacheBlend r=0.15 要算約 26% 的 token（第 0、1 層是全算），TTFT 比 full 省約 55%。
2. **CacheBlend 在 1B 模型上效果有限**：cb 子集上 blend:0.15 ≥ full（16.7 vs 12.7，但 n=150 的 CI 約 ±6 pt，差異不顯著）；musique500 上 blend 只把 concat 的 6.4 拉回 9.0，離 full 的 13.6 還很遠。對照：Mistral-7B 上 blend 幾乎無損。推測小模型的 cross-chunk attention 依賴分布更分散，只重算 15% 的 token 不夠。
3. **我們的 CacheBlend 比論文表中的 CacheBlend 好很多**（MuSiQue 9.0–16.7 vs 論文 3.7；2Wiki 33.5 vs 31.0；SAMSum .086 vs .074）。論文沒說明 recompute ratio 和是否保留 BOS sink，從 4.4 看，沒有 sink 的 concat 只剩 4.7，論文的 CacheBlend 數字可能偏低。
4. **BOS attention sink 對直接拼接影響很大**（11.3 vs 4.7），但 CacheBlend 會重算 sink 附近的偏差，所以 blend 對它不敏感。

### 4.6 限制
- cb 子集 n=150/200，CI 約 ±6–7 pt。
- SAMSum 上原模型的 full 很低（Instruct 模型不照 few-shot 格式輸出），prompt 需要再調。
- TTFT 假設 KV 已經在 GPU；沒量 CPU→GPU 搬運成本。
- accuracy 用 subspan EM，F1 很低是因為模型回答長句，不代表答錯。

---

## 5. 相關工作：CacheWeave（arXiv 2611.01735v1，2026-11-01）

來源：arXiv HTML 版全文（v1，無附錄）。

| 項目 | CacheWeave |
|---|---|
| Stage 1：模型適應 | 全參數微調。用 base 模型 full prefill 生成的答案當目標（self-distillation），在分段 attention mask（PIC）下用 CE 訓練。 |
| Stage 2：選擇器 | 凍結適應後的模型，訓練 block 級選擇器（g 個 token 一塊，serving 預設 g=32）。writer 端：段落 hidden state 投影成 128 維 key，跟 KV 一起存；reader 端：**用問題 token 的 hidden state** 打分（4 heads、ReLU、gating），跨層加權。參數約 0.2–1.5%。 |
| oracle 標籤 | 多跳 QA：utility（梯度 × ΔK/ΔV，貪婪多輪）；檢索：Q-full（ProphetKV 的 attention 規則套在 full KV 上） |
| loss | KL(p*‖p) ＋ 只看 top-2m 候選的 KL，預算 β ~ U(0.025, 0.15) |
| 推論流程 | 先用 PIC cache 對問題做一次 prefill → 選擇器打分 → 重算選中的區塊 → 再 prefill 問題。**沒有** CacheBlend 那種前兩層全算的探測。 |
| 模型 / 資料 | Qwen3-4B、Qwen3-32B、Gemma4-12B；LongBench HotpotQA / MuSiQue / 2Wiki、RULER MV。 |
| 基準 | CacheBlend、ProphetKV、trained PIC、full。EPIC 被省略。 |
| 主要結果 | 5% 預算平均比 CacheBlend 高 7.2、比 ProphetKV 高 3.5；10% 起平均追平 full；TTFT 比 CacheBlend 快 1.5–3.0×（24K tokens）。 |
| 關鍵消融 | 在適應後的模型上套 CacheBlend / ProphetKV「都沒有穩定幫助」；只訓練 reader 端（Attuner-like）2Wiki 只有 13.5，全參數 71.8。 |
| 程式碼 | 未釋出 |

對我們的啟發：(1) 先用上限實驗確認「挑哪些 token」還有多少空間（第 6、7 節）；(2) 規則式選法是為 base 模型的偏差設計的，模型被微調後要讓它和重算流程**一起**適應（第 13 節 BlendLoRA 的出發點之一）。

---

## 6. 上限實驗：完美選擇器（oracle）（2026-12-06）

新增選法（`kvreuse.py`；r=1.0 時三種都與 full 的 logits 完全相同）：
- `oracle:r`：用 full prefill 算出每個 token 各層真實的 K/V 偏差（每層正規化後加總），挑最大的 r；流程與 CacheBlend 相同（第 0、1 層全算）。
- `oracle0:r`：同樣的分數，但從第 0 層就只算選中的 token（沒有前兩層全算）。
- `edge0:r`：EPIC 式靜態選法，每段開頭的前幾個 token，從第 0 層開始。

TTFT：這批是 3–5 個任務同時跑，TTFT 只能在同一列內比較。

原始 Llama-3.2-1B-Instruct（chunk_bos=1，accuracy %）：

| 資料集 (n) | full | concat | blend:0.15 (ΔV) | oracle:0.05 | oracle:0.15 | oracle0:0.15 | edge0:0.15 |
|---|---|---|---|---|---|---|---|
| cb_musique (150) | 12.7 | 11.3 | 16.7 | 14.0 | 16.7 | 15.3 | 15.3 |
| cb_wikimqa (200) | 31.5 | 29.0 | 33.5 | 32.0 | 31.0 | 30.0 | 30.0 |
| musique (500) | 13.6 | 6.4 | 9.0 | 9.4 | 9.8 | 9.2 | 7.2 |

musique500 逐題比較 oracle:0.15 vs blend:0.15：oracle 多答對 23 題、少答對 19 題（不顯著）。

### 結論
1. **「照 KV 偏差挑」這條路已經到頂**：完美的 KV 偏差選擇器只跟 CacheBlend 的 ΔV 差不多（musique500 9.8 vs 9.0）。訓練選擇器去模仿 KV 偏差不會贏 CacheBlend。
2. **不在前兩層全算（oracle0）不掉分**，算的 token 從 26% 降到約 16%，跟 CacheWeave「不做前層探測」的設計一致；前提是要有辦法在不探測的情況下挑對。
3. EPIC 在 cb 子集與 CacheBlend 差不多，在 musique500 較差（7.2 vs 9.0）。
4. 剩下的差距（musique 9.8 → 13.6）不是靠「KV 偏差大的 token」補得回來，需要直接跟答案有關的標準：CacheWeave 的 utility oracle（梯度 × ΔKV）或 Q-full（問題 token 在 full KV 上的 attention）。

---

## 7. 上限實驗：Q-full（跟問題相關的 oracle）（2026-12-06）

`qfull:r` / `qfull0:r`：用 full prefill 算問題 token 對每個 token 的 attention（平均所有層、head、問題 token），挑最高的 r（排除精確的 prefix）。流程分別同 `oracle` / `oracle0`。結果 `results/Q_*`。TTFT 為並行執行，不可跨列比較；改看 recompute frac（線上計算的 token-layer 比例）。

| 設定 | full | concat | blend:0.15 | KV oracle0:0.15 | qfull:0.05 | qfull:0.15 | **qfull0:0.05** | **qfull0:0.15** |
|---|---|---|---|---|---|---|---|---|
| 原始 1B，musique500 acc | 13.6 | 6.4 | 9.0 | 9.2 | 7.8 | 9.6 | 8.6 | 10.4 |
| 　recompute frac | 1.00 | 0.01 | 0.26 | 0.16 | 0.18 | 0.26 | **0.06** | 0.16 |

逐題 sign test：
- qfull0:0.15 vs blend:0.15：+35/−28（p=0.45）→ 不顯著。
- qfull0:0.15 vs full：仍較差（p=0.09）。
- qfull0:0.05 vs blend:0.15：+26/−28 → **準確率相同**。

### 結論
1. **準確率：選得更準也追不上 full**。Q-full 讓 logit 誤差明顯變小，但在 1B、≤15% 預算下 accuracy 只比 CacheBlend 高 1–2 pt（不顯著）。KV 偏差和 Q-full 兩種 oracle 都卡在同一個區間，代表在這個規模下，「挑哪些 token」不是準確率的主要瓶頸。
2. **效率：同樣準確率，計算量少 3–4 倍**。qfull0:0.05 只算 6% 的 token，準確率跟 CacheBlend 15%（算 26%）相同。好處來自兩點：不必在前兩層全算（探測），以及問題相關的分數在小預算下挑得夠準。
3. 因此學習式選擇器的可行目標是**效率**而不是準確率：訓練一個不需要 full prefill 的選擇器來預測 Q-full 分數（CacheWeave 的 reader 端做的就是這件事），目標是用 5% 預算、不探測，達到 CacheBlend 15% 的準確率。

---

## 8. Q-full 的選擇有沒有不用 full 就能取得的規律？（`analyze_qfull.py`，每組 50 題，預算 5%）

| 指標 | MuSiQue | NQ |
|---|---|---|
| gold 文件佔所有段落 token 的比例（= 隨機挑中 gold 的比例） | 10.5% | 8.5% |
| Q-full 挑中的 token 落在 gold 文件 | 23.1% | 5.1% |
| Q-full 挑中的 token 落在每段開頭（EPIC 集合） | 20.9% | 20.4% |
| **Q-full 挑中的 token 有多少也被 qpic 挑中** | **57.5%** | **62.7%** |
| 隨機挑的重疊（基準） | 5% | 5% |
| qpic 與 Q-full 的「最重要文件」相同 | 92% | 100% |

qpic = 在「各段分開算、直接拼起來」的 cache 上，只算一次問題 token，用問題對各 token 的 attention 打分（不需要 full prefill，額外成本只有問題那幾十個 token；概念上就是 ProphetKV）。gold：NQ 為正確文件，MuSiQue 為 supporting paragraphs。

### 結論
1. **不是「找到正確文件」**：NQ 上 Q-full 挑的 token 並沒有集中在正確文件（5.1%，低於隨機的 8.5%）；MuSiQue 只集中約 2.2 倍。所以無法用「先檢索正確文件、只重算它」代替。
2. **不是「每段開頭」**：只有約 20% 落在 EPIC 集合，EPIC 只抓到約五分之一。
3. **但可以用便宜的方式近似**：qpic 不跑 full，就能挑中 Q-full 58–63% 的 token（隨機只有 5%，約 12 倍），最重要文件 92–100% 一致。
4. 剩下約 40% 的差距就是學習式選擇器（CacheWeave 的做法）可以補的空間；但 qpic 本身是否夠快，要用實際量測確認（第 9 節）。

---

## 9. 實際可用版本（qpic0）的單獨 TTFT 量測（`ttft_bench.py`，GPU 無其他任務，每組 40 題中位數）

`qpic0:r`（`kvreuse.py`）：在拼起來的 cache 上先算一次問題 token、用問題的 attention 挑前 r 的 token，再從第 0 層重算。挑選的那一趟**計入 TTFT 與 frac**。r=1.0 時 logits 與 full 相同。

| 資料（median tokens） | full | concat | blend:0.05 | blend:0.15 | qpic0:0.05 | qpic0:0.15 |
|---|---|---|---|---|---|---|
| musique（2286） | 88.5 ms | 18.3 | 26.9 | 33.9 | 39.9 | 47.2 |
| cb_musique（5754） | 251.6 | 25.2 | 60.6 | 92.1 | 65.1 | 98.7 |
| samsum（9870） | 517.3 | 43.6 | 139.8 | 218.8 | 184.7 | 267.0 |
| frac（cb_musique） | 1.00 | 0.003 | 0.17 | 0.26 | 0.06 | 0.16 |

**結論：計算量少不等於比較快。** qpic0:0.05 只算 6% 的 token，卻比算 26% 的 blend:0.15 一樣慢甚至更慢。原因：
1. 1B 模型每層的計算量很小，時間主要花在固定開銷：每層把整個 cache 複製一次、對全長做 attention、RoPE 重新旋轉。這些開銷跟挑多少 token 無關。
2. qpic 的挑選那一趟，要把 16 層全部再跑一次（每層也要複製 cache、算一個 [問題 × 全長] 的 attention 矩陣），等於多一趟固定開銷。
3. 理論下限是 concat（不重算）：cb_musique 25 ms。就算把實作優化到接近下限，qpic0:0.05 也只能比 blend:0.15（92 ms）快約 2 倍；CacheWeave 在 24K、4B–32B 模型上報告的也是比 CacheBlend 快 1.5–3 倍。

→ 加速路線在 1B / ≤10K tokens 的設定下，最好的情況約比 CacheBlend 快 2 倍，目前實作反而更慢。

---

## 10. 改進方案 ①：免訓練的 KV 縮放（失敗，2026-12-07）

想法（CARVE arXiv 2612.01288、APE 2502.05431）：concat 的問題之一是各段獨立編碼後，問題對文件的 attention 分布和 full 不同。嘗試在拼接後，對文件段的 K 乘上溫度 1/T、對 V 乘上係數 a（`kvs:T:a` 全層共用；`kvsl:` 逐層各自一組），用 `kl_sweep.py` / `layer_search.py` 搜尋讓「最後一個 prompt token 的 next-token 分布」最接近 full 的係數。

| 資料 (n) | full | concat | kvs（全層共用） | kvsl（逐層） |
|---|---|---|---|---|
| musique500 | 13.6 | 6.4 | 2.8 | 2.4 |
| cb_wikimqa (200) | 31.5 | 29.0 | 26.0 | 29.5 |

**結論：失敗。** 最後一個 token 的 KL 從約 1.1 降到 0.4，但 accuracy 反而比 concat 差。只看最後一個 token 的 KL 會誤導：縮放把第一個 token 拉近 full，卻破壞後續生成。縮放屬於「不改模型、只改 cache」的作法，能調的自由度太少。

---

## 11. 改進方案 ②：q_proj LoRA 蒸餾（Attuner 式，arXiv 2609.36722）（2026-12-07）

`train_qlora.py`：
- **學生** = 我們引擎的 concat（文件段各自編碼 + 各自的 sink BOS，問題 / 答案看得到所有文件），用和 `kvreuse.py` 同樣的元件組成。已驗證學生的 logits 與引擎 concat 一致。
- **老師** = 同一個模型、關掉 LoRA、一般的 full causal attention。
- **只訓練** 每層 `q_proj` 的 LoRA（rank 16，約 1.05M 參數，佔 0.08%），loss = 問題到答案每個位置的 KL(老師 ‖ 學生)。不需要標準答案（自蒸餾）；答案 token 只用來讓 KL 覆蓋生成階段。
- 3000 筆、lr 2e-4、accum 8，訓練完把 LoRA 合併回 `q_proj`，推論時**跟 concat 完全一樣快**（不重算任何 token）。
- MuSiQue train 3000 筆：37 分鐘，dev KL 0.46 → 0.097。模型：`models/Llama1B-qlora`。

| 資料 (n) | full | concat | blend:0.15 | **LoRA concat** | LoRA vs concat | 補回差距 |
|---|---|---|---|---|---|---|
| musique500（訓練同分布） | 13.6 | 6.4 | 9.0 | **12.4** | p=.0004 | 約 83% |
| hotpotqa500（沒訓練過） | 50.2 | 37.6 | 39.2 | 41.2 | p=.12 | 約 29% |
| cb_wikimqa (200) | 31.5 | 29.0 | 33.5 | 30.5 | n.s. | 沒有空間 |

p 值為逐題配對的符號檢定。MuSiQue 上 LoRA 與 full 差異不顯著，與 blend:0.15 相比 p=.05。

---

## 12. 新資料集（專案第 3 項）

規則（12-07 訂）：第 3 項正式實驗**只用 CacheBlend 論文（2Wiki / MuSiQue / SAMSum / MultiNews）沒用過的資料集**，不混用舊資料集。

### 12.1 MultiHopRAG（`build_mhrag.py`）— 沒有改良空間

建構方式：去掉 null_query → 2255 題；每篇新聞切成約 150 字的段落；gold = 每條 evidence 在原文中和 fact 字詞重疊最多的段落；其餘以 BM25 補到 K=10，順序打亂；test 500 / train 1755。指標 `mhrag_em`（yes/no 題只看回答中第一個 yes/no，其他題 subspan EM）。

| 設定（500 題） | full | concat | blend:0.05 | blend:0.15 |
|---|---|---|---|---|
| 原模型 K=10 | 46.8 | 50.4 | 50.0 | 50.4 |
| 原模型 K=20 | 44.6 | 49.8 | — | 46.4 |

| 模型（concat，K=10） | acc |
|---|---|
| LoRA（MHRAG train 訓練）| 47.2（+blend:0.15 → 42.2）|
| LoRA（MuSiQue 訓練）| 45.6 |
| 消融：rank 4 / rank 64 | 46.8 / 48.8 |
| 消融：訓練 1000 / 6000 筆 | 48.4 / 47.8 |
| 消融：seed 1 / seed 2 | 48.4 / 47.0 |
| 消融：q,k,v 都加 LoRA | 47.2 |
| 消融：改用 CE（直接拿標準答案監督） | 85.0 |
| K=20：LoRA / LoRA+blend:0.15 | 46.2 / 45.4 |

TTFT（GPU 無其他任務，40 題中位數，2286 tokens）：full 87.8 ms、concat 19.1、blend:0.05 26.7、blend:0.15 35.8；LoRA concat 23.5。

**結論：** MultiHopRAG 上 full 不比 concat 好（K=10、K=20 都是），所以「讓 concat 學 full」的方法沒有東西可以補回，所有方法都在 45–50 之間（seed 間差異約 ±1）。原因：500 題中 304 題是 yes/no，分數主要受回答格式和偏向影響；新聞段落本身意思完整，分開編碼幾乎不吃虧。CE 的 85 分是直接學到這個資料集的答案分布和格式（yes/no 比例、常見答案），**不是修好了 KV 重用的問題**，不能當作改良成果。

### 12.2 尋找有改良空間的新資料集

先用原模型各跑 120–150 題的 full / concat / blend:0.15（`max_new_tokens=32`，`results/W_probe_*`）：

| 資料集（建構腳本） | 形式 | full | concat | blend:0.15 | 空間 |
|---|---|---|---|---|---|
| WikiHop 選擇題（`build_wikihop.py`） | 每篇 support 一段，附候選項 | 38.5 | 37.5 | 37.5 | 無 |
| WikiHop 開放式 | 同上，不給候選項，評分取最先提到的候選 | 31.1 | 35.2 | 32.8 | 無 |
| ConcurrentQA（`build_cqa.py`） | Wikipedia + Enron 郵件的 bridge 題，2 gold + BM25 補到 10 | 32.2 | 31.4 | 38.0 | 無 |
| Quoref 切段（`build_quoref.py`） | 單篇文章依句子切成約 60 字的段 | 51.7 | 50.8 | 50.8 | 無 |
| **IIRC（`build_iirc.py`）** | 主文 + 連結文章片段 + BM25 干擾片段 | **36.8** | **24.3** | **25.7** | **有** |

觀察：差距不隨長度變化（HotpotQA / MuSiQue 依 token 數分四組，每組差距都差不多）。從 HotpotQA / MuSiQue 中 full 對、concat 錯的例子看，concat 錯在**被相似實體的干擾段帶偏**（抓錯人、抓錯日期）。新聞、郵件、單篇文章切段這類每段意思自足的資料，分開編碼幾乎不吃虧。

### 12.3 IIRC（Ferguson et al. 2020）

問題寫在一篇 Wikipedia 文章上，但答案要到文中連結的其他文章才找得到。建構：只保留 span 答案（value 題要算術、binary 和 none 題不適用）；每題 = 主文 + 回答者標出的連結文章片段（gold）+ BM25 從同 split 所有連結片段中選的干擾段，共 10 段，順序打亂；test = 官方 dev 的 500 題，train = 官方 train 的 3000 題；指標 best_subspan_em。**干擾段是我們自己組的，不是官方設定。**

結果（500 題）。原模型是用 `max_new_tokens=32` 跑的，其他用 200；greedy 解碼下 200 token 回答的前 32 token 等於直接生成 32 token，所以**表中一律截到前 32 token 重新計分**（`iirc_ana.py`），括號內是 200 token 的分數：

| 方法 | acc | vs 原模型 concat | vs 原模型 full | TTFT |
|---|---|---|---|---|
| 原模型 full | 35.6 | p=.0001 | — | 32.7 ms |
| 原模型 concat | 26.6 | — | p=.0001 | 17.6 |
| 原模型 blend:0.15 | 29.2 | n.s. (p=.19) | p=.005 | 18.6 |
| **LoRA（IIRC 訓練）concat，3 seeds** | **35.1 ± 1.2**（39.5 ± 0.8） | **每個 seed 都 p≤.0004** | 每個 seed 都 n.s. | 17.7 |
| **LoRA（只用 MuSiQue 訓練）concat** | **35.2**（40.6） | **p=.0001** | n.s. | 同上 |
| LoRA（IIRC）+ blend:0.15 | 30.4（37.6） | n.s. | p=.016 | 18.9 |

TTFT 欄：`ttft_bench.py`，GPU 無其他任務，37 題中位數（758 tokens）。IIRC 的 LoRA 訓練只花 11 分鐘（dev KL 0.35 → 0.096）。

IIRC LoRA 的 3 個 seed（0 / 1 / 2，LoRA 初始化與資料順序不同）：@32 為 34.4 / 34.4 / 36.4，dev KL 0.096 / 0.101 / 0.100；平均補回約 94% 的差距（各 seed 87% / 87% / 109%）。

**結論：**
1. **方案 ② 在新資料集上成立**：原模型 full 與 concat 差 9.0 分，LoRA 平均補回約 94%（3 個 seed：35.1 ± 1.2），用 MuSiQue 訓練的版本補回約 96%，與 full 差異不顯著，推論速度和 concat 一樣。CacheBlend 重算 15% 的 token 只補回約 29%。
2. **跨資料集遷移成功**：只用 MuSiQue 訓練的 LoRA 在沒看過的 IIRC 上補回約 96%（HotpotQA 上只有約 29%，遷移效果依資料而定）。
3. **LoRA 和 blend 不互補**：LoRA 加上 blend 反而變差（IIRC、MHRAG 都是）。LoRA 是針對 concat 訓練的，部分重算後的混合 cache 跟它對不上。
4. **TTFT**：IIRC 的 prompt 短（中位數 758 tokens），所以 concat 只比 full 快 1.86 倍（17.6 vs 32.7 ms），blend 幾乎沒有額外成本；長 prompt 下的差距見 12.1（2286 tokens：4.6 倍）與第 9 節（cb_musique 5754 tokens：10 倍）。LoRA 合併進權重後，TTFT 和 concat 相同（17.7 ms）。

### 12.4 限制
- IIRC 和 MHRAG 的干擾段都是用 BM25 自行建構的。
- IIRC 的 LoRA 跑了 3 個 seed（標準差 1.2 分）；用 MuSiQue 訓練的 LoRA 只跑一次。
- 為了找到有空間的資料集試了 5 個，IIRC 的選擇本身帶有篩選偏差。報告應完整列出這 5 個的結果（12.2 表）。

---

## 13. 改良：配合 CacheBlend 訓練的 LoRA（BlendLoRA）（2026-12-08）

改良的定義（12-08 訂）：改良要建立在已復現的技術（CacheBlend）上，並和 CacheBlend 自己的分數比較；只用 LoRA 取代它不算改良。第 11、12 節的 LoRA（用 concat 訓練）在這裡當作動機。

### 13.1 方法

`train_qlora.py` 新增選項 `STUDENT=blend:<r>`：學生改成**可微分的 CacheBlend**：
1. 先用 concat 學生的 forward（LoRA 開著、可反向傳播）算出每層的獨立編碼 KV，等於引擎離線建的 doc / prefix cache；
2. 再照 `Engine.prefill("blend:r")` 的流程：第 0、1 層所有 token 都重算，第 1 層依 ‖V_fresh − V_cached‖² 選出 r 比例的 token（**選擇這一步不傳梯度**），第 2 層以後只重算選到的 token 和問題。
- 驗證：LoRA 關掉時，5 題的最後一個 token logits 和引擎的 blend:0.15 最多差 0.02–0.05，argmax 5/5 一致。
- 老師一樣是同一個模型關掉 LoRA、full attention；loss = 問題到答案的 KL；只訓練 q_proj LoRA（rank 16，0.08%）；IIRC train 3000 筆，訓練 14 分鐘。

### 13.2 IIRC 結果（500 題，一律截到前 32 token 計分，括號內是 200 token）

| 方法 | 推論 | acc | vs CacheBlend 同比例 | vs full |
|---|---|---|---|---|
| 原模型 full | full | 35.6 | — | — |
| 原模型 concat | concat | 26.6 | — | p=.0001 |
| **CacheBlend（原版）** | blend:0.15 | **29.2** | — | p=.005 |
| CacheBlend（原版） | blend:0.05 | 29.6（34.0） | — | p=.008 |
| LoRA（用 concat 訓練）＋ CacheBlend | blend:0.15 | 30.4（37.6） | n.s. | p=.016 |
| **BlendLoRA（用 blend:0.15 訓練），3 seeds** | blend:0.15 | **35.0 ± 1.7**（39.9 ± 1.1） | 每個 seed 都顯著：p=.0003 / .040 / .005 | 每個 seed 都 n.s. |
| BlendLoRA（用 blend:0.05 訓練） | blend:0.05 | **35.2**（40.4） | p=.010（vs blend:0.05）、p=.005（vs blend:0.15） | n.s.（p=.92） |
| BlendLoRA（用 0.15 訓練，改用 0.05 推論） | blend:0.05 | 34.6（39.8） | p=.014 | n.s. |
| 參考：LoRA（用 concat 訓練），3 seeds | concat | 35.1 ± 1.2 | — | n.s. |

- seed 0 / 1 / 2：36.8 / 33.4 / 34.8；dev KL（blend 學生）0.189 → 0.064 / 0.069 / 0.066。補回 CacheBlend 和 full 之間的差距 119% / 66% / 87%（平均約 91%）。
- 用 blend:0.05 訓練的版本 dev KL 0.085。

### 13.3 單獨量測的 TTFT（`ttft_bench.py`，GPU 無其他任務，37 題中位數，758 tokens）

| | full | concat | blend:0.05 | blend:0.15 |
|---|---|---|---|---|
| 原模型 | 32.6 ms | 18.9 | 19.0 | 19.2 |
| BlendLoRA（LoRA 已合併） | 32.6 | 17.9 | 18.8 | 19.4 |

LoRA 合併進 q_proj 後，**推論沒有任何額外成本**。IIRC 的 prompt 很短，所以重算 5% 和 15% 的時間差不多；長 prompt 下的差距見第 9 節（cb_musique 5754 tokens：blend:0.05 60.6 ms vs blend:0.15 92.1 ms，SAMSum 9870 tokens：139.8 vs 218.8 ms）。

### 13.4 結論

1. **BlendLoRA 改良了 CacheBlend**：同樣重算 15%，準確率從 29.2 提升到 35.0 ± 1.7（3 個 seed 都顯著），和 full 差異不顯著，推論時間不變；訓練只需 0.08% 參數、14 分鐘、不需要標準答案。
2. **配合 CacheBlend 訓練是關鍵**：用 concat 訓練的 LoRA 加上 CacheBlend 只有 30.4，改成配合 CacheBlend 訓練後是 35.0。失敗原因是訓練和推論的 cache 狀態不一致。
3. **可以降低重算比例**：BlendLoRA 只重算 5%（35.2）就顯著贏過原版 CacheBlend 重算 15%（29.2，p=.005），而且用 15% 訓練的模型改用 5% 推論也還有 34.6，對比例不敏感。長 prompt 時，5% 比 15% 快約 1.5 倍（第 9 節）。

### 13.5 限制

- **在 IIRC 上，BlendLoRA ＋ blend（35.0）和 LoRA ＋ concat（35.1）一樣好**：LoRA 已經讓 concat 追上 full，CacheBlend 額外重算的 token 沒有剩下的差距可補。BlendLoRA 的貢獻是「讓 CacheBlend 能和 LoRA 一起用、而且比原版 CacheBlend 好很多」，不是「比單純 LoRA ＋ concat 更好」。如果要顯示兩者結合的必要性，需要在 concat LoRA 補不完的資料上測（例如 HotpotQA：MuSiQue 訓練的 LoRA concat 只補回 29%）。
- 只測了 IIRC（干擾段是自己用 BM25 組的）；用 0.05 訓練的版本只跑了一個 seed。
- 基準（原模型 full / concat / blend:0.15）來自 `max_new_tokens=32` 的探測，其他用 200 再截到 32 token 計分；greedy 解碼下兩者等價。

分析腳本：`blendlora_ana.py`、`blendlora_ana2.py`；佇列 `blendlora_queue.sh`、`blendlora_queue2.sh`；log `logs/blendlora_queue*.log`。
