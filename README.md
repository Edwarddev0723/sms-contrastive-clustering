# SMS Contrastive Clustering

繁體中文 SMS 的語意表徵學習與主題分群研究。以 Sentence Transformers、語意配對微調、候選粗分群、條件式 HDBSCAN 精分與關鍵詞摘要，探索大量短訊的主題結構。

這個 repository 展示我如何定義簡訊分群問題、設計訓練訊號、建立分析流程，並透過對照結果檢視方法的效果與限制。目前以 notebooks 和歷史實驗產物為主，完整重現環境與結果 lineage 仍待補齊。

## 問題與研究目標

短訊常有相似模板、重複內容及不同表達方式。單靠關鍵詞不容易整理語意相近的訊息，而直接指定業務類別又需要標註成本。

本專案探索三個問題：

1. 語意配對微調能否提供更適合 SMS 領域的表徵？
2. 粗分群搭配條件式精分，能否兼顧主題概覽與細節？
3. 如何用代表句、關鍵詞與分群指標，讓結果可以被業務與研究人員檢查？

分群階段使用資料驅動的方法；配對資料生成則使用既有 `label` 與 LLM 判斷，屬於帶有弱監督訊號的表徵學習。粗分群也會搜尋候選簇數，因此不將整個流程描述為免標籤、免設定的 zero-shot 系統。

## 我的貢獻

- 獨立負責任務定義、模型與分群架構、損失設計及模型訓練。
- 實作 SMS 配對資料處理、語意相似度微調、分群分析與結果摘要流程。
- 整理代表句、原型向量、關鍵詞及歷史對照結果，讓方法可以被檢查。

交付狀態（作者說明）：成果曾交付資料團隊；線上部署與正式採用狀態未確認。

## 方法概覽

```mermaid
flowchart LR
    A["SMS：清理空值與去重"] --> B["Sentence Transformers 表徵"]
    P["既有 label 與 LLM 語意配對"] --> T["可選：領域微調"]
    T --> B
    B --> C["PCA 與 L2 normalization"]
    C --> D["搜尋候選粗分群"]
    D --> E["條件式 HDBSCAN 精分"]
    E --> F["代表句、原型與關鍵詞摘要"]
    F --> G["分群指標與結果檢查"]
```

### 表徵學習

[配對資料 notebook][pair-notebook] 依旅遊／非旅遊標籤選取候選，再以 LLM 判斷語意配對，產生正負樣本。

[訓練 v2][train-v2] 包含不同模型與 loss 的探索段落；後段實際建立的模型為 `shibing624/text2vec-base-chinese`，訓練目標為 `CosineSimilarityLoss`。句對以 `random_state=42`、80%／20% 分層切分 train／validation。這是句對層級切分，尚未驗證同一 SMS 或相似模板是否跨越兩個集合。

### 分群與解釋

- **去重**：主分群入口以 `sms_body` 清理空值與完全重複文本，保留映射以回填原始記錄。
- **粗分群**：比較 KMeans，以及 MiniBatchKMeans 後對中心做 AgglomerativeClustering 的替代路徑；用抽樣 cosine Silhouette 選擇候選設定。
- **條件式精分**：對符合條件的大簇嘗試 HDBSCAN，依品質檢查決定是否接受分割。
- **結果解釋**：抽取代表句、建立原型向量，並用 TF-IDF、TextRank／YAKE、N-gram、LDA 產生摘要候選；另提供人工命名流程。

不同入口的模型設定不同：[分群 v1][cluster-v1] 指向本機微調權重；[分群 v3][cluster-v3] 載入公開的 `shibing624/text2vec-base-chinese`。這些入口不能直接視為同一次實驗的完整 lineage。

## 已提交的實驗結果

下列數字是 repository 已提交產物中的記錄。本次文件核對沒有重新訓練或重跑分群；表格不代表已完成乾淨環境重現，也不代表 held-out 泛化效能。

### 分群快照與整體指標

[簇大小表][cluster-sizes] 合計 **154,811 筆去重後記錄、6 個簇**。[整體指標 JSON][global-metrics] 記錄的指標評估數量是 **50,000 筆**。兩個分母需分開理解。

| 項目 | 已提交值 | 來源／範圍 |
|---|---:|---|
| 簇大小合計 | 154,811 | `cluster_sizes.csv` |
| 簇數 | 6 | 簇大小表與整體指標 |
| 指標評估樣本數 | 50,000 | `n_samples_eval` |
| Silhouette | 0.2798 | `global_metrics.json` |
| Calinski–Harabasz | 4892.0283 | `global_metrics.json` |
| Davies–Bouldin | 2.1100 | `global_metrics.json` |
| 評估子集噪音數 | 0 | `n_noise` |

v3 的指標函式使用最多 50,000 筆、seed 42 的抽樣；Silhouette 使用 cosine distance，CH／DB 使用 scikit-learn 的預設實作。但已保存的 notebook 上游曾中斷，並可載入既有 state，因此目前仍無法確認這組結果對應的完整模型、embedding 與標籤來源。

Silhouette 反映向量空間中的簇內／簇間距離，不是分類 accuracy；0 噪音也不直接等同語意正確。指標定義可參考 [scikit-learn Silhouette][silhouette-doc] 與 [Davies–Bouldin][db-doc] 文件。

### 歷史消融記錄

來源：[ablation_study_results_20250802_100505.json][ablation-results]。檔案設定 `sample_size=150000`；每個指標實際使用的樣本數、模型 checkpoint、metric 空間與 seed 未記錄，不能當成 150,000 筆完整 held-out 評估。

| 組別 | 檔案記錄的配置 | 簇數 | Silhouette ↑ | CH ↑ | DB ↓ |
|---|---|---:|---:|---:|---:|
| baseline | 對比學習＋多層分群（基準） | 154 | **0.0873** | **230.7771** | 2.0823 |
| group_a | 無對比學習＋多層分群 | 154 | 0.0561 | 19.5687 | 2.9418 |
| group_b | 對比學習＋無多層分群 | 232 | 0.0528 | 170.6184 | **2.0281** |
| group_c | 無對比學習＋無多層分群 | 232 | 0.0496 | 14.6308 | 2.7530 |

在這份歷史記錄中，完整配置的 Silhouette 與 CH 最高，DB 則以 group_b 最低。這呈現不同品質指標的取捨；由於實驗 metadata 與可執行消融入口尚未補齊，結果只能視為歷史對照，不能宣稱兩個組件已被證明必不可少。

**0.2798 屬於前一組整體快照；這份消融的 baseline 是 0.0873，不能混用。**

## Repository 導覽

| 位置 | 用途 |
|---|---|
| [model_fine_tune/][train-dir] | 配對資料處理、模型微調與分析 |
| [sms_clu_with_finetunemodel/][cluster-dir] | 分群、原型與關鍵詞分析 |
| [llm_contractive_data_aug/][pair-dir] | LLM 輔助語意配對 |
| [baseline notebook][baseline-notebook] | HDBSCAN 與 PCA 分析；目前也指向本機微調權重，不宜直接當成「未微調」對照 |
| [exp_result/][result-dir] | 歷史 JSON／CSV 結果與圖表 |
| [old_ver/][old-dir] | 歷史實作；目前樹中保留 pipeline notebook，未見完整模型權重 |

## 執行前準備

先讀取已提交結果，再依研究目的選擇 notebook。以下只提供環境與入口準備；目前沒有驗證可直接從乾淨 checkout 執行完整流程。

```bash
git clone https://github.com/Edwarddev0723/sms-contrastive-clustering.git
cd sms-contrastive-clustering

uv venv
source .venv/bin/activate
uv pip install -r requirements.txt

jupyter notebook
```

執行前需要：

1. 準備含 `sms_body` 的 CSV，修改 notebook 的 `data_path`；目前主入口沒有自動接受 `message`／`text`／`content` 的 schema。
2. 調整資料、embedding、模型與輸出路徑；notebooks 仍保留作者本機的絕對路徑。
3. 使用微調路徑時，準備正負句對資料及確切 checkpoint；公開樹中未提供該入口所指向的完整權重。
4. 依選用入口處理額外依賴，例如 `faiss-cpu`、`psutil`、`optuna`、`emoji`、`zhconv` 或 `together`；目前 requirements 未涵蓋所有直接匯入。
5. 補齊已知錯誤後，從新 kernel 驗證執行順序。v3 已保存輸出包含路徑錯誤，不宜直接按 Run All 作為重現方式。

## 限制與後續工作

目前可檢查的內容包括方法實作、分群摘要與歷史結果檔。後續優先補齊：

- **結果 lineage**：資料版本、清理後 cohort、model／embedding／label hash、seed、metric 空間與每個指標的分母。
- **評估切分**：檢查句對的 SMS／模板重疊，建立獨立的驗證與測試資料。
- **可重現入口**：整理 notebook 執行順序、路徑與依賴，恢復可執行且設定一致的消融流程。
- **語意品質**：以人工審查驗證分群與命名；目前沒有足夠依據宣稱分類正確率、跨資料集泛化或正式採用成效。

## 作者與授權

[Edward Huang／Edwarddev0723](https://github.com/Edwarddev0723)。程式碼依 [MIT License][license] 授權。

本文件依據 2026-10-14 讀取的 commit `11b94b1cfce5787402f547660c0a7092ea1bfb2f`；以下證據連結固定於該快照。

[global-metrics]: https://github.com/Edwarddev0723/sms-contrastive-clustering/blob/11b94b1cfce5787402f547660c0a7092ea1bfb2f/exp_result/global_metrics.json
[cluster-sizes]: https://github.com/Edwarddev0723/sms-contrastive-clustering/blob/11b94b1cfce5787402f547660c0a7092ea1bfb2f/exp_result/cluster_sizes.csv
[ablation-results]: https://github.com/Edwarddev0723/sms-contrastive-clustering/blob/11b94b1cfce5787402f547660c0a7092ea1bfb2f/exp_result/ablation_study_results_20250802_100505.json
[train-v2]: https://github.com/Edwarddev0723/sms-contrastive-clustering/blob/11b94b1cfce5787402f547660c0a7092ea1bfb2f/model_fine_tune/sms_topic_model_finetune_pipeline_v2.ipynb
[pair-notebook]: https://github.com/Edwarddev0723/sms-contrastive-clustering/blob/11b94b1cfce5787402f547660c0a7092ea1bfb2f/llm_contractive_data_aug/llm_contractive_aug.ipynb
[cluster-v1]: https://github.com/Edwarddev0723/sms-contrastive-clustering/blob/11b94b1cfce5787402f547660c0a7092ea1bfb2f/sms_clu_with_finetunemodel/sms_clustering_with_finetuned_model_v1.ipynb
[cluster-v3]: https://github.com/Edwarddev0723/sms-contrastive-clustering/blob/11b94b1cfce5787402f547660c0a7092ea1bfb2f/sms_clu_with_finetunemodel/sms_clustering_with_finetuned_model_v3.ipynb
[baseline-notebook]: https://github.com/Edwarddev0723/sms-contrastive-clustering/blob/11b94b1cfce5787402f547660c0a7092ea1bfb2f/%5Bbase_line%5Dsms_clu_hdbscan/base_line.ipynb
[train-dir]: https://github.com/Edwarddev0723/sms-contrastive-clustering/tree/11b94b1cfce5787402f547660c0a7092ea1bfb2f/model_fine_tune
[cluster-dir]: https://github.com/Edwarddev0723/sms-contrastive-clustering/tree/11b94b1cfce5787402f547660c0a7092ea1bfb2f/sms_clu_with_finetunemodel
[pair-dir]: https://github.com/Edwarddev0723/sms-contrastive-clustering/tree/11b94b1cfce5787402f547660c0a7092ea1bfb2f/llm_contractive_data_aug
[result-dir]: https://github.com/Edwarddev0723/sms-contrastive-clustering/tree/11b94b1cfce5787402f547660c0a7092ea1bfb2f/exp_result
[old-dir]: https://github.com/Edwarddev0723/sms-contrastive-clustering/tree/11b94b1cfce5787402f547660c0a7092ea1bfb2f/old_ver
[license]: https://github.com/Edwarddev0723/sms-contrastive-clustering/blob/11b94b1cfce5787402f547660c0a7092ea1bfb2f/LICENSE
[silhouette-doc]: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html
[db-doc]: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.davies_bouldin_score.html
