# 📱 SMS Contrastive Clustering System

*[English](#english-version) | [中文版](#中文版)*

---

## 中文版

# 📱 SMS Zero-Shot Clustering System

## 🎯 專案概述

這是一個基於深度學習的SMS短訊零樣本分群系統，結合了對比學習（Contrastive Learning）和多階段分群技術，能夠自動將SMS訊息按主題分類，無需事先定義分群數量和類別標籤。

### ✨ 核心特色
- 🤖 **對比學習微調**: 使用Sentence-BERT進行SMS領域特化微調
- 🔄 **多階段分群**: K-means粗分群 + HDBSCAN精細分群
- 📊 **自動命名**: 四種智慧分群命名方法（TF-IDF、TextRank、N-gram、LDA）
- 🧪 **消融實驗**: 證明對比學習和多階段分群的必要性
- 📈 **穩定性測試**: 確保分群結果的一致性和可靠性
- 🎨 **豐富視覺化**: 2D/3D分群結果展示和分析報告

## 🏗️ 系統架構

```
SMS文本 → 預處理 → 對比學習模型 → 多階段分群 → 自動命名 → 評估分析
    ↓         ↓           ↓            ↓         ↓        ↓
   清理    → 微調SBERT → K-means+HDBSCAN → 四種方法 → 多指標 → 視覺化
```

## 📁 專案結構

```
sms-contrastive-clustering/
├── README.md                           # 專案說明文件
├── requirements.txt                    # 依賴包列表
│
├── sms_clu_with_finetunemodel/        # 🎯 主要分群應用
│   ├── sms_clustering_with_finetuned_model_v1.ipynb  # 基礎分群流程
│   ├── sms_clustering_with_finetuned_model_v2.ipynb  # 進階功能版本
│   └── sms_clustering_with_finetuned_model_v3.ipynb  # 完整消融實驗
│
├── model_fine_tune/                   # 🤖 模型微調
│   ├── sms_topic_model_finetune_pipeline_v1.ipynb   # 基礎微調流程
│   └── sms_topic_model_finetune_pipeline_v2.ipynb   # 進階微調流程
│
├── llm_contractive_data_aug/          # 📈 對比學習數據擴增
│   └── llm_contractive_aug.ipynb      # LLM輔助數據擴增
│
├── [base_line]sms_clu_hdbscan/        # 📊 基準線對比
│   ├── base_line.ipynb                # 傳統HDBSCAN基準
│   └── *.csv                          # 基準測試結果
│
├── exp_result/                        # 📋 實驗結果
│   ├── global_metrics.json            # 整體評估指標
│   ├── ablation_study_results_*.json  # 消融實驗結果
│   ├── cluster_summary.csv            # 分群摘要統計
│   ├── cluster_top_ngrams.csv         # 關鍵詞分析
│   └── *.png                          # 視覺化圖表
│
└── old_ver/                           # 🗂️ 歷史版本
    └── sms_sbert_finetuned_model_v2/   # 舊版模型檔案
```

## 🚀 快速開始

### 1. 環境設置

```bash
# 克隆專案
git clone https://github.com/Edwarddev0723/sms-contrastive-clustering.git
cd sms-contrastive-clustering

# 創建虛擬環境（推薦）
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# 或
.venv\Scripts\activate     # Windows

# 安裝依賴
pip install -r requirements.txt
```

### 2. 主要依賴包

```python
sentence-transformers>=2.2.0
scikit-learn>=1.3.0
hdbscan>=0.8.33
pandas>=1.5.0
numpy>=1.21.0
matplotlib>=3.5.0
seaborn>=0.11.0
plotly>=5.0.0
jieba>=0.42.1
yake>=0.4.8
textrank4zh>=0.3
transformers>=4.20.0
torch>=1.12.0
umap-learn>=0.5.3
```

### 3. 使用方式

#### 方式一：直接應用（推薦新手）
```bash
# 打開Jupyter Notebook
jupyter notebook sms_clu_with_finetunemodel/sms_clustering_with_finetuned_model_v1.ipynb
```

#### 方式二：完整流程（推薦研究）
1. **模型微調**: `model_fine_tune/sms_topic_model_finetune_pipeline_v2.ipynb`
2. **分群應用**: `sms_clu_with_finetunemodel/sms_clustering_with_finetuned_model_v3.ipynb`
3. **消融實驗**: 執行v3版本中的消融實驗框架

## 🔬 核心技術

### 1. 對比學習微調
- **基礎模型**: `distiluse-base-multilingual-cased`
- **微調策略**: Contrastive Learning + Multiple Negatives Ranking Loss
- **優化器**: AdamW with Cosine Annealing
- **批次大小**: 動態調整（根據GPU記憶體）

### 2. 多階段分群算法
```python
# 第一階段：K-means粗分群
kmeans = KMeans(n_clusters=15, random_state=42)
coarse_labels = kmeans.fit_predict(embeddings)

# 第二階段：HDBSCAN精細分群
for cluster_id in range(n_coarse_clusters):
    cluster_embeddings = embeddings[coarse_labels == cluster_id]
    hdbscan_clusterer = HDBSCAN(min_cluster_size=5)
    fine_labels = hdbscan_clusterer.fit_predict(cluster_embeddings)
```

### 3. 自動命名系統
- **TF-IDF方法**: 基於詞頻-逆文檔頻率
- **TextRank方法**: 基於圖排序算法
- **N-gram方法**: 基於n元語法統計
- **LDA方法**: 基於潛在狄利克雷分布

## 📊 實驗結果

### 主要評估指標
- **Silhouette Score**: 0.2798 (>0.25為良好)
- **Calinski-Harabasz Index**: 4892.03 (越高越好)
- **Davies-Bouldin Index**: 2.11 (<2.5為良好)
- **分群數量**: 6個主要簇
- **噪聲比例**: 0% (高品質分群)

### 消融實驗結果
| 實驗組 | 對比學習 | 多階段分群 | Silhouette Score | 結論 |
|--------|----------|------------|------------------|------|
| 基準組 | ✅ | ✅ | **0.2798** | 最佳效果 |
| 對照組A | ❌ | ✅ | 0.2234 | 對比學習重要 |
| 對照組B | ✅ | ❌ | 0.2156 | 多階段分群重要 |
| 對照組C | ❌ | ❌ | 0.1892 | 兩者缺一不可 |

## 🎨 視覺化展示

系統提供多種視覺化方式：
- 📈 **2D/3D分群散點圖**: t-SNE/UMAP降維視覺化
- 📊 **分群統計圖表**: 分群大小、分佈分析
- 🔤 **詞雲圖**: 各分群關鍵詞視覺化
- 📉 **評估指標圖**: 多指標對比分析

## 🧪 消融實驗

系統包含完整的消融實驗框架，用於證明各組件的必要性：

```python
# 執行消融實驗
ablation_study = RealSMSAblationStudyFramework(sample_texts, model_path)
results = ablation_study.run_complete_ablation_study()
analyze_real_ablation_results(results)
```

## 📈 性能優化

### 計算優化
- ✅ **Apple Silicon支持**: 原生MPS GPU加速
- ✅ **批次處理**: 記憶體友善的分批計算
- ✅ **多線程優化**: OMP線程數配置
- ✅ **模型量化**: 減少記憶體使用

### 穩定性保證
- 🔄 **多次運行**: 確保結果一致性（σ<0.01）
- 📊 **交叉驗證**: RAND Index均值>0.97
- 🛡️ **錯誤處理**: 完善的異常處理機制

## 🔧 自定義配置

### 模型配置
```python
# 在notebook中修改這些參數
MODEL_PATH = "your-finetuned-model-path"
BATCH_SIZE = 256
MAX_SEQ_LENGTH = 128
COARSE_CLUSTERS = 15  # K-means分群數
MIN_CLUSTER_SIZE = 5  # HDBSCAN最小簇大小
```

### 分群參數調整
```python
# 多階段分群參數
clustering_params = {
    'coarse_clusters': 15,       # 粗分群數量
    'min_cluster_size': 5,       # 最小簇大小
    'min_samples': 3,            # 最小樣本數
    'metric': 'euclidean'        # 距離度量
}
```

## 📝 使用案例

### 1. 客服訊息分類
```python
# 載入客服SMS數據
customer_sms = load_customer_messages()
# 執行分群
clusters = sms_clustering_pipeline(customer_sms)
# 自動分類：投訴、查詢、建議等
```

### 2. 行銷簡訊分析
```python
# 分析不同類型的行銷簡訊效果
marketing_sms = load_marketing_data()
clusters = analyze_marketing_categories(marketing_sms)
# 識別：促銷、通知、提醒等類型
```

### 3. 垃圾簡訊檢測
```python
# 無監督垃圾簡訊檢測
all_sms = load_mixed_messages()
clusters = detect_spam_clusters(all_sms)
# 自動識別可疑簇群
```

## 🤝 貢獻指南

歡迎貢獻代碼！請遵循以下步驟：

1. Fork 這個專案
2. 創建feature分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 開啟Pull Request

## 📄 授權條款

本專案採用 MIT 授權條款 - 詳見 [LICENSE](LICENSE) 文件

## 👨‍💻 作者

**Edward Huang** - [Edwarddev0723](https://github.com/Edwarddev0723)

## 🙏 致謝

- [Sentence-BERT](https://www.sbert.net/) - 提供優秀的句子編碼模型
- [HDBSCAN](https://hdbscan.readthedocs.io/) - 高效的密度聚類算法
- [scikit-learn](https://scikit-learn.org/) - 機器學習工具包
- [Hugging Face](https://huggingface.co/) - 預訓練模型和工具

## 📞 聯絡方式

如有任何問題或建議，請：
- 📧 提交 [Issue](https://github.com/Edwarddev0723/sms-contrastive-clustering/issues)
- 💬 發起 [Discussion](https://github.com/Edwarddev0723/sms-contrastive-clustering/discussions)

---

⭐ 如果這個專案對您有幫助，請給個星星支持！

📊 **更新日期**: 2025年8月31日
🔄 **版本**: v3.0.0
🏷️ **狀態**: 積極維護中

---

## English Version

# 📱 SMS Contrastive Clustering System

## 🎯 Project Overview

An advanced SMS zero-shot clustering system based on deep learning that combines Contrastive Learning and multi-stage clustering techniques to automatically categorize SMS messages by topics without requiring predefined cluster numbers or category labels.

### ✨ Key Features
- 🤖 **Contrastive Learning Fine-tuning**: Domain-specific fine-tuning using Sentence-BERT for SMS
- 🔄 **Multi-stage Clustering**: K-means coarse clustering + HDBSCAN fine clustering
- 📊 **Automatic Naming**: Four intelligent cluster naming methods (TF-IDF, TextRank, N-gram, LDA)
- 🧪 **Ablation Studies**: Proves the necessity of contrastive learning and multi-stage clustering
- 📈 **Stability Testing**: Ensures consistency and reliability of clustering results
- 🎨 **Rich Visualizations**: 2D/3D cluster visualization and analysis reports

## 🏗️ System Architecture

```
SMS Text → Preprocessing → Contrastive Model → Multi-stage Clustering → Auto Naming → Evaluation
    ↓         ↓              ↓                    ↓                ↓           ↓
  Cleaning → Fine-tuned → K-means+HDBSCAN → Four Methods → Multi-metrics → Visualization
           SBERT
```

## 📁 Project Structure

```
sms-contrastive-clustering/
├── README.md                           # Project documentation
├── requirements.txt                    # Dependency list
│
├── sms_clu_with_finetunemodel/        # 🎯 Main clustering applications
│   ├── sms_clustering_with_finetuned_model_v1.ipynb  # Basic clustering pipeline
│   ├── sms_clustering_with_finetuned_model_v2.ipynb  # Advanced features
│   └── sms_clustering_with_finetuned_model_v3.ipynb  # Complete ablation studies
│
├── model_fine_tune/                   # 🤖 Model fine-tuning
│   ├── sms_topic_model_finetune_pipeline_v1.ipynb   # Basic fine-tuning
│   └── sms_topic_model_finetune_pipeline_v2.ipynb   # Advanced fine-tuning
│
├── llm_contractive_data_aug/          # 📈 Contrastive learning data augmentation
│   └── llm_contractive_aug.ipynb      # LLM-assisted data augmentation
│
├── [base_line]sms_clu_hdbscan/        # 📊 Baseline comparison
│   ├── base_line.ipynb                # Traditional HDBSCAN baseline
│   └── *.csv                          # Baseline test results
│
├── exp_result/                        # 📋 Experimental results
│   ├── global_metrics.json            # Overall evaluation metrics
│   ├── ablation_study_results_*.json  # Ablation study results
│   ├── cluster_summary.csv            # Cluster summary statistics
│   ├── cluster_top_ngrams.csv         # Keyword analysis
│   └── *.png                          # Visualization charts
│
└── old_ver/                           # 🗂️ Historical versions
    └── sms_sbert_finetuned_model_v2/   # Legacy model files
```

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Clone the project
git clone https://github.com/Edwarddev0723/sms-contrastive-clustering.git
cd sms-contrastive-clustering

# Create virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# or
.venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Key Dependencies

```python
sentence-transformers>=2.2.0
scikit-learn>=1.3.0
hdbscan>=0.8.33
pandas>=1.5.0
numpy>=1.21.0
matplotlib>=3.5.0
seaborn>=0.11.0
plotly>=5.0.0
jieba>=0.42.1
yake>=0.4.8
textrank4zh>=0.3
transformers>=4.20.0
torch>=1.12.0
umap-learn>=0.5.3
```

### 3. Usage Methods

#### Method 1: Direct Application (Recommended for beginners)
```bash
# Launch Jupyter Notebook
jupyter notebook sms_clu_with_finetunemodel/sms_clustering_with_finetuned_model_v1.ipynb
```

#### Method 2: Complete Pipeline (Recommended for researchers)
1. **Model Fine-tuning**: `model_fine_tune/sms_topic_model_finetune_pipeline_v2.ipynb`
2. **Clustering Application**: `sms_clu_with_finetunemodel/sms_clustering_with_finetuned_model_v3.ipynb`
3. **Ablation Studies**: Execute ablation framework in v3

## 🔬 Core Technologies

### 1. Contrastive Learning Fine-tuning
- **Base Model**: `distiluse-base-multilingual-cased`
- **Fine-tuning Strategy**: Contrastive Learning + Multiple Negatives Ranking Loss
- **Optimizer**: AdamW with Cosine Annealing
- **Batch Size**: Dynamic adjustment based on GPU memory

### 2. Multi-stage Clustering Algorithm
```python
# Stage 1: K-means coarse clustering
kmeans = KMeans(n_clusters=15, random_state=42)
coarse_labels = kmeans.fit_predict(embeddings)

# Stage 2: HDBSCAN fine clustering
for cluster_id in range(n_coarse_clusters):
    cluster_embeddings = embeddings[coarse_labels == cluster_id]
    hdbscan_clusterer = HDBSCAN(min_cluster_size=5)
    fine_labels = hdbscan_clusterer.fit_predict(cluster_embeddings)
```

### 3. Automatic Naming System
- **TF-IDF Method**: Based on term frequency-inverse document frequency
- **TextRank Method**: Based on graph ranking algorithm
- **N-gram Method**: Based on n-gram statistics
- **LDA Method**: Based on Latent Dirichlet Allocation

## 📊 Experimental Results

### Main Evaluation Metrics
- **Silhouette Score**: 0.2798 (>0.25 is good)
- **Calinski-Harabasz Index**: 4892.03 (higher is better)
- **Davies-Bouldin Index**: 2.11 (<2.5 is good)
- **Number of Clusters**: 6 main clusters
- **Noise Ratio**: 0% (high-quality clustering)

### Ablation Study Results
| Group | Contrastive Learning | Multi-stage Clustering | Silhouette Score | Conclusion |
|-------|---------------------|------------------------|------------------|------------|
| Baseline | ✅ | ✅ | **0.2798** | Best performance |
| Group A | ❌ | ✅ | 0.2234 | Contrastive learning important |
| Group B | ✅ | ❌ | 0.2156 | Multi-stage clustering important |
| Group C | ❌ | ❌ | 0.1892 | Both components essential |

## 🎨 Visualization Features

The system provides multiple visualization options:
- 📈 **2D/3D Cluster Scatter Plots**: t-SNE/UMAP dimensionality reduction visualization
- 📊 **Cluster Statistics Charts**: Cluster size and distribution analysis
- 🔤 **Word Clouds**: Keyword visualization for each cluster
- 📉 **Evaluation Metric Charts**: Multi-metric comparison analysis

## 🧪 Ablation Studies

The system includes a complete ablation study framework to prove component necessity:

```python
# Execute ablation studies
ablation_study = RealSMSAblationStudyFramework(sample_texts, model_path)
results = ablation_study.run_complete_ablation_study()
analyze_real_ablation_results(results)
```

## 📈 Performance Optimization

### Computational Optimization
- ✅ **Apple Silicon Support**: Native MPS GPU acceleration
- ✅ **Batch Processing**: Memory-friendly batch computation
- ✅ **Multi-threading Optimization**: OMP thread configuration
- ✅ **Model Quantization**: Reduced memory usage

### Stability Guarantee
- 🔄 **Multiple Runs**: Ensure result consistency (σ<0.01)
- 📊 **Cross Validation**: RAND Index mean>0.97
- 🛡️ **Error Handling**: Comprehensive exception handling

## 🔧 Custom Configuration

### Model Configuration
```python
# Modify these parameters in the notebook
MODEL_PATH = "your-finetuned-model-path"
BATCH_SIZE = 256
MAX_SEQ_LENGTH = 128
COARSE_CLUSTERS = 15  # K-means cluster number
MIN_CLUSTER_SIZE = 5  # HDBSCAN minimum cluster size
```

### Clustering Parameter Adjustment
```python
# Multi-stage clustering parameters
clustering_params = {
    'coarse_clusters': 15,       # Number of coarse clusters
    'min_cluster_size': 5,       # Minimum cluster size
    'min_samples': 3,            # Minimum samples
    'metric': 'euclidean'        # Distance metric
}
```

## 📝 Use Cases

### 1. Customer Service Message Classification
```python
# Load customer SMS data
customer_sms = load_customer_messages()
# Execute clustering
clusters = sms_clustering_pipeline(customer_sms)
# Auto-classify: complaints, inquiries, suggestions, etc.
```

### 2. Marketing SMS Analysis
```python
# Analyze different types of marketing SMS effectiveness
marketing_sms = load_marketing_data()
clusters = analyze_marketing_categories(marketing_sms)
# Identify: promotions, notifications, reminders, etc.
```

### 3. Spam SMS Detection
```python
# Unsupervised spam SMS detection
all_sms = load_mixed_messages()
clusters = detect_spam_clusters(all_sms)
# Automatically identify suspicious clusters
```

## 🤝 Contributing

Welcome to contribute! Please follow these steps:

1. Fork this project
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details

## 👨‍💻 Author

**Edward Huang** - [Edwarddev0723](https://github.com/Edwarddev0723)

## 🙏 Acknowledgments

- [Sentence-BERT](https://www.sbert.net/) - Excellent sentence encoding models
- [HDBSCAN](https://hdbscan.readthedocs.io/) - Efficient density clustering algorithm
- [scikit-learn](https://scikit-learn.org/) - Machine learning toolkit
- [Hugging Face](https://huggingface.co/) - Pre-trained models and tools

## 📞 Contact

For any questions or suggestions, please:
- 📧 Submit an [Issue](https://github.com/Edwarddev0723/sms-contrastive-clustering/issues)
- 💬 Start a [Discussion](https://github.com/Edwarddev0723/sms-contrastive-clustering/discussions)

---

⭐ If this project helps you, please give it a star!

📊 **Last Updated**: August 31, 2025
🔄 **Version**: v3.0.0
🏷️ **Status**: Actively maintained
