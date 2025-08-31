# 🚀 快速開始指南

## 📋 最簡安裝步驟

### 1. 環境準備
```bash
# Python 3.8+ 必須
python --version  # 確認版本

# 克隆專案
git clone https://github.com/Edwarddev0723/sms-contrastive-clustering.git
cd sms-contrastive-clustering

# 安裝依賴
pip install -r requirements.txt
```

### 2. 立即體驗 (5分鐘)
```bash
# 啟動Jupyter
jupyter notebook

# 打開這個檔案開始：
# sms_clu_with_finetunemodel/sms_clustering_with_finetuned_model_v1.ipynb
```

### 3. 準備您的SMS數據
```python
# 數據格式要求（CSV檔案）
# 欄位名稱: 'message' 或 'text' 或 'content'
# 範例:
"""
message
"您的包裹已送達，請查收"
"恭喜您獲得免費贈品，點擊領取"
"會議時間改為明天下午3點"
"""
```

## 🎯 三種使用場景

### 場景1: 我只想看分群結果 (新手推薦)
1. 打開 `sms_clustering_with_finetuned_model_v1.ipynb`
2. 修改數據路徑：`data_path = "your_sms_data.csv"`
3. 執行所有cell
4. 查看分群結果和視覺化

### 場景2: 我想要最佳效果 (進階用戶)
1. 打開 `sms_clustering_with_finetuned_model_v3.ipynb`
2. 載入您的SMS數據
3. 執行完整的消融實驗
4. 獲得詳細的分析報告

### 場景3: 我想從頭訓練模型 (研究人員)
1. 準備您的SMS訓練數據
2. 打開 `model_fine_tune/sms_topic_model_finetune_pipeline_v2.ipynb`
3. 執行模型微調流程
4. 使用微調後的模型進行分群

## ⚠️ 常見問題

### Q1: 記憶體不足怎麼辦？
```python
# 在notebook中調整這些參數
BATCH_SIZE = 64  # 降低批次大小
sample_size = 1000  # 限制樣本數量
```

### Q2: 沒有GPU可以運行嗎？
```python
# 完全可以！系統會自動使用CPU
device = 'cpu'  # 自動檢測並切換
```

### Q3: 分群效果不理想？
```python
# 嘗試調整這些參數
coarse_clusters = 10  # 減少初始分群數
min_cluster_size = 8  # 增加最小簇大小
```

## 📊 預期結果

運行成功後，您將獲得：
- 📈 **分群視覺化圖表**: 2D/3D散點圖
- 📋 **分群統計報告**: 每個簇的詳細分析
- 🏷️ **自動命名結果**: 四種方法為每個簇命名
- 📊 **評估指標**: Silhouette、Davies-Bouldin等
- 📄 **詳細報告**: JSON和CSV格式的結果文件

## 🆘 需要幫助？

- 📖 詳細文檔：查看主README.md
- 🐛 問題回報：[GitHub Issues](https://github.com/Edwarddev0723/sms-contrastive-clustering/issues)
- 💬 討論交流：[GitHub Discussions](https://github.com/Edwarddev0723/sms-contrastive-clustering/discussions)

---
💡 **小提示**: 第一次運行可能需要下載模型，請耐心等待！
