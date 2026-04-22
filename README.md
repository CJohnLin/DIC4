# 結合深度強化學習與聰明錢概念之智能交易系統 (SMC + DRL Trading System)

本專案旨在建立一個結合「聰明錢概念 (Smart Money Concept, SMC)」與「深度強化學習 (Deep Reinforcement Learning, DRL)」的端到端演算法交易系統，並附帶一個基於 Streamlit 的互動式分析應用程式 (App)。

## 🌐 Live Demo 線上展示

👉 **[點此訪問 SMC+DRL 互動式分析儀表板](https://gvnpp97fgue3vhc693rvsr.streamlit.app/)**

## 🎯 系統架構

1. **資料擷取與對齊 (`src/data_loader.py`)**
   - 自動從 `yfinance` 獲取指定標的之歷史 K 線資料 (日線、週線等)。
2. **SMC 特徵工程 (`src/smc_extractor.py`)**
   - 透過 Pandas 向量化運算萃取 SMC 關鍵結構，如：
     - FVG (合理價值缺口)
     - Swing Highs / Swing Lows (流動性高低點)
     - BOS (結構破壞) / ChoCh (市場特徵轉變)
3. **強化學習交易環境 (`src/trading_env.py`)**
   - 繼承自 Gymnasium，打造支援做多、做空 (權重範圍 `[-1, 1]`) 與交易成本 (手續費、滑價) 的動態環境。
   - 將價格與 SMC 特徵合併作為神經網路可讀取的觀察狀態 (State)。
4. **PPO 代理人訓練 (`src/train.py`)**
   - 基於 `stable-baselines3` 建構的 DRL 訓練引擎，並預設支援多檔台股高交易量標的。
5. **前台互動 App (`app.py`)**
   - 透過 `Streamlit` 提供可視化的 K 線圖表與 SMC 標註，並串接訓練好的 DRL 模型輸出即時的資金權重建議。

## 🚀 快速開始

### 環境需求
請確保您的系統安裝了支援 CUDA 的 PyTorch (建議 RTX 3000 系列及以上顯卡)。
```bash
pip install -r requirements.txt
```

### 模型訓練
自動依序為台股前 5 大熱門標的 (如 2330.TW, 2317.TW 等) 下載資料、萃取特徵並訓練模型：
```bash
python src/train.py
```
*訓練好的權重與 TensorBoard Log 會儲存在 `models/` 目錄下。*

### 啟動互動儀表板
```bash
streamlit run app.py
```

## 📊 核心特色

- **連續動作空間**：系統並非僅給出買賣訊號，而是給出具體的「資金配置權重」。
- **SMC 語義引導**：DRL 代理人不再處於黑箱中摸索，SMC 特徵提供了市場結構與流動性區域的「路標」，大幅加速模型收斂。
- **免資料庫與輕量化設計**：完全利用本地運算資源。

---
> **免責聲明 (Disclaimer):** 本專案為學術研究與量化開發之用。AI 模型之預測結果不代表任何投資建議，使用者須自行承擔任何市場交易之風險。
