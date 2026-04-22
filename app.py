import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import sys
import os

# Ensure src modules can be imported
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from data_loader import DataLoader
from smc_extractor import SMCExtractor
from stable_baselines3 import PPO
import numpy as np

st.set_page_config(page_title="SMC+DRL Trading System", layout="wide")

st.title("SMC 圖表綜合分析大師 Pro 應用程式")
st.markdown("結合 **深度強化學習 (DRL)** 與 **聰明錢概念 (SMC)** 的互動式交易儀表板。")

# Sidebar configurations
st.sidebar.header("設定")
tickers = ["2330.TW", "2317.TW", "2303.TW", "3231.TW", "2603.TW"]
ticker = st.sidebar.selectbox("股票代號 (Ticker)", tickers)
start_date = st.sidebar.date_input("開始日期", value=pd.to_datetime("2023-01-01"))
end_date = st.sidebar.date_input("結束日期", value=pd.to_datetime("2024-01-01"))

if st.sidebar.button("分析"):
    with st.spinner("獲取資料與特徵萃取中..."):
        loader = DataLoader(ticker, start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d"), data_dir="data")
        daily, weekly = loader.fetch_data()
        
        extractor = SMCExtractor(daily)
        df_features = extractor.extract_all()
        
        if df_features is None or len(df_features) == 0:
            st.error(f"無法獲取 {ticker} 在指定日期區間的資料，請確認股票代號或日期範圍是否正確。")
            st.stop()
        
        st.success("資料載入與分析完成！")
            
        # Draw Candlestick Chart with SMC annotations
        st.subheader(f"{ticker} 日線圖 (包含 SMC 結構標註)")
        
        fig = go.Figure(data=[go.Candlestick(x=df_features.index,
                        open=df_features['open'],
                        high=df_features['high'],
                        low=df_features['low'],
                        close=df_features['close'],
                        name="Price")])

        # Add FVG Annotations
        # Only draw the latest few FVGs to avoid clutter
        latest_bull_fvg = df_features[df_features['fvg_bullish'] == 1].tail(5)
        for idx, row in latest_bull_fvg.iterrows():
            fig.add_shape(type="rect",
                x0=idx, y0=row['fvg_bull_gap_bottom'], x1=df_features.index[-1], y1=row['fvg_bull_gap_top'],
                line=dict(color="rgba(0,255,0,0)"),
                fillcolor="rgba(0, 255, 0, 0.2)",
                layer="below"
            )
            
        latest_bear_fvg = df_features[df_features['fvg_bearish'] == 1].tail(5)
        for idx, row in latest_bear_fvg.iterrows():
            fig.add_shape(type="rect",
                x0=idx, y0=row['fvg_bear_gap_bottom'], x1=df_features.index[-1], y1=row['fvg_bear_gap_top'],
                line=dict(color="rgba(255,0,0,0)"),
                fillcolor="rgba(255, 0, 0, 0.2)",
                layer="below"
            )

        fig.update_layout(height=600, xaxis_rangeslider_visible=False, template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)
        
        # Display extracted features tail
        st.subheader("SMC 特徵數據")
        st.dataframe(df_features[['close', 'swing_high', 'swing_low', 'fvg_bullish', 'fvg_bearish', 'bos_bullish', 'bos_bearish']].tail(20))
        
        # Simulated action display placeholder
        st.subheader("DRL 代理人建議")
        model_path = os.path.join("models", f"ppo_smc_{ticker.replace('.', '_')}.zip")
        if os.path.exists(model_path):
            model = PPO.load(model_path)
            
            # Predict action for the last observation
            feature_cols = [col for col in df_features.columns if pd.api.types.is_numeric_dtype(df_features[col])]
            last_obs = df_features.iloc[-1][feature_cols].values
            last_obs = np.append(last_obs, [0.0]) # Assume current position weight is 0
            last_obs = np.nan_to_num(last_obs).astype(np.float32)
            
            action, _ = model.predict(last_obs, deterministic=True)
            suggested_weight = action[0]
            
            if suggested_weight > 0:
                st.success(f"Agent 建議動作: **做多 (Long)**，權重配置: **{suggested_weight*100:.2f}%**")
            elif suggested_weight < 0:
                st.error(f"Agent 建議動作: **做空 (Short)**，權重配置: **{abs(suggested_weight)*100:.2f}%**")
            else:
                st.info("Agent 建議動作: **觀望 (Neutral)**")
        else:
            st.warning(f"尚未找到 {ticker} 的訓練模型。請在終端機執行 `python src/train.py` 以訓練該標的。")
