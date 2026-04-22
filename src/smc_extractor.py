import pandas as pd
import numpy as np

class SMCExtractor:
    def __init__(self, df: pd.DataFrame):
        # Flatten MultiIndex columns if necessary (yfinance latest version)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [col[0] for col in df.columns]
        
        self.df = df.copy()
        # Rename columns to standard names if needed
        col_mapping = {
            'Open': 'open', 'High': 'high', 'Low': 'low', 'Close': 'close', 'Volume': 'volume'
        }
        self.df.rename(columns=col_mapping, inplace=True)
        # Ensure column names are lower case
        self.df.columns = [col.lower() for col in self.df.columns]
        
    def extract_fvg(self):
        """
        Fair Value Gap (FVG)
        Bullish FVG: Low of candle 3 > High of candle 1
        Bearish FVG: High of candle 3 < Low of candle 1
        """
        df = self.df
        df['fvg_bullish'] = np.where(df['low'] > df['high'].shift(2), 1, 0)
        df['fvg_bearish'] = np.where(df['high'] < df['low'].shift(2), 1, 0)
        
        df['fvg_bull_gap_top'] = np.where(df['fvg_bullish'] == 1, df['low'], np.nan)
        df['fvg_bull_gap_bottom'] = np.where(df['fvg_bullish'] == 1, df['high'].shift(2), np.nan)
        
        df['fvg_bear_gap_bottom'] = np.where(df['fvg_bearish'] == 1, df['high'], np.nan)
        df['fvg_bear_gap_top'] = np.where(df['fvg_bearish'] == 1, df['low'].shift(2), np.nan)
        return self

    def extract_swing_points(self, window=5):
        """
        Swing Highs and Lows (Fractals)
        """
        df = self.df
        df['swing_high'] = df['high'] == df['high'].rolling(window=window*2+1, center=True).max()
        df['swing_low'] = df['low'] == df['low'].rolling(window=window*2+1, center=True).min()
        
        # Propagate the last swing high/low values for BOS logic
        df['last_swing_high_val'] = np.where(df['swing_high'], df['high'], np.nan)
        df['last_swing_high_val'] = df['last_swing_high_val'].ffill()
        
        df['last_swing_low_val'] = np.where(df['swing_low'], df['low'], np.nan)
        df['last_swing_low_val'] = df['last_swing_low_val'].ffill()
        
        return self

    def extract_bos_choch(self):
        """
        Break of Structure (BOS) / Change of Character (ChoCh)
        Simplified logic: closing above last swing high or below last swing low
        """
        df = self.df
        df['bos_bullish'] = np.where((df['close'] > df['last_swing_high_val'].shift(1)) & (df['close'].shift(1) <= df['last_swing_high_val'].shift(1)), 1, 0)
        df['bos_bearish'] = np.where((df['close'] < df['last_swing_low_val'].shift(1)) & (df['close'].shift(1) >= df['last_swing_low_val'].shift(1)), 1, 0)
        return self

    def extract_all(self):
        self.extract_fvg()
        self.extract_swing_points()
        self.extract_bos_choch()
        self.df.fillna(0, inplace=True)
        return self.df

if __name__ == "__main__":
    from data_loader import DataLoader
    loader = DataLoader("2330.TW", "2023-01-01", "2024-01-01", data_dir="../data")
    daily, weekly = loader.load_data()
    
    extractor = SMCExtractor(daily)
    df_smc = extractor.extract_all()
    print("Columns extracted:", df_smc.columns.tolist())
    print(df_smc[['close', 'fvg_bullish', 'fvg_bearish', 'bos_bullish', 'bos_bearish']].tail(20))
