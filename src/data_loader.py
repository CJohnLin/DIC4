import yfinance as yf
import pandas as pd
import os
from typing import Tuple

class DataLoader:
    def __init__(self, ticker: str, start_date: str, end_date: str, data_dir: str = "../data"):
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date
        self.data_dir = data_dir
        os.makedirs(self.data_dir, exist_ok=True)
        
    def fetch_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Fetch daily and weekly data and save to csv."""
        file_path_d = os.path.join(self.data_dir, f"{self.ticker}_daily.csv")
        file_path_w = os.path.join(self.data_dir, f"{self.ticker}_weekly.csv")
        
        # Download Daily Data
        print(f"Downloading daily data for {self.ticker}...")
        df_daily = yf.download(self.ticker, start=self.start_date, end=self.end_date, interval="1d")
        df_daily.to_csv(file_path_d)
        
        # Download Weekly Data
        print(f"Downloading weekly data for {self.ticker}...")
        df_weekly = yf.download(self.ticker, start=self.start_date, end=self.end_date, interval="1wk")
        df_weekly.to_csv(file_path_w)
        
        return df_daily, df_weekly
        
    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load data from csv if exists, else fetch."""
        file_path_d = os.path.join(self.data_dir, f"{self.ticker}_daily.csv")
        file_path_w = os.path.join(self.data_dir, f"{self.ticker}_weekly.csv")
        
        if os.path.exists(file_path_d) and os.path.exists(file_path_w):
            print(f"Loading data from {self.data_dir}...")
            # For yfinance data, the first few rows might have a multi-index header if multiple tickers, 
            # but for single ticker it's usually standard. We set header accordingly.
            df_daily = pd.read_csv(file_path_d, header=[0, 1], index_col=0, parse_dates=True)
            df_weekly = pd.read_csv(file_path_w, header=[0, 1], index_col=0, parse_dates=True)
            return df_daily, df_weekly
        else:
            return self.fetch_data()

if __name__ == "__main__":
    # Test DataLoader
    loader = DataLoader("2330.TW", "2020-01-01", "2024-01-01", data_dir="data")
    daily, weekly = loader.fetch_data()
    print(f"Daily shape: {daily.shape}")
    print(f"Weekly shape: {weekly.shape}")
