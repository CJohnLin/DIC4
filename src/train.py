import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from data_loader import DataLoader
from smc_extractor import SMCExtractor
from trading_env import TradingEnv

def train_model(ticker="2330.TW", start_date="2020-01-01", end_date="2024-01-01", total_timesteps=5000):
    print(f"\n========== Training {ticker} ==========")
    print(f"Loading data for {ticker}...")
    loader = DataLoader(ticker, start_date, end_date, data_dir="../data")
    daily, _ = loader.load_data()
    
    print("Extracting SMC features...")
    extractor = SMCExtractor(daily)
    df_features = extractor.extract_all()
    
    print("Initializing environment...")
    env = TradingEnv(df_features)
    vec_env = DummyVecEnv([lambda: env])
    
    print("Initializing PPO Agent...")
    model = PPO("MlpPolicy", vec_env, verbose=0, tensorboard_log="../models/ppo_smc_tensorboard/")
    
    print("Starting training...")
    model.learn(total_timesteps=total_timesteps)
    
    os.makedirs("../models", exist_ok=True)
    model_path = f"../models/ppo_smc_{ticker.replace('.', '_')}"
    model.save(model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    # Ensure cwd is src
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    # Top 5 popular / high volume tickers in Taiwan
    tickers = ["2330.TW", "2317.TW", "2303.TW", "3231.TW", "2603.TW"]
    
    for t in tickers:
        train_model(ticker=t, total_timesteps=5000)

