import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

class TradingEnv(gym.Env):
    """A custom continuous trading environment for SMC+DRL."""
    metadata = {'render_modes': ['human']}

    def __init__(self, df: pd.DataFrame, initial_balance=100000.0, transaction_fee_percent=0.001):
        super(TradingEnv, self).__init__()
        self.df = df.reset_index(drop=True)
        self.initial_balance = initial_balance
        self.transaction_fee_percent = transaction_fee_percent
        
        # Define feature columns to include in observation
        # exclude non-numeric or date columns
        self.feature_cols = [col for col in self.df.columns if pd.api.types.is_numeric_dtype(self.df[col])]
        self.obs_shape = len(self.feature_cols) + 1 # +1 for current position weight
        
        # Action space: [-1, 1] representing position weight
        # -1 = fully short, 1 = fully long, 0 = no position
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        
        # Observation space: features + current position
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.obs_shape,), dtype=np.float32)
        
        self.current_step = 0
        self.balance = self.initial_balance
        self.current_position_weight = 0.0 # From -1.0 to 1.0
        self.net_worth = self.initial_balance
        self.history = []

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.balance = self.initial_balance
        self.net_worth = self.initial_balance
        self.current_position_weight = 0.0
        self.history = []
        return self._get_obs(), {}

    def _get_obs(self):
        obs = self.df.loc[self.current_step, self.feature_cols].values
        obs = np.append(obs, [self.current_position_weight])
        # Replace NaNs with 0 for safety
        obs = np.nan_to_num(obs)
        return obs.astype(np.float32)

    def step(self, action):
        prev_net_worth = self.net_worth
        
        # Current price
        current_price = self.df.loc[self.current_step, 'close']
        
        # Calculate target position weight
        target_weight = action[0]
        
        # Calculate transaction costs if position changed
        weight_diff = abs(target_weight - self.current_position_weight)
        cost = weight_diff * self.net_worth * self.transaction_fee_percent
        
        self.current_position_weight = target_weight
        
        # Move to next step
        self.current_step += 1
        done = self.current_step >= len(self.df) - 1
        truncated = False
        
        if not done:
            next_price = self.df.loc[self.current_step, 'close']
            # Price return
            price_return = (next_price - current_price) / current_price
            
            # Position return
            # if long (weight > 0), gain when price goes up
            # if short (weight < 0), gain when price goes down
            position_return = self.current_position_weight * price_return
            
            # Update net worth
            self.net_worth = self.net_worth * (1 + position_return) - cost
            
        # Reward is the change in net worth or log return
        reward = np.log(self.net_worth / prev_net_worth) if self.net_worth > 0 else -1.0
        
        info = {
            'net_worth': self.net_worth,
            'current_price': current_price,
            'position_weight': self.current_position_weight
        }
        self.history.append(info)
        
        if self.net_worth <= 0:
            done = True
            
        return self._get_obs(), float(reward), done, truncated, info

    def render(self):
        print(f"Step: {self.current_step}, Net Worth: {self.net_worth:.2f}, Position: {self.current_position_weight:.2f}")

if __name__ == "__main__":
    from smc_extractor import SMCExtractor
    # Mock data
    np.random.seed(42)
    dates = pd.date_range("2023-01-01", periods=100)
    prices = np.cumprod(1 + np.random.randn(100) * 0.01) * 100
    df = pd.DataFrame({'close': prices, 'open': prices, 'high': prices*1.01, 'low': prices*0.99, 'volume': 1000}, index=dates)
    extractor = SMCExtractor(df)
    df_features = extractor.extract_all()
    
    env = TradingEnv(df_features)
    obs, _ = env.reset()
    for _ in range(5):
        action = env.action_space.sample()
        obs, reward, done, _, info = env.step(action)
        env.render()
