# Getting Started with FinRL: Incorporating Your New RL Ideas

## Overview of FinRL Framework

FinRL (Financial Reinforcement Learning) is the first open-source framework for financial reinforcement learning. It follows a three-layer architecture:

1. **Market Environments** - Gym-style market environments
2. **Agents** - Various DRL algorithms implementation
3. **Applications** - Real-world financial tasks

## Repository Structure

```
FinRL/
├── finrl/ (main folder)
│   ├── applications/ (financial tasks like stock trading, portfolio optimization)
│   ├── agents/ (DRL algorithms from different libraries)
│   │   ├── elegantrl/
│   │   ├── rllib/
│   │   └── stablebaselines3/
│   ├── meta/ (market environments and data processors)
│   │   ├── env_stock_trading/
│   │   ├── env_portfolio_allocation/
│   │   ├── env_cryptocurrency_trading/
│   │   └── data_processor.py
│   ├── config.py (hyperparameters and configurations)
│   ├── train.py (training pipeline)
│   ├── test.py (testing pipeline)
│   └── trade.py (trading pipeline)
├── examples/ (tutorial notebooks)
└── unit_tests/ (tests for environments and data)
```

## Getting Started Steps

### 1. Installation
```bash
pip install -r requirements.txt
# Or install specific packages:
pip install stable-baselines3[extra] elegantrl ray[default] yfinance
```

### 2. Understanding the Core Components

#### A. Market Environment (`finrl/meta/`)
- Located in `finrl/meta/env_stock_trading/`
- Implements gym-style environments for various financial tasks
- Key features: transaction costs, turbulence penalties, technical indicators

#### B. DRL Agents (`finrl/agents/`)
Three major libraries supported:
- **Stable-Baselines3**: A2C, PPO, DDPG, TD3, SAC
- **ElegantRL**: More advanced algorithms optimized for finance
- **RLlib**: Ray-based distributed RL

#### C. Training Pipeline (`finrl/train.py`)
- Handles data downloading, preprocessing, and feature engineering
- Supports multiple data sources (Yahoo Finance, Alpaca, etc.)
- Configurable hyperparameters

### 3. How to Add Your New RL Ideas

#### Option A: Implement a New Algorithm in Existing Libraries

1. **Add to Stable-Baselines3 agents** (`finrl/agents/stablebaselines3/models.py`):
   ```python
   # Import your custom algorithm
   from your_algorithm_library import YourAlgorithm
   
   # Add to MODELS dictionary
   MODELS = {"a2c": A2C, "ddpg": DDPG, "td3": TD3, "sac": SAC, "ppo": PPO, "your_algo": YourAlgorithm}
   
   # Add default parameters to config.py
   YOUR_ALGO_PARAMS = {"param1": value1, "param2": value2}
   ```

2. **Create a wrapper class** similar to the existing `DRLAgent` class

#### Option B: Create a New Agent Library

1. Create a new directory in `finrl/agents/`:
   ```
   finrl/agents/my_new_rl/
   ├── __init__.py
   ├── models.py
   └── README.md
   ```

2. Implement your agent following the pattern:
   ```python
   class MyNewRLAgent:
       def __init__(self, env):
           self.env = env
       
       def get_model(self, model_name, **kwargs):
           # Initialize your model
           pass
       
       def train_model(self, model, total_timesteps, **kwargs):
           # Training logic
           pass
       
       def predict(self, model, obs):
           # Prediction logic
           pass
   ```

#### Option C: Enhance Existing Components

1. **Modify Environment**: Enhance the stock trading environment in `finrl/meta/env_stock_trading/`
2. **Add New Features**: Add new technical indicators in `finrl/meta/data_processor.py`
3. **Improve Reward Functions**: Modify reward calculation in environment classes

### 4. Integration Examples

#### Example: Adding a Custom Algorithm
```python
# In finrl/agents/my_new_rl/models.py
from finrl import config

class CustomRLAgent:
    def __init__(self, env):
        self.env = env
    
    def get_model(self, model_name, model_kwargs=None):
        # Initialize your custom model
        if model_name == "my_custom_algo":
            # Set up your algorithm
            return MyCustomModel(self.env, **model_kwargs)
    
    def train_model(self, model, total_timesteps):
        # Training loop
        for timestep in range(total_timesteps):
            # Your training logic
            pass
        return model
```

#### Example: Testing Your Algorithm
```python
# Test your new algorithm with the existing pipeline
from finrl.main import check_and_make_directories
from finrl.config import TRAIN_START_DATE, TRAIN_END_DATE
from finrl.config_tickers import DOW_30_TICKER
from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv
from finrl.train import train

# Define your new algorithm parameters
MY_CUSTOM_PARAMS = {
    "learning_rate": 0.001,
    "batch_size": 64,
    # Add other parameters
}

# Train your model
train(
    start_date=TRAIN_START_DATE,
    end_date=TRAIN_END_DATE,
    ticker_list=DOW_30_TICKER,
    data_source="yahoofinance",
    time_interval="1D",
    technical_indicator_list=config.INDICATORS,
    drl_lib="my_new_rl",  # Your new library
    env=StockTradingEnv,
    model_name="my_custom_algo",
    cwd="./trained_models/my_custom_algo",
    model_kwargs=MY_CUSTOM_PARAMS,
    total_timesteps=10000,
)
```

### 5. Best Practices for Adding New RL Ideas

1. **Follow the existing patterns**: Maintain consistency with the codebase structure
2. **Modular design**: Keep your algorithm separate and easily integrable
3. **Configurability**: Make your algorithm configurable through config.py
4. **Testing**: Write unit tests for your new components
5. **Documentation**: Document your algorithm and its parameters
6. **Benchmarking**: Compare your algorithm against existing ones using standard metrics

### 6. Useful Resources

- **Examples**: Check the notebooks in `/examples/` for practical usage
- **Configuration**: Review `/finrl/config.py` for hyperparameters
- **Environment**: Study `/finrl/meta/env_stock_trading/` for environment details
- **Training Pipeline**: Examine `/finrl/train.py` for the complete workflow

### 7. Running Your First Test

1. Start with modifying existing algorithms to understand the flow
2. Use the example notebooks to test basic functionality
3. Gradually introduce your innovations
4. Benchmark against baseline algorithms

## Quick Start Command
```bash
# Run a simple training example
python -c "
from finrl import config
from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv
from finrl.train import train
from finrl.config_tickers import DOW_30_TICKER

train(
    start_date='2014-01-06',
    end_date='2020-07-31', 
    ticker_list=DOW_30_TICKER[:5],  # Use first 5 stocks for quick test
    data_source='yahoofinance',
    time_interval='1D',
    technical_indicator_list=config.INDICATORS,
    drl_lib='stable_baselines3',
    env=StockTradingEnv,
    model_name='ppo',
    cwd='./test_ppo',
    total_timesteps=1000  # Small number for testing
)
"
```

This guide should give you a solid foundation to start incorporating your new RL ideas into the FinRL framework!