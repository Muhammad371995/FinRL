# Simple Example: Adding a Custom RL Algorithm to FinRL

Here's a practical example of how to integrate a simple custom RL algorithm into the FinRL framework.

## Step 1: Create the Algorithm Module

First, create a new directory and file for your custom algorithm:

```bash
mkdir -p /workspace/finrl/agents/custom_rl
touch /workspace/finrl/agents/custom_rl/__init__.py
```

Then create the algorithm implementation:

```python
# File: /workspace/finrl/agents/custom_rl/models.py
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Any, Dict, List, Optional, Tuple

from finrl import config
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.policies import BasePolicy
from stable_baselines3.common.utils import get_device


class SimpleRLPolicy(BasePolicy):
    """
    A simple neural network policy for demonstration purposes.
    """
    def __init__(self, observation_space, action_space, lr_schedule, net_arch=None, activation_fn=nn.ReLU):
        super().__init__(
            observation_space=observation_space,
            action_space=action_space,
            features_extractor=None,
            normalize_images=False
        )
        
        self.obs_dim = observation_space.shape[0]
        self.act_dim = action_space.shape[0]
        
        # Simple neural network
        self.network = nn.Sequential(
            nn.Linear(self.obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, self.act_dim),
            nn.Tanh()
        )
        
    def forward(self, obs, deterministic=False):
        action = self.network(obs)
        return action, None, None  # action, value, log_prob


class SimpleRLAgent(BaseAlgorithm):
    """
    A simple custom RL algorithm for demonstration.
    This is a simplified version that demonstrates how to integrate with FinRL.
    """
    def __init__(self, 
                 policy, 
                 env, 
                 learning_rate=7e-4, 
                 buffer_size=100000,
                 batch_size=64,
                 tau=0.005,
                 gamma=0.99,
                 train_freq=1,
                 gradient_steps=1,
                 verbose=0,
                 device='auto'):
        
        super().__init__(
            policy=policy,
            env=env,
            learning_rate=learning_rate,
            policy_kwargs=None,
            verbose=verbose,
            device=device,
            support_multi_env=False,
            create_eval_env=False,
            monitor_wrapper=True,
        )
        
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.tau = tau
        self.gamma = gamma
        self.train_freq = train_freq
        self.gradient_steps = gradient_steps
        
        # Initialize replay buffer
        self.replay_buffer = []
        
        # Initialize networks
        self.q_network = SimpleRLPolicy(env.observation_space, env.action_space, None)
        self.target_network = SimpleRLPolicy(env.observation_space, env.action_space, None)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        
        # Copy weights to target network
        self.target_network.load_state_dict(self.q_network.state_dict())
        
    def train(self, gradient_steps, batch_size=-1):
        """
        Custom training method
        """
        if len(self.replay_buffer) < self.batch_size:
            return
            
        for _ in range(gradient_steps):
            # Sample batch from replay buffer
            batch = self.sample_batch(self.batch_size)
            obs_batch, action_batch, reward_batch, next_obs_batch, done_batch = batch
            
            # Convert to tensors
            obs_tensor = torch.FloatTensor(obs_batch).to(self.device)
            action_tensor = torch.FloatTensor(action_batch).to(self.device)
            reward_tensor = torch.FloatTensor(reward_batch).to(self.device)
            next_obs_tensor = torch.FloatTensor(next_obs_batch).to(self.device)
            done_tensor = torch.BoolTensor(done_batch).to(self.device)
            
            # Compute target Q values
            with torch.no_grad():
                next_q_values = self.target_network(next_obs_tensor)[0]
                target_q_values = reward_tensor + (1 - done_tensor.float()) * self.gamma * next_q_values
            
            # Compute current Q values
            current_q_values = self.q_network(obs_tensor)[0]
            
            # Compute loss
            loss = nn.MSELoss()(current_q_values, target_q_values.unsqueeze(1))
            
            # Optimize
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
    
    def sample_batch(self, batch_size):
        """
        Sample a batch from replay buffer
        """
        indices = np.random.choice(len(self.replay_buffer), batch_size, replace=False)
        batch = [self.replay_buffer[i] for i in indices]
        
        obs_batch = np.array([exp[0] for exp in batch])
        action_batch = np.array([exp[1] for exp in batch])
        reward_batch = np.array([exp[2] for exp in batch])
        next_obs_batch = np.array([exp[3] for exp in batch])
        done_batch = np.array([exp[4] for exp in batch])
        
        return obs_batch, action_batch, reward_batch, next_obs_batch, done_batch
    
    def learn(self, total_timesteps, callback=None, log_interval=4, tb_log_name=None, reset_num_timesteps=True):
        """
        Main learning loop
        """
        obs = self.env.reset()
        episode_reward = 0
        episode_timesteps = 0
        
        for t in range(int(total_timesteps)):
            # Get action from policy
            with torch.no_grad():
                action = self.q_network(torch.FloatTensor(obs).unsqueeze(0))[0].numpy()[0]
                
            # Take action in environment
            new_obs, reward, done, info = self.env.step(action)
            
            # Store experience in replay buffer
            self.replay_buffer.append((obs, action, reward, new_obs, done))
            if len(self.replay_buffer) > self.buffer_size:
                self.replay_buffer.pop(0)
            
            obs = new_obs
            episode_reward += reward
            episode_timesteps += 1
            
            # Train the model
            if t % self.train_freq == 0:
                self.train(self.gradient_steps, self.batch_size)
            
            # Update target network
            if t % 100 == 0:
                self.target_network.load_state_dict(self.q_network.state_dict())
            
            # Reset environment if episode is done
            if done:
                obs = self.env.reset()
                if self.verbose >= 1 and t % log_interval == 0:
                    print(f"Episode Reward: {episode_reward}, Timestep: {t}")
                episode_reward = 0
                episode_timesteps = 0
        
        return self

    def predict(self, observation, state=None, mask=None, deterministic=True):
        """
        Predict action for given observation
        """
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(observation).unsqueeze(0)
            action = self.q_network(obs_tensor)[0].numpy()[0]
            
            if deterministic:
                return action, state
            else:
                # Add some noise for exploration
                noise = np.random.normal(0, 0.1, action.shape)
                return np.clip(action + noise, -1, 1), state

    def save(self, path: str) -> None:
        """Save the model"""
        torch.save({
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)

    @classmethod
    def load(cls, path: str, env=None, **kwargs):
        """Load the model"""
        checkpoint = torch.load(path)
        
        # We need to recreate the model with the proper parameters
        # This is a simplified example - in practice you'd need to reconstruct properly
        model = cls(env=env, **kwargs)
        model.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        model.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        model.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        return model
```

## Step 2: Update Configuration

Add your algorithm parameters to the config file:

```python
# In /workspace/finrl/config.py, add:
SIMPLERL_PARAMS = {
    "learning_rate": 7e-4,
    "batch_size": 64,
    "buffer_size": 100000,
    "tau": 0.005,
    "gamma": 0.99,
    "train_freq": 1,
    "gradient_steps": 1,
}
```

## Step 3: Register Your Algorithm

Update the main models.py file to include your algorithm:

```python
# In /workspace/finrl/agents/stablebaselines3/models.py, add to MODELS dict:
from finrl.agents.custom_rl.models import SimpleRLAgent

MODELS = {
    "a2c": A2C, 
    "ddpg": DDPG, 
    "td3": TD3, 
    "sac": SAC, 
    "ppo": PPO,
    "simple_rl": SimpleRLAgent  # Add your custom algorithm
}
```

## Step 4: Test Your Algorithm

Here's a simple script to test your new algorithm:

```python
# test_simple_rl.py
from finrl import config
from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv
from finrl.train import train
from finrl.config_tickers import DOW_30_TICKER

# Test your new algorithm
train(
    start_date='2014-01-06',
    end_date='2018-01-01', 
    ticker_list=DOW_30_TICKER[:3],  # Use first 3 stocks for quick test
    data_source="yahoofinance",
    time_interval="1D",
    technical_indicator_list=config.INDICATORS,
    drl_lib="stable_baselines3",  # Use stable_baselines3 wrapper
    env=StockTradingEnv,
    model_name="simple_rl",  # Your custom algorithm name
    cwd="./test_simple_rl",
    agent_params=config.SIMPLERL_PARAMS,
    total_timesteps=5000  # Small number for testing
)
```

## Key Points for Integration

1. **Follow the Interface**: Your custom algorithm should follow the same interface as existing algorithms in Stable-Baselines3 or ElegantRL.

2. **Environment Compatibility**: Make sure your algorithm works with the FinRL environments which have specific observation and action spaces.

3. **Configuration**: Add your algorithm parameters to the config file for easy tuning.

4. **Integration with Train Pipeline**: The train function in `/workspace/finrl/train.py` handles the data preparation and environment setup, so your algorithm just needs to work with the prepared environment.

5. **Testing**: Always test with a small number of timesteps first to ensure everything works correctly.

This example provides a basic template for integrating a custom RL algorithm into the FinRL framework. For a production-ready implementation, you would need to add proper error handling, more sophisticated training logic, and ensure compatibility with all FinRL features.