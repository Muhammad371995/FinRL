#!/usr/bin/env python3
"""
Simple script to demonstrate how to use FinRL and get started with your own RL ideas.
This script runs a basic example to verify the setup and demonstrate the core concepts.
"""

import sys
import os

# Add the workspace to Python path
sys.path.insert(0, '/workspace')

def main():
    print("Welcome to FinRL - Financial Reinforcement Learning Framework!")
    print("="*60)
    
    print("\n1. Repository Overview:")
    print("   FinRL is a comprehensive framework for financial reinforcement learning")
    print("   with three main components:")
    print("   - Market Environments (meta/)")
    print("   - DRL Agents (agents/) - supporting Stable-Baselines3, ElegantRL, RLlib")
    print("   - Applications (applications/) - real-world financial tasks")
    
    print("\n2. Key Files and Directories:")
    print("   - finrl/train.py: Main training pipeline")
    print("   - finrl/config.py: Hyperparameters and settings")
    print("   - finrl/agents/: DRL algorithm implementations")
    print("   - examples/: Tutorial notebooks")
    
    print("\n3. How to Start with Your RL Ideas:")
    print("   - Option A: Extend existing agents in finrl/agents/")
    print("   - Option B: Create a new agent class following existing patterns")
    print("   - Option C: Modify environments in finrl/meta/")
    print("   - Option D: Add new features to data processing pipeline")
    
    print("\n4. Basic Example - Training a PPO agent:")
    print("   The following demonstrates a minimal training example...")
    
    try:
        from finrl import config
        from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv
        from finrl.config_tickers import DOW_30_TICKER
        
        print(f"   ✓ Successfully imported FinRL components")
        print(f"   ✓ Using {len(DOW_30_TICKER)} stocks from DOW_30")
        print(f"   ✓ Technical indicators: {config.INDICATORS}")
        
    except ImportError as e:
        print(f"   ✗ Error importing FinRL: {e}")
        print("   Make sure you have installed the required dependencies.")
        return
    
    print("\n5. Next Steps:")
    print("   - Review the GETTING_STARTED_RL_GUIDE.md for detailed instructions")
    print("   - Look at examples in /workspace/examples/ for practical usage")
    print("   - Consider starting with modifying existing algorithms")
    print("   - Create your custom agent following the patterns in finrl/agents/")
    print("   - Test with small datasets first to validate your approach")
    
    print("\n6. Resources:")
    print("   - Documentation: https://finrl.readthedocs.io/")
    print("   - GitHub: https://github.com/AI4Finance-Foundation/FinRL")
    print("   - Paper: 'FinRL: Deep reinforcement learning framework to automate trading in quantitative finance'")
    
    print("\n" + "="*60)
    print("You're now ready to start implementing your RL ideas with FinRL!")
    print("Check out the documentation files we've created for more details.")

if __name__ == "__main__":
    main()