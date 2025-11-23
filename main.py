import time
import logging
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from gemrl.connector.simple_connector import SimpleBinanceConnector as BinanceConnector
from gemrl.env.trading_env import TradingEnv

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    symbol = "CAKEUSDT"
    
    # Initialize Connector
    logger.info(f"Initializing Binance Connector for {symbol}...")
    connector = BinanceConnector(symbol=symbol)
    connector.start()
    
    # Wait for data to be ready
    logger.info("Waiting for Order Book data...")
    while not connector.orderbook.ready:
        time.sleep(1)
    logger.info("Order Book ready!")
    
    # Initialize Environment
    env = TradingEnv(connector=connector)
    
    # Initialize Agent
    logger.info("Initializing PPO Agent...")
    model = PPO("MlpPolicy", env, verbose=1, learning_rate=0.0003, n_steps=2048)
    
    # Train
    logger.info("Starting Training Loop (Real-time)...")
    try:
        # Train for 10,000 steps (this will take time as it's bound by real-time data/processing)
        model.learn(total_timesteps=20000)
        
        # Save model
        model.save("ppo_cakeusdt_v1")
        logger.info("Model saved.")
        
    except KeyboardInterrupt:
        logger.info("Training interrupted by user.")
    finally:
        connector.stop()
        logger.info("Connector stopped.")

if __name__ == "__main__":
    main()
