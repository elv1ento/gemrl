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
    
    # Configuration for Battle Test
    DURATION_HOURS = 6
    STEP_INTERVAL = 0.1 # 10 Hz
    TOTAL_SECONDS = DURATION_HOURS * 3600
    TOTAL_STEPS = int(TOTAL_SECONDS / STEP_INTERVAL)
    
    logger.info(f"Starting {DURATION_HOURS}-hour Battle Test.")
    logger.info(f"Step Interval: {STEP_INTERVAL}s, Total Steps: {TOTAL_STEPS}")

    # Initialize Connector
    logger.info("Initializing Binance Connector for CAKEUSDT...")
    connector = BinanceConnector(symbol="CAKEUSDT")
    connector.start()
    
    try:
        # Wait for data
        logger.info("Waiting for Order Book data...")
        while not connector.orderbook.ready:
            time.sleep(1)
        logger.info("Order Book ready!")
        
        # Initialize Environment
        env = TradingEnv(connector=connector, max_steps=TOTAL_STEPS, step_interval=STEP_INTERVAL)
        
        # Initialize Agent
        logger.info("Initializing PPO Agent...")
        model = PPO("MlpPolicy", env, verbose=1, tensorboard_log="./logs/battle_test/")
        
        # Train
        logger.info("Starting Training Loop (Real-time)...")
        model.learn(total_timesteps=TOTAL_STEPS)
        
        # Save Model
        model.save("ppo_gemrl_battle_test")
        logger.info("Model saved.")
        
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
        model.save("ppo_gemrl_interrupted")
    except Exception as e:
        logger.error(f"An error occurred: {e}")
        model.save("ppo_gemrl_error")
    finally:
        connector.stop()
        logger.info("Connector stopped.")

if __name__ == "__main__":
    main()
