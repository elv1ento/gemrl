import time
import logging
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from gemrl.connector.simple_connector import SimpleBinanceConnector as BinanceConnector
from gemrl.env.trading_env import TradingEnv

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    symbol = "CAKEUSDT"
    
    # Configuration for Battle Test 2 (Optimization)
    DURATION_HOURS = 3
    STEP_INTERVAL = 0.1 # 10 Hz
    TOTAL_SECONDS = DURATION_HOURS * 3600
    TOTAL_STEPS = int(TOTAL_SECONDS / STEP_INTERVAL)
    
    # Shorter episodes for better learning
    EPISODE_STEPS = 36000 # 1 hour
    
    logger.info(f"Starting {DURATION_HOURS}-hour Battle Test 2.")
    logger.info(f"Step Interval: {STEP_INTERVAL}s, Total Steps: {TOTAL_STEPS}, Episode Steps: {EPISODE_STEPS}")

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
        env = TradingEnv(connector=connector, max_steps=EPISODE_STEPS, step_interval=STEP_INTERVAL)
        
        # Wrap in VecNormalize for feature scaling
        env = DummyVecEnv([lambda: env])
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.)
        
        # Initialize Agent with tuned hyperparameters
        logger.info("Initializing PPO Agent...")
        model = PPO(
            "MlpPolicy", 
            env, 
            verbose=1, 
            tensorboard_log="./logs/battle_test_2/",
            ent_coef=0.01, # Increased entropy to encourage exploration
            learning_rate=0.0003,
            n_steps=2048,
            batch_size=64
        )
        
        # Train
        logger.info("Starting Training Loop (Real-time)...")
        model.learn(total_timesteps=TOTAL_STEPS)
        
        # Save Model
        model.save("ppo_gemrl_battle_test_2")
        env.save("vec_normalize.pkl") # Save normalization stats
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
