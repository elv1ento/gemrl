import logging
import time
from gemrl.data.downloader import DataDownloader
from gemrl.connector.historical_connector import HistoricalConnector
from gemrl.env.trading_env import TradingEnv
from gemrl.utils.metrics_logger import MetricsLogger
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    # 1. Download Data
    downloader = DataDownloader()
    logger.info("Downloading data...")
    # Download Jan 2024 data for CAKEUSDT
    csv_path = downloader.download_monthly_data("CAKEUSDT", 2024, 1, "aggTrades")
    
    if not csv_path:
        logger.error("Failed to download data.")
        return

    logger.info("Loading data...")
    df = downloader.load_data(csv_path)
    # Use a subset for quick testing (first 100k rows)
    df = df.iloc[:100000]
    logger.info(f"Loaded {len(df)} trades.")

    # 2. Initialize Historical Connector
    connector = HistoricalConnector(df)
    connector.start()

    # 3. Initialize Metrics Logger
    logger.info("Initializing Metrics Logger...")
    metrics_logger = MetricsLogger(log_dir="logs/backtest_metrics", verbose=True)

    # 4. Initialize Environment
    # Note: We need to subclass TradingEnv or modify it to call connector.step()
    # because HistoricalConnector is passive (driven by step), unlike WebSocket which is active.
    # However, for simplicity, we can make the Env drive the connector if it detects it's historical.

    # Let's wrap the env to drive the connector
    class BacktestTradingEnv(TradingEnv):
        def step(self, action):
            # Advance simulation time by step_interval (e.g. 100ms)
            self.connector.step(duration_ms=int(self.step_interval * 1000))
            return super().step(action)

    env = BacktestTradingEnv(
        connector=connector,
        max_steps=len(df),
        step_interval=0.1,
        real_time=False,
        metrics_logger=metrics_logger
    )
    
    # Wrap
    env = DummyVecEnv([lambda: env])
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.)

    # 4. Initialize Agent
    logger.info("Initializing PPO Agent...")
    model = PPO(
        "MlpPolicy", 
        env, 
        verbose=1, 
        tensorboard_log="./logs/backtest/",
        ent_coef=0.01,
        learning_rate=0.0003,
        n_steps=2048,
        batch_size=64
    )

    # 6. Run Backtest
    logger.info("Starting Backtest...")
    start_time = time.time()

    # We train on the data
    model.learn(total_timesteps=100000)

    end_time = time.time()
    duration = end_time - start_time
    logger.info(f"Backtest finished in {duration:.2f}s")

    model.save("ppo_gemrl_backtest")
    logger.info("Model saved.")

    # 7. Save Metrics
    logger.info("Saving metrics...")
    metrics_logger.save_step_metrics()

    # Print final statistics
    stats = metrics_logger.get_statistics()
    logger.info("\n" + "="*80)
    logger.info("BACKTEST SUMMARY")
    logger.info("-"*80)
    logger.info(f"Total Steps:     {stats.get('total_steps', 0)}")
    logger.info(f"Episodes:        {stats.get('episodes', 0)}")
    logger.info(f"Final Balance:   ${stats.get('final_balance', 0):.2f}")
    logger.info(f"Total Reward:    {stats.get('total_reward', 0):.4f}")
    logger.info(f"Avg Reward:      {stats.get('avg_reward', 0):.4f}")
    logger.info(f"Total Trades:    {stats.get('total_trades', 0)}")
    logger.info(f"Win Rate:        {stats.get('win_rate', 0):.2f}%")
    logger.info("="*80)

if __name__ == "__main__":
    main()
