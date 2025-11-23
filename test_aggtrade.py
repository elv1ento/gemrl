import time
import logging
from gemrl.connector.simple_connector import SimpleBinanceConnector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    symbol = "CAKEUSDT"
    connector = SimpleBinanceConnector(symbol=symbol)
    connector.start()
    
    try:
        for i in range(10):
            time.sleep(1)
            trades = connector.trade_buffer.get_recent_trades(window_ms=2000)
            logger.info(f"Recent Trades (2s): {len(trades)}")
            if trades:
                logger.info(f"Latest Trade: {trades[-1]}")
    except KeyboardInterrupt:
        pass
    finally:
        connector.stop()

if __name__ == "__main__":
    main()
