import time
import logging
from gemrl.connector.binance_client import BinanceConnector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    symbol = "CAKEUSDT"
    connector = BinanceConnector(symbol=symbol)
    connector.start()
    
    try:
        for i in range(20):
            time.sleep(1)
            if connector.orderbook.ready:
                bids, asks = connector.orderbook.get_snapshot(1)
                logger.info(f"Top Bid: {bids[0]}, Top Ask: {asks[0]}")
            else:
                logger.info("Waiting for order book...")
    except KeyboardInterrupt:
        pass
    finally:
        connector.stop()

if __name__ == "__main__":
    main()
