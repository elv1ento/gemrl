import os
import requests
import zipfile
import io
import pandas as pd
import logging
from typing import Optional

logger = logging.getLogger(__name__)

class DataDownloader:
    BASE_URL = "https://data.binance.vision/data/spot/monthly"
    
    def __init__(self, data_dir: str = "gemrl/data"):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        
    def download_monthly_data(self, symbol: str, year: int, month: int, data_type: str = "aggTrades") -> Optional[str]:
        """
        Download monthly data from Binance Vision.
        data_type: 'aggTrades' or 'klines'
        Returns path to the extracted CSV file.
        """
        symbol = symbol.upper()
        month_str = f"{month:02d}"
        filename = f"{symbol}-{data_type}-{year}-{month_str}"
        zip_filename = f"{filename}.zip"
        csv_filename = f"{filename}.csv"
        
        local_csv_path = os.path.join(self.data_dir, csv_filename)
        
        if os.path.exists(local_csv_path):
            logger.info(f"Data already exists: {local_csv_path}")
            return local_csv_path
            
        url = f"{self.BASE_URL}/{data_type}/{symbol}/{zip_filename}"
        logger.info(f"Downloading {url}...")
        
        try:
            response = requests.get(url)
            if response.status_code == 200:
                with zipfile.ZipFile(io.BytesIO(response.content)) as z:
                    z.extractall(self.data_dir)
                logger.info(f"Downloaded and extracted to {local_csv_path}")
                return local_csv_path
            else:
                logger.error(f"Failed to download {url}. Status: {response.status_code}")
                return None
        except Exception as e:
            logger.error(f"Error downloading data: {e}")
            return None

    def load_data(self, csv_path: str, data_type: str = "aggTrades") -> pd.DataFrame:
        """
        Load CSV data into DataFrame with correct column names.
        """
        if data_type == "aggTrades":
            # Binance AggTrades headers: 
            # agg_trade_id, price, quantity, first_trade_id, last_trade_id, transact_time, is_buyer_maker, was_best_price_match
            headers = ['agg_trade_id', 'price', 'qty', 'first_trade_id', 'last_trade_id', 'transact_time', 'is_buyer_maker', 'was_best_price_match']
        elif data_type == "depthUpdate":
            # Binance Depth Update headers (variable, usually: event_time, trans_time, first_update_id, final_update_id, bids..., asks...)
            # Actually, Binance Vision CSVs for depthUpdate are usually:
            # event_time, transaction_time, first_update_id, final_update_id, symbol, bids, asks
            # But the format can be tricky (JSON inside CSV or specific columns).
            # Let's assume standard format: event_time, trans_time, first_u, final_u, bids, asks (as strings)
            # We might need to inspect the file first.
            headers = None # Let pandas infer or use default
            
        df = pd.read_csv(csv_path, names=headers)
        return df

if __name__ == "__main__":
    # Test
    logging.basicConfig(level=logging.INFO)
    downloader = DataDownloader()
    # Download 1 month of CAKEUSDT trades
    csv_path = downloader.download_monthly_data("CAKEUSDT", 2024, 1, "aggTrades")
    if csv_path:
        df = downloader.load_data(csv_path)
        print(df.head())
