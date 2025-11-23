import logging
import pandas as pd
import time
import threading
from typing import Optional, Dict
from ..core.orderbook import OrderBook
from ..core.trade_buffer import TradeBuffer

logger = logging.getLogger(__name__)

class HistoricalConnector:
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.orderbook = OrderBook("BACKTEST")
        self.trade_buffer = TradeBuffer(maxlen=5000)
        self.analyzer = None
        
        # Simulation state
        self.current_idx = 0
        self.running = False
        self.done = False
        
        # Pre-process data if needed (sort by time)
        self.df = self.df.sort_values('transact_time').reset_index(drop=True)
        self.total_rows = len(self.df)
        
        # Mock initial snapshot (use first trade price)
        if self.total_rows > 0:
            initial_price = self.df.iloc[0]['price']
            self._mock_snapshot(initial_price)
            
    def set_analyzer(self, analyzer):
        self.analyzer = analyzer

    def start(self):
        self.running = True
        self.orderbook.ready = True # Ready immediately
        logger.info(f"HistoricalConnector started with {self.total_rows} trades.")

    def stop(self):
        self.running = False

    def step(self, duration_ms: int = 100):
        """
        Advance the simulation by duration_ms.
        Process all trades within the next time window.
        """
        if not self.running or self.current_idx >= self.total_rows:
            self.done = True
            return

        start_time = self.df.iloc[self.current_idx]['transact_time']
        end_time = start_time + duration_ms
        
        # Process trades in this window
        while self.current_idx < self.total_rows:
            row = self.df.iloc[self.current_idx]
            ts = row['transact_time']
            
            if ts > end_time:
                break
                
            # Create trade event dict (mimic Binance WS format)
            trade_event = {
                "e": "aggTrade",
                "E": ts,
                "s": "BACKTEST",
                "a": row['agg_trade_id'],
                "p": str(row['price']),
                "q": str(row['qty']),
                "f": row['first_trade_id'],
                "l": row['last_trade_id'],
                "T": ts,
                "m": row['is_buyer_maker']
            }
            
            # Update components
            if self.analyzer:
                self.analyzer.on_trade(trade_event)
                # Note: We don't have depth updates in aggTrades CSV.
                # For a simple backtest, we can simulate depth updates or just skip.
                # Ideally, we need depth data too. For now, we assume static depth 
                # or simple price-following depth.
                self._simulate_depth_update(row['price'], ts)
                
            self.trade_buffer.add_trade(trade_event)
            self.current_idx += 1
            
        if self.current_idx >= self.total_rows:
            self.done = True

    def _mock_snapshot(self, price: float):
        """
        Create a fake orderbook around the price.
        """
        bids = [[str(price * (1 - 0.0001 * i)), "10.0"] for i in range(1, 21)]
        asks = [[str(price * (1 + 0.0001 * i)), "10.0"] for i in range(1, 21)]
        
        snapshot = {
            "lastUpdateId": 0,
            "bids": bids,
            "asks": asks
        }
        self.orderbook.apply_snapshot(snapshot)

    def _simulate_depth_update(self, price: float, ts: int):
        """
        Simulate a depth update to keep the orderbook centered on the price.
        This is a HACK because we only have trade data.
        """
        # Simple logic: Move bids/asks to follow price
        # We construct a fake depth update
        
        # New BBO
        best_bid = price - 0.01
        best_ask = price + 0.01
        
        update = {
            "e": "depthUpdate",
            "E": ts,
            "s": "BACKTEST",
            "U": 0,
            "u": 0,
            "b": [[str(best_bid), "10.0"]],
            "a": [[str(best_ask), "10.0"]]
        }
        
        if self.analyzer:
            self.analyzer.on_depth_update(update, self.orderbook)
        self.orderbook.apply_update(update)
