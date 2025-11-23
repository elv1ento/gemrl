import logging
import pandas as pd
import time
import threading
import heapq
import json
from typing import Optional, Dict, List, Iterator
from ..core.orderbook import OrderBook
from ..core.trade_buffer import TradeBuffer

logger = logging.getLogger(__name__)

class HistoricalConnector:
    def __init__(self, trades_df: pd.DataFrame, depth_df: Optional[pd.DataFrame] = None):
        self.trades_df = trades_df
        self.depth_df = depth_df
        self.orderbook = OrderBook("BACKTEST")
        self.trade_buffer = TradeBuffer(maxlen=5000)
        self.analyzer = None
        
        self.running = False
        self.done = False
        
        # Prepare Event Stream
        self.event_stream = self._merge_streams()
        self.next_event = None
        self._advance_event()
        
        # Mock initial snapshot (use first trade price)
        if not self.trades_df.empty:
            initial_price = self.trades_df.iloc[0]['price']
            self._mock_snapshot(initial_price)

    def _merge_streams(self) -> Iterator[Dict]:
        """
        Merge trades and depth updates into a single chronological stream.
        Yields event dicts.
        """
        # Create iterators
        trade_iter = self.trades_df.sort_values('transact_time').iterrows()
        depth_iter = iter([])
        if self.depth_df is not None and not self.depth_df.empty:
            depth_iter = self.depth_df.sort_values(0).iterrows() # Assuming col 0 is timestamp
            
        # We use a heap to merge sort
        # Heap elements: (timestamp, event_type, event_data)
        heap = []
        
        # Helper to push next item from iterator
        def push_next(it, type_str):
            try:
                idx, row = next(it)
                ts = row['transact_time'] if type_str == 'trade' else row[0] # Adjust column index for depth
                heapq.heappush(heap, (ts, type_str, row))
            except StopIteration:
                pass

        push_next(trade_iter, 'trade')
        # push_next(depth_iter, 'depth') # Uncomment when depth format is confirmed
        
        while heap:
            ts, type_str, row = heapq.heappop(heap)
            
            if type_str == 'trade':
                yield self._create_trade_event(row)
                push_next(trade_iter, 'trade')
            elif type_str == 'depth':
                yield self._create_depth_event(row)
                push_next(depth_iter, 'depth')

    def _create_trade_event(self, row) -> Dict:
        return {
            "e": "aggTrade",
            "E": int(row['transact_time']),
            "s": "BACKTEST",
            "a": row['agg_trade_id'],
            "p": str(row['price']),
            "q": str(row['qty']),
            "f": row['first_trade_id'],
            "l": row['last_trade_id'],
            "T": int(row['transact_time']),
            "m": row['is_buyer_maker']
        }

    def _create_depth_event(self, row) -> Dict:
        # Placeholder for depth event creation
        # Need to parse bids/asks from row
        return {}

    def _advance_event(self):
        try:
            self.next_event = next(self.event_stream)
        except StopIteration:
            self.next_event = None

    def set_analyzer(self, analyzer):
        self.analyzer = analyzer

    def start(self):
        self.running = True
        self.orderbook.ready = True
        logger.info("HistoricalConnector started.")

    def stop(self):
        self.running = False

    def step(self, duration_ms: int = 100):
        """
        Advance the simulation by duration_ms.
        Process all events within the next time window.
        """
        if not self.running or self.next_event is None:
            self.done = True
            return

        # Determine window end time based on the current event's time
        # We use the event time itself to drive the clock
        current_time = self.next_event['E']
        end_time = current_time + duration_ms
        
        while self.next_event and self.next_event['E'] <= end_time:
            event = self.next_event
            
            if event['e'] == 'aggTrade':
                if self.analyzer:
                    self.analyzer.on_trade(event)
                    # Simulate depth if we don't have real depth
                    if self.depth_df is None:
                        self._simulate_depth_update(float(event['p']), event['E'])
                self.trade_buffer.add_trade(event)
                
            elif event['e'] == 'depthUpdate':
                if self.analyzer:
                    self.analyzer.on_depth_update(event, self.orderbook)
                self.orderbook.apply_update(event)
                
            self._advance_event()
            
        if self.next_event is None:
            self.done = True

    def _mock_snapshot(self, price: float):
        bids = [[str(price * (1 - 0.0001 * i)), "10.0"] for i in range(1, 21)]
        asks = [[str(price * (1 + 0.0001 * i)), "10.0"] for i in range(1, 21)]
        snapshot = {"lastUpdateId": 0, "bids": bids, "asks": asks}
        self.orderbook.apply_snapshot(snapshot)

    def _simulate_depth_update(self, price: float, ts: int):
        best_bid = price - 0.01
        best_ask = price + 0.01
        update = {
            "e": "depthUpdate",
            "E": ts,
            "s": "BACKTEST",
            "U": 0, "u": 0,
            "b": [[str(best_bid), "10.0"]],
            "a": [[str(best_ask), "10.0"]]
        }
        if self.analyzer:
            self.analyzer.on_depth_update(update, self.orderbook)
        self.orderbook.apply_update(update)
