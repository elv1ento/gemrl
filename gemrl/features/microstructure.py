import numpy as np
from collections import deque
from typing import Dict, List, Tuple, Optional
import time
import threading
from ..core.orderbook import OrderBook

class MicrostructureAnalyzer:
    def __init__(self):
        self.lock = threading.Lock()
        
        # Buffers for Spoofing Detection (Window: 1000ms)
        self.window_ns = 1_000_000_000 # 1 second in nanoseconds (if using ns timestamps) or ms
        # Binance timestamps are ms.
        self.window_ms = 1000
        
        # Stores (timestamp, qty)
        self.bid_reductions = deque() 
        self.ask_reductions = deque()
        
        # Stores (timestamp, qty)
        self.bid_trades = deque() # Sells hitting bids
        self.ask_trades = deque() # Buys hitting asks
        
    def on_depth_update(self, update: Dict, current_book: OrderBook):
        """
        Process depth update to detect cancellations.
        MUST be called BEFORE the update is applied to the OrderBook.
        """
        with self.lock:
            ts = update['E']
            
            # We only care about updates near the BBO to save time/noise
            # Get current BBO
            best_bid = max(current_book.bids.keys()) if current_book.bids else 0
            best_ask = min(current_book.asks.keys()) if current_book.asks else float('inf')
            
            # Threshold: 0.1% from BBO
            bid_threshold = best_bid * 0.999
            ask_threshold = best_ask * 1.001
            
            # Analyze Bids
            for p_str, q_str in update['b']:
                p = float(p_str)
                if p < bid_threshold: continue
                
                new_q = float(q_str)
                old_q = current_book.bids.get(p, 0.0)
                
                if new_q < old_q:
                    reduction = old_q - new_q
                    self.bid_reductions.append((ts, reduction))

            # Analyze Asks
            for p_str, q_str in update['a']:
                p = float(p_str)
                if p > ask_threshold: continue
                
                new_q = float(q_str)
                old_q = current_book.asks.get(p, 0.0)
                
                if new_q < old_q:
                    reduction = old_q - new_q
                    self.ask_reductions.append((ts, reduction))
                    
            self._cleanup(ts)

    def on_trade(self, trade: Dict):
        """
        Process trade to track volume.
        """
        with self.lock:
            ts = trade['T']
            qty = float(trade['q'])
            is_buyer_maker = trade['m']
            
            if is_buyer_maker:
                # Buyer is maker -> Seller is taker -> Hits Bid
                self.bid_trades.append((ts, qty))
            else:
                # Buyer is taker -> Hits Ask
                self.ask_trades.append((ts, qty))
                
            self._cleanup(ts)

    def _cleanup(self, current_ts: int):
        cutoff = current_ts - self.window_ms
        
        while self.bid_reductions and self.bid_reductions[0][0] < cutoff:
            self.bid_reductions.popleft()
        while self.ask_reductions and self.ask_reductions[0][0] < cutoff:
            self.ask_reductions.popleft()
        while self.bid_trades and self.bid_trades[0][0] < cutoff:
            self.bid_trades.popleft()
        while self.ask_trades and self.ask_trades[0][0] < cutoff:
            self.ask_trades.popleft()

    def calculate_features(self, orderbook: OrderBook, trade_buffer_list: List[Dict]) -> np.ndarray:
        """
        Compute the full feature vector.
        """
        with self.lock:
            # 1. Order Flow Imbalance (OFI)
            buy_vol = sum(t['qty'] for t in trade_buffer_list if not t['is_buyer_maker'])
            sell_vol = sum(t['qty'] for t in trade_buffer_list if t['is_buyer_maker'])
            total_vol = buy_vol + sell_vol
            ofi = (buy_vol - sell_vol) / total_vol if total_vol > 0 else 0.0
            
            # 2. Liquidity Density (Gini)
            bids, asks = orderbook.get_snapshot(50)
            bid_gini = self._gini(bids[:, 1]) if len(bids) > 0 else 0.0
            ask_gini = self._gini(asks[:, 1]) if len(asks) > 0 else 0.0
            
            # 3. Spoofing Indicator
            # Cancelled Vol = Reduction - Trade Vol
            total_bid_reduction = sum(x[1] for x in self.bid_reductions)
            total_ask_reduction = sum(x[1] for x in self.ask_reductions)
            
            total_bid_trade = sum(x[1] for x in self.bid_trades)
            total_ask_trade = sum(x[1] for x in self.ask_trades)
            
            bid_cancel = max(0, total_bid_reduction - total_bid_trade)
            ask_cancel = max(0, total_ask_reduction - total_ask_trade)
            
            # Ratio of Cancelled / (Traded + Cancelled)
            # If lots of cancels and no trades -> 1.0 (High Spoofing)
            # If all reductions are trades -> 0.0 (No Spoofing)
            
            bid_spoof = bid_cancel / (bid_cancel + total_bid_trade + 1e-5)
            ask_spoof = ask_cancel / (ask_cancel + total_ask_trade + 1e-5)
            
            spoofing_score = (bid_spoof + ask_spoof) / 2.0
            
            # 4. Iceberg Indicator (Placeholder for now, or simple volume/price impact)
            # We can use the ratio of Trade Vol / Price Change from the buffer
            price_change = 0.0
            if len(trade_buffer_list) > 1:
                price_change = abs(trade_buffer_list[-1]['price'] - trade_buffer_list[0]['price'])
            
            absorption = total_vol / (price_change + 1e-8)
            iceberg_score = np.log1p(absorption) if total_vol > 0 else 0.0
            
            return np.array([ofi, bid_gini, ask_gini, spoofing_score, iceberg_score], dtype=np.float32)

    def _gini(self, array):
        if len(array) == 0: return 0.0
        array = array.flatten()
        if np.amin(array) < 0: array -= np.amin(array)
        array += 1e-7
        array = np.sort(array)
        index = np.arange(1, array.shape[0] + 1)
        n = array.shape[0]
        return ((np.sum((2 * index - n  - 1) * array)) / (n * np.sum(array)))
