import numpy as np
from collections import deque, defaultdict
from typing import Dict, List, Tuple, Optional
import threading
from ..core.orderbook import OrderBook

class MicrostructureAnalyzer:
    def __init__(self):
        self.lock = threading.Lock()
        
        # Buffers for Spoofing Detection (Window: 1000ms)
        self.window_ms = 1000
        
        # Spoofing: Track cancellations per price level
        # (timestamp, price, qty_delta)
        self.bid_cancellations = deque() 
        self.ask_cancellations = deque()
        
        # Iceberg: Track replenishment per price level
        # Price -> {'replenish_count': int, 'total_volume': float, 'last_qty': float}
        self.bid_levels = defaultdict(lambda: {'replenish_count': 0, 'total_volume': 0.0, 'last_qty': 0.0})
        self.ask_levels = defaultdict(lambda: {'replenish_count': 0, 'total_volume': 0.0, 'last_qty': 0.0})
        
        # Trades for correlation
        self.trades = deque() # (timestamp, price, qty, is_buyer_maker)
        
    def on_depth_update(self, update: Dict, current_book: OrderBook):
        """
        Process depth update to detect cancellations and icebergs.
        MUST be called BEFORE the update is applied to the OrderBook.
        """
        with self.lock:
            ts = update['E']
            
            # Analyze Bids
            for p_str, q_str in update['b']:
                p = float(p_str)
                new_q = float(q_str)
                old_q = current_book.bids.get(p, 0.0)
                
                # Spoofing: Large reduction without trade (approximate check later)
                if new_q < old_q:
                    reduction = old_q - new_q
                    self.bid_cancellations.append((ts, p, reduction))
                
                # Iceberg: Replenishment (Increase after being hit)
                # Ideally we check if it was hit recently. For now, simple replenishment count.
                if new_q > old_q and old_q > 0:
                    self.bid_levels[p]['replenish_count'] += 1
                    self.bid_levels[p]['total_volume'] += (new_q - old_q)
                
                self.bid_levels[p]['last_qty'] = new_q

            # Analyze Asks
            for p_str, q_str in update['a']:
                p = float(p_str)
                new_q = float(q_str)
                old_q = current_book.asks.get(p, 0.0)
                
                if new_q < old_q:
                    reduction = old_q - new_q
                    self.ask_cancellations.append((ts, p, reduction))
                    
                if new_q > old_q and old_q > 0:
                    self.ask_levels[p]['replenish_count'] += 1
                    self.ask_levels[p]['total_volume'] += (new_q - old_q)
                    
                self.ask_levels[p]['last_qty'] = new_q
                    
            self._cleanup(ts)

    def on_trade(self, trade: Dict):
        """
        Process trade to track volume.
        """
        with self.lock:
            ts = trade['T']
            price = float(trade['p'])
            qty = float(trade['q'])
            is_buyer_maker = trade['m']
            
            self.trades.append((ts, price, qty, is_buyer_maker))
            self._cleanup(ts)

    def _cleanup(self, current_ts: int):
        cutoff = current_ts - self.window_ms
        
        while self.bid_cancellations and self.bid_cancellations[0][0] < cutoff:
            self.bid_cancellations.popleft()
        while self.ask_cancellations and self.ask_cancellations[0][0] < cutoff:
            self.ask_cancellations.popleft()
        while self.trades and self.trades[0][0] < cutoff:
            self.trades.popleft()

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
            
            # 3. Spoofing Indicator (Price-Specific)
            # We check if cancellations happened at the SAME price as trades or not.
            # Actually, Spoofing is cancellation WITHOUT trade.
            # So we sum cancellations at prices that had NO trades in the window.
            
            traded_prices = set(t[1] for t in self.trades)
            
            bid_spoof_vol = sum(c[2] for c in self.bid_cancellations if c[1] not in traded_prices)
            ask_spoof_vol = sum(c[2] for c in self.ask_cancellations if c[1] not in traded_prices)
            
            # Normalize by total volume
            spoofing_score = (bid_spoof_vol + ask_spoof_vol) / (total_vol + 1e-5)
            spoofing_score = np.log1p(spoofing_score) # Log scale
            
            # 4. Iceberg Indicator (Replenishment Count at BBO)
            # Get current BBO
            best_bid = bids[0][0] if len(bids) > 0 else 0
            best_ask = asks[0][0] if len(asks) > 0 else 0
            
            bid_iceberg = self.bid_levels[best_bid]['replenish_count']
            ask_iceberg = self.ask_levels[best_ask]['replenish_count']
            
            iceberg_score = float(bid_iceberg + ask_iceberg)
            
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
