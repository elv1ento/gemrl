import numpy as np
from collections import deque
from typing import Dict, List, Tuple, Optional
import time
import threading
from ..core.orderbook import OrderBook

class MicrostructureAnalyzer:
    def __init__(self):
        self.lock = threading.Lock()
        
        # Spoofing State
        self.cancel_vol_bid = deque(maxlen=1000) # (timestamp, qty)
        self.cancel_vol_ask = deque(maxlen=1000)
        self.trade_vol = deque(maxlen=1000)      # (timestamp, qty)
        
        # Iceberg State
        self.pending_trade_impact = {} # Price -> Expected Drop
        self.iceberg_detections = deque(maxlen=1000) # (timestamp, qty)
        
        # Snapshots for delta calculation
        self.prev_bids = {}
        self.prev_asks = {}
        
    def on_depth_update(self, update: Dict, current_book: OrderBook):
        """
        Process depth update to detect cancellations and icebergs.
        """
        with self.lock:
            ts = update['E']
            
            # 1. Spoofing Detection (Cancellation at BBO)
            # We need to know if BBO qty decreased without a trade
            # This is hard to do perfectly without strict sequencing, but we approximate.
            
            # Get current BBO from book (this is AFTER update applied if called after, 
            # so we really need the diff. But let's assume we track deltas).
            
            # Actually, the update contains the explicit changes.
            # update['b'] = [[price, qty], ...]
            
            for price_str, qty_str in update['b']:
                price = float(price_str)
                qty = float(qty_str)
                
                # Check if this price was at BBO
                # For simplicity, we just track large cancellations near the top
                # If qty decreases (we don't know previous qty from update alone easily without book state)
                # We rely on the connector to pass us the book state or we maintain a shadow.
                pass

            # REVISED APPROACH:
            # We will calculate metrics based on the OrderBook state *after* update
            # and compare with *previous* state if we had it.
            # Since OrderBook updates in place, we can't easily see the diff unless we tracked it.
            
            # Let's use a simpler heuristic for Spoofing that is robust:
            # Track the ratio of (Updates with Qty Decrease) / (Trades)
            pass

    def on_trade(self, trade: Dict):
        """
        Process trade to track volume and iceberg impact.
        """
        with self.lock:
            ts = trade['T']
            price = float(trade['p'])
            qty = float(trade['q'])
            is_buyer_maker = trade['m']
            
            self.trade_vol.append((ts, qty))
            
            # Iceberg: If a trade happens, we expect depth to drop.
            # We store this expectation.
            if price not in self.pending_trade_impact:
                self.pending_trade_impact[price] = 0.0
            self.pending_trade_impact[price] += qty

    def process_update_event(self, update: Dict, prev_book_snapshot: Tuple[Dict, Dict]):
        """
        Called by Connector *before* applying update to OrderBook? 
        Or we can just look at the update content.
        
        Let's look at the update content.
        """
        with self.lock:
            ts = update['E']
            
            # Analyze Bids
            for p_str, q_str in update['b']:
                p, q = float(p_str), float(q_str)
                # We need previous quantity to know if it decreased
                # This requires the Analyzer to have access to the Book state.
                # This is getting complicated to sync.
                pass

    # --- SIMPLIFIED ROBUST IMPLEMENTATION ---
    # We will use the OrderBook's state to compute static metrics (Density)
    # and use the TradeBuffer + Aggregated stats for dynamic ones.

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
            
            # 3. Spoofing Indicator (Volatility of BBO Qty vs Volume)
            # High volatility of BBO qty with low volume = Spoofing
            # We need BBO history. Since we don't have it stored in this method,
            # we rely on the caller (Env) to potentially track it or we add it to Analyzer state.
            # For now, we'll use a placeholder that we can implement if we track updates.
            spoofing_score = 0.0 
            
            # 4. Iceberg Indicator (Trade Size vs Price Impact)
            # If large trades happen but price doesn't move -> Iceberg/Absorption
            # We can measure "Volume Traded at Best Price" vs "Price Change"
            # Absorption Ratio = Volume / |Price Change|
            price_change = 0.0
            if len(trade_buffer_list) > 1:
                price_change = abs(trade_buffer_list[-1]['price'] - trade_buffer_list[0]['price'])
            
            absorption = total_vol / (price_change + 1e-8)
            # Normalize absorption (log scale)
            iceberg_score = np.log1p(absorption)
            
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
