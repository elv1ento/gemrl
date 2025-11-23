import logging
from typing import Dict, List, Tuple, Optional
import numpy as np
import threading

logger = logging.getLogger(__name__)

class OrderBook:
    def __init__(self, symbol: str):
        self.symbol = symbol
        self.bids: Dict[float, float] = {}  # Price -> Quantity
        self.asks: Dict[float, float] = {}  # Price -> Quantity
        self.last_update_id = 0
        self.ready = False
        self.lock = threading.Lock()

    def apply_snapshot(self, snapshot: Dict):
        """
        Apply the initial snapshot from REST API.
        """
        with self.lock:
            self.last_update_id = snapshot['lastUpdateId']
            self.bids = {float(p): float(q) for p, q in snapshot['bids']}
            self.asks = {float(p): float(q) for p, q in snapshot['asks']}
            self.ready = True
        logger.info(f"Snapshot applied for {self.symbol}. LastUpdateId: {self.last_update_id}")

    def apply_update(self, update: Dict):
        """
        Apply a depth update from WebSocket.
        """
        # Binance Futures depth update format
        # u: Final update ID in event
        # U: First update ID in event
        # pu: Final update ID in last event (optional check)
        # b: Bids to be updated [Price, Qty]
        # a: Asks to be updated [Price, Qty]
        
        u = update['u']
        U = update['U']
        pu = update.get('pu')

        # If we haven't applied a snapshot yet, we can't process updates
        if not self.ready:
            return

        # Drop any event where u is < last_update_id
        if u <= self.last_update_id:
            return
        
        # Basic sequence check (can be stricter)
        # For the very first update after snapshot, U <= last_update_id + 1 <= u
        # For subsequent, pu == last_update_id
        
        with self.lock:
            self._update_side(self.bids, update['b'])
            self._update_side(self.asks, update['a'])
            self.last_update_id = u

    def _update_side(self, book_side: Dict[float, float], updates: List[List[str]]):
        for price_str, qty_str in updates:
            price = float(price_str)
            qty = float(qty_str)
            
            if qty == 0.0:
                if price in book_side:
                    del book_side[price]
            else:
                book_side[price] = qty

    def get_snapshot(self, depth: int = 20) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get top N bids and asks as numpy arrays.
        Returns: (bids, asks) where each is shape (N, 2) -> [Price, Qty]
        """
        with self.lock:
            # Sort bids descending, asks ascending
            sorted_bids = sorted(self.bids.items(), key=lambda x: x[0], reverse=True)[:depth]
            sorted_asks = sorted(self.asks.items(), key=lambda x: x[0])[:depth]
        
        # Pad if fewer than depth
        if len(sorted_bids) < depth:
            sorted_bids += [(0.0, 0.0)] * (depth - len(sorted_bids))
        if len(sorted_asks) < depth:
            sorted_asks += [(0.0, 0.0)] * (depth - len(sorted_asks))
            
        return np.array(sorted_bids), np.array(sorted_asks)

    def get_mid_price(self) -> Optional[float]:
        with self.lock:
            if not self.bids or not self.asks:
                return None
            best_bid = max(self.bids.keys())
            best_ask = min(self.asks.keys())
        return (best_bid + best_ask) / 2.0
