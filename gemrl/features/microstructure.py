import numpy as np
from typing import Dict, List, Tuple
from ..core.orderbook import OrderBook
from ..core.trade_buffer import TradeBuffer

class MicrostructureAnalyzer:
    def __init__(self, orderbook: OrderBook, trade_buffer: TradeBuffer):
        self.orderbook = orderbook
        self.trade_buffer = trade_buffer
        
    def get_spoofing_indicator(self, window_ms: int = 1000) -> float:
        """
        Detects flash liquidity: Large orders added and removed quickly without execution.
        Simplified metric: Ratio of (Cancelled Volume / Traded Volume) near BBO.
        Note: Real spoofing detection requires tracking specific order IDs or granular depth updates.
        With L2 snapshots, we approximate by looking at depth volatility vs trade volume.
        
        Returns:
            float: 0.0 to 1.0 indicating spoofing probability/intensity.
        """
        # This is a placeholder for the complex logic described in the plan.
        # For L2 data, we can measure "flickering" at the best bid/ask.
        # High variance in best bid/ask qty with low trade volume = Suspicious.
        
        # TODO: Implement full logic tracking depth updates vs trades.
        # For now, return a dummy value or simple volatility metric.
        return 0.0

    def get_iceberg_detector(self) -> float:
        """
        Detects hidden liquidity refill.
        Logic: If Trade Volume > Depth Change at BBO, there is hidden liquidity.
        """
        # Requires tracking state changes between updates.
        # This would need to be called *after* an update but *before* the next one, 
        # or by comparing snapshots over time.
        return 0.0

    def get_liquidity_density(self) -> Tuple[float, float]:
        """
        Calculate the Gini coefficient of the order book to measure liquidity concentration.
        Returns:
            (bid_gini, ask_gini)
        """
        bids, asks = self.orderbook.get_snapshot(depth=50)
        
        def gini(array):
            """Calculate the Gini coefficient of a numpy array."""
            if len(array) == 0: return 0.0
            array = array.flatten()
            if np.amin(array) < 0:
                array -= np.amin(array)
            array += 0.0000001
            array = np.sort(array)
            index = np.arange(1, array.shape[0] + 1)
            n = array.shape[0]
            return ((np.sum((2 * index - n  - 1) * array)) / (n * np.sum(array)))

        bid_gini = gini(bids[:, 1]) if len(bids) > 0 else 0.0
        ask_gini = gini(asks[:, 1]) if len(asks) > 0 else 0.0
        
        return bid_gini, ask_gini

    def get_order_flow_imbalance(self, window_ms: int = 1000) -> float:
        """
        Calculate Order Flow Imbalance (OFI) based on recent trades.
        OFI = Buy Volume - Sell Volume
        """
        trades = self.trade_buffer.get_recent_trades(window_ms)
        buy_vol = sum(t['qty'] for t in trades if not t['is_buyer_maker']) # Buyer is taker = Buy
        sell_vol = sum(t['qty'] for t in trades if t['is_buyer_maker'])  # Buyer is maker = Sell
        
        total_vol = buy_vol + sell_vol
        if total_vol == 0:
            return 0.0
            
        return (buy_vol - sell_vol) / total_vol # Normalized -1 to 1
