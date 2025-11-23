import threading
from collections import deque
from typing import List, Dict, Optional
import time

class TradeBuffer:
    def __init__(self, maxlen: int = 1000):
        self.trades = deque(maxlen=maxlen)
        self.lock = threading.Lock()
        
    def add_trade(self, trade: Dict):
        """
        Add a raw AggTrade event.
        Format:
        {
          "e": "aggTrade",  // Event type
          "E": 123456789,   // Event time
          "s": "BNBUSDT",   // Symbol
          "a": 5933014,     // Aggregate trade ID
          "p": "0.001",     // Price
          "q": "100",       // Quantity
          "f": 100,         // First trade ID
          "l": 105,         // Last trade ID
          "T": 123456785,   // Trade time
          "m": true,        // Is the buyer the market maker?
        }
        """
        with self.lock:
            # Parse essential fields to save memory/processing time later
            parsed_trade = {
                'price': float(trade['p']),
                'qty': float(trade['q']),
                'time': trade['T'],
                'is_buyer_maker': trade['m']
            }
            self.trades.append(parsed_trade)

    def get_recent_trades(self, window_ms: int = 1000) -> List[Dict]:
        """
        Get trades that occurred within the last window_ms milliseconds.
        Uses the timestamp of the LATEST trade in the buffer as the reference 'current_time'.
        """
        recent_trades = []
        with self.lock:
            if not self.trades:
                return []
                
            # Use the latest trade's time as the reference point
            # This ensures we are consistent with server time
            current_time = self.trades[-1]['time']
            cutoff_time = current_time - window_ms
            
            # Iterate backwards
            for trade in reversed(self.trades):
                if trade['time'] < cutoff_time:
                    break
                recent_trades.append(trade)
        
        return list(reversed(recent_trades)) # Return in chronological order

    def get_all(self) -> List[Dict]:
        with self.lock:
            return list(self.trades)
