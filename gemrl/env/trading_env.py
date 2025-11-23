import gymnasium as gym
import numpy as np
from gymnasium import spaces
from typing import Optional
import logging
import time

from ..connector.binance_client import BinanceConnector
from ..features.microstructure import MicrostructureAnalyzer

logger = logging.getLogger(__name__)

class TradingEnv(gym.Env):
    metadata = {'render.modes': ['human']}

    def __init__(self, connector: BinanceConnector, initial_balance: float = 1000.0, max_steps: int = 10000, step_interval: float = 0.1, real_time: bool = True):
        super(TradingEnv, self).__init__()
        
        self.connector = connector
        self.microstructure = MicrostructureAnalyzer()
        self.connector.set_analyzer(self.microstructure)
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.position = 0.0 # Positive for Long, Negative for Short
        self.entry_price = 0.0
        
        # Fee Config (Binance Futures Taker Fee: 0.04% approx)
        self.taker_fee = 0.0004
        
        # Action Space: 0: Hold, 1: Buy (Long), 2: Sell (Short), 3: Close
        self.action_space = spaces.Discrete(4)
        
        # Observation Space: 
        # Top 20 bids (P, Q) + Top 20 asks (P, Q) = 80
        # Account: [Position, Balance, UnrealizedPnL] = 3
        # Microstructure: [OFI, BidGini, AskGini, Spoofing, Iceberg] = 5
        # Total = 88
        self.depth_level = 20
        self.obs_dim = (self.depth_level * 4) + 3 + 5
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32)
        
        self.max_steps = max_steps
        self.step_interval = step_interval
        self.real_time = real_time
        self.current_step = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.balance = self.initial_balance
        self.position = 0.0
        self.entry_price = 0.0
        self.current_step = 0
        
        # Wait for connector to be ready
        while not self.connector.orderbook.ready:
            time.sleep(1)
            
        return self._get_observation(), {}

    def step(self, action):
        # Throttle to match market frequency (only if real_time)
        if self.real_time and self.step_interval > 0:
            time.sleep(self.step_interval)
            
        self.current_step += 1
        
        # Get current market price (mid price for simplicity, or best bid/ask for execution)
        bids, asks = self.connector.orderbook.get_snapshot(1)
        best_bid = bids[0][0]
        best_ask = asks[0][0]
        mid_price = (best_bid + best_ask) / 2.0
        
        prev_net_worth = self._calculate_net_worth(mid_price)
        
        # Execute Action
        # 0: Hold
        if action == 1: # Buy
            self._open_position(side='long', price=best_ask)
        elif action == 2: # Sell
            self._open_position(side='short', price=best_bid)
        elif action == 3: # Close
            self._close_position(price=best_bid if self.position > 0 else best_ask)
            
        current_net_worth = self._calculate_net_worth(mid_price)
        
        # Reward = Change in Net Worth (includes fees paid)
        reward = current_net_worth - prev_net_worth
        
        # Penalize holding if no profit (optional, to encourage activity or closing)
        # For now, we rely on fees to discourage spamming and PnL to encourage profit.
        
        terminated = self.current_step >= self.max_steps or current_net_worth <= 0
        truncated = False
        
        info = {
            'net_worth': current_net_worth,
            'position': self.position,
            'step': self.current_step
        }
        
        return self._get_observation(), reward, terminated, truncated, info

    def _open_position(self, side: str, price: float, quantity: float = 1.0):
        # Simple fixed quantity for now
        if self.position != 0:
            return # Already have a position
            
        cost = price * quantity
        fee = cost * self.taker_fee
        self.balance -= fee # Deduct fee immediately
        
        if side == 'long':
            self.position = quantity
            self.entry_price = price
        else:
            self.position = -quantity
            self.entry_price = price

    def _close_position(self, price: float):
        if self.position == 0:
            return
            
        # PnL = (Exit - Entry) * Side * Qty
        pnl = (price - self.entry_price) * self.position
        
        cost = price * abs(self.position)
        fee = cost * self.taker_fee
        
        self.balance += pnl - fee # Add PnL and deduct fee
        self.position = 0.0
        self.entry_price = 0.0

    def _calculate_net_worth(self, current_price: float) -> float:
        unrealized_pnl = (current_price - self.entry_price) * self.position if self.position != 0 else 0
        # Note: We don't deduct exit fee here for unrealized, but we could to be stricter.
        # Standard practice is usually just PnL.
        return self.balance + unrealized_pnl

    def _get_observation(self):
        bids, asks = self.connector.orderbook.get_snapshot(self.depth_level)
        
        # Flatten
        bids_flat = bids.flatten()
        asks_flat = asks.flatten()
        
        mid_price = self.connector.orderbook.get_mid_price() or 0
        unrealized_pnl = (mid_price - self.entry_price) * self.position if self.position != 0 else 0
        
        # Microstructure Features
        # We need to pass the recent trades to the analyzer
        recent_trades = self.connector.trade_buffer.get_recent_trades(window_ms=1000)
        micro_features = self.microstructure.calculate_features(self.connector.orderbook, recent_trades)
        
        state = np.concatenate([
            bids_flat, 
            asks_flat, 
            np.array([self.position, self.balance, unrealized_pnl]),
            micro_features
        ])
        return state.astype(np.float32)
