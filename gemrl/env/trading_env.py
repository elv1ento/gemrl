import gymnasium as gym
import numpy as np
from gymnasium import spaces
from typing import Optional
import logging
import time

from ..connector.binance_client import BinanceConnector
from ..features.microstructure import MicrostructureAnalyzer
from ..utils.metrics_logger import MetricsLogger

logger = logging.getLogger(__name__)

class TradingEnv(gym.Env):
    metadata = {'render.modes': ['human']}

    def __init__(self, connector: BinanceConnector, initial_balance: float = 1000.0, max_steps: int = 10000, step_interval: float = 0.1, real_time: bool = True, metrics_logger: Optional[MetricsLogger] = None):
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

        # Reward shaping parameters
        self.position_risk_penalty = 0.0001  # Penalty per unit position per step
        self.holding_cost = 0.00005  # Cost of holding position per step

        # Metrics logger (optional)
        self.metrics_logger = metrics_logger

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

        # Track previous balance for realized PnL calculation
        self.prev_balance = initial_balance

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.balance = self.initial_balance
        self.position = 0.0
        self.entry_price = 0.0
        self.current_step = 0
        self.prev_balance = self.initial_balance

        # Wait for connector to be ready
        while not self.connector.orderbook.ready:
            time.sleep(1)

        # Log episode start
        if self.metrics_logger:
            self.metrics_logger.start_episode(self.initial_balance)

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

        # Track balance before action for realized PnL
        balance_before = self.balance

        # Execute Action
        # 0: Hold
        if action == 1: # Buy
            self._open_position(side='long', price=best_ask)
        elif action == 2: # Sell
            self._open_position(side='short', price=best_bid)
        elif action == 3: # Close
            self._close_position(price=best_bid if self.position > 0 else best_ask)

        # Calculate reward based on IMPROVED strategy
        reward = self._calculate_reward(action, balance_before, mid_price)

        current_net_worth = self._calculate_net_worth(mid_price)

        terminated = self.current_step >= self.max_steps or current_net_worth <= 0
        truncated = False

        info = {
            'net_worth': current_net_worth,
            'position': self.position,
            'step': self.current_step,
            'balance': self.balance
        }

        # Log step metrics
        if self.metrics_logger:
            # Calculate realized PnL for this step
            realized_pnl = self.balance - balance_before

            # Get microstructure features
            recent_trades = self.connector.trade_buffer.get_recent_trades(window_ms=1000)
            micro_features = self.microstructure.calculate_features(self.connector.orderbook, recent_trades)

            step_metrics = {
                'step': self.current_step,
                'action': action,
                'reward': reward,
                'balance': self.balance,
                'position': self.position,
                'net_worth': current_net_worth,
                'mid_price': mid_price,
                'best_bid': best_bid,
                'best_ask': best_ask,
                'realized_pnl': realized_pnl,
                'ofi': micro_features[0],
                'spoofing_score': micro_features[3] if len(micro_features) > 3 else 0.0
            }
            self.metrics_logger.log_step(step_metrics)

        # Log episode end
        if terminated and self.metrics_logger:
            self.metrics_logger.end_episode(self.balance, current_net_worth)

        return self._get_observation(), reward, terminated, truncated, info

    def _open_position(self, side: str, price: float, quantity: float = 1.0):
        # Simple fixed quantity for now
        if self.position != 0:
            return # Already have a position

        cost = price * quantity
        fee = cost * self.taker_fee

        # Check if sufficient balance for fee
        if self.balance < fee:
            logger.warning(f"Insufficient balance for fee. Balance: {self.balance}, Fee: {fee}")
            return

        # Deduct fee from balance
        self.balance -= fee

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

    def _calculate_reward(self, action: int, balance_before: float, mid_price: float) -> float:
        """
        Calculate reward using improved strategy:
        1. Realized PnL (when closing position)
        2. Risk-adjusted penalties
        3. Holding cost

        This encourages:
        - Closing positions with profit
        - Avoiding excessive risk
        - Active trading vs passive holding
        """
        # Component 1: Realized PnL (balance change)
        realized_pnl = self.balance - balance_before

        # Component 2: Risk penalty (penalize large positions)
        position_penalty = -abs(self.position) * self.position_risk_penalty

        # Component 3: Holding cost (encourage closing positions)
        holding_penalty = 0.0
        if action == 0 and self.position != 0:  # Hold with open position
            holding_penalty = -abs(self.position) * self.holding_cost

        # Component 4: Small bonus for closing profitable positions
        close_bonus = 0.0
        if action == 3 and realized_pnl > 0:  # Closed position with profit
            close_bonus = realized_pnl * 0.1  # 10% bonus

        # Total reward
        reward = realized_pnl + position_penalty + holding_penalty + close_bonus

        return reward

    def _get_observation(self):
        bids, asks = self.connector.orderbook.get_snapshot(self.depth_level)

        mid_price = self.connector.orderbook.get_mid_price()
        if mid_price is None or mid_price == 0:
            # Fallback if orderbook not ready
            mid_price = 1.0

        # NORMALIZATION: Key improvement for stable training

        # 1. Normalize orderbook prices relative to mid price
        # Bids: columns are [price, qty]
        bids_prices = bids[:, 0]
        bids_qty = bids[:, 1]
        asks_prices = asks[:, 0]
        asks_qty = asks[:, 1]

        # Normalize prices: (price - mid) / mid -> range typically [-0.01, 0.01]
        bids_prices_norm = (bids_prices - mid_price) / mid_price
        asks_prices_norm = (asks_prices - mid_price) / mid_price

        # Normalize quantities: log-scale to handle wide range
        # log1p(x) = log(1 + x) to handle zeros
        bids_qty_norm = np.log1p(bids_qty) / 10.0  # Scale to ~[0, 1]
        asks_qty_norm = np.log1p(asks_qty) / 10.0

        # Flatten normalized orderbook
        orderbook_norm = np.concatenate([
            bids_prices_norm,
            bids_qty_norm,
            asks_prices_norm,
            asks_qty_norm
        ])

        # 2. Normalize account features
        unrealized_pnl = (mid_price - self.entry_price) * self.position if self.position != 0 else 0

        # Position: normalize by typical max position (e.g., 10.0)
        position_norm = self.position / 10.0

        # Balance: normalize relative to initial balance
        balance_norm = (self.balance - self.initial_balance) / self.initial_balance

        # Unrealized PnL: normalize relative to initial balance
        pnl_norm = unrealized_pnl / self.initial_balance

        account_features = np.array([position_norm, balance_norm, pnl_norm])

        # 3. Microstructure features (already in [-1, 1] or [0, 1] range typically)
        recent_trades = self.connector.trade_buffer.get_recent_trades(window_ms=1000)
        micro_features = self.microstructure.calculate_features(self.connector.orderbook, recent_trades)

        # Concatenate all features
        state = np.concatenate([
            orderbook_norm,
            account_features,
            micro_features
        ])

        return state.astype(np.float32)
