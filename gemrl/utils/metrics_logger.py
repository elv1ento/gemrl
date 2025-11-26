"""
Metrics Logger - Comprehensive logging system for RL agent performance tracking.

Features:
- Step-by-step action logging
- Episode statistics
- CSV export for analysis
- Real-time monitoring
- Configurable verbosity
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


class MetricsLogger:
    """
    Logs comprehensive metrics for RL agent trading performance.

    Tracks:
    - Actions and rewards per step
    - Balance and position changes
    - Market conditions (price, spread, volatility)
    - Microstructure signals
    - Episode summary statistics
    """

    def __init__(self, log_dir: str = "logs/metrics", verbose: bool = True):
        """
        Args:
            log_dir: Directory to save metric logs
            verbose: Print statistics to console
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.verbose = verbose

        # Step-level metrics storage
        self.step_metrics: List[Dict] = []

        # Episode-level tracking
        self.episode_count = 0
        self.episode_start_balance = 0.0
        self.episode_start_step = 0

        # Cumulative statistics
        self.total_trades = 0
        self.winning_trades = 0
        self.losing_trades = 0
        self.total_profit = 0.0
        self.total_loss = 0.0

        # Peak tracking for drawdown
        self.peak_balance = 0.0

        logger.info(f"MetricsLogger initialized. Log directory: {self.log_dir}")

    def log_step(self, metrics: Dict):
        """
        Log metrics for a single step.

        Expected metrics:
        - step: int
        - action: int (0=Hold, 1=Long, 2=Short, 3=Close)
        - reward: float
        - balance: float
        - position: float
        - net_worth: float
        - mid_price: float
        - best_bid: float (optional)
        - best_ask: float (optional)
        - ofi: float (optional)
        - spoofing_score: float (optional)
        - realized_pnl: float (optional)
        """
        # Add timestamp
        metrics['timestamp'] = datetime.now().isoformat()

        # Store
        self.step_metrics.append(metrics)

        # Track trades
        if 'action' in metrics:
            action = metrics['action']
            if action in [1, 2]:  # Open position
                self.total_trades += 1
            elif action == 3:  # Close position
                if 'realized_pnl' in metrics:
                    pnl = metrics['realized_pnl']
                    if pnl > 0:
                        self.winning_trades += 1
                        self.total_profit += pnl
                    elif pnl < 0:
                        self.losing_trades += 1
                        self.total_loss += abs(pnl)

        # Track peak for drawdown
        if 'balance' in metrics:
            balance = metrics['balance']
            if balance > self.peak_balance:
                self.peak_balance = balance

        # Verbose logging (every 100 steps)
        if self.verbose and 'step' in metrics and metrics['step'] % 100 == 0:
            self._log_progress(metrics)

    def _log_progress(self, metrics: Dict):
        """Print progress to console."""
        step = metrics.get('step', 0)
        balance = metrics.get('balance', 0)
        position = metrics.get('position', 0)
        reward = metrics.get('reward', 0)
        net_worth = metrics.get('net_worth', balance)

        action_names = ['HOLD', 'LONG', 'SHORT', 'CLOSE']
        action = metrics.get('action', 0)
        action_name = action_names[action] if 0 <= action < 4 else 'UNKNOWN'

        logger.info(
            f"Step {step:6d} | Action: {action_name:6s} | "
            f"Balance: ${balance:8.2f} | Position: {position:+6.2f} | "
            f"Reward: {reward:+8.4f} | NetWorth: ${net_worth:8.2f}"
        )

    def start_episode(self, initial_balance: float):
        """
        Mark the start of a new episode.

        Args:
            initial_balance: Starting balance for this episode
        """
        self.episode_count += 1
        self.episode_start_balance = initial_balance
        self.episode_start_step = len(self.step_metrics)
        self.peak_balance = initial_balance

        logger.info(f"\n{'='*80}")
        logger.info(f"Episode {self.episode_count} Started | Initial Balance: ${initial_balance:.2f}")
        logger.info(f"{'='*80}\n")

    def end_episode(self, final_balance: float, final_net_worth: float):
        """
        Mark the end of an episode and compute statistics.

        Args:
            final_balance: Final balance at episode end
            final_net_worth: Final net worth (balance + unrealized PnL)
        """
        # Compute episode statistics
        episode_return = final_balance - self.episode_start_balance
        episode_return_pct = (episode_return / self.episode_start_balance) * 100

        # Get episode metrics
        episode_metrics = self.step_metrics[self.episode_start_step:]

        if len(episode_metrics) > 0:
            rewards = [m.get('reward', 0) for m in episode_metrics]
            total_reward = sum(rewards)
            avg_reward = np.mean(rewards)

            # Calculate drawdown
            balances = [m.get('balance', self.episode_start_balance) for m in episode_metrics]
            max_drawdown = self._calculate_max_drawdown(balances)
            max_drawdown_pct = (max_drawdown / self.peak_balance) * 100 if self.peak_balance > 0 else 0

            # Win rate
            win_rate = (self.winning_trades / self.total_trades * 100) if self.total_trades > 0 else 0

            # Profit factor
            profit_factor = (self.total_profit / self.total_loss) if self.total_loss > 0 else float('inf')
        else:
            total_reward = 0
            avg_reward = 0
            max_drawdown = 0
            max_drawdown_pct = 0
            win_rate = 0
            profit_factor = 0

        # Log episode summary
        logger.info(f"\n{'='*80}")
        logger.info(f"Episode {self.episode_count} Completed")
        logger.info(f"{'-'*80}")
        logger.info(f"  Initial Balance:    ${self.episode_start_balance:10.2f}")
        logger.info(f"  Final Balance:      ${final_balance:10.2f}")
        logger.info(f"  Final Net Worth:    ${final_net_worth:10.2f}")
        logger.info(f"  Episode Return:     ${episode_return:+10.2f} ({episode_return_pct:+6.2f}%)")
        logger.info(f"  Total Reward:       {total_reward:10.4f}")
        logger.info(f"  Avg Reward/Step:    {avg_reward:10.4f}")
        logger.info(f"  Max Drawdown:       ${max_drawdown:10.2f} ({max_drawdown_pct:6.2f}%)")
        logger.info(f"  Total Trades:       {self.total_trades:10d}")
        logger.info(f"  Winning Trades:     {self.winning_trades:10d}")
        logger.info(f"  Losing Trades:      {self.losing_trades:10d}")
        logger.info(f"  Win Rate:           {win_rate:9.2f}%")
        logger.info(f"  Profit Factor:      {profit_factor:10.2f}")
        logger.info(f"  Total Profit:       ${self.total_profit:10.2f}")
        logger.info(f"  Total Loss:         ${self.total_loss:10.2f}")
        logger.info(f"{'='*80}\n")

        # Save episode summary
        self._save_episode_summary({
            'episode': self.episode_count,
            'initial_balance': self.episode_start_balance,
            'final_balance': final_balance,
            'final_net_worth': final_net_worth,
            'return': episode_return,
            'return_pct': episode_return_pct,
            'total_reward': total_reward,
            'avg_reward': avg_reward,
            'max_drawdown': max_drawdown,
            'max_drawdown_pct': max_drawdown_pct,
            'total_trades': self.total_trades,
            'winning_trades': self.winning_trades,
            'losing_trades': self.losing_trades,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'total_profit': self.total_profit,
            'total_loss': self.total_loss
        })

        # Reset episode counters
        self.total_trades = 0
        self.winning_trades = 0
        self.losing_trades = 0
        self.total_profit = 0.0
        self.total_loss = 0.0

    def _calculate_max_drawdown(self, balances: List[float]) -> float:
        """Calculate maximum drawdown from balance series."""
        if not balances:
            return 0.0

        peak = balances[0]
        max_dd = 0.0

        for balance in balances:
            if balance > peak:
                peak = balance
            dd = peak - balance
            if dd > max_dd:
                max_dd = dd

        return max_dd

    def save_step_metrics(self, filename: Optional[str] = None):
        """
        Save step-level metrics to CSV.

        Args:
            filename: Custom filename (default: metrics_TIMESTAMP.csv)
        """
        if not self.step_metrics:
            logger.warning("No step metrics to save.")
            return

        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"metrics_{timestamp}.csv"

        filepath = self.log_dir / filename

        df = pd.DataFrame(self.step_metrics)
        df.to_csv(filepath, index=False)

        logger.info(f"Step metrics saved to: {filepath}")
        logger.info(f"Total steps logged: {len(self.step_metrics)}")

    def _save_episode_summary(self, summary: Dict):
        """Append episode summary to episodes.csv file."""
        filepath = self.log_dir / "episodes.csv"

        df = pd.DataFrame([summary])

        # Append to existing file or create new
        if filepath.exists():
            df.to_csv(filepath, mode='a', header=False, index=False)
        else:
            df.to_csv(filepath, index=False)

    def get_statistics(self) -> Dict:
        """
        Get current cumulative statistics.

        Returns:
            Dict with current stats
        """
        if not self.step_metrics:
            return {}

        df = pd.DataFrame(self.step_metrics)

        return {
            'total_steps': len(self.step_metrics),
            'episodes': self.episode_count,
            'avg_reward': df['reward'].mean() if 'reward' in df else 0,
            'total_reward': df['reward'].sum() if 'reward' in df else 0,
            'final_balance': df['balance'].iloc[-1] if 'balance' in df and len(df) > 0 else 0,
            'total_trades': self.total_trades,
            'win_rate': (self.winning_trades / self.total_trades * 100) if self.total_trades > 0 else 0
        }

    def clear(self):
        """Clear all logged metrics (useful for new training run)."""
        self.step_metrics.clear()
        self.episode_count = 0
        self.total_trades = 0
        self.winning_trades = 0
        self.losing_trades = 0
        self.total_profit = 0.0
        self.total_loss = 0.0
        self.peak_balance = 0.0

        logger.info("MetricsLogger cleared.")
