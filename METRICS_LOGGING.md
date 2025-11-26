# Metrics Logging - Comprehensive Agent Performance Tracking

## Обзор

`MetricsLogger` - это система комплексного логирования для анализа производительности RL-агента в торговой среде. Она отслеживает все действия агента, рыночные условия, микроструктурные сигналы и финансовые метрики на каждом шаге обучения.

## Возможности

### 1. **Step-Level Logging**
Детальное логирование каждого шага с полным контекстом:
- Действие агента (Hold, Long, Short, Close)
- Полученная награда (reward)
- Баланс и позиция
- Net worth (баланс + нереализованная прибыль)
- Рыночные цены (mid price, best bid, best ask)
- Микроструктурные сигналы (OFI, spoofing score)
- Реализованная прибыль/убыток (realized PnL)

### 2. **Episode-Level Statistics**
Автоматический расчет статистики по окончании каждого эпизода:
- **Return**: Абсолютная и процентная доходность
- **Rewards**: Суммарная и средняя награда за эпизод
- **Drawdown**: Максимальная просадка в абсолютных и относительных значениях
- **Trading Metrics**:
  - Total Trades (количество сделок)
  - Winning/Losing Trades (прибыльные/убыточные)
  - Win Rate (процент прибыльных сделок)
  - Profit Factor (отношение прибыли к убыткам)
  - Total Profit/Loss (суммарная прибыль и убытки)

### 3. **CSV Export**
Экспорт всех step-level метрик в CSV для детального анализа:
- `metrics_YYYYMMDD_HHMMSS.csv` - полная история шагов
- `episodes.csv` - сводная статистика по эпизодам

### 4. **Real-Time Console Logging**
Вывод прогресса в консоль каждые 100 шагов:
```
Step    100 | Action: HOLD   | Balance: $ 1000.00 | Position: +0.00 | Reward: +0.0012 | NetWorth: $ 1000.00
```

---

## Использование

### Базовая интеграция

#### 1. Импорт и инициализация

```python
from gemrl.utils.metrics_logger import MetricsLogger

# Создать logger
metrics_logger = MetricsLogger(
    log_dir="logs/backtest_metrics",  # Директория для сохранения
    verbose=True                       # Вывод в консоль
)
```

#### 2. Передача в Environment

```python
from gemrl.env.trading_env import TradingEnv

env = TradingEnv(
    connector=connector,
    initial_balance=1000.0,
    metrics_logger=metrics_logger  # Передать logger в env
)
```

#### 3. Автоматическое логирование

После интеграции логирование происходит автоматически:
- `reset()` → `metrics_logger.start_episode()`
- `step()` → `metrics_logger.log_step()`
- `terminated=True` → `metrics_logger.end_episode()`

#### 4. Сохранение после обучения

```python
# После завершения обучения
metrics_logger.save_step_metrics()

# Получить финальную статистику
stats = metrics_logger.get_statistics()
print(f"Total Steps: {stats['total_steps']}")
print(f"Final Balance: ${stats['final_balance']:.2f}")
print(f"Win Rate: {stats['win_rate']:.2f}%")
```

---

## Структура данных

### Step Metrics (логируются на каждом шаге)

```python
{
    'step': 42,                     # Номер шага
    'action': 1,                    # 0=Hold, 1=Long, 2=Short, 3=Close
    'reward': 0.0012,               # Полученная награда
    'balance': 1000.50,             # Текущий баланс
    'position': 1.0,                # Текущая позиция (+ long, - short)
    'net_worth': 1002.30,           # Баланс + unrealized PnL
    'mid_price': 2.5000,            # Средняя цена (bid+ask)/2
    'best_bid': 2.4995,             # Лучшая цена покупки
    'best_ask': 2.5005,             # Лучшая цена продажи
    'realized_pnl': 0.50,           # Реализованная прибыль на этом шаге
    'ofi': 0.15,                    # Order Flow Imbalance
    'spoofing_score': 0.02,         # Сигнал спуфинга
    'timestamp': '2024-01-15T10:30:42.123456'  # ISO timestamp
}
```

### Episode Summary (рассчитывается в конце эпизода)

```python
{
    'episode': 1,                   # Номер эпизода
    'initial_balance': 1000.00,     # Начальный баланс
    'final_balance': 1050.00,       # Финальный баланс
    'final_net_worth': 1048.50,     # Финальный net worth
    'return': 50.00,                # Абсолютная доходность
    'return_pct': 5.00,             # Процентная доходность
    'total_reward': 15.2345,        # Суммарная награда
    'avg_reward': 0.0152,           # Средняя награда за шаг
    'max_drawdown': 25.00,          # Максимальная просадка ($)
    'max_drawdown_pct': 2.50,       # Максимальная просадка (%)
    'total_trades': 45,             # Всего сделок
    'winning_trades': 28,           # Прибыльных сделок
    'losing_trades': 17,            # Убыточных сделок
    'win_rate': 62.22,              # Процент побед
    'profit_factor': 1.65,          # Profit / Loss
    'total_profit': 120.00,         # Суммарная прибыль
    'total_loss': 70.00             # Суммарные убытки
}
```

---

## Анализ логов

### 1. Чтение Step-Level данных

```python
import pandas as pd

# Загрузить step-level метрики
df = pd.read_csv('logs/backtest_metrics/metrics_20240115_103042.csv')

# Посмотреть распределение действий
print(df['action'].value_counts())

# Средняя награда по действиям
print(df.groupby('action')['reward'].mean())

# График баланса во времени
import matplotlib.pyplot as plt
plt.plot(df['step'], df['balance'])
plt.xlabel('Step')
plt.ylabel('Balance ($)')
plt.title('Balance Evolution')
plt.show()
```

### 2. Чтение Episode Summary

```python
# Загрузить эпизодную статистику
episodes_df = pd.read_csv('logs/backtest_metrics/episodes.csv')

# Средняя доходность
print(f"Avg Return: {episodes_df['return_pct'].mean():.2f}%")

# Средний Win Rate
print(f"Avg Win Rate: {episodes_df['win_rate'].mean():.2f}%")

# Средний Profit Factor
print(f"Avg Profit Factor: {episodes_df['profit_factor'].mean():.2f}")
```

### 3. Анализ производительности

```python
# Распределение наград
df['reward'].hist(bins=50)
plt.xlabel('Reward')
plt.ylabel('Frequency')
plt.title('Reward Distribution')
plt.show()

# Корреляция между OFI и реализованной прибылью
import seaborn as sns
sns.scatterplot(data=df, x='ofi', y='realized_pnl', hue='action')
plt.title('OFI vs Realized PnL')
plt.show()

# Прибыльность по действиям
action_pnl = df.groupby('action')['realized_pnl'].sum()
action_names = ['Hold', 'Long', 'Short', 'Close']
plt.bar(action_names, action_pnl)
plt.xlabel('Action')
plt.ylabel('Total Realized PnL ($)')
plt.title('Profitability by Action')
plt.show()
```

---

## Примеры использования

### Пример 1: Backtest с логированием

```python
from gemrl.data.downloader import DataDownloader
from gemrl.connector.historical_connector import HistoricalConnector
from gemrl.env.trading_env import TradingEnv
from gemrl.utils.metrics_logger import MetricsLogger
from stable_baselines3 import PPO

# 1. Загрузить данные
downloader = DataDownloader()
csv_path = downloader.download_monthly_data("CAKEUSDT", 2024, 1, "aggTrades")
df = downloader.load_data(csv_path)

# 2. Создать connector
connector = HistoricalConnector(df)
connector.start()

# 3. Создать logger
metrics_logger = MetricsLogger(
    log_dir="logs/backtest_metrics",
    verbose=True
)

# 4. Создать environment
env = TradingEnv(
    connector=connector,
    initial_balance=1000.0,
    max_steps=10000,
    metrics_logger=metrics_logger
)

# 5. Обучить агента
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=100000)

# 6. Сохранить метрики
metrics_logger.save_step_metrics()

# 7. Анализ результатов
stats = metrics_logger.get_statistics()
print(f"Episodes: {stats['episodes']}")
print(f"Final Balance: ${stats['final_balance']:.2f}")
print(f"Win Rate: {stats['win_rate']:.2f}%")
```

### Пример 2: Live trading с логированием

```python
from gemrl.connector.binance_client import BinanceConnector
from gemrl.env.trading_env import TradingEnv
from gemrl.utils.metrics_logger import MetricsLogger

# 1. Создать live connector
connector = BinanceConnector(
    api_key="your_api_key",
    api_secret="your_api_secret",
    symbol="CAKEUSDT"
)
connector.start()

# 2. Создать logger
metrics_logger = MetricsLogger(
    log_dir="logs/live_metrics",
    verbose=True
)

# 3. Создать environment
env = TradingEnv(
    connector=connector,
    initial_balance=1000.0,
    metrics_logger=metrics_logger
)

# 4. Загрузить обученную модель
model = PPO.load("ppo_gemrl_backtest")

# 5. Запустить live trading
obs = env.reset()
for _ in range(10000):
    action, _ = model.predict(obs)
    obs, reward, terminated, truncated, info = env.step(action)

    if terminated:
        obs = env.reset()

# 6. Сохранить метрики
metrics_logger.save_step_metrics()
```

### Пример 3: Анализ микроструктурных сигналов

```python
import pandas as pd
import matplotlib.pyplot as plt

# Загрузить данные
df = pd.read_csv('logs/backtest_metrics/metrics_20240115_103042.csv')

# Фильтровать только Close actions (action=3)
closes = df[df['action'] == 3].copy()

# Разделить на прибыльные и убыточные
profitable = closes[closes['realized_pnl'] > 0]
unprofitable = closes[closes['realized_pnl'] <= 0]

# Сравнить средние значения OFI
print(f"Avg OFI (profitable): {profitable['ofi'].mean():.4f}")
print(f"Avg OFI (unprofitable): {unprofitable['ofi'].mean():.4f}")

# Сравнить средние значения spoofing_score
print(f"Avg Spoofing (profitable): {profitable['spoofing_score'].mean():.4f}")
print(f"Avg Spoofing (unprofitable): {unprofitable['spoofing_score'].mean():.4f}")

# Визуализация
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].hist(profitable['ofi'], bins=30, alpha=0.5, label='Profitable')
axes[0].hist(unprofitable['ofi'], bins=30, alpha=0.5, label='Unprofitable')
axes[0].set_xlabel('OFI')
axes[0].set_ylabel('Frequency')
axes[0].set_title('OFI Distribution')
axes[0].legend()

axes[1].hist(profitable['spoofing_score'], bins=30, alpha=0.5, label='Profitable')
axes[1].hist(unprofitable['spoofing_score'], bins=30, alpha=0.5, label='Unprofitable')
axes[1].set_xlabel('Spoofing Score')
axes[1].set_ylabel('Frequency')
axes[1].set_title('Spoofing Score Distribution')
axes[1].legend()

plt.tight_layout()
plt.show()
```

---

## Настройка

### Параметры конструктора

```python
MetricsLogger(
    log_dir: str = "logs/metrics",  # Директория для сохранения
    verbose: bool = True             # Вывод прогресса в консоль
)
```

### Частота консольного вывода

По умолчанию прогресс выводится каждые 100 шагов. Можно изменить в `metrics_logger.py:110`:

```python
if self.verbose and 'step' in metrics and metrics['step'] % 100 == 0:
    self._log_progress(metrics)
```

Измените `100` на желаемую частоту (например, `50` для вывода каждые 50 шагов).

---

## Интерпретация метрик

### Reward Interpretation

Reward складывается из 4 компонентов (см. `trading_env.py:153-184`):

```
reward = realized_pnl + position_penalty + holding_penalty + close_bonus
```

- **realized_pnl**: Изменение баланса (положительное при прибыли)
- **position_penalty**: `-abs(position) * 0.0001` (штраф за размер позиции)
- **holding_penalty**: `-abs(position) * 0.00005` (штраф за удержание, только при Hold)
- **close_bonus**: `realized_pnl * 0.1` (бонус за закрытие с прибылью)

**Ожидаемые значения**:
- Reward обычно в диапазоне `[-0.01, +0.01]` для большинства шагов
- При закрытии прибыльной позиции: `+0.5` до `+5.0` (зависит от волатильности)
- При закрытии убыточной позиции: `-0.5` до `-5.0`

### Win Rate Interpretation

- **< 50%**: Агент теряет больше, чем зарабатывает - требуется улучшение
- **50-55%**: Нормальный результат для начального обучения
- **55-60%**: Хороший результат
- **> 60%**: Отличный результат (осторожно с overfitting!)

### Profit Factor Interpretation

`Profit Factor = Total Profit / Total Loss`

- **< 1.0**: Агент теряет деньги (убытки превышают прибыль)
- **1.0-1.2**: Минимальная прибыльность (едва окупает комиссии)
- **1.2-1.5**: Хорошая прибыльность
- **1.5-2.0**: Отличная прибыльность
- **> 2.0**: Выдающаяся прибыльность (проверьте на overfitting)

### Max Drawdown Interpretation

Максимальная просадка от пика баланса:

- **< 10%**: Очень консервативная стратегия
- **10-20%**: Нормальная просадка
- **20-30%**: Высокая просадка (приемлемо для агрессивных стратегий)
- **> 30%**: Очень высокий риск (требуется risk management)

---

## Troubleshooting

### Проблема: Метрики не сохраняются

**Решение**: Убедитесь, что `metrics_logger` передан в `TradingEnv`:

```python
env = TradingEnv(
    connector=connector,
    metrics_logger=metrics_logger  # Не забудьте передать!
)
```

### Проблема: CSV файлы пустые

**Решение**: Убедитесь, что вызвали `save_step_metrics()` после обучения:

```python
# После model.learn()
metrics_logger.save_step_metrics()
```

### Проблема: Episode statistics не обновляются

**Решение**: Проверьте, что эпизод завершается (`terminated=True` в `step()`). В `trading_env.py` эпизод заканчивается когда:
- `self.current_step >= self.max_steps`
- `current_net_worth <= 0` (банкротство)

### Проблема: OFI и spoofing_score всегда 0

**Решение**: Проверьте, что `MicrostructureAnalyzer` правильно инициализирован и получает данные. Добавьте debug logging:

```python
micro_features = self.microstructure.calculate_features(self.connector.orderbook, recent_trades)
logger.debug(f"Micro features: {micro_features}")
```

---

## Заключение

`MetricsLogger` предоставляет полный инструментарий для:
- ✅ Мониторинга обучения в реальном времени
- ✅ Детального анализа действий агента
- ✅ Оценки прибыльности стратегии
- ✅ Выявления проблем в обучении
- ✅ Анализа влияния микроструктурных сигналов

Используйте логи для:
1. **Debugging**: Понять, почему агент принимает определенные решения
2. **Performance Analysis**: Оценить прибыльность и риски
3. **Feature Engineering**: Определить, какие микроструктурные сигналы работают
4. **Model Selection**: Сравнить разные модели и гиперпараметры

**Следующие шаги**:
- Создайте visualization dashboard (Streamlit/Dash) для real-time мониторинга
- Добавьте alerting для критических событий (большая просадка, банкротство)
- Интегрируйте с Weights & Biases или TensorBoard для tracking experiments
