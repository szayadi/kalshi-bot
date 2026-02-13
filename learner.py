"""Adaptive learning engine for the Kalshi trading bot."""

import json, logging, math, os
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

logger = logging.getLogger(__name__)
LEARN_FILE = os.path.join(os.path.dirname(__file__), "learned.json")
MIN_TRADES_FOR_CONFIDENCE = 3
DECAY_RATE = 0.10
BLACKLIST_WIN_RATE = 0.25
HOT_STREAK_THRESHOLD = 3
COLD_STREAK_THRESHOLD = 2


@dataclass
class TradeRecord:
    timestamp: str; strategy: str; ticker: str; event_ticker: str
    side: str; entry_price_cents: int; exit_price_cents: int
    count: int; pnl_cents: int; edge_predicted: float; edge_actual: float
    category: str; series_ticker: str; question: str; price_bucket: str
    won: bool; volume_at_entry: int = 0; hold_time_hours: float = 0.0

@dataclass
class StrategyStats:
    total_trades: int = 0; wins: int = 0; losses: int = 0
    total_pnl_cents: int = 0; avg_edge_predicted: float = 0.0
    avg_edge_actual: float = 0.0; win_rate: float = 0.0
    weighted_win_rate: float = 0.0; weighted_avg_pnl: float = 0.0
    current_streak: int = 0; best_streak: int = 0; worst_streak: int = 0
    avg_hold_hours: float = 0.0; roi_per_hour: float = 0.0


class AdaptiveLearner:
    def __init__(self, learn_path=LEARN_FILE):
        self.learn_path = learn_path
        self.trades: list[TradeRecord] = []
        self.strategy_stats: dict[str, StrategyStats] = {}
        self.category_blacklist: set[str] = set()
        self.price_bucket_win_rates: dict = {}
        self.edge_multipliers: dict[str, float] = {}
        self.size_multipliers: dict[str, float] = {}
        self.ticker_scores: dict[str, float] = {}
        self.load()

    def record_trade(self, strategy, ticker, event_ticker, side, entry_price_cents,
                     exit_price_cents, count, pnl_cents, edge_predicted,
                     category="", series_ticker="", question="",
                     volume_at_entry=0, hold_time_hours=0.0):
        won = pnl_cents > 0
        edge_actual = (exit_price_cents - entry_price_cents) / entry_price_cents if entry_price_cents > 0 else 0
        record = TradeRecord(
            timestamp=datetime.now(timezone.utc).isoformat(), strategy=strategy,
            ticker=ticker, event_ticker=event_ticker, side=side,
            entry_price_cents=entry_price_cents, exit_price_cents=exit_price_cents,
            count=count, pnl_cents=pnl_cents, edge_predicted=edge_predicted,
            edge_actual=edge_actual, category=category, series_ticker=series_ticker,
            question=question, price_bucket=self._price_bucket(entry_price_cents),
            won=won, volume_at_entry=volume_at_entry, hold_time_hours=hold_time_hours)
        self.trades.append(record)
        self._recompute(); self.save()

    def should_trade(self, strategy, category="", price_cents=0):
        stats = self.strategy_stats.get(strategy)
        if not stats or stats.total_trades < MIN_TRADES_FOR_CONFIDENCE:
            return True, "insufficient data"
        if category and category in self.category_blacklist:
            return False, f"category '{category}' blacklisted"
        bucket = self._price_bucket(price_cents)
        bucket_rates = self.price_bucket_win_rates.get(strategy, {})
        bd = bucket_rates.get(bucket)
        if bd is not None and bd < BLACKLIST_WIN_RATE:
            return False, f"price bucket {bucket} win rate {bd:.0%}"
        if stats.weighted_win_rate < BLACKLIST_WIN_RATE and stats.total_trades >= MIN_TRADES_FOR_CONFIDENCE * 2:
            return False, f"strategy win rate {stats.weighted_win_rate:.0%}"
        return True, "approved"

    def get_edge_multiplier(self, strategy): return self.edge_multipliers.get(strategy, 1.0)

    def get_size_multiplier(self, strategy):
        base = self.size_multipliers.get(strategy, 1.0)
        stats = self.strategy_stats.get(strategy)
        if stats:
            if stats.current_streak >= HOT_STREAK_THRESHOLD:
                base = min(2.0, base + 0.1 * (stats.current_streak - HOT_STREAK_THRESHOLD + 1))
            elif stats.current_streak <= -COLD_STREAK_THRESHOLD:
                base = max(0.2, base - 0.15 * abs(stats.current_streak + COLD_STREAK_THRESHOLD - 1))
        return base

    def _recompute(self):
        self.strategy_stats = {}
        cat_stats = defaultdict(lambda: {"wins": 0, "total": 0})
        bucket_stats = defaultdict(lambda: defaultdict(lambda: {"wins": 0, "total": 0}))
        streaks = {}
        for i, t in enumerate(self.trades):
            weight = math.exp(DECAY_RATE * (i - len(self.trades)))
            if t.strategy not in self.strategy_stats:
                self.strategy_stats[t.strategy] = StrategyStats()
            ss = self.strategy_stats[t.strategy]
            ss.total_trades += 1
            if t.won: ss.wins += 1
            else: ss.losses += 1
            ss.total_pnl_cents += t.pnl_cents
            ss.weighted_win_rate += weight * (1.0 if t.won else 0.0)
            ss.weighted_avg_pnl += weight * t.pnl_cents
            if t.strategy not in streaks: streaks[t.strategy] = 0
            if t.won: streaks[t.strategy] = max(1, streaks[t.strategy] + 1)
            else: streaks[t.strategy] = min(-1, streaks[t.strategy] - 1)
            ss.current_streak = streaks[t.strategy]
            ss.best_streak = max(ss.best_streak, streaks[t.strategy])
            ss.worst_streak = min(ss.worst_streak, streaks[t.strategy])
            if t.category: cat_stats[t.category]["total"] += 1; (t.won and cat_stats[t.category].__setitem__("wins", cat_stats[t.category]["wins"]+1))
            bucket_stats[t.strategy][t.price_bucket]["total"] += 1
            if t.won: bucket_stats[t.strategy][t.price_bucket]["wins"] += 1
        for name, ss in self.strategy_stats.items():
            if ss.total_trades > 0:
                ss.win_rate = ss.wins / ss.total_trades
                strat_trades = [t for t in self.trades if t.strategy == name]
                ss.avg_edge_predicted = sum(t.edge_predicted for t in strat_trades) / len(strat_trades)
                ss.avg_edge_actual = sum(t.edge_actual for t in strat_trades) / len(strat_trades)
                total_w = sum(math.exp(DECAY_RATE * (i - len(self.trades)))
                              for i, t in enumerate(self.trades) if t.strategy == name)
                if total_w > 0: ss.weighted_win_rate /= total_w; ss.weighted_avg_pnl /= total_w
        self.category_blacklist = set()
        for cat, data in cat_stats.items():
            if data["total"] >= MIN_TRADES_FOR_CONFIDENCE and data["wins"]/data["total"] < BLACKLIST_WIN_RATE:
                self.category_blacklist.add(cat)
        self.price_bucket_win_rates = {}
        for strat, buckets in bucket_stats.items():
            self.price_bucket_win_rates[strat] = {}
            for bucket, data in buckets.items():
                if data["total"] >= MIN_TRADES_FOR_CONFIDENCE:
                    self.price_bucket_win_rates[strat][bucket] = data["wins"] / data["total"]
        for name, ss in self.strategy_stats.items():
            if ss.total_trades < MIN_TRADES_FOR_CONFIDENCE: continue
            if ss.avg_edge_predicted > 0 and ss.avg_edge_actual != 0:
                cal = ss.avg_edge_actual / ss.avg_edge_predicted
                self.edge_multipliers[name] = max(0.3, min(3.0, 1.0 / max(cal, 0.01)))
            else: self.edge_multipliers[name] = 1.0
            wr = ss.weighted_win_rate
            if wr >= 0.8: self.size_multipliers[name] = 2.0
            elif wr >= 0.7: self.size_multipliers[name] = min(1.8, 0.5 + wr)
            elif wr >= 0.5: self.size_multipliers[name] = 1.0
            elif wr >= 0.3: self.size_multipliers[name] = 0.5
            else: self.size_multipliers[name] = 0.2

    @staticmethod
    def _price_bucket(price_cents):
        if price_cents <= 20: return "0-20"
        elif price_cents <= 40: return "20-40"
        elif price_cents <= 60: return "40-60"
        elif price_cents <= 80: return "60-80"
        else: return "80-100"

    def save(self):
        data = {"trades": [asdict(t) for t in self.trades],
                "edge_multipliers": self.edge_multipliers,
                "size_multipliers": self.size_multipliers,
                "ticker_scores": self.ticker_scores}
        try:
            with open(self.learn_path, "w") as f: json.dump(data, f, indent=2)
        except Exception as e: logger.error("Failed to save: %s", e)

    def load(self):
        if not os.path.exists(self.learn_path): return
        try:
            with open(self.learn_path) as f: data = json.load(f)
            self.trades = []
            for t in data.get("trades", []):
                t.setdefault("volume_at_entry", 0); t.setdefault("hold_time_hours", 0.0)
                self.trades.append(TradeRecord(**t))
            self.edge_multipliers = data.get("edge_multipliers", {})
            self.size_multipliers = data.get("size_multipliers", {})
            self.ticker_scores = data.get("ticker_scores", {})
            self._recompute()
        except Exception as e: logger.error("Failed to load: %s", e)
