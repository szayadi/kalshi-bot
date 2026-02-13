"""Strategy 2: LMSR Fair Value Trading.

Uses the Logarithmic Market Scoring Rule as an independent fair-value model
to detect mispricings in individual binary markets.

From Kroer et al., the LMSR cost function:
    C(θ) = b · ln(Σ exp(θ_i / b))

produces prices via softmax:
    p_i(θ) = exp(θ_i / b) / Σ exp(θ_j / b)

We treat recent trades as sequential updates to an LMSR state.
The resulting LMSR price is our best estimate of the true probability.
When the current market price deviates from LMSR fair value by more
than fees, we trade the gap.

This REPLACES both the old tail_bets and momentum strategies with a
single, mathematically grounded approach:

  - Tail bets → detected when LMSR fair value is near 0 or 1 and
    market price hasn't caught up
  - Momentum → detected when recent trades push LMSR fair value
    consistently away from the current market price

Sizing uses Kelly criterion calibrated by the Bregman divergence
between fair value and market price.
"""

import logging
import math
from datetime import datetime, timezone, timedelta

from client import KalshiClient
from math_engine import (
    lmsr_fair_price_from_trades,
    lmsr_fair_price_from_price_series,
    compute_edge,
    kelly_count,
    kl_divergence,
    bayesian_update,
)
from strategies.base import BaseStrategy

logger = logging.getLogger(__name__)

# LMSR model parameters
LMSR_LIQUIDITY_B = 25.0   # Liquidity param — lower = faster reaction to trades
LMSR_DECAY = 0.93         # Recency weighting — recent trades matter more

# Minimum divergence between fair value and market to trade
MIN_PRICE_DIVERGENCE = 0.04   # 4 cents minimum deviation
# Minimum edge after fees to act
MIN_EDGE_AFTER_FEES = 0.02    # 2% minimum expected profit
# Fair value extremes that indicate near-certain outcomes
TAIL_THRESHOLD_HIGH = 0.88    # LMSR says >88% YES → look for cheap YES
TAIL_THRESHOLD_LOW = 0.12     # LMSR says <12% YES → look for cheap NO

# Volume requirements
MIN_TRADES_FOR_MODEL = 5      # Need at least 5 trades to build a model
MIN_VOLUME_24H = 30           # Minimum 24h volume

# Urgency: markets resolving sooner get boosted edge
URGENCY_HOURS = 48


class LMSRValueStrategy(BaseStrategy):
    """Trade the gap between LMSR fair value and market price."""

    name = "lmsr_value"
    use_research = True  # Validate with external data

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Cache fair values across cycles to detect persistent mispricings
        self._fair_value_cache: dict[str, list[float]] = {}

    def scan(self) -> list[dict]:
        signals = []

        try:
            markets = self.client.get_all_markets(status="open", max_pages=10)
        except Exception as e:
            logger.error("[lmsr_value] Failed to fetch markets: %s", e)
            return signals

        candidates = [m for m in markets if self._is_candidate(m)]
        logger.info("[lmsr_value] Evaluating %d candidates (from %d markets)",
                     len(candidates), len(markets))

        for market in candidates:
            try:
                sig = self._evaluate_market(market)
                if sig:
                    signals.append(sig)
            except Exception as e:
                logger.debug("[lmsr_value] Error on %s: %s",
                             market.get("ticker", ""), e)

        signals.sort(key=lambda s: s["edge"], reverse=True)
        logger.info("[lmsr_value] Found %d value signals", len(signals))
        return signals

    def _resolves_soon(self, market: dict) -> bool:
        cutoff = datetime.now(timezone.utc) + timedelta(
            days=self.cfg.max_days_to_resolve)
        for field in ("expected_expiration_time", "close_time",
                      "latest_expiration_time", "expiration_time",
                      "end_date_time", "settlement_timer_expiration_time"):
            ts = market.get(field)
            if ts:
                try:
                    if isinstance(ts, str):
                        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                    else:
                        dt = datetime.fromtimestamp(ts, tz=timezone.utc)
                    if dt <= cutoff:
                        return True
                    else:
                        return False
                except (ValueError, TypeError, OSError):
                    continue
        return True  # No time field → accept

    def _hours_to_resolve(self, market: dict) -> float:
        now = datetime.now(timezone.utc)
        for field in ("expected_expiration_time", "close_time",
                      "latest_expiration_time", "expiration_time",
                      "end_date_time", "settlement_timer_expiration_time"):
            ts = market.get(field)
            if ts:
                try:
                    if isinstance(ts, str):
                        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                    else:
                        dt = datetime.fromtimestamp(ts, tz=timezone.utc)
                    hours = (dt - now).total_seconds() / 3600.0
                    if hours > 0:
                        return hours
                except (ValueError, TypeError, OSError):
                    continue
        return 9999.0

    def _is_candidate(self, market: dict) -> bool:
        """Quick filter before expensive trade-history fetch."""
        if market.get("status", "") not in ("open", "active"):
            return False
        if not self._resolves_soon(market):
            return False

        vol24 = int(market.get("volume_24h", 0) or 0)
        volume = int(market.get("volume", 0) or 0)
        if vol24 < MIN_VOLUME_24H and volume < self.cfg.min_volume_24h:
            return False

        ticker = market.get("ticker", "")
        if self.tracker.has_position(ticker):
            return False

        return True

    def _evaluate_market(self, market: dict) -> dict | None:
        """Build LMSR model from trades and compare to market price.

        Steps:
          1. Fetch recent trades for this market
          2. Feed them into the LMSR fair-value model
          3. Compute divergence between fair value and market price
          4. If divergence > threshold, compute edge and size with Kelly
        """
        ticker = market.get("ticker", "")

        # ── Get current market price ──
        yes_bid = market.get("yes_bid")
        yes_ask = market.get("yes_ask")
        if yes_bid is not None and yes_ask is not None:
            yes_bid, yes_ask = int(yes_bid), int(yes_ask)
        else:
            yes_bid, yes_ask = self.client.get_best_bid_ask(ticker)
            if yes_bid is None or yes_ask is None:
                return None

        if yes_bid <= 0 or yes_ask <= 0 or yes_ask >= 100:
            return None

        mid_cents = (yes_bid + yes_ask) / 2.0
        market_prob = mid_cents / 100.0

        # ── Fetch trade history ──
        trades = self.client.get_trades(ticker, limit=100)
        if not trades or len(trades) < MIN_TRADES_FOR_MODEL:
            # Fallback: try price-series approach if we have cached data
            return self._evaluate_from_cache(market, market_prob,
                                              yes_bid, yes_ask)

        # ── Build LMSR fair value ──
        fair_prob = lmsr_fair_price_from_trades(
            trades, b=LMSR_LIQUIDITY_B, decay=LMSR_DECAY
        )
        if fair_prob is None:
            return None

        # Cache this fair value for cross-cycle tracking
        if ticker not in self._fair_value_cache:
            self._fair_value_cache[ticker] = []
        self._fair_value_cache[ticker].append(fair_prob)
        self._fair_value_cache[ticker] = self._fair_value_cache[ticker][-20:]

        # ── Check for persistent divergence ──
        # If fair value has been consistently above/below market for
        # multiple cycles, the signal is stronger
        persistence_boost = 1.0
        cache = self._fair_value_cache.get(ticker, [])
        if len(cache) >= 3:
            recent_fair = cache[-3:]
            if all(f > market_prob + 0.02 for f in recent_fair):
                persistence_boost = 1.3  # Persistent underpricing
            elif all(f < market_prob - 0.02 for f in recent_fair):
                persistence_boost = 1.3  # Persistent overpricing

        return self._generate_signal(
            market, fair_prob, market_prob, yes_bid, yes_ask,
            persistence_boost, trades
        )

    def _evaluate_from_cache(self, market: dict, market_prob: float,
                              yes_bid: int, yes_ask: int) -> dict | None:
        """Fallback: use cached price observations as a price series."""
        ticker = market.get("ticker", "")
        cache = self._fair_value_cache.get(ticker, [])
        if len(cache) < 3:
            # Not enough data yet — record current price for next cycle
            if ticker not in self._fair_value_cache:
                self._fair_value_cache[ticker] = []
            self._fair_value_cache[ticker].append(market_prob)
            return None

        # Use price series model
        price_cents = [int(p * 100) for p in cache]
        fair_prob = lmsr_fair_price_from_price_series(
            price_cents, b=15.0, decay=0.90
        )
        if fair_prob is None:
            return None

        return self._generate_signal(
            market, fair_prob, market_prob, yes_bid, yes_ask,
            1.0, None
        )

    def _generate_signal(
        self,
        market: dict,
        fair_prob: float,
        market_prob: float,
        yes_bid: int,
        yes_ask: int,
        persistence_boost: float,
        trades: list | None,
    ) -> dict | None:
        """Generate a trade signal from fair value vs market price divergence."""
        ticker = market.get("ticker", "")
        divergence = abs(fair_prob - market_prob)

        if divergence < MIN_PRICE_DIVERGENCE:
            return None

        # ── Determine trade direction ──
        if fair_prob > market_prob:
            # LMSR says YES is underpriced → buy YES
            side = "yes"
            price_cents = yes_ask
            p_true = fair_prob
        else:
            # LMSR says YES is overpriced → buy NO
            side = "no"
            price_cents = 100 - yes_bid
            p_true = fair_prob  # Still the LMSR estimate of P(YES)

        if price_cents <= 0 or price_cents >= 100:
            return None

        # ── Compute edge ──
        edge = compute_edge(p_true, price_cents, side)

        # Apply persistence boost
        edge *= persistence_boost

        # Urgency boost for fast-resolving markets
        hours_left = self._hours_to_resolve(market)
        if hours_left <= URGENCY_HOURS:
            urgency = 1.0 + (URGENCY_HOURS - hours_left) / URGENCY_HOURS * 0.5
            edge *= min(urgency, 1.5)

        # Detect tail situations (near-certain outcomes)
        tail_label = ""
        if fair_prob >= TAIL_THRESHOLD_HIGH and side == "yes":
            tail_label = " [TAIL-YES]"
            edge *= 1.2  # Boost for high-confidence tail
        elif fair_prob <= TAIL_THRESHOLD_LOW and side == "no":
            tail_label = " [TAIL-NO]"
            edge *= 1.2

        if edge < max(MIN_EDGE_AFTER_FEES, self.get_min_edge()):
            return None

        # ── KL divergence for information-theoretic ranking ──
        market_dist = [market_prob, 1.0 - market_prob]
        fair_dist = [fair_prob, 1.0 - fair_prob]
        kl_div = kl_divergence(fair_dist, market_dist)

        # ── Kelly sizing ──
        bankroll_cents = int(self.cfg.bankroll * 100)
        count = kelly_count(
            p_true=p_true if side == "yes" else 1.0 - p_true,
            price_cents=price_cents,
            bankroll_cents=bankroll_cents,
            side=side,
            max_fraction=self.cfg.max_bet_fraction,
        )
        if count <= 0:
            # Kelly says no bet → edge too small for the odds
            return None

        # Metadata
        event_ticker = market.get("event_ticker", "")
        category = market.get("category", "")
        series_ticker = market.get("series_ticker", "")
        question = market.get("yes_sub_title", market.get("title", ticker))
        resolve_str = f"{hours_left:.0f}h" if hours_left < 9999 else "?"
        n_trades = len(trades) if trades else 0

        direction = "BUY YES" if side == "yes" else "BUY NO"

        return {
            "ticker": ticker,
            "event_ticker": event_ticker,
            "side": side,
            "action": "buy",
            "price_cents": price_cents,
            "count": count,
            "edge": edge,
            "divergence": kl_div,
            "reason": (
                f"LMSR{tail_label}: {direction} | "
                f"fair={fair_prob:.3f} mkt={market_prob:.3f} "
                f"Δ={divergence:.3f} | "
                f"KL={kl_div:.4f} edge={edge:.1%} | "
                f"Kelly={count}x@{price_cents}c | "
                f"trades={n_trades} resolves={resolve_str} | "
                f"{question}"
            ),
            "question": question,
            "category": category,
            "series_ticker": series_ticker,
        }
