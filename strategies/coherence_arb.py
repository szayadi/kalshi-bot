"""Strategy 1: Coherence Arbitrage (Marginal Polytope Method).

Implements the core arbitrage detection from Kroer et al. (EC'16):

  Prices are COHERENT if they lie in the marginal polytope M = conv(Z),
  where Z is the set of valid payoff vectors. For mutually exclusive events
  on Kalshi, M is the probability simplex (prices must sum to 1.0).

  When prices are INCOHERENT (sum ≠ 1.0), Proposition 2.4 tells us:
    - The maximum guaranteed profit = D(μ* || θ), the Bregman divergence
    - The optimal trade moves prices to μ* (the Bregman projection onto M)

This replaces the naive "sum < 100" Dutch Book check with:
  1. Bregman divergence to QUANTIFY exact arbitrage magnitude
  2. KL divergence to RANK opportunities by information-theoretic distance
  3. Kelly criterion (calibrated by divergence) for SIZING

The divergence is more powerful than a simple gap check because it captures
how DISTRIBUTED the mispricing is — a 5c gap spread evenly across 10 outcomes
is more exploitable than a 5c gap concentrated in one illiquid outcome.
"""

import logging
import math
from datetime import datetime, timezone, timedelta

from client import KalshiClient
from math_engine import (
    coherence_gap,
    kl_divergence,
    project_simplex,
    kelly_count,
    compute_edge,
)
from strategies.base import BaseStrategy

logger = logging.getLogger(__name__)

# Minimum Bregman divergence to act on (filters noise)
MIN_DIVERGENCE = 0.001  # ~0.1% guaranteed profit
# Minimum gap in cents after fees
MIN_NET_PROFIT_CENTS = 1


class CoherenceArbStrategy(BaseStrategy):
    """Multi-outcome arbitrage using marginal polytope coherence."""

    name = "coherence_arb"

    def scan(self) -> list[dict]:
        signals = []

        try:
            events = self.client.get_all_events(status="open", max_pages=10)
        except Exception as e:
            logger.error("[coherence_arb] Failed to fetch events: %s", e)
            return signals

        logger.info("[coherence_arb] Scanning %d events for incoherent prices",
                     len(events))

        for event in events:
            try:
                sigs = self._evaluate_event(event)
                signals.extend(sigs)
            except Exception as e:
                logger.debug("[coherence_arb] Error on event: %s", e)

        # Rank by Bregman divergence (highest profit first)
        signals.sort(key=lambda s: s.get("divergence", 0), reverse=True)
        logger.info("[coherence_arb] Found %d coherence violations", len(signals))
        return signals

    def _is_fast_resolving(self, markets: list[dict]) -> bool:
        cutoff = datetime.now(timezone.utc) + timedelta(
            days=self.cfg.max_days_to_resolve)
        found_any = False
        for m in markets:
            for field in ("expected_expiration_time", "close_time",
                          "latest_expiration_time", "expiration_time",
                          "end_date_time", "settlement_timer_expiration_time"):
                ts = m.get(field)
                if ts:
                    found_any = True
                    try:
                        if isinstance(ts, str):
                            dt = datetime.fromisoformat(
                                ts.replace("Z", "+00:00"))
                        else:
                            dt = datetime.fromtimestamp(ts, tz=timezone.utc)
                        if dt <= cutoff:
                            return True
                    except (ValueError, TypeError, OSError):
                        continue
        return not found_any

    def _has_volume(self, markets: list[dict]) -> bool:
        total = 0
        for m in markets:
            total += max(int(m.get("volume_24h", 0) or 0),
                         int(m.get("volume", 0) or 0))
        return total >= self.cfg.min_volume_24h

    def _evaluate_event(self, event: dict) -> list[dict]:
        """Apply marginal polytope coherence check to a multi-outcome event.

        Steps:
          1. Collect YES ask prices for all outcomes
          2. Compute coherence gap and Bregman divergence
          3. If D(μ*||p) > threshold, compute fee-adjusted profit
          4. Size with Kelly criterion using divergence as confidence
        """
        markets = event.get("markets", [])
        if not markets or len(markets) < 2:
            return []

        if not event.get("mutually_exclusive", False):
            return []

        if not self._is_fast_resolving(markets):
            return []
        if not self._has_volume(markets):
            return []

        event_ticker = event.get("event_ticker", "")
        event_title = event.get("title", "Unknown")
        category = event.get("category", "")
        series_ticker = event.get("series_ticker", "")

        # Already have a position in this event?
        if self.tracker.get_event_exposure_cents(event_ticker) > 0:
            return []

        # ── Step 1: Collect prices ──
        market_data = []
        prices_cents = []

        for m in markets:
            ticker = m.get("ticker", "")
            status = m.get("status", "")
            if status not in ("open", "active"):
                continue

            yes_ask = m.get("yes_ask")
            if yes_ask is None:
                _, ask = self.client.get_best_bid_ask(ticker)
                if ask is None:
                    return []  # Can't price → skip event
                yes_ask = ask
            else:
                yes_ask = int(yes_ask)

            if yes_ask <= 0 or yes_ask >= 100:
                return []

            market_data.append({
                "ticker": ticker,
                "yes_ask": yes_ask,
                "question": m.get("yes_sub_title", m.get("title", "")),
            })
            prices_cents.append(yes_ask)

        if len(market_data) < 2:
            return []

        # ── Step 2: Coherence check via Bregman divergence ──
        gap_cents, div, coherent_prices = coherence_gap(prices_cents)

        # Only interested in buy-all arbitrage (gap > 0)
        if gap_cents <= 0:
            return []

        # ── Step 3: Fee-adjusted profit ──
        total_ask = sum(prices_cents)
        total_fee_cents = sum(
            self.client.calc_taker_fee(1, md["yes_ask"])
            for md in market_data
        )
        net_profit_cents = gap_cents - total_fee_cents
        net_profit_pct = net_profit_cents / total_ask if total_ask > 0 else 0

        if net_profit_cents < MIN_NET_PROFIT_CENTS:
            return []
        if net_profit_pct < self.get_min_edge():
            return []
        if div < MIN_DIVERGENCE:
            return []

        # ── Step 4: Kelly sizing ──
        # For arbitrage, "true probability" of winning = 1.0 (guaranteed)
        # But we use divergence magnitude to scale confidence
        # Higher divergence → more aggressive sizing
        bankroll_cents = int(self.cfg.bankroll * 100)
        max_cost_per_set = total_ask

        # Kelly for guaranteed profit: f = profit / cost
        kelly_frac = net_profit_cents / max_cost_per_set
        # Scale by divergence confidence (higher div = more sets)
        div_confidence = min(1.0, div / 0.05)  # Saturates at 5% divergence
        adjusted_frac = kelly_frac * (0.5 + 0.5 * div_confidence)

        max_bet_cents = int(self.cfg.max_bet_size * 100)
        sets_by_kelly = max(1, int(adjusted_frac * bankroll_cents / max_cost_per_set))
        sets_by_limit = max(1, max_bet_cents // max_cost_per_set)
        sets = min(sets_by_kelly, sets_by_limit)

        # ── Build signals for each outcome ──
        signals = []
        for i, md in enumerate(market_data):
            signals.append({
                "ticker": md["ticker"],
                "event_ticker": event_ticker,
                "side": "yes",
                "action": "buy",
                "price_cents": md["yes_ask"],
                "count": sets,
                "edge": net_profit_pct,
                "divergence": div,
                "reason": (
                    f"Coherence arb: {event_title} | "
                    f"Σasks={total_ask}c gap={gap_cents:.0f}c | "
                    f"D(μ*||p)={div:.4f} | "
                    f"net={net_profit_cents:.1f}c/set ({net_profit_pct:.1%}) | "
                    f"fair={coherent_prices[i]:.3f} vs mkt={prices_cents[i]/100:.2f}"
                ),
                "question": md["question"],
                "category": category,
                "series_ticker": series_ticker,
            })

        return signals
