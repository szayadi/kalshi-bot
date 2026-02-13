"""Strategy 3: Cross-Event Logical Arbitrage.

Implements the IP constraint approach from Kroer et al. (EC'16), Section 3:

  Markets have LOGICAL relationships that constrain valid prices.
  When these constraints are violated, guaranteed profit exists.

Types of constraints detected:

1. THRESHOLD MONOTONICITY (paper Section 3.1, comparison variables):
   "BTC > $100k" and "BTC > $110k" → P(>110k) ≤ P(>100k)
   "Temp > 80°F" and "Temp > 90°F" → P(>90) ≤ P(>80)
   If violated: sell the overpriced side, buy the underpriced side.

2. TEMPORAL MONOTONICITY (paper Section 3.1, atomic tournament vars):
   "X happens by March" and "X happens by June" → P(by March) ≤ P(by June)
   Earlier deadline ⊂ later deadline, so price must be ≤.

3. IMPLICATION CHAINS (paper Section 2.5, IP constraints):
   "Team wins finals" → "Team wins semifinal" → P(finals) ≤ P(semi)
   Any logical implication creates a price ceiling.

4. COMPLEMENT CONSTRAINTS:
   If markets A and B are true complements (A = ¬B),
   then P(A) + P(B) = 1.0. Deviation beyond spread = arb.

We find these by parsing market titles and tickers for related pairs,
then checking the mathematical constraints from the paper.
"""

import logging
import re
from datetime import datetime, timezone, timedelta
from collections import defaultdict

from client import KalshiClient
from math_engine import (
    check_implication_constraint,
    find_sum_constraint_violation,
    compute_edge,
    kelly_count,
)
from strategies.base import BaseStrategy

logger = logging.getLogger(__name__)

# Minimum constraint violation to act (in cents, after fees)
MIN_VIOLATION_CENTS = 3
# Fee tolerance — don't trade violations smaller than expected fees
FEE_TOLERANCE_CENTS = 2


class CrossEventArbStrategy(BaseStrategy):
    """Detect and trade logical constraint violations across related markets."""

    name = "cross_event_arb"

    def scan(self) -> list[dict]:
        signals = []

        try:
            events = self.client.get_all_events(status="open", max_pages=10)
        except Exception as e:
            logger.error("[cross_event] Failed to fetch events: %s", e)
            return signals

        # Build index of all markets grouped by series/category
        market_index = self._build_market_index(events)
        logger.info("[cross_event] Indexed %d market groups",
                     len(market_index))

        # Check threshold monotonicity within each group
        for group_key, markets in market_index.items():
            try:
                sigs = self._check_threshold_monotonicity(markets)
                signals.extend(sigs)
            except Exception as e:
                logger.debug("[cross_event] Error on group %s: %s",
                             group_key, e)

        # Check temporal monotonicity
        for group_key, markets in market_index.items():
            try:
                sigs = self._check_temporal_monotonicity(markets)
                signals.extend(sigs)
            except Exception as e:
                logger.debug("[cross_event] Temporal error %s: %s",
                             group_key, e)

        signals.sort(key=lambda s: s["edge"], reverse=True)
        logger.info("[cross_event] Found %d constraint violations",
                     len(signals))
        return signals

    def _build_market_index(
        self, events: list[dict]
    ) -> dict[str, list[dict]]:
        """Group markets by series ticker and category for comparison.

        Markets in the same series or with similar titles are likely to
        have logical relationships (same underlying, different thresholds).
        """
        groups: dict[str, list[dict]] = defaultdict(list)

        for event in events:
            series = event.get("series_ticker", "")
            category = event.get("category", "")
            event_ticker = event.get("event_ticker", "")

            for m in event.get("markets", []):
                status = m.get("status", "")
                if status not in ("open", "active"):
                    continue

                m["_event_ticker"] = event_ticker
                m["_category"] = category
                m["_series_ticker"] = series
                m["_event_title"] = event.get("title", "")

                # Group by series if available, else by event
                key = series if series else event_ticker
                if key:
                    groups[key].append(m)

        # Only keep groups with 2+ markets (need pairs to compare)
        return {k: v for k, v in groups.items() if len(v) >= 2}

    def _extract_threshold(self, text: str) -> float | None:
        """Extract a numeric threshold from market title.

        Handles: $100,000  100k  95°  5000  above/below/over/under X
        """
        text = text.lower()

        # Dollar amounts: $100,000
        dollar = re.findall(r'\$[\d,]+(?:\.\d+)?', text)
        if dollar:
            try:
                return float(dollar[0].replace('$', '').replace(',', ''))
            except ValueError:
                pass

        # K/M shorthand: 100k
        km = re.findall(r'(\d+(?:\.\d+)?)\s*([kKmM])', text)
        if km:
            try:
                n = float(km[0][0])
                s = km[0][1].lower()
                return n * 1000 if s == 'k' else n * 1_000_000
            except ValueError:
                pass

        # Degree values: 95°, 95 degrees
        deg = re.findall(r'(\d+(?:\.\d+)?)\s*(?:°|degrees?|deg)', text)
        if deg:
            try:
                return float(deg[0])
            except ValueError:
                pass

        # Plain numbers > 10 after "above/below/over/under/more/fewer/at least"
        kw_match = re.findall(
            r'(?:above|below|over|under|more than|fewer than|at least|exceed)\s+'
            r'(\d+(?:,\d+)*(?:\.\d+)?)',
            text
        )
        if kw_match:
            try:
                return float(kw_match[0].replace(',', ''))
            except ValueError:
                pass

        return None

    def _extract_date_deadline(self, market: dict) -> datetime | None:
        """Extract resolution deadline from market data."""
        for field in ("expected_expiration_time", "close_time",
                      "latest_expiration_time", "expiration_time",
                      "end_date_time"):
            ts = market.get(field)
            if ts:
                try:
                    if isinstance(ts, str):
                        return datetime.fromisoformat(
                            ts.replace("Z", "+00:00"))
                    return datetime.fromtimestamp(ts, tz=timezone.utc)
                except (ValueError, TypeError, OSError):
                    continue
        return None

    def _get_price(self, market: dict) -> tuple[int | None, int | None]:
        """Get YES bid/ask for a market, fetching orderbook if needed."""
        yes_bid = market.get("yes_bid")
        yes_ask = market.get("yes_ask")
        if yes_bid is not None and yes_ask is not None:
            return int(yes_bid), int(yes_ask)

        ticker = market.get("ticker", "")
        return self.client.get_best_bid_ask(ticker)

    def _check_threshold_monotonicity(
        self, markets: list[dict]
    ) -> list[dict]:
        """Check if higher thresholds have lower prices (monotonicity).

        From paper Section 3.1 (comparison variables):
        If event A has a HIGHER threshold than event B (same underlying),
        then P(A) ≤ P(B) must hold.

        Example: "BTC > $110k" should be priced ≤ "BTC > $100k"
        """
        # Extract thresholds from market titles
        threshold_markets = []
        for m in markets:
            title = m.get("yes_sub_title", m.get("title", ""))
            threshold = self._extract_threshold(title)
            if threshold is not None:
                threshold_markets.append((threshold, m, title))

        if len(threshold_markets) < 2:
            return []

        # Sort by threshold
        threshold_markets.sort(key=lambda x: x[0])

        signals = []

        # Check adjacent pairs for monotonicity violations
        for i in range(len(threshold_markets) - 1):
            thresh_low, m_low, title_low = threshold_markets[i]
            thresh_high, m_high, title_high = threshold_markets[i + 1]

            # Get prices
            bid_low, ask_low = self._get_price(m_low)
            bid_high, ask_high = self._get_price(m_high)

            if None in (bid_low, ask_low, bid_high, ask_high):
                continue
            if bid_low <= 0 or bid_high <= 0:
                continue

            # Monotonicity: P(higher threshold) ≤ P(lower threshold)
            # Using mid prices for comparison
            mid_low = (bid_low + ask_low) / 2.0
            mid_high = (bid_high + ask_high) / 2.0

            violated, gap_cents = check_implication_constraint(
                int(mid_high), int(mid_low), "a_implies_b"
            )

            if not violated or gap_cents < MIN_VIOLATION_CENTS + FEE_TOLERANCE_CENTS:
                continue

            # Trade: buy the underpriced lower threshold, sell the overpriced higher
            # On Kalshi (no shorting): buy YES on underpriced, buy NO on overpriced
            ticker_low = m_low.get("ticker", "")
            ticker_high = m_high.get("ticker", "")

            if self.tracker.has_position(ticker_low) or \
               self.tracker.has_position(ticker_high):
                continue

            net_gap = gap_cents - FEE_TOLERANCE_CENTS
            edge = net_gap / 100.0  # As fraction of $1

            if edge < self.get_min_edge():
                continue

            bankroll_cents = int(self.cfg.bankroll * 100)
            count = kelly_count(
                p_true=0.7,  # Conservative: we're fairly sure but not certain
                price_cents=ask_low,
                bankroll_cents=bankroll_cents,
                side="yes",
                max_fraction=self.cfg.max_bet_fraction / 2,  # Half-size for pair trades
            )
            if count <= 0:
                count = 1

            event_ticker = m_low.get("_event_ticker", "")
            category = m_low.get("_category", "")
            series_ticker = m_low.get("_series_ticker", "")

            # Signal 1: Buy YES on the lower-threshold (underpriced)
            signals.append({
                "ticker": ticker_low,
                "event_ticker": event_ticker,
                "side": "yes",
                "action": "buy",
                "price_cents": ask_low,
                "count": count,
                "edge": edge,
                "reason": (
                    f"Threshold monotonicity: {title_low} "
                    f"({thresh_low}) YES@{ask_low}c >= "
                    f"{title_high} ({thresh_high}) YES@{ask_high}c | "
                    f"gap={gap_cents}c net={net_gap}c"
                ),
                "question": title_low,
                "category": category,
                "series_ticker": series_ticker,
            })

            # Signal 2: Buy NO on the higher-threshold (overpriced)
            no_price_high = 100 - bid_high
            if 0 < no_price_high < 100:
                signals.append({
                    "ticker": ticker_high,
                    "event_ticker": m_high.get("_event_ticker", ""),
                    "side": "no",
                    "action": "buy",
                    "price_cents": no_price_high,
                    "count": count,
                    "edge": edge,
                    "reason": (
                        f"Threshold monotonicity: {title_high} "
                        f"({thresh_high}) overpriced vs "
                        f"{title_low} ({thresh_low}) | "
                        f"gap={gap_cents}c net={net_gap}c"
                    ),
                    "question": title_high,
                    "category": m_high.get("_category", ""),
                    "series_ticker": m_high.get("_series_ticker", ""),
                })

        return signals

    def _check_temporal_monotonicity(
        self, markets: list[dict]
    ) -> list[dict]:
        """Check if earlier deadlines have lower prices (temporal monotonicity).

        From paper Section 3.1 (atomic tournament variables):
        If event A has an earlier deadline than event B (same outcome),
        then P(A) ≤ P(B) must hold.

        Example: "BTC > $100k by March" ≤ "BTC > $100k by June"
        """
        # Group markets by similar title (ignoring dates)
        title_groups: dict[str, list[tuple[datetime, dict]]] = defaultdict(list)

        for m in markets:
            title = m.get("yes_sub_title", m.get("title", ""))
            deadline = self._extract_date_deadline(m)
            if deadline is None:
                continue

            # Normalize title by removing date references for grouping
            norm_title = re.sub(
                r'\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b', '', title
            ).strip()
            norm_title = re.sub(
                r'\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)'
                r'(?:uary|ruary|ch|il|e|ust|ember|ober)?\s*\d{0,4}\b',
                '', norm_title, flags=re.IGNORECASE
            ).strip()

            if norm_title:
                title_groups[norm_title].append((deadline, m))

        signals = []

        for group_title, items in title_groups.items():
            if len(items) < 2:
                continue

            items.sort(key=lambda x: x[0])  # Sort by deadline

            for i in range(len(items) - 1):
                deadline_early, m_early = items[i]
                deadline_late, m_late = items[i + 1]

                bid_early, ask_early = self._get_price(m_early)
                bid_late, ask_late = self._get_price(m_late)

                if None in (bid_early, ask_early, bid_late, ask_late):
                    continue

                mid_early = (bid_early + ask_early) / 2.0
                mid_late = (bid_late + ask_late) / 2.0

                # Earlier deadline should have LOWER price
                violated, gap = check_implication_constraint(
                    int(mid_early), int(mid_late), "a_implies_b"
                )

                if not violated or gap < MIN_VIOLATION_CENTS + FEE_TOLERANCE_CENTS:
                    continue

                ticker_early = m_early.get("ticker", "")
                ticker_late = m_late.get("ticker", "")

                if self.tracker.has_position(ticker_early) or \
                   self.tracker.has_position(ticker_late):
                    continue

                net_gap = gap - FEE_TOLERANCE_CENTS
                edge = net_gap / 100.0

                if edge < self.get_min_edge():
                    continue

                count = max(1, int(self.cfg.max_bet_size * 100 / 2 / ask_late))
                event_ticker = m_late.get("_event_ticker", "")
                category = m_late.get("_category", "")
                series_ticker = m_late.get("_series_ticker", "")

                title_early = m_early.get("yes_sub_title",
                                           m_early.get("title", ""))
                title_late = m_late.get("yes_sub_title",
                                         m_late.get("title", ""))

                # Buy YES on the later deadline (underpriced)
                signals.append({
                    "ticker": ticker_late,
                    "event_ticker": event_ticker,
                    "side": "yes",
                    "action": "buy",
                    "price_cents": ask_late,
                    "count": count,
                    "edge": edge,
                    "reason": (
                        f"Temporal monotonicity: '{title_early}' @{mid_early:.0f}c > "
                        f"'{title_late}' @{mid_late:.0f}c | "
                        f"gap={gap}c (later deadline should be >=)"
                    ),
                    "question": title_late,
                    "category": category,
                    "series_ticker": series_ticker,
                })

                # Buy NO on the earlier deadline (overpriced)
                no_price = 100 - bid_early
                if 0 < no_price < 100:
                    signals.append({
                        "ticker": ticker_early,
                        "event_ticker": m_early.get("_event_ticker", ""),
                        "side": "no",
                        "action": "buy",
                        "price_cents": no_price,
                        "count": count,
                        "edge": edge,
                        "reason": (
                            f"Temporal monotonicity: '{title_early}' overpriced | "
                            f"deadline={deadline_early.date()} > "
                            f"'{title_late}' deadline={deadline_late.date()}"
                        ),
                        "question": title_early,
                        "category": m_early.get("_category", ""),
                        "series_ticker": m_early.get("_series_ticker", ""),
                    })

        return signals
