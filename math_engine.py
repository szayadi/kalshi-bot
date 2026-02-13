"""Mathematical engine for prediction market trading.

Implements core formulas from Kroer et al. (EC'16):
"Arbitrage-Free Combinatorial Market Making via Integer Programming"

Key concepts adapted for a market TAKER on Kalshi:

1. LMSR (Logarithmic Market Scoring Rule)
   - Cost function: C(θ) = b · ln(Σ e^(θ_i/b))
   - Price function: p_i(θ) = e^(θ_i/b) / Σ e^(θ_j/b)   [softmax]
   - Used as a fair-value estimator from trade history

2. Bregman Divergence (KL Divergence for LMSR)
   - D(μ || θ) = Σ μ_i · ln(μ_i / p_i(θ))
   - Measures distance from coherent prices → quantifies arbitrage profit
   - D > 0 means arbitrage exists; D = exact max guaranteed profit

3. Marginal Polytope Coherence
   - Valid prices must lie in M = conv(Z), the convex hull of payoff vectors
   - For mutually exclusive events: prices must sum to 1.0
   - Violation = guaranteed profit opportunity

4. Kelly Criterion (calibrated by Bregman divergence)
   - f* = (b·p - q) / b  where p = true prob, b = odds, q = 1-p
   - Scaled by divergence confidence for position sizing

5. Cross-Event Logical Constraints
   - If event A ⊃ event B, then P(A) ≥ P(B)
   - Violations of logical monotonicity = arbitrage
"""

import math
from typing import Optional


# ─── LMSR Core Functions ────────────────────────────────────────

def lmsr_cost(theta: list[float], b: float) -> float:
    """LMSR cost function: C(θ) = b · ln(Σ exp(θ_i / b))

    From Hanson (2003, 2007). The potential function that determines
    how prices respond to trading volume.

    Args:
        theta: State vector (cumulative shares sold per outcome).
        b: Liquidity parameter. Higher b = slower price movement.

    Returns:
        Cost function value.
    """
    if not theta or b <= 0:
        return 0.0
    # Numerically stable: subtract max before exp
    max_t = max(t / b for t in theta)
    log_sum = max_t + math.log(sum(math.exp(t / b - max_t) for t in theta))
    return b * log_sum


def lmsr_prices(theta: list[float], b: float) -> list[float]:
    """LMSR price function (softmax): p_i = exp(θ_i/b) / Σ exp(θ_j/b)

    From paper Eq. (4) and Example 2.1.
    These are the instantaneous prices — the market's current probability
    estimates for each outcome.

    Args:
        theta: State vector.
        b: Liquidity parameter.

    Returns:
        Price vector (sums to 1.0, each entry in (0,1)).
    """
    if not theta or b <= 0:
        n = max(len(theta), 1)
        return [1.0 / n] * n
    # Numerically stable softmax
    max_t = max(t / b for t in theta)
    exp_vals = [math.exp(t / b - max_t) for t in theta]
    total = sum(exp_vals)
    return [e / total for e in exp_vals]


def lmsr_inverse_theta(prices: list[float], b: float) -> list[float]:
    """Inverse LMSR: recover θ from observed prices.

    Since p_i = exp(θ_i/b) / Z, we have θ_i = b · ln(p_i) + const.
    The constant cancels out in the softmax, so we set it to 0.

    Args:
        prices: Observed price vector (should sum to ~1.0).
        b: Liquidity parameter.

    Returns:
        Estimated state vector θ.
    """
    return [b * math.log(max(p, 1e-10)) for p in prices]


# ─── Bregman Divergence (KL Divergence for LMSR) ────────────────

def kl_divergence(p: list[float], q: list[float]) -> float:
    """KL(p || q) = Σ p_i · ln(p_i / q_i)

    This IS the Bregman divergence for LMSR (Example 2.3 in paper).
    It measures how far market prices q are from coherent prices p.

    Key property (Proposition 2.4):
        If D(μ* || θ) > 0, an arbitrage opportunity exists with
        guaranteed profit exactly equal to D(μ* || θ).

    Args:
        p: Target (coherent) distribution.
        q: Current (possibly incoherent) distribution.

    Returns:
        KL divergence (non-negative). 0 = prices are coherent.
    """
    if len(p) != len(q):
        return 0.0
    div = 0.0
    for pi, qi in zip(p, q):
        pi = max(pi, 1e-12)
        qi = max(qi, 1e-12)
        div += pi * math.log(pi / qi)
    return max(div, 0.0)


def bregman_divergence(mu: list[float], theta: list[float], b: float) -> float:
    """Full Bregman divergence: D(μ || θ) = R(μ) + C(θ) - θ · μ

    Where R(μ) = negative entropy for LMSR (Example 2.3).
    This is the EXACT maximum guaranteed arbitrage profit from state θ
    when the coherent prices are μ.

    Args:
        mu: Coherent price vector (in the marginal polytope M).
        theta: Current market state vector.
        b: Liquidity parameter.

    Returns:
        Bregman divergence value (= guaranteed profit in $).
    """
    # R(μ) = Σ μ_i · ln(μ_i) for LMSR (negative entropy)
    r_mu = sum(m * math.log(max(m, 1e-12)) for m in mu)
    # C(θ) = LMSR cost
    c_theta = lmsr_cost(theta, b)
    # θ · μ
    dot = sum(t * m for t, m in zip(theta, mu))
    return r_mu + c_theta - dot


# ─── Marginal Polytope & Coherence ──────────────────────────────

def project_simplex(prices: list[float]) -> list[float]:
    """Project prices onto the probability simplex.

    This is the Bregman projection for LMSR: find the nearest coherent
    price vector μ* ∈ M to the current prices.

    For the simple case of mutually exclusive outcomes, M is the simplex,
    and projection is just normalization.

    For more complex constraint sets, this would need the Frank-Wolfe
    algorithm from the paper (Algorithm 2). We implement the simple case
    since Kalshi events are typically simple mutually-exclusive sets.

    Args:
        prices: Current market prices (may not sum to 1).

    Returns:
        Projected prices (sum to 1, all non-negative).
    """
    total = sum(prices)
    if total <= 0:
        n = len(prices)
        return [1.0 / n] * n
    return [p / total for p in prices]


def coherence_gap(prices_cents: list[int]) -> tuple[float, float, list[float]]:
    """Compute the coherence gap and Bregman divergence for multi-outcome prices.

    This is the core arbitrage detection from the paper.
    For mutually exclusive events, coherent prices must sum to 100c.

    Args:
        prices_cents: YES prices in cents for each outcome in a
                      mutually exclusive event.

    Returns:
        (gap_cents, bregman_div, coherent_prices)
        - gap_cents: 100 - sum(prices). Positive = buy-all-outcomes arbitrage.
        - bregman_div: KL divergence measuring arbitrage magnitude.
        - coherent_prices: The Bregman-projected prices (sum to 1.0).
    """
    if not prices_cents:
        return 0.0, 0.0, []

    total = sum(prices_cents)
    gap_cents = 100.0 - total

    # Convert to probabilities
    market_probs = [p / 100.0 for p in prices_cents]
    coherent = project_simplex(market_probs)

    # Bregman divergence = exact max guaranteed profit (as fraction of $1)
    div = kl_divergence(coherent, market_probs) if total > 0 else 0.0

    return gap_cents, div, coherent


# ─── LMSR Fair Value Estimation ──────────────────────────────────

def lmsr_fair_price_from_trades(
    trades: list[dict],
    b: float = 30.0,
    decay: float = 0.95,
) -> Optional[float]:
    """Estimate the fair YES probability using LMSR as an information aggregator.

    Models the market as an LMSR that processes each trade sequentially.
    Each trade updates the state θ in proportion to the traded price and
    volume, with exponential recency weighting.

    This is the key insight from the paper applied to market TAKING:
    use LMSR not as the pricing mechanism, but as an independent fair-value
    model. When the model's price diverges from the market, trade the gap.

    Args:
        trades: List of recent trades, each with:
            - 'yes_price' (int, cents): price of YES contract
            - 'count' (int): number of contracts
            - 'taker_side' (str): 'yes' or 'no'
        b: Liquidity parameter (higher = smoother, more conservative).
        decay: Exponential decay for recency weighting (0.9-0.99).

    Returns:
        Fair YES price as probability (0.0 to 1.0), or None if no trades.
    """
    if not trades:
        return None

    # Start from uniform prior: θ = [0, 0] → p = [0.5, 0.5]
    theta_yes = 0.0
    theta_no = 0.0

    for i, trade in enumerate(trades):
        # Recency weight: most recent trade has weight 1.0
        weight = decay ** (len(trades) - 1 - i)

        price_cents = trade.get("yes_price", 50)
        count = trade.get("count", 1)
        side = trade.get("taker_side", "yes")

        # Convert price to implied probability
        p_implied = price_cents / 100.0

        # The trade reveals information: someone is willing to pay p for YES
        # (or 1-p for NO). Update θ proportionally.
        # This follows the LMSR update rule: buying YES at price p
        # moves θ_yes up by the trade's "information content"
        info_weight = weight * math.log(max(count, 1) + 1)

        if side == "yes":
            # Buying YES → bullish signal proportional to price paid
            theta_yes += info_weight * p_implied
            theta_no += info_weight * (1.0 - p_implied) * 0.3  # Weak counter-signal
        else:
            # Buying NO → bearish signal
            theta_no += info_weight * (1.0 - p_implied)
            theta_yes += info_weight * p_implied * 0.3

    # Compute LMSR fair price
    prices = lmsr_prices([theta_yes, theta_no], b)
    return prices[0]  # P(YES)


def lmsr_fair_price_from_price_series(
    prices_cents: list[int],
    b: float = 20.0,
    decay: float = 0.92,
) -> Optional[float]:
    """Estimate fair value from a series of price observations.

    Simplified version when we only have price snapshots (no trade details).
    Uses exponentially weighted LMSR aggregation.

    Args:
        prices_cents: Time-ordered YES prices in cents.
        b: Liquidity parameter.
        decay: Recency decay.

    Returns:
        Fair YES price as probability (0.0 to 1.0).
    """
    if not prices_cents:
        return None

    theta_yes = 0.0
    theta_no = 0.0

    for i, price in enumerate(prices_cents):
        weight = decay ** (len(prices_cents) - 1 - i)
        p = price / 100.0
        theta_yes += weight * math.log(max(p, 1e-6))
        theta_no += weight * math.log(max(1.0 - p, 1e-6))

    prices = lmsr_prices([theta_yes, theta_no], b)
    return prices[0]


# ─── Kelly Criterion ─────────────────────────────────────────────

def kelly_fraction(
    p_true: float,
    price_cents: int,
    side: str = "yes",
    fee_pct: float = 0.07,
) -> float:
    """Kelly-optimal bet fraction, adjusted for Kalshi fees.

    The Kelly criterion maximizes long-run growth rate:
        f* = (b·p - q) / b
    where b = net odds, p = true probability, q = 1-p.

    We use HALF-Kelly (f*/2) for practical safety — full Kelly has
    high variance and assumes perfect probability estimates.

    Args:
        p_true: Our estimate of the true probability of the outcome.
        price_cents: Price we'd pay per contract (in cents).
        side: 'yes' or 'no'.
        fee_pct: Fee rate (Kalshi formula: 0.07 * P * (1-P)).

    Returns:
        Optimal fraction of bankroll to bet (0.0 to ~0.25).
        Returns 0.0 if no edge.
    """
    if price_cents <= 0 or price_cents >= 100:
        return 0.0

    cost = price_cents / 100.0  # What we pay
    payout = 1.0  # Binary contract pays $1

    # Fee per contract
    fee = fee_pct * cost * (1.0 - cost)
    net_cost = cost + fee

    if net_cost >= payout:
        return 0.0

    if side == "yes":
        p = p_true
    else:
        p = 1.0 - p_true

    # Net odds: what we win / what we risk
    win_amount = payout - net_cost  # Profit if we win
    # Kelly: f = p/cost - (1-p)/(1-cost)... simplified:
    # f = (p * payout - net_cost) / (payout - net_cost)... no:
    # Standard Kelly for binary bet: f = (p·b - q) / b
    # where b = win/risk ratio, q = 1-p
    b_odds = win_amount / net_cost
    q = 1.0 - p

    kelly = (b_odds * p - q) / b_odds if b_odds > 0 else 0.0

    # HALF-Kelly for safety (less variance, still profitable)
    half_kelly = kelly / 2.0

    # Clamp to reasonable range
    return max(0.0, min(half_kelly, 0.25))


def kelly_count(
    p_true: float,
    price_cents: int,
    bankroll_cents: int,
    side: str = "yes",
    max_fraction: float = 0.15,
) -> int:
    """Compute Kelly-optimal number of contracts.

    Args:
        p_true: Our estimated true probability.
        price_cents: Cost per contract in cents.
        bankroll_cents: Total bankroll in cents.
        side: 'yes' or 'no'.
        max_fraction: Hard cap on bankroll fraction (risk limit).

    Returns:
        Number of contracts to buy.
    """
    if price_cents <= 0 or bankroll_cents <= 0:
        return 0

    frac = kelly_fraction(p_true, price_cents, side)
    frac = min(frac, max_fraction)

    bet_cents = int(frac * bankroll_cents)
    count = bet_cents // price_cents
    return max(0, count)


# ─── Edge Computation ────────────────────────────────────────────

def compute_edge(
    p_true: float,
    price_cents: int,
    side: str = "yes",
    fee_pct: float = 0.07,
) -> float:
    """Compute the expected edge (expected profit per dollar risked).

    Edge = E[profit] / cost
        = (p_true * payout - cost - fee) / cost

    This is the fundamental signal metric. A positive edge means
    we expect to profit in the long run.

    Args:
        p_true: Our estimated true probability of YES.
        price_cents: What we'd pay per contract.
        side: 'yes' or 'no'.
        fee_pct: Fee rate.

    Returns:
        Edge as a fraction. >0 = favorable, <0 = unfavorable.
    """
    if price_cents <= 0 or price_cents >= 100:
        return -1.0

    cost = price_cents / 100.0
    fee = fee_pct * cost * (1.0 - cost)
    net_cost = cost + fee

    if side == "yes":
        # We win $1 if YES, lose net_cost if NO
        ev = p_true * 1.0 - net_cost
    else:
        # We win $1 if NO, lose net_cost if YES
        ev = (1.0 - p_true) * 1.0 - net_cost

    return ev / net_cost if net_cost > 0 else -1.0


# ─── Cross-Event Constraint Detection ────────────────────────────

def check_implication_constraint(
    price_a_cents: int,
    price_b_cents: int,
    relation: str = "a_implies_b",
) -> tuple[bool, float]:
    """Check if two related markets violate a logical constraint.

    From paper Section 3.1 (IP constraints between variables):
    If event A logically implies event B, then P(A) ≤ P(B).
    A violation means arbitrage exists.

    Examples:
        - "BTC > $110k" implies "BTC > $100k"
          → P(>110k) ≤ P(>100k) must hold
        - "Team wins finals" implies "Team reaches finals"
          → P(wins finals) ≤ P(reaches finals)

    Args:
        price_a_cents: YES price for event A (the stronger claim).
        price_b_cents: YES price for event B (the weaker claim).
        relation: 'a_implies_b' means A→B, so P(A) ≤ P(B).

    Returns:
        (violated, gap_cents)
        - violated: True if the constraint is broken.
        - gap_cents: Size of violation in cents. Positive = profit opportunity.
    """
    if relation == "a_implies_b":
        # A → B means P(A) ≤ P(B)
        # If P(A) > P(B), violation exists
        gap = price_a_cents - price_b_cents
        return gap > 0, max(gap, 0)
    elif relation == "mutex":
        # A and B mutually exclusive: P(A) + P(B) ≤ 1.0
        total = price_a_cents + price_b_cents
        gap = total - 100
        return gap > 0, max(gap, 0)
    elif relation == "complement":
        # A = ¬B: P(A) + P(B) = 1.0
        total = price_a_cents + price_b_cents
        gap = abs(total - 100)
        return gap > 2, gap  # Allow 2c tolerance for spread
    return False, 0


def find_sum_constraint_violation(
    prices_cents: list[int],
    constraint_sum_cents: int = 100,
    tolerance_cents: int = 0,
) -> tuple[bool, float]:
    """Check if prices violate a sum constraint (from paper Section 2.2).

    For mutually exclusive and exhaustive outcomes:
        Σ P(outcome_i) = 1.0  (i.e., sum of prices = 100c)

    Violations:
        - Sum < 100c: Buy all → guaranteed profit (Dutch book)
        - Sum > 100c: Sell all → guaranteed profit (reverse Dutch book)

    Args:
        prices_cents: Prices for all outcomes.
        constraint_sum_cents: Expected sum (100 for complete set).
        tolerance_cents: Spread/fee tolerance before signaling.

    Returns:
        (violated, gap_cents): True if sum deviates beyond tolerance.
    """
    total = sum(prices_cents)
    gap = constraint_sum_cents - total  # Positive = buy opportunity
    return abs(gap) > tolerance_cents, gap


# ─── Probability Calibration ─────────────────────────────────────

def bayesian_update(
    prior: float,
    signal_strength: float,
    signal_direction: str = "yes",
) -> float:
    """Simple Bayesian probability update given a signal.

    Used to combine LMSR fair value with external data (research module).

    Args:
        prior: Prior probability of YES (from LMSR model).
        signal_strength: How strong the signal is (0.0 to 1.0).
                        0 = no information, 1 = certain.
        signal_direction: 'yes' or 'no' — which direction the signal supports.

    Returns:
        Updated probability of YES.
    """
    if signal_strength <= 0:
        return prior

    # Likelihood ratio based on signal
    lr = 1.0 + signal_strength * 3.0  # Scale: 0→1x, 1→4x

    if signal_direction == "yes":
        posterior = (prior * lr) / (prior * lr + (1.0 - prior))
    else:
        posterior = prior / (prior + (1.0 - prior) * lr)

    return max(0.01, min(0.99, posterior))


def calibration_score(
    predicted_probs: list[float],
    outcomes: list[bool],
) -> float:
    """Brier score for calibration assessment.

    Lower is better. 0 = perfect calibration.
    Used by the learner to assess model quality over time.

    Args:
        predicted_probs: Our predicted P(YES) for each market.
        outcomes: True if YES resolved, False if NO.

    Returns:
        Mean Brier score (0.0 to 1.0).
    """
    if not predicted_probs or len(predicted_probs) != len(outcomes):
        return 1.0
    total = 0.0
    for p, o in zip(predicted_probs, outcomes):
        actual = 1.0 if o else 0.0
        total += (p - actual) ** 2
    return total / len(predicted_probs)
