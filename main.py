#!/usr/bin/env python3
"""Kalshi Trading Bot — LMSR Mathematical Framework.

Three strategies grounded in Kroer et al. (EC'16):

  1. Coherence Arbitrage — Bregman divergence detects incoherent multi-outcome
     prices. Guaranteed profit = D(μ*||θ). Kelly-sized by divergence magnitude.

  2. LMSR Fair Value — Uses LMSR cost function as an independent fair-value
     model. Trades when market price deviates from model price beyond fees.
     Subsumes old tail bets (extreme fair values) and momentum (persistent drift).

  3. Cross-Event Logical Arb — Detects IP constraint violations between related
     markets: threshold monotonicity (BTC>110k ≤ BTC>100k), temporal monotonicity
     (by March ≤ by June), and implication chains.

All sizing uses Kelly criterion calibrated by Bregman divergence.
"""

import argparse
import logging
import signal
import sys
import time
from datetime import datetime, timezone

from config import Config
from client import KalshiClient
from learner import AdaptiveLearner
from positions import Position, PositionTracker
from researcher import MarketResearcher
from risk import RiskManager
from strategies.coherence_arb import CoherenceArbStrategy
from strategies.lmsr_value import LMSRValueStrategy
from strategies.cross_event import CrossEventArbStrategy

# ── Logging ──────────────────────────────────────────────────────

file_handler = logging.FileHandler("bot.log", mode="a")
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(logging.Formatter(
    "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
))

console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.WARNING)
console_handler.setFormatter(logging.Formatter("  !! %(message)s"))

logging.basicConfig(level=logging.DEBUG, handlers=[console_handler, file_handler])
logger = logging.getLogger("kalshi-bot")
logger.setLevel(logging.INFO)

_shutdown = False

# ── Console Output Helpers ────────────────────────────────────────

DIM = "\033[2m"
BOLD = "\033[1m"
GREEN = "\033[32m"
RED = "\033[31m"
YELLOW = "\033[33m"
CYAN = "\033[36m"
RESET = "\033[0m"


def _print(msg: str = ""):
    print(msg, flush=True)


def _color_pnl(cents: int) -> str:
    d = cents / 100.0
    if cents > 0:
        return f"{GREEN}+${d:.2f}{RESET}"
    elif cents < 0:
        return f"{RED}-${abs(d):.2f}{RESET}"
    return "$0.00"


def _print_banner(cfg: Config):
    mode = f"{RED}LIVE{RESET}" if not cfg.dry_run else f"{YELLOW}DRY RUN{RESET}"
    env_label = f"{RED}PRODUCTION{RESET}" if cfg.env == "production" else f"{CYAN}DEMO{RESET}"

    _print()
    _print(f"{BOLD}{'=' * 62}{RESET}")
    _print(f"{BOLD}  KALSHI BOT v4 — LMSR MATHEMATICAL FRAMEWORK{RESET}")
    _print(f"  {DIM}Kroer et al. (EC'16): Bregman divergence + Kelly sizing{RESET}")
    _print(f"{'=' * 62}")
    _print()
    _print(f"  {DIM}Environment{RESET}  {env_label}    {DIM}Mode{RESET}  {mode}")
    _print(f"  {DIM}Bankroll{RESET}     ${cfg.bankroll:.2f}    {DIM}Max bet{RESET}  ${cfg.max_bet_size:.2f}")
    _print(f"  {DIM}Min edge{RESET}     {cfg.min_edge*100:.1f}%       {DIM}Reserve{RESET}  {cfg.cash_reserve_pct*100:.0f}%")
    _print(f"  {DIM}LMSR b{RESET}       {cfg.lmsr_liquidity_b}     {DIM}Decay{RESET}    {cfg.lmsr_decay}")
    _print(f"  {DIM}Resolve{RESET}      ≤{cfg.max_days_to_resolve}d       {DIM}Poll{RESET}     {cfg.poll_interval}s")
    _print()

    strats = []
    if cfg.strategy_coherence_arb:
        strats.append("Coherence Arb (Bregman)")
    if cfg.strategy_lmsr_value:
        strats.append("LMSR Fair Value")
    if cfg.strategy_cross_event:
        strats.append("Cross-Event Logic")
    _print(f"  {DIM}Strategies{RESET}   {', '.join(strats)}")

    features = []
    if cfg.enable_research:
        features.append("Research")
    features.append("Learner")
    features.append("Kelly Sizing")
    _print(f"  {DIM}Features{RESET}     {', '.join(features)}")
    _print()
    _print(f"{'=' * 62}")
    _print()


def _print_cycle_header(cycle: int, balance: float, drawdown: float,
                         daily_pnl_cents: int):
    now = datetime.now().strftime("%H:%M:%S")
    pnl_str = _color_pnl(daily_pnl_cents)
    dd_str = f"{RED}{-drawdown*100:.1f}%{RESET}" if drawdown > 0.01 else f"{DIM}0%{RESET}"
    _print(f"{DIM}{'─' * 62}{RESET}")
    _print(f"  {BOLD}Cycle {cycle}{RESET}  {DIM}{now}{RESET}"
           f"    {DIM}Balance{RESET} ${balance:.2f}"
           f"    {DIM}Daily{RESET} {pnl_str}"
           f"    {DIM}DD{RESET} {dd_str}")


def _print_scan_results(results: list[tuple[str, int, int]]):
    for name, signals, trades in results:
        if signals == 0 and trades == 0:
            continue
        t_str = f"{GREEN}{trades} traded{RESET}" if trades > 0 else f"{DIM}0 traded{RESET}"
        _print(f"  {DIM}|{RESET} {name:<18} {signals:>3} signals  {t_str}")


def _print_trade(strategy: str, action: str, side: str, ticker: str,
                 count: int, price: int, edge: float, reason: str):
    side_c = GREEN if side == "yes" else CYAN
    cost = count * price
    _print(f"  {BOLD}>>>{RESET} {strategy:<18} {action.upper()} "
           f"{side_c}{side.upper()}{RESET} {ticker} "
           f"x{count} @{price}c "
           f"{DIM}(${cost/100:.2f}, edge {edge:.1%}){RESET}")


def _print_settlement(strategy: str, ticker: str, pnl_cents: int,
                       hold_hours: float):
    pnl = _color_pnl(pnl_cents)
    _print(f"  {BOLD}SETTLED{RESET}  {strategy:<18} {ticker}  {pnl}  {DIM}({hold_hours:.1f}h){RESET}")


def _print_portfolio(tracker: PositionTracker):
    open_pos = tracker.get_open()
    if not open_pos:
        _print(f"  {DIM}Portfolio: no open positions{RESET}")
        return
    exposure = tracker.get_exposure_dollars()
    unrealized = tracker.get_total_unrealized_pnl_cents()
    _print(f"  {DIM}Portfolio:{RESET} {len(open_pos)} open"
           f"  {DIM}Exposure{RESET} ${exposure:.2f}"
           f"  {DIM}Unrealized{RESET} {_color_pnl(unrealized)}")


def _print_learner_report(learner: AdaptiveLearner):
    if not learner.trades:
        return
    total_pnl = sum(t.pnl_cents for t in learner.trades)
    _print()
    _print(f"  {BOLD}Learning Report{RESET}  {DIM}({len(learner.trades)} trades, "
           f"total {_color_pnl(total_pnl)}{DIM}){RESET}")
    for name, stats in learner.strategy_stats.items():
        em = learner.edge_multipliers.get(name, 1.0)
        sm = learner.get_size_multiplier(name)
        wr_c = GREEN if stats.win_rate >= 0.5 else RED
        streak = stats.current_streak
        s_str = f"{GREEN}+{streak}{RESET}" if streak > 0 else \
                f"{RED}{streak}{RESET}" if streak < 0 else "0"
        _print(f"  {name:<18}  W {stats.wins:>2} / L {stats.losses:>2}  "
               f"{wr_c}{stats.win_rate:>4.0%}{RESET}  "
               f"PnL {_color_pnl(stats.total_pnl_cents)}  "
               f"streak {s_str}  "
               f"{DIM}edge:{em:.1f}x size:{sm:.1f}x{RESET}")
    if learner.category_blacklist:
        _print(f"  {DIM}Blacklisted: {', '.join(learner.category_blacklist)}{RESET}")
    _print()


# ── Signal handler ────────────────────────────────────────────────

def _handle_shutdown(signum, frame):
    global _shutdown
    _print(f"\n  {YELLOW}Shutting down...{RESET}")
    _shutdown = True


# ── Main ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Kalshi Bot v4 — LMSR Framework")
    parser.add_argument("--reset", action="store_true",
                        help="Clear all open positions and start fresh")
    args = parser.parse_args()

    cfg = Config()
    _print_banner(cfg)

    if not cfg.api_key_id and not cfg.dry_run:
        _print(f"  {RED}ERROR: KALSHI_API_KEY_ID required for live trading{RESET}")
        sys.exit(1)

    # ── Initialize ───────────────────────────────────────────────
    client = KalshiClient(cfg)
    tracker = PositionTracker()
    learner = AdaptiveLearner()

    if args.reset:
        count = tracker.reset()
        _print(f"  {YELLOW}RESET: Closed {count} positions. Fresh start.{RESET}")

    stale_closed = tracker.clear_stale(max_age_days=14)
    if stale_closed:
        _print(f"  {YELLOW}Cleaned {stale_closed} stale positions (>14d){RESET}")

    risk = RiskManager(cfg, tracker)

    exchange = client.get_exchange_status()
    if exchange:
        logger.info("Exchange status: %s", exchange)

    live_balance = client.get_balance_dollars()
    if live_balance is not None:
        _print(f"  {DIM}Live balance:{RESET} ${live_balance:.2f}")
        cfg.bankroll = live_balance
        risk.update_balance(live_balance)
    else:
        _print(f"  {DIM}Using config balance:{RESET} ${cfg.bankroll:.2f}")

    if learner.trades:
        _print_learner_report(learner)

    researcher = MarketResearcher() if cfg.enable_research else None

    # Build strategies — priority order
    strategies = []
    if cfg.strategy_coherence_arb:
        strategies.append(CoherenceArbStrategy(
            client, cfg, risk, tracker, learner, researcher))
    if cfg.strategy_lmsr_value:
        strategies.append(LMSRValueStrategy(
            client, cfg, risk, tracker, learner, researcher))
    if cfg.strategy_cross_event:
        strategies.append(CrossEventArbStrategy(
            client, cfg, risk, tracker, learner, researcher))

    if not strategies:
        _print(f"  {RED}ERROR: No strategies enabled{RESET}")
        sys.exit(1)

    _print(f"  {DIM}Ready. Polling every {cfg.poll_interval}s...{RESET}")
    _print()

    signal.signal(signal.SIGINT, _handle_shutdown)
    signal.signal(signal.SIGTERM, _handle_shutdown)

    # ── Main loop ────────────────────────────────────────────────
    cycle = 0
    REPORT_EVERY = 10

    while not _shutdown:
        cycle += 1

        balance = client.get_balance_dollars()
        if balance is not None:
            cfg.bankroll = balance
            risk.update_balance(balance)

        drawdown = risk.get_drawdown_pct()
        daily_pnl = tracker.get_daily_pnl_cents()

        _print_cycle_header(cycle, cfg.bankroll, drawdown, daily_pnl)

        halted, reason = risk.is_halted()
        if halted:
            if "SURVIVAL" in reason:
                _print(f"  {RED}{BOLD}DEAD — balance hit survival floor. Exiting.{RESET}")
                break
            _print(f"  {YELLOW}HALTED: {reason}{RESET}")
            _sleep(cfg.poll_interval * 4)
            continue

        # Run strategies
        strategy_results = []
        cycle_trades = []

        for strategy in strategies:
            try:
                signals = strategy.scan()
                results = strategy.execute(signals) if signals else []
                strategy_results.append((strategy.name, len(signals), len(results)))

                for r in results:
                    sig = r["signal"]
                    cycle_trades.append((
                        strategy.name, sig["action"], sig["side"],
                        sig["ticker"], sig.get("count", 1),
                        sig["price_cents"], sig["edge"], sig["reason"],
                    ))
            except Exception as e:
                logger.error("[%s] Error: %s", strategy.name, e, exc_info=True)
                strategy_results.append((strategy.name, 0, 0))

        total_signals = sum(s for _, s, _ in strategy_results)
        total_trades = sum(t for _, _, t in strategy_results)

        if total_signals > 0:
            _print_scan_results(strategy_results)

        for trade in cycle_trades:
            _print_trade(*trade)

        # Settlements
        _check_settlements(client, tracker, learner)
        _update_prices(client, tracker)
        _print_portfolio(tracker)

        if cycle % REPORT_EVERY == 0 and learner.trades:
            _print_learner_report(learner)

        logger.info("Cycle %d: %d signals -> %d trades | balance=$%.2f | daily=%dc",
                     cycle, total_signals, total_trades, cfg.bankroll, daily_pnl)

        tracker.save()
        learner.save()
        _sleep(cfg.poll_interval)

    # ── Shutdown ─────────────────────────────────────────────────
    if not cfg.dry_run:
        client.cancel_all_orders()
    tracker.save()
    learner.save()
    _print()
    if learner.trades:
        _print_learner_report(learner)
    _print(f"  {DIM}Bot stopped.{RESET}")
    _print()


def _check_settlements(client: KalshiClient, tracker: PositionTracker,
                        learner: AdaptiveLearner):
    settlements = client.get_settlements(limit=50)
    if not settlements:
        return

    settled_tickers = {s.get("ticker") for s in settlements}

    for pos in tracker.get_open():
        if pos.ticker not in settled_tickers:
            continue

        for s in settlements:
            if s.get("ticker") != pos.ticker:
                continue

            revenue_cents = int(s.get("revenue", 0))
            cost_cents = pos.cost_cents
            pnl_cents = revenue_cents - cost_cents

            result = s.get("market_result", "")
            if pos.side == "yes":
                exit_price = 100 if result == "yes" else 0
            else:
                exit_price = 100 if result == "no" else 0

            hold_hours = 0.0
            try:
                entry_time = datetime.fromisoformat(pos.timestamp)
                hold_hours = (datetime.now(timezone.utc) - entry_time).total_seconds() / 3600.0
            except (ValueError, TypeError):
                pass

            tracker.close(pos.ticker, pnl_cents, exit_price)

            learner.record_trade(
                strategy=pos.strategy,
                ticker=pos.ticker,
                event_ticker=pos.event_ticker,
                side=pos.side,
                entry_price_cents=pos.entry_price_cents,
                exit_price_cents=exit_price,
                count=pos.count,
                pnl_cents=pnl_cents,
                edge_predicted=pos.edge_predicted,
                category="",
                question=pos.question,
                hold_time_hours=hold_hours,
            )

            _print_settlement(pos.strategy, pos.ticker, pnl_cents, hold_hours)
            break


def _update_prices(client: KalshiClient, tracker: PositionTracker):
    for pos in tracker.get_open():
        try:
            market = client.get_market(pos.ticker)
            if market:
                if pos.side == "yes":
                    price = int(market.get("yes_bid", 0) or 0)
                else:
                    price = int(market.get("no_bid", 0) or 0)
                if price > 0:
                    tracker.update_price(pos.ticker, price)
        except Exception:
            pass


def _sleep(seconds: int):
    for _ in range(seconds):
        if _shutdown:
            return
        time.sleep(1)


if __name__ == "__main__":
    main()
