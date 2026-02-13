"""Risk manager with survival floor."""

import logging
from config import Config
from positions import PositionTracker

logger = logging.getLogger(__name__)


class RiskManager:
    def __init__(self, cfg: Config, tracker: PositionTracker):
        self.cfg = cfg
        self.tracker = tracker
        self._halted = False
        self._halt_reason = ""
        self._initial_bankroll = cfg.bankroll
        self._peak_bankroll = cfg.bankroll

    def update_balance(self, balance_dollars):
        if balance_dollars > self._peak_bankroll:
            self._peak_bankroll = balance_dollars
        if balance_dollars <= self.cfg.survival_floor:
            self._halted = True
            self._halt_reason = (f"SURVIVAL FLOOR BREACHED: ${balance_dollars:.2f} <= "
                                 f"${self.cfg.survival_floor:.2f}")
            logger.critical(self._halt_reason)

    def get_growth_factor(self):
        if self._initial_bankroll <= 0: return 1.0
        ratio = self.cfg.bankroll / self._initial_bankroll
        if ratio >= 1.0: return min(3.0, ratio ** 0.5)
        else: return max(0.2, ratio ** 1.5)

    def get_drawdown_pct(self):
        if self._peak_bankroll <= 0: return 0.0
        return 1.0 - (self.cfg.bankroll / self._peak_bankroll)

    def can_trade(self, cost_cents, ticker, event_ticker=""):
        if self._halted: return False, self._halt_reason
        growth = self.get_growth_factor()
        max_bet_cents = int(self.cfg.max_bet_size * 100 * growth)
        if cost_cents > max_bet_cents:
            return False, f"Cost {cost_cents}c > max {max_bet_cents}c"
        drawdown = self.get_drawdown_pct()
        if drawdown > 0.35:
            max_bet_cents = int(max_bet_cents * 0.5)
            if cost_cents > max_bet_cents:
                return False, f"Drawdown protection: {drawdown:.0%}"
        max_exp_cents = int(self.cfg.max_market_exposure * 100 * growth)
        current_exp = self.tracker.get_market_exposure_cents(ticker)
        if current_exp + cost_cents > max_exp_cents:
            return False, f"Market exposure limit"
        if event_ticker:
            event_exp = self.tracker.get_event_exposure_cents(event_ticker)
            if event_exp + cost_cents > max_exp_cents * 3:
                return False, "Event exposure limit"
        daily_pnl = self.tracker.get_daily_pnl_cents()
        daily_cap_cents = int(self.cfg.daily_loss_cap * 100)
        if daily_pnl < -daily_cap_cents:
            return False, f"Daily loss cap: {daily_pnl}c"
        total_exposure = self.tracker.get_exposure_cents()
        bankroll_cents = int(self.cfg.bankroll * 100)
        reserve_cents = int(self.cfg.cash_reserve * 100)
        available = bankroll_cents - total_exposure
        if available - cost_cents < reserve_cents:
            return False, f"Cash reserve limit"
        return True, ""

    def adjust_count(self, requested_count, price_cents, ticker):
        if price_cents <= 0: return 0
        growth = self.get_growth_factor()
        max_cost_cents = int(self.cfg.max_bet_size * 100 * growth)
        max_count = max_cost_cents // price_cents
        if self.get_drawdown_pct() > 0.35:
            max_count = max(1, max_count // 2)
        max_exp_cents = int(self.cfg.max_market_exposure * 100 * growth)
        current_exp = self.tracker.get_market_exposure_cents(ticker)
        max_by_exp = max(0, max_exp_cents - current_exp) // price_cents
        total_exp = self.tracker.get_exposure_cents()
        bankroll_cents = int(self.cfg.bankroll * 100)
        reserve_cents = int(self.cfg.cash_reserve * 100)
        max_by_cash = max(0, bankroll_cents - total_exp - reserve_cents) // price_cents
        return max(0, min(requested_count, max_count, max_by_exp, max_by_cash))

    def is_halted(self):
        if self._halted: return True, self._halt_reason
        daily_pnl = self.tracker.get_daily_pnl_cents()
        daily_cap = int(self.cfg.daily_loss_cap * 100)
        if daily_pnl < -daily_cap:
            return True, f"Daily loss cap: {daily_pnl}c"
        return False, ""
