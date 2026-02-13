"""Kalshi API client with RSA-PSS authentication.

Handles all interaction with the Kalshi REST API:
- Market discovery (events, markets, orderbooks)
- Order placement and management
- Portfolio and balance queries
- Rate limiting to stay under tier limits
"""

import base64
import logging
import time
import uuid
from typing import Optional

import requests
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding

from config import Config

logger = logging.getLogger(__name__)

_request_times: list[float] = []
MAX_REQUESTS_PER_SECOND = 8


def _rate_limit():
    now = time.time()
    _request_times[:] = [t for t in _request_times if now - t < 1.0]
    if len(_request_times) >= MAX_REQUESTS_PER_SECOND:
        sleep_for = 1.0 - (now - _request_times[0]) + 0.05
        time.sleep(max(sleep_for, 0.1))
    _request_times.append(time.time())


class KalshiClient:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.base_url = cfg.base_url
        self._private_key = None
        self._load_private_key()

    def _load_private_key(self):
        try:
            with open(self.cfg.private_key_path, "rb") as f:
                self._private_key = serialization.load_pem_private_key(f.read(), password=None)
            logger.info("Loaded private key from %s", self.cfg.private_key_path)
        except FileNotFoundError:
            logger.warning("Private key not found at %s (dry-run ok)", self.cfg.private_key_path)
        except Exception as e:
            logger.warning("Failed to load private key: %s", e)

    def _sign(self, timestamp_ms: str, method: str, path: str) -> str:
        message = f"{timestamp_ms}{method.upper()}/trade-api/v2{path}"
        signature = self._private_key.sign(
            message.encode("utf-8"),
            padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH),
            hashes.SHA256(),
        )
        return base64.b64encode(signature).decode("utf-8")

    def _auth_headers(self, method: str, path: str) -> dict:
        timestamp_ms = str(int(time.time() * 1000))
        sign_path = path.split("?")[0]
        signature = self._sign(timestamp_ms, method, sign_path)
        return {
            "KALSHI-ACCESS-KEY": self.cfg.api_key_id,
            "KALSHI-ACCESS-TIMESTAMP": timestamp_ms,
            "KALSHI-ACCESS-SIGNATURE": signature,
            "Content-Type": "application/json",
        }

    def _request(self, method: str, path: str, params: dict = None,
                 json_data: dict = None, auth: bool = True) -> Optional[dict]:
        _rate_limit()
        url = f"{self.base_url}{path}"
        headers = self._auth_headers(method, path) if auth and self._private_key else {}
        try:
            resp = requests.request(method, url, headers=headers, params=params,
                                    json=json_data, timeout=15)
            if resp.status_code == 429:
                logger.warning("Rate limited — backing off 2s")
                time.sleep(2)
                return self._request(method, path, params, json_data, auth)
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.HTTPError as e:
            logger.error("API error %s %s: %s", method, path, e)
            if resp is not None:
                logger.debug("Response body: %s", resp.text[:500])
            return None
        except Exception as e:
            logger.error("Request failed %s %s: %s", method, path, e)
            return None

    def get_markets(self, limit=100, cursor="", status="open", event_ticker="", series_ticker=""):
        params = {"limit": limit, "status": status}
        if cursor: params["cursor"] = cursor
        if event_ticker: params["event_ticker"] = event_ticker
        if series_ticker: params["series_ticker"] = series_ticker
        return self._request("GET", "/markets", params=params, auth=False)

    def get_all_markets(self, status="open", max_pages=5):
        all_markets, cursor = [], ""
        for _ in range(max_pages):
            result = self.get_markets(limit=200, cursor=cursor, status=status)
            if not result or not result.get("markets"): break
            all_markets.extend(result["markets"])
            cursor = result.get("cursor", "")
            if not cursor: break
        return all_markets

    def get_market(self, ticker):
        result = self._request("GET", f"/markets/{ticker}", auth=False)
        return result.get("market") if result else None

    def get_events(self, limit=100, cursor="", status="open", with_nested_markets=True):
        params = {"limit": limit, "status": status,
                  "with_nested_markets": str(with_nested_markets).lower()}
        if cursor: params["cursor"] = cursor
        return self._request("GET", "/events", params=params, auth=False)

    def get_all_events(self, status="open", max_pages=5):
        all_events, cursor = [], ""
        for _ in range(max_pages):
            result = self.get_events(limit=200, cursor=cursor, status=status, with_nested_markets=True)
            if not result or not result.get("events"): break
            all_events.extend(result["events"])
            cursor = result.get("cursor", "")
            if not cursor: break
        return all_events

    def get_event(self, event_ticker):
        result = self._request("GET", f"/events/{event_ticker}", auth=False)
        return result.get("event") if result else None

    def get_orderbook(self, ticker, depth=10):
        result = self._request("GET", f"/markets/{ticker}/orderbook", params={"depth": depth}, auth=False)
        return result.get("orderbook") if result else None

    def get_best_bid_ask(self, ticker):
        book = self.get_orderbook(ticker, depth=1)
        if not book: return None, None
        yes_bid, yes_ask = None, None
        if book.get("yes") and book["yes"]:
            yes_bid = int(book["yes"][0][0])
        if book.get("no") and book["no"]:
            best_no_bid = int(book["no"][0][0])
            yes_ask = 100 - best_no_bid
        return yes_bid, yes_ask

    def get_trades(self, ticker, limit=50):
        result = self._request("GET", f"/markets/{ticker}/trades", params={"limit": limit}, auth=False)
        return result.get("trades") if result else None

    def get_market_history(self, ticker, limit=100):
        result = self._request("GET", f"/markets/{ticker}/trades", params={"limit": limit}, auth=False)
        return result.get("trades") if result else None

    def get_balance(self):
        result = self._request("GET", "/portfolio/balance")
        return result.get("balance") if result else None

    def get_balance_dollars(self):
        cents = self.get_balance()
        return cents / 100.0 if cents is not None else None

    def get_positions(self, ticker="", event_ticker=""):
        params = {"limit": 200}
        if ticker: params["ticker"] = ticker
        if event_ticker: params["event_ticker"] = event_ticker
        result = self._request("GET", "/portfolio/positions", params=params)
        return result.get("market_positions") if result else None

    def get_fills(self, ticker="", limit=100):
        params = {"limit": limit}
        if ticker: params["ticker"] = ticker
        result = self._request("GET", "/portfolio/fills", params=params)
        return result.get("fills") if result else None

    def get_settlements(self, limit=100):
        result = self._request("GET", "/portfolio/settlements", params={"limit": limit})
        return result.get("settlements") if result else None

    def get_orders(self, ticker="", status="resting"):
        params = {"limit": 200, "status": status}
        if ticker: params["ticker"] = ticker
        result = self._request("GET", "/portfolio/orders", params=params)
        return result.get("orders") if result else None

    def place_order(self, ticker, side, action, count, yes_price_cents=None,
                    no_price_cents=None, time_in_force="good_till_canceled", dry_run=True):
        price_str = ""
        if yes_price_cents: price_str = f"yes@{yes_price_cents}c"
        elif no_price_cents: price_str = f"no@{no_price_cents}c"
        logger.info("ORDER: %s %s %s x%d %s %s", action.upper(), side.upper(),
                     ticker, count, price_str, "[DRY RUN]" if dry_run else "[LIVE]")
        if dry_run:
            return {"status": "dry_run", "ticker": ticker, "side": side,
                    "action": action, "count": count,
                    "yes_price": yes_price_cents, "no_price": no_price_cents}
        body = {"ticker": ticker, "side": side, "action": action, "count": count,
                "client_order_id": str(uuid.uuid4()), "time_in_force": time_in_force}
        if yes_price_cents is not None: body["yes_price"] = yes_price_cents
        if no_price_cents is not None: body["no_price"] = no_price_cents
        result = self._request("POST", "/portfolio/orders", json_data=body)
        if result and "order" in result:
            logger.info("Order placed: %s", result["order"].get("order_id", ""))
        return result.get("order") if result else None

    def cancel_order(self, order_id):
        result = self._request("DELETE", f"/portfolio/orders/{order_id}")
        if result: logger.info("Order cancelled: %s", order_id)
        return result

    def cancel_all_orders(self):
        orders = self.get_orders(status="resting")
        if not orders: return
        for order in orders:
            oid = order.get("order_id", "")
            if oid: self.cancel_order(oid)
        logger.info("Cancelled %d orders", len(orders))

    @staticmethod
    def calc_taker_fee(count, price_cents):
        import math
        p = price_cents / 100.0
        fee = 0.07 * count * p * (1.0 - p)
        return math.ceil(fee * 100) / 100.0

    @staticmethod
    def calc_fee_pct(price_cents):
        p = price_cents / 100.0
        if p <= 0 or p >= 1: return 0.0
        return 0.07 * p * (1.0 - p) / p

    def get_exchange_status(self):
        return self._request("GET", "/exchange/status", auth=False)
