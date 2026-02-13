"""Pre-trade market researcher — validates signals with external data."""

import logging, re, requests
from typing import Optional

logger = logging.getLogger(__name__)
API_TIMEOUT = 3.0

CITY_COORDS = {
    "nyc": (40.71, -74.01), "new york": (40.71, -74.01),
    "chicago": (41.88, -87.63), "los angeles": (34.05, -118.24),
    "la": (34.05, -118.24), "miami": (25.76, -80.19),
    "houston": (29.76, -95.37), "dallas": (32.78, -96.80),
    "phoenix": (33.45, -112.07), "philadelphia": (39.95, -75.17),
    "san francisco": (37.77, -122.42), "sf": (37.77, -122.42),
    "seattle": (47.61, -122.33), "denver": (39.74, -104.98),
    "boston": (42.36, -71.06), "austin": (30.27, -97.74),
    "atlanta": (33.75, -84.39), "dc": (38.91, -77.04),
    "washington": (38.91, -77.04), "las vegas": (36.17, -115.14),
}

CRYPTO_IDS = {
    "bitcoin": "bitcoin", "btc": "bitcoin", "ethereum": "ethereum",
    "eth": "ethereum", "solana": "solana", "sol": "solana",
    "dogecoin": "dogecoin", "doge": "dogecoin", "xrp": "ripple",
}


class MarketResearcher:
    def validate_signal(self, signal):
        question = signal.get("question", "").lower()
        ticker = signal.get("ticker", "").lower()
        reason_text = signal.get("reason", "").lower()
        combined = f"{question} {ticker} {reason_text}"
        try:
            if self._is_weather_market(combined): return self._check_weather(combined, signal)
            elif self._is_crypto_market(combined): return self._check_crypto(combined, signal)
            else: return True, "no external data available", 1.0
        except Exception as e:
            return True, f"research error: {e}", 1.0

    @staticmethod
    def _is_weather_market(text):
        return any(kw in text for kw in ["rain", "snow", "temperature", "daily high",
                   "degrees", "weather", "precipitation", "heat", "cold", "storm"])
    @staticmethod
    def _is_crypto_market(text):
        return any(kw in text for kw in ["bitcoin", "btc", "ethereum", "eth",
                   "crypto", "solana", "sol", "dogecoin", "xrp"])

    def _check_weather(self, text, signal):
        city, coords = self._extract_city(text)
        if not coords: return True, "weather: city not recognized", 1.0
        try:
            resp = requests.get("https://api.open-meteo.com/v1/forecast",
                params={"latitude": coords[0], "longitude": coords[1],
                        "daily": "temperature_2m_max,precipitation_sum,rain_sum,snowfall_sum",
                        "temperature_unit": "fahrenheit", "timezone": "America/New_York",
                        "forecast_days": 3}, timeout=API_TIMEOUT)
            resp.raise_for_status(); data = resp.json()
        except: return True, "weather API unavailable", 1.0
        daily = data.get("daily", {})
        if not daily: return True, "weather: no data", 1.0
        side, confidence = signal.get("side", ""), 1.0
        if "rain" in text:
            rain = daily.get("rain_sum", [])
            if rain:
                max_rain = max(rain[:2])
                will_rain = max_rain > 0.5
                if ("no" in side and will_rain) or ("yes" in side and not will_rain): confidence = 0.5
                elif ("no" in side and not will_rain) or ("yes" in side and will_rain): confidence = 1.3
                return True, f"weather: rain={max_rain:.1f}mm for {city}", confidence
        return True, f"weather: data for {city}", confidence

    def _check_crypto(self, text, signal):
        coin_id = self._extract_crypto(text)
        if not coin_id: return True, "crypto: not recognized", 1.0
        try:
            resp = requests.get("https://api.coingecko.com/api/v3/simple/price",
                params={"ids": coin_id, "vs_currencies": "usd",
                        "include_24hr_change": "true"}, timeout=API_TIMEOUT)
            resp.raise_for_status(); data = resp.json()
        except: return True, "crypto API unavailable", 1.0
        coin_data = data.get(coin_id, {})
        if not coin_data: return True, f"crypto: no data for {coin_id}", 1.0
        price = coin_data.get("usd", 0)
        change = coin_data.get("usd_24h_change", 0)
        threshold = self._extract_number(text)
        confidence = 1.0
        if threshold and price > 0:
            if "above" in text or "over" in text:
                if price > threshold * 1.05: confidence = 1.3
                elif price < threshold * 0.95: confidence = 0.5
            elif "below" in text or "under" in text:
                if price < threshold * 0.95: confidence = 1.3
                elif price > threshold * 1.05: confidence = 0.5
        return True, f"crypto: {coin_id}=${price:,.0f} (24h: {change:+.1f}%)", confidence

    def _extract_city(self, text):
        for city in sorted(CITY_COORDS.keys(), key=len, reverse=True):
            if city in text.lower(): return city, CITY_COORDS[city]
        return "", None

    def _extract_crypto(self, text):
        for kw, cid in CRYPTO_IDS.items():
            if kw in text.lower(): return cid
        return None

    @staticmethod
    def _extract_number(text):
        dollar = re.findall(r'\$[\d,]+(?:\.\d+)?', text)
        if dollar:
            try: return float(dollar[0].replace('$', '').replace(',', ''))
            except: pass
        km = re.findall(r'(\d+(?:\.\d+)?)\s*([kKmM])', text)
        if km:
            try:
                n = float(km[0][0]); s = km[0][1].lower()
                return n * 1000 if s == 'k' else n * 1_000_000
            except: pass
        plain = re.findall(r'(?<!\d)(\d{2,}(?:\.\d+)?)(?!\d)', text)
        if plain:
            nums = [float(n) for n in plain if float(n) > 50]
            if nums: return max(nums)
        return None
