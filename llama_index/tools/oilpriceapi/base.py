"""OilPriceAPI tool spec for LlamaIndex agents.

Exposes live prices, batch quotes, point-in-time historical ``as_of`` lookups,
carrier fuel surcharge receipts, ICE futures curves, market overviews, and
Ed25519 zero-hallucination cryptographic signature verification.

API reference: https://docs.oilpriceapi.com
Base URL: https://api.oilpriceapi.com
Auth: ``Authorization: Token <key>`` (get a key at https://www.oilpriceapi.com)
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import httpx
from llama_index.core.tools.tool_spec.base import BaseToolSpec

from llama_index.tools.oilpriceapi.provenance import (
    DEFAULT_JWKS_URL,
    extract_signature_headers,
    verify_price_signature as _verify_price_signature,
)

DEFAULT_BASE_URL = "https://api.oilpriceapi.com"
CREDIT_PACK_URL = "https://www.oilpriceapi.com/pricing#credits"
CREDIT_PACK_ENDPOINT = "POST /billing/credit_purchases"
CREDIT_PACK_PRICE_USD = 9
MAX_BATCH_CODES = 50

FUTURES_CONTRACTS = {
    "ice-brent": "ice-brent",
    "brent": "ice-brent",
    "ice-wti": "ice-wti",
    "wti": "ice-wti",
    "ice-gasoil": "ice-gasoil",
    "gasoil": "ice-gasoil",
    "nbp-gas": "nbp-gas",
    "nbp": "nbp-gas",
    "irish-power": "irish-power",
    "isem": "irish-power",
}

# Daily settlement curves: the base route returns the whole curve, and there is
# no /curve route.
SETTLEMENT_CURVES = {"nbp-gas", "irish-power"}


class OilPriceAPIError(RuntimeError):
    """Raised when OilPriceAPI returns an error or is unreachable."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        error_code: Optional[str] = None,
        remediation_url: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.remediation_url = remediation_url


class OilPricePaymentRequiredError(OilPriceAPIError):
    """Raised on HTTP 402 Payment Required with $9 credit-pack recovery metadata."""

    def __init__(
        self,
        message: str,
        *,
        error_code: Optional[str] = "PAYMENT_REQUIRED",
        remediation_url: Optional[str] = None,
        credit_pack_url: str = CREDIT_PACK_URL,
        credit_pack_endpoint: str = CREDIT_PACK_ENDPOINT,
        credit_pack_price_usd: int = CREDIT_PACK_PRICE_USD,
        payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            message,
            status_code=402,
            error_code=error_code,
            remediation_url=remediation_url or credit_pack_url,
        )
        self.credit_pack_url = credit_pack_url
        self.credit_pack_endpoint = credit_pack_endpoint
        self.credit_pack_price_usd = credit_pack_price_usd
        self.payload = payload or {}


def _attach_receipt(data: Any, receipt: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(data, dict):
        result = dict(data)
        result["provenance"] = receipt
        return result
    return {"data": data, "provenance": receipt}


class OilPriceAPIToolSpec(BaseToolSpec):
    """OilPriceAPI tool spec for LlamaIndex agents.

    Provides agent tools for real-time and point-in-time (``as_of``) historical
    commodity prices, 1-call batch quotes, LTL/parcel fuel surcharge receipts,
    ICE futures curves, and Ed25519 cryptographic signature verification.
    """

    spec_functions = [
        "get_latest_price",
        "get_batch_prices",
        "get_historical_prices",
        "get_fuel_surcharge",
        "verify_price_signature",
        "list_commodities",
        "get_futures",
        "get_futures_curve",
        "compare_prices",
        "get_market_overview",
    ]

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 30.0,
        verify_signatures: bool = False,
        jwks: Optional[Dict[str, Any]] = None,
        jwks_url: str = DEFAULT_JWKS_URL,
    ) -> None:
        self.api_key = api_key or os.environ.get("OILPRICEAPI_KEY")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.verify_signatures = verify_signatures
        self.jwks = jwks
        self.jwks_url = jwks_url

    # ------------------------------------------------------------------ #
    # Internal HTTP & provenance helpers
    # ------------------------------------------------------------------ #
    def _headers(self) -> Dict[str, str]:
        if not self.api_key:
            raise OilPriceAPIError(
                "No API key configured. Pass api_key=... or set the "
                "OILPRICEAPI_KEY environment variable. Get a key at "
                "https://www.oilpriceapi.com."
            )
        return {
            "Authorization": f"Token {self.api_key}",
            "Accept": "application/json",
            "X-SDK-Name": "llamaindex-oilpriceapi",
        }

    def _build_402_error(self, resp: httpx.Response, url: str) -> OilPricePaymentRequiredError:
        payload: Dict[str, Any] = {}
        try:
            parsed = resp.json()
            if isinstance(parsed, dict):
                payload = parsed
        except ValueError:
            payload = {}

        options = payload.get("options") if isinstance(payload.get("options"), dict) else {}
        purchase_credits = (
            options.get("purchase_credits")
            if isinstance(options.get("purchase_credits"), dict)
            else {}
        )
        credit_url = purchase_credits.get("url") or CREDIT_PACK_URL
        credit_endpoint = purchase_credits.get("endpoint") or CREDIT_PACK_ENDPOINT
        remediation_url = (
            payload.get("upgrade_url")
            or payload.get("remediation_url")
            or credit_url
        )

        err_obj = payload.get("error")
        if isinstance(err_obj, dict):
            detail = err_obj.get("message") or str(err_obj)
            err_code = err_obj.get("code") or "PAYMENT_REQUIRED"
        else:
            detail = (
                payload.get("message")
                or (str(err_obj) if err_obj else "")
                or resp.text[:250]
            )
            err_code = payload.get("code") or "PAYMENT_REQUIRED"

        msg = (
            f"Payment Required (402) for {url}: {detail or 'Quota or plan limit reached'}. "
            f"Recover immediately with a one-time ${CREDIT_PACK_PRICE_USD} credit pack at "
            f"{credit_url} (or via {credit_endpoint})."
        )
        return OilPricePaymentRequiredError(
            msg,
            error_code=str(err_code),
            remediation_url=str(remediation_url),
            credit_pack_url=str(credit_url),
            credit_pack_endpoint=str(credit_endpoint),
            credit_pack_price_usd=CREDIT_PACK_PRICE_USD,
            payload=payload,
        )

    def _handle_response(
        self, resp: httpx.Response, url: str
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if resp.status_code == 401:
            raise OilPriceAPIError(
                "Authentication failed (401). Check your OilPriceAPI key.",
                status_code=401,
                error_code="UNAUTHORIZED",
            )
        if resp.status_code == 402:
            raise self._build_402_error(resp, url)
        if resp.status_code == 429:
            raise OilPriceAPIError(
                "Rate limit exceeded (429). Slow down, batch via get_batch_prices, "
                f"or add a $9 credit pack at {CREDIT_PACK_URL}.",
                status_code=429,
                error_code="RATE_LIMIT_EXCEEDED",
                remediation_url=CREDIT_PACK_URL,
            )
        if resp.status_code >= 400:
            raise OilPriceAPIError(
                f"OilPriceAPI returned HTTP {resp.status_code} for {url}: "
                f"{resp.text[:300]}",
                status_code=resp.status_code,
            )

        try:
            parsed = resp.json()
        except ValueError as exc:
            raise OilPriceAPIError(
                f"Could not parse JSON from {url}: {resp.text[:300]}"
            ) from exc

        raw_body = getattr(resp, "content", None)
        if raw_body is None:
            raw_body = getattr(resp, "text", "").encode("utf-8")
        resp_headers = getattr(resp, "headers", None) or {}
        sig_headers = extract_signature_headers(resp_headers)

        receipt: Dict[str, Any] = {
            "signed": len(sig_headers) == 4,
            "headers": sig_headers,
            "raw_body": raw_body.decode("utf-8", errors="replace")
            if isinstance(raw_body, (bytes, bytearray))
            else str(raw_body),
        }

        if self.verify_signatures:
            verification = _verify_price_signature(
                raw_body=raw_body,
                headers=resp_headers,
                jwks=self.jwks,
                jwks_url=self.jwks_url,
                timeout=self.timeout,
            )
            receipt["verification"] = verification
            if not verification["verified"]:
                raise OilPriceAPIError(
                    f"Ed25519 signature verification failed for {url}: "
                    f"{verification['reason']}",
                    error_code="INVALID_SIGNATURE",
                )

        return parsed, receipt

    def _get_with_receipt(
        self, path: str, params: Optional[Dict[str, Any]] = None
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        url = f"{self.base_url}{path}"
        try:
            resp = httpx.get(
                url,
                headers=self._headers(),
                params=params,
                timeout=self.timeout,
            )
        except httpx.HTTPError as exc:
            raise OilPriceAPIError(f"Request to {url} failed: {exc}") from exc
        return self._handle_response(resp, url)

    def _post_with_receipt(
        self,
        path: str,
        json_body: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        url = f"{self.base_url}{path}"
        headers = self._headers()
        headers["Content-Type"] = "application/json"
        try:
            resp = httpx.post(
                url,
                headers=headers,
                json=json_body,
                params=params,
                timeout=self.timeout,
            )
        except httpx.HTTPError as exc:
            raise OilPriceAPIError(f"Request to {url} failed: {exc}") from exc
        return self._handle_response(resp, url)

    def _get(
        self, path: str, params: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        parsed, _ = self._get_with_receipt(path, params=params)
        return parsed

    # ------------------------------------------------------------------ #
    # Tools
    # ------------------------------------------------------------------ #
    def get_latest_price(
        self, commodity: str, include_receipt: bool = False
    ) -> Dict[str, Any]:
        """Get the latest source-timestamped spot price for a single commodity.

        Args:
            commodity: Commodity code, e.g. ``BRENT_CRUDE_USD``, ``WTI_USD``,
                ``NATURAL_GAS_USD``, ``GOLD_USD``, ``EUR_USD``.
            include_receipt: When True, include Ed25519 signed receipt metadata
                (``provenance``) for downstream cryptographic verification.
        """
        if not commodity or not commodity.strip():
            raise OilPriceAPIError("commodity code is required")
        payload, receipt = self._get_with_receipt(
            "/v1/prices/latest", params={"by_code": commodity.strip()}
        )
        data = payload.get("data", payload)
        return _attach_receipt(data, receipt) if include_receipt else data

    def get_batch_prices(
        self, commodities: List[str], include_receipt: bool = False
    ) -> Dict[str, Any]:
        """Fetch latest prices for up to 50 commodities in one API request.

        Calls ``POST /v1/prices/batch`` (counts as 1 request against quota).

        Args:
            commodities: List of 1 to 50 commodity codes.
            include_receipt: When True, include Ed25519 provenance receipt metadata.
        """
        cleaned = [c.strip().upper() for c in (commodities or []) if c and c.strip()]
        if not cleaned:
            raise OilPriceAPIError("provide at least one commodity code")
        if len(cleaned) > MAX_BATCH_CODES:
            raise OilPriceAPIError(
                f"too many codes ({len(cleaned)}); maximum per batch is {MAX_BATCH_CODES}"
            )
        payload, receipt = self._post_with_receipt(
            "/v1/prices/batch", json_body={"codes": cleaned}
        )
        data = payload.get("data", payload)
        return _attach_receipt(data, receipt) if include_receipt else data

    def get_historical_prices(
        self,
        commodity: str,
        period: str = "past_year",
        start: Optional[str] = None,
        end: Optional[str] = None,
        as_of: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Get historical prices for a commodity with optional point-in-time ``as_of``.

        Args:
            commodity: Commodity code, e.g. ``WTI_USD`` or ``BRENT_CRUDE_USD``.
            period: One of ``past_day``, ``past_week``, ``past_month``,
                ``past_year`` (default) when ``start``/``end`` are not set.
            start: Optional custom range start date (``YYYY-MM-DD``).
            end: Optional custom range end date (``YYYY-MM-DD``).
            as_of: Optional point-in-time vintage timestamp (``YYYY-MM-DD`` or
                ISO-8601 UTC) for lookahead-free backtesting.
        """
        if not commodity:
            raise OilPriceAPIError("commodity code is required")

        if start or end:
            params: Dict[str, Any] = {"by_code": commodity}
            if start:
                params["start_date"] = start
            if end:
                params["end_date"] = end
            if as_of:
                params["as_of"] = as_of
            data = self._get("/v1/prices/historical", params=params)
            return data.get("data", data)

        allowed = {"past_day", "past_week", "past_month", "past_year"}
        if period not in allowed:
            raise OilPriceAPIError(
                f"period must be one of {sorted(allowed)} or pass start/end"
            )
        params = {"by_code": commodity}
        if as_of:
            params["as_of"] = as_of
        data = self._get(f"/v1/prices/{period}", params=params)
        return data.get("data", data)

    def get_fuel_surcharge(
        self,
        carrier: Optional[str] = None,
        mode: str = "ltl",
        service_level: Optional[str] = None,
        history: bool = False,
        include_receipt: bool = True,
    ) -> Dict[str, Any]:
        """Get official carrier fuel surcharge percentages with cryptographic receipt.

        Supports LTL and parcel carriers (latest rate or weekly history) and is
        available on every plan including free.

        Args:
            carrier: Optional carrier slug (e.g. ``fedex-freight``, ``ups``,
                ``xpo``, ``odfl``). Omit to list all covered carriers.
            mode: Freight mode — ``ltl`` (default) or ``parcel``.
            service_level: Optional parcel service level (e.g. ``ground``).
            history: When True (requires ``carrier``), return weekly history.
            include_receipt: Include Ed25519 provenance receipt metadata (default True).
        """
        normalized_mode = (mode or "ltl").strip().lower()
        if normalized_mode not in {"ltl", "parcel"}:
            raise OilPriceAPIError("mode must be 'ltl' or 'parcel'")

        slug = carrier.strip().lower() if carrier else None
        if history and not slug:
            raise OilPriceAPIError("carrier slug is required when history=True")

        params: Dict[str, Any] = {}
        if normalized_mode == "parcel":
            if slug:
                suffix = "history" if history else "latest"
                path = f"/v1/fuel-surcharge/parcel/{slug}/{suffix}"
                if service_level:
                    params["service_level"] = service_level.strip().lower()
            else:
                path = "/v1/fuel-surcharge/parcel"
        else:
            if slug:
                suffix = "history" if history else "latest"
                path = f"/v1/fuel-surcharge/{slug}/{suffix}"
            else:
                path = "/v1/fuel-surcharge"

        payload, receipt = self._get_with_receipt(path, params=params or None)
        data = payload.get("data", payload)
        return _attach_receipt(data, receipt) if include_receipt else data

    def verify_price_signature(
        self,
        raw_body: str,
        headers: Dict[str, str],
        jwks: Optional[Dict[str, Any]] = None,
        jwks_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Verify an OilPriceAPI Ed25519 signed price receipt against JWKS.

        Proves zero-hallucination cryptographic provenance by validating the
        SHA-256 digest of ``raw_body`` and the Ed25519 signature over canonical
        UTF-8 ``{timestamp}.{content_sha256_hex}``.

        Args:
            raw_body: Exact raw HTTP response body string.
            headers: Dict containing ``X-OilPriceAPI-Key-Id``,
                ``X-OilPriceAPI-Signature-Timestamp``,
                ``X-OilPriceAPI-Content-SHA256``, and
                ``X-OilPriceAPI-Signature`` (``v1=<base64url>``).
            jwks: Optional JWKS dict for 100% offline verification.
            jwks_url: Optional JWKS URL override.
        """
        return _verify_price_signature(
            raw_body=raw_body,
            headers=headers,
            jwks=jwks if jwks is not None else self.jwks,
            jwks_url=jwks_url or self.jwks_url,
            timeout=self.timeout,
        )

    def list_commodities(self) -> Dict[str, Any]:
        """List all commodities available from OilPriceAPI grouped by category."""
        data = self._get("/v1/commodities")
        return data.get("data", data)

    def get_futures(self, contract: str = "ice-brent") -> Dict[str, Any]:
        """Get the latest front-month futures quote for an ICE contract.

        Args:
            contract: ice-brent, ice-wti or ice-gasoil. nbp-gas (UK NBP gas,
                pence per therm) and irish-power (Irish SEM baseload power, EUR
                per MWh) return the full daily settlement curve instead.
        """
        slug = FUTURES_CONTRACTS.get(contract.lower().strip())
        if not slug:
            raise OilPriceAPIError(
                f"Unknown contract {contract!r}. Valid: "
                f"{sorted(set(FUTURES_CONTRACTS.values()))}"
            )
        data = self._get(f"/v1/futures/{slug}")
        return data.get("data", data)

    def get_futures_curve(self, contract: str = "ice-brent") -> Dict[str, Any]:
        """Get the full forward futures curve (term structure) for a contract.

        Args:
            contract: ice-brent, ice-wti, ice-gasoil, nbp-gas (UK NBP gas, pence
                per therm) or irish-power (Irish SEM baseload power, EUR per
                MWh). The last two return daily settlements. Quarters, seasons
                and years of nbp-gas are averages derived from the months. Irish
                power is thinly traded, so a settlement may be an exchange
                estimate.
        """
        slug = FUTURES_CONTRACTS.get(contract.lower().strip())
        if not slug:
            raise OilPriceAPIError(
                f"Unknown contract {contract!r}. Valid: "
                f"{sorted(set(FUTURES_CONTRACTS.values()))}"
            )
        suffix = "" if slug in SETTLEMENT_CURVES else "/curve"
        data = self._get(f"/v1/futures/{slug}{suffix}")
        return data.get("data", data)

    def compare_prices(self, commodities: List[str]) -> Dict[str, Any]:
        """Compare the latest prices of several commodities side by side."""
        if not commodities:
            raise OilPriceAPIError("provide at least one commodity code")

        results: Dict[str, Any] = {}
        prices: Dict[str, Any] = {}
        for code in commodities:
            try:
                payload = self.get_latest_price(code)
                results[code] = payload
                prices[code] = (
                    payload.get("price") if isinstance(payload, dict) else None
                )
            except OilPriceAPIError as exc:
                results[code] = {"error": str(exc)}
                prices[code] = None
        return {"comparisons": results, "prices": prices}

    def get_market_overview(self) -> Dict[str, Any]:
        """Get a one-call snapshot of all current commodity prices."""
        data = self._get("/v1/prices/all")
        return data.get("data", data)


__all__ = [
    "CREDIT_PACK_ENDPOINT",
    "CREDIT_PACK_PRICE_USD",
    "CREDIT_PACK_URL",
    "DEFAULT_BASE_URL",
    "OilPriceAPIError",
    "OilPriceAPIToolSpec",
    "OilPricePaymentRequiredError",
]
