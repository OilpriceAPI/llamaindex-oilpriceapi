"""Unit tests for llamaindex-oilpriceapi (real Ed25519 vectors + mocked HTTP)."""

from __future__ import annotations

import base64
import hashlib
import json
from typing import Any, Dict, Optional, Tuple

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from llama_index.tools.oilpriceapi import (
    OilPriceAPIError,
    OilPriceAPIToolSpec,
    OilPricePaymentRequiredError,
    verify_price_signature,
)
from llamaindex_oilpriceapi import OilPriceAPIToolSpec as AliasToolSpec


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _make_signed_fixture(
    body_obj: Dict[str, Any],
    *,
    kid: str = "opa-ed25519-test-v1",
    timestamp: str = "2026-12-24T02:00:00Z",
) -> Tuple[str, Dict[str, str], Dict[str, Any]]:
    private_key = Ed25519PrivateKey.generate()
    public_bytes = private_key.public_key().public_bytes(
        encoding=Encoding.Raw, format=PublicFormat.Raw
    )
    jwks = {
        "keys": [
            {
                "kty": "OKP",
                "crv": "Ed25519",
                "alg": "EdDSA",
                "use": "sig",
                "kid": kid,
                "x": _b64url(public_bytes),
            }
        ]
    }
    raw_body = json.dumps(body_obj, separators=(",", ":"))
    content_sha256 = hashlib.sha256(raw_body.encode("utf-8")).hexdigest()
    canonical = f"{timestamp}.{content_sha256}".encode("utf-8")
    sig_bytes = private_key.sign(canonical)
    headers = {
        "X-OilPriceAPI-Key-Id": kid,
        "X-OilPriceAPI-Signature-Timestamp": timestamp,
        "X-OilPriceAPI-Content-SHA256": content_sha256,
        "X-OilPriceAPI-Signature": f"v1={_b64url(sig_bytes)}",
    }
    return raw_body, headers, jwks


class _FakeResponse:
    def __init__(
        self,
        status_code: int,
        json_data: Any = None,
        text: Optional[str] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> None:
        self.status_code = status_code
        self._json = json_data
        if text is not None:
            self.text = text
        elif json_data is not None:
            self.text = json.dumps(json_data, separators=(",", ":"))
        else:
            self.text = ""
        self.content = self.text.encode("utf-8")
        self.headers = headers or {}

    def json(self) -> Any:
        if self._json is None:
            raise ValueError("not json")
        return self._json

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}",
                request=httpx.Request("GET", "https://api.oilpriceapi.com"),
                response=httpx.Response(self.status_code),
            )


def _patch_get(monkeypatch: pytest.MonkeyPatch, capture: dict, response: _FakeResponse) -> None:
    def fake_get(url: str, headers=None, params=None, timeout=None):
        capture["url"] = url
        capture["headers"] = headers
        capture["params"] = params
        capture["timeout"] = timeout
        return response

    monkeypatch.setattr(httpx, "get", fake_get)


def _patch_post(monkeypatch: pytest.MonkeyPatch, capture: dict, response: _FakeResponse) -> None:
    def fake_post(url: str, headers=None, json=None, params=None, timeout=None):
        capture["url"] = url
        capture["headers"] = headers
        capture["json"] = json
        capture["params"] = params
        capture["timeout"] = timeout
        return response

    monkeypatch.setattr(httpx, "post", fake_post)


@pytest.fixture
def spec() -> OilPriceAPIToolSpec:
    return OilPriceAPIToolSpec(api_key="test-key")


def test_top_level_alias_matches() -> None:
    assert AliasToolSpec is OilPriceAPIToolSpec


def test_to_tool_list_exposes_all_functions(spec: OilPriceAPIToolSpec) -> None:
    tools = spec.to_tool_list()
    assert len(tools) == len(spec.spec_functions) == 10
    names = {t.metadata.name for t in tools}
    assert set(spec.spec_functions) == names
    for t in tools:
        assert t.metadata.description


def test_get_latest_price_with_receipt(
    monkeypatch: pytest.MonkeyPatch, spec: OilPriceAPIToolSpec
) -> None:
    capture: dict = {}
    body = {"status": "success", "data": {"code": "BRENT_CRUDE_USD", "price": 90.48, "currency": "USD"}}
    raw_body, sig_headers, _ = _make_signed_fixture(body)
    _patch_get(monkeypatch, capture, _FakeResponse(200, body, text=raw_body, headers=sig_headers))

    out = spec.get_latest_price("BRENT_CRUDE_USD", include_receipt=True)
    assert out["price"] == 90.48
    assert out["provenance"]["signed"] is True
    assert capture["params"] == {"by_code": "BRENT_CRUDE_USD"}
    assert capture["url"].endswith("/v1/prices/latest")
    assert capture["headers"]["Authorization"] == "Token test-key"


def test_get_batch_prices(
    monkeypatch: pytest.MonkeyPatch, spec: OilPriceAPIToolSpec
) -> None:
    capture: dict = {}
    body = {"status": "success", "data": {"prices": [{"code": "WTI_USD", "price": 86.12}]}}
    _patch_post(monkeypatch, capture, _FakeResponse(200, body))

    out = spec.get_batch_prices(["wti_usd", "brent_crude_usd"])
    assert out["prices"][0]["price"] == 86.12
    assert capture["url"].endswith("/v1/prices/batch")
    assert capture["json"] == {"codes": ["WTI_USD", "BRENT_CRUDE_USD"]}

    with pytest.raises(OilPriceAPIError):
        spec.get_batch_prices([])
    with pytest.raises(OilPriceAPIError, match="maximum per batch is 50"):
        spec.get_batch_prices([f"C_{i}" for i in range(51)])


def test_get_historical_prices_with_as_of(
    monkeypatch: pytest.MonkeyPatch, spec: OilPriceAPIToolSpec
) -> None:
    capture: dict = {}
    payload = {"data": {"prices": [{"price": 81.5}, {"price": 82.0}]}}
    _patch_get(monkeypatch, capture, _FakeResponse(200, payload))

    out = spec.get_historical_prices("WTI_USD", period="past_month", as_of="2026-10-01")
    assert len(out["prices"]) == 2
    assert capture["url"].endswith("/v1/prices/past_month")
    assert capture["params"] == {"by_code": "WTI_USD", "as_of": "2026-10-01"}


def test_get_historical_custom_range_and_as_of(
    monkeypatch: pytest.MonkeyPatch, spec: OilPriceAPIToolSpec
) -> None:
    capture: dict = {}
    _patch_get(monkeypatch, capture, _FakeResponse(200, {"data": {"prices": []}}))

    spec.get_historical_prices(
        "WTI_USD", start="2026-01-01", end="2026-02-01", as_of="2026-02-15T00:00:00Z"
    )
    assert capture["url"].endswith("/v1/prices/historical")
    assert capture["params"] == {
        "by_code": "WTI_USD",
        "start_date": "2026-01-01",
        "end_date": "2026-02-01",
        "as_of": "2026-02-15T00:00:00Z",
    }


def test_get_fuel_surcharge_receipt(
    monkeypatch: pytest.MonkeyPatch, spec: OilPriceAPIToolSpec
) -> None:
    capture: dict = {}
    body = {
        "status": "success",
        "data": {"carrier": "fedex-freight", "rate_pct": 28.5, "effective_date": "2026-12-21"},
    }
    raw_body, sig_headers, jwks = _make_signed_fixture(body)
    _patch_get(monkeypatch, capture, _FakeResponse(200, body, text=raw_body, headers=sig_headers))

    out = spec.get_fuel_surcharge("fedex-freight")
    assert out["rate_pct"] == 28.5
    assert out["provenance"]["signed"] is True
    assert capture["url"].endswith("/v1/fuel-surcharge/fedex-freight/latest")

    # Verify the returned receipt end-to-end
    check = spec.verify_price_signature(
        raw_body=out["provenance"]["raw_body"],
        headers=out["provenance"]["headers"],
        jwks=jwks,
    )
    assert check["verified"] is True
    assert check["reason"] == "ok"


def test_get_fuel_surcharge_parcel_and_validation(
    monkeypatch: pytest.MonkeyPatch, spec: OilPriceAPIToolSpec
) -> None:
    capture: dict = {}
    _patch_get(monkeypatch, capture, _FakeResponse(200, {"data": {"rate_pct": 18.25}}))

    out = spec.get_fuel_surcharge(
        carrier="ups", mode="parcel", service_level="ground", include_receipt=False
    )
    assert out["rate_pct"] == 18.25
    assert capture["url"].endswith("/v1/fuel-surcharge/parcel/ups/latest")
    assert capture["params"] == {"service_level": "ground"}

    with pytest.raises(OilPriceAPIError, match="mode must be"):
        spec.get_fuel_surcharge(mode="ocean")
    with pytest.raises(OilPriceAPIError, match="carrier slug is required"):
        spec.get_fuel_surcharge(history=True)


def test_verify_price_signature_tamper_rejection(spec: OilPriceAPIToolSpec) -> None:
    body = {"status": "success", "data": {"code": "BRENT_CRUDE_USD", "price": 90.48}}
    raw_body, headers, jwks = _make_signed_fixture(body)

    assert spec.verify_price_signature(raw_body, headers, jwks=jwks)["verified"] is True

    tampered = raw_body.replace("90.48", "91.48")
    bad = spec.verify_price_signature(tampered, headers, jwks=jwks)
    assert bad["verified"] is False
    assert bad["reason"] == "CONTENT_SHA256_MISMATCH"

    bad_ts_headers = dict(headers)
    bad_ts_headers["X-OilPriceAPI-Signature-Timestamp"] = "2026-12-24T02:05:00Z"
    bad_ts = spec.verify_price_signature(raw_body, bad_ts_headers, jwks=jwks)
    assert bad_ts["verified"] is False
    assert bad_ts["reason"] == "INVALID_SIGNATURE"


def test_auto_verify_signatures_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    body = {"status": "success", "data": {"code": "WTI_USD", "price": 86.12}}
    raw_body, headers, jwks = _make_signed_fixture(body)

    strict_spec = OilPriceAPIToolSpec(api_key="test-key", verify_signatures=True, jwks=jwks)
    _patch_get(monkeypatch, {}, _FakeResponse(200, body, text=raw_body, headers=headers))
    assert strict_spec.get_latest_price("WTI_USD")["price"] == 86.12

    tampered = raw_body.replace("86.12", "11.11")
    _patch_get(monkeypatch, {}, _FakeResponse(200, body, text=tampered, headers=headers))
    with pytest.raises(OilPriceAPIError, match="Ed25519 signature verification failed"):
        strict_spec.get_latest_price("WTI_USD")


def test_verify_signature_fetches_jwks(monkeypatch: pytest.MonkeyPatch) -> None:
    body = {"status": "success", "data": {"code": "BRENT_CRUDE_USD", "price": 90.48}}
    raw_body, headers, jwks = _make_signed_fixture(body)
    capture: dict = {}
    _patch_get(monkeypatch, capture, _FakeResponse(200, jwks))

    res = verify_price_signature(raw_body=raw_body, headers=headers)
    assert res["verified"] is True
    assert capture["url"] == "https://api.oilpriceapi.com/.well-known/jwks.json"


def test_402_credit_pack_recovery(
    monkeypatch: pytest.MonkeyPatch, spec: OilPriceAPIToolSpec
) -> None:
    payload_402 = {
        "error": {"code": "FREE_TIER_QUOTA_EXCEEDED", "message": "Monthly quota reached"},
        "options": {
            "purchase_credits": {
                "url": "https://www.oilpriceapi.com/pricing#credits",
                "endpoint": "POST /billing/credit_purchases",
            }
        },
    }
    _patch_get(monkeypatch, {}, _FakeResponse(402, payload_402))
    with pytest.raises(OilPricePaymentRequiredError) as exc_info:
        spec.get_latest_price("BRENT_CRUDE_USD")

    err = exc_info.value
    assert err.status_code == 402
    assert err.credit_pack_price_usd == 9
    assert "pricing#credits" in str(err)
    assert "$9" in str(err)


def test_existing_market_methods_and_errors(
    monkeypatch: pytest.MonkeyPatch, spec: OilPriceAPIToolSpec
) -> None:
    capture: dict = {}
    _patch_get(monkeypatch, capture, _FakeResponse(200, {"data": {"ok": True}}))

    spec.list_commodities()
    assert capture["url"].endswith("/v1/commodities")
    spec.get_futures("brent")
    assert capture["url"].endswith("/v1/futures/ice-brent")
    spec.get_futures_curve("wti")
    assert capture["url"].endswith("/v1/futures/ice-wti/curve")
    spec.get_market_overview()
    assert capture["url"].endswith("/v1/prices/all")

    _patch_get(monkeypatch, {}, _FakeResponse(401, None, text="unauthorized"))
    with pytest.raises(OilPriceAPIError, match="401"):
        spec.get_market_overview()

    _patch_get(monkeypatch, {}, _FakeResponse(429, None, text="rate limited"))
    with pytest.raises(OilPriceAPIError, match="429"):
        spec.get_market_overview()


@pytest.mark.parametrize("method", ["get_futures", "get_futures_curve"])
@pytest.mark.parametrize(
    "contract,slug",
    [
        ("nbp-gas", "nbp-gas"),
        ("NBP", "nbp-gas"),
        ("irish-power", "irish-power"),
        ("isem", "irish-power"),
    ],
)
def test_settlement_curves_use_the_base_route(
    monkeypatch: pytest.MonkeyPatch, spec: OilPriceAPIToolSpec, method, contract, slug
) -> None:
    body = {"unit": "pence per therm", "contracts": [{"contract": "2027-01", "settlement": 163.2}]}
    capture: dict = {}
    _patch_get(monkeypatch, capture, _FakeResponse(200, body))
    assert getattr(spec, method)(contract) == body
    assert capture["url"].endswith(f"/v1/futures/{slug}")
