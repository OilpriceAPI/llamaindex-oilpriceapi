# llamaindex-oilpriceapi

[![CI](https://github.com/OilpriceAPI/llamaindex-oilpriceapi/actions/workflows/ci.yml/badge.svg)](https://github.com/OilpriceAPI/llamaindex-oilpriceapi/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official [LlamaIndex](https://www.llamaindex.ai) `BaseToolSpec` (`OilPriceAPIToolSpec`) for [OilPriceAPI](https://www.oilpriceapi.com) — equipping LlamaIndex agents with **live commodity prices**, **point-in-time historical `as_of` vintage data**, **1-call batch quotes**, **LTL & parcel fuel surcharge receipts**, **Ed25519 zero-hallucination cryptographic signature verification**, and **HTTP `402` `$9` credit-pack recovery**.

## Installation

```bash
pip install llamaindex-oilpriceapi
```

Get a free API key at <https://www.oilpriceapi.com> and export it:

```bash
export OILPRICEAPI_KEY=your_key_here
```

## Tool Spec Methods

| Method | Endpoint / Capability |
| ------ | --------------------- |
| `get_latest_price(commodity, include_receipt=False)` | `GET /v1/prices/latest` with optional Ed25519 provenance receipt |
| `get_batch_prices(commodities, include_receipt=False)` | `POST /v1/prices/batch` (up to 50 commodities in 1 request) |
| `get_historical_prices(commodity, period, start, end, as_of)` | `GET /v1/prices/{period}` or `/v1/prices/historical` with point-in-time `as_of` vintage |
| `get_fuel_surcharge(carrier, mode, service_level, history, include_receipt=True)` | `GET /v1/fuel-surcharge[/parcel][/{carrier}/{latest\|history}]` with signed receipt |
| `verify_price_signature(raw_body, headers, jwks, jwks_url)` | Offline / JWKS Ed25519 signature verification (`https://api.oilpriceapi.com/.well-known/jwks.json`) |
| `list_commodities()` | `GET /v1/commodities` |
| `get_futures(contract)` | `GET /v1/futures/{ice-brent\|ice-wti\|ice-gasoil\|nbp-gas\|irish-power}` |
| `get_futures_curve(contract)` | `GET /v1/futures/{...}/curve` |
| `compare_prices(commodities)` | Side-by-side latest price comparison |
| `get_market_overview()` | `GET /v1/prices/all` |

## Quickstart

```python
import os
from llama_index.tools.oilpriceapi import OilPriceAPIToolSpec

# Both import paths are supported:
# from llamaindex_oilpriceapi import OilPriceAPIToolSpec

spec = OilPriceAPIToolSpec(api_key=os.environ["OILPRICEAPI_KEY"])

# Live price + signed provenance receipt
quote = spec.get_latest_price("BRENT_CRUDE_USD", include_receipt=True)

# Point-in-time historical lookup (lookahead-free backtesting)
vintage = spec.get_historical_prices("WTI_USD", period="past_month", as_of="2026-10-01")

# Carrier fuel surcharge receipt (LTL or parcel)
surcharge = spec.get_fuel_surcharge(carrier="fedex-freight")

# Verify Ed25519 signature offline or against OilPriceAPI JWKS
check = spec.verify_price_signature(
    raw_body=surcharge["provenance"]["raw_body"],
    headers=surcharge["provenance"]["headers"],
)
assert check["verified"] is True
```

### Wiring into a LlamaIndex Agent

```python
import os
from llama_index.core.agent import ReActAgent
from llama_index.llms.openai import OpenAI
from llama_index.tools.oilpriceapi import OilPriceAPIToolSpec

tool_spec = OilPriceAPIToolSpec(api_key=os.environ["OILPRICEAPI_KEY"])
agent = ReActAgent.from_tools(
    tool_spec.to_tool_list(),
    llm=OpenAI(model="gpt-4o-mini"),
    verbose=True,
)
print(agent.chat("What is the latest FedEx Freight fuel surcharge and Brent crude spot price?"))
```

### HTTP `402` `$9` Credit-Pack Recovery

When quota is reached (`HTTP 402`), `OilPriceAPIToolSpec` raises `OilPricePaymentRequiredError` (a subclass of `OilPriceAPIError`) with structured recovery attributes (`credit_pack_url`, `credit_pack_endpoint`, `credit_pack_price_usd=9`) pointing to <https://www.oilpriceapi.com/pricing#credits>.

## Development

```bash
pip install -e ".[test]"
pytest -v
```

Tests use real Ed25519 keypairs and mocked HTTP — no network access or API key required.

## License

MIT — see [LICENSE](LICENSE).
