"""Connector discovery and thin clients for Claude and Firecrawl via the Sprites gateway.

No keys live here: the gateway identifies the Sprite and attaches credentials.
"""
import functools
import json
import os

import requests

GATEWAY = os.environ.get("SPRITES_GATEWAY", "http://sprite.internal/v1/gateway")
SONNET = "claude-sonnet-5-5"
HAIKU = "claude-haiku-5-5"


class GatewayError(RuntimeError):
    pass


@functools.lru_cache(maxsize=1)
def connections():
    r = requests.get(f"{GATEWAY}/list", timeout=15)
    r.raise_for_status()
    return r.json()["connections"]


def base_url(service):
    for c in connections():
        if c["provider"] == service:
            return c["gateway_base_url"]
    raise GatewayError(f"no {service} connector is available to this Sprite")


def _post(service, path, body, timeout, headers=None):
    r = requests.post(base_url(service) + path, json=body, headers=headers, timeout=timeout)
    if not r.ok:
        raise GatewayError(f"{service} {path} returned {r.status_code}: {r.text[:400]}")
    return r.json()


def claude(content, *, model=SONNET, system=None, schema=None, max_tokens=8000, effort="low", timeout=60):
    """One Messages call. Returns text, or the parsed object when a JSON schema is given."""
    body = {"model": model, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": content}],
            "output_config": {"effort": effort}}
    if system:
        body["system"] = system
    if schema:
        body["output_config"]["format"] = {"type": "json_schema", "schema": schema}
    d = _post("anthropic", "/v1/messages", body, timeout, {"anthropic-version": "2023-06-01"})
    if d["stop_reason"] != "end_turn":
        raise GatewayError(f"Claude stopped early: {d['stop_reason']}")
    text = "".join(b["text"] for b in d["content"] if b["type"] == "text")
    return json.loads(text) if schema else text


def search(query, limit=8):
    """2 credits per 10 results."""
    d = _post("firecrawl", "/v2/search", {"query": query, "limit": limit}, 45)
    return d.get("data", {}).get("web", [])


def search_images(query, limit=10):
    """2 credits per 10 results. Returns image URLs."""
    d = _post("firecrawl", "/v2/search", {"query": query, "limit": limit, "sources": ["images"]}, 45)
    return [i["imageUrl"] for i in d.get("data", {}).get("images", []) if i.get("imageUrl")]


def scrape(url):
    """1 credit. Returns {'markdown': ..., 'rawHtml': ..., 'images': [...], 'screenshot': address, 'metadata': ...}. The whole page:
    "main content only" drops folded sections, which is where shops keep the technical data."""
    formats = ["markdown", "rawHtml", "images"]
    shot = {"type": "screenshot", "fullPage": True, "viewport": {"width": 2560, "height": 1600}}
    try:
        return _post("firecrawl", "/v2/scrape", {"url": url, "formats": [*formats, shot], "onlyMainContent": False}, 75)["data"]
    except GatewayError as e:
        if " 402" in str(e):  # out of credit
            raise
        return _post("firecrawl", "/v2/scrape", {"url": url, "formats": formats, "onlyMainContent": False}, 60)["data"]


if __name__ == "__main__":
    for c in connections():
        print(f"{c['provider']:12} {c['id']}  {c['display_name']}")
