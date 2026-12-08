from collections import Counter
import ipaddress
import math
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from ...config import settings

MODEL_VERSION = "phishing-url-hybrid-v2"
PROJECT_ROOT = Path(__file__).resolve().parents[4]
FEATURE_NAMES = (
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "dot_count",
    "subdomain_count",
    "hyphen_count",
    "digit_count",
    "at_count",
    "percent_count",
    "equals_count",
    "ampersand_count",
    "slash_count",
    "suspicious_token_count",
    "is_https",
    "has_ip_address",
    "has_port",
    "has_punycode",
    "host_entropy",
    "path_entropy",
    "query_entropy",
    "digit_ratio_url",
    "digit_ratio_host",
    "suspicious_tld",
    "is_shortener",
    "brand_in_subdomain",
    "brand_in_path",
    "suspicious_token_in_host",
    "suspicious_token_in_path",
    "prefix_suffix_host",
    "path_segment_count",
    "query_param_count",
    "has_double_slash_redirect",
)
SUSPICIOUS_TOKENS = ("login", "secure", "account", "update", "-verify")
EXTENDED_SUSPICIOUS_TOKENS = SUSPICIOUS_TOKENS + (
    "verify",
    "signin",
    "banking",
    "confirm",
    "wallet",
    "password",
)
SUSPICIOUS_TLDS = frozenset({
    "tk", "ml", "ga", "cf", "gq", "xyz", "top", "click", "work",
    "zip", "mov", "cam", "loan", "buzz", "club", "icu", "online",
    "site", "website", "space",
})
URL_SHORTENERS = frozenset({
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly",
    "is.gd", "buff.ly", "cutt.ly", "rb.gy", "tiny.cc",
})
IMPERSONATED_BRANDS = (
    "paypal", "apple", "microsoft", "google", "amazon", "netflix",
    "chase", "wellsfargo", "bankofamerica", "facebook", "instagram",
    "whatsapp", "binance", "coinbase", "steam", "dropbox", "adobe",
    "dhl", "fedex",
)


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def _parse_url(url: str):
    normalized = url.strip()
    if normalized.startswith("//"):
        normalized = f"https:{normalized}"
    elif "://" not in normalized:
        normalized = f"https://{normalized}"
    return urlparse(normalized)


def _has_ip_address(hostname: str) -> int:
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        return 0
    return 1


def _split_host_parts(hostname: str) -> tuple[str, str, str]:
    parts = [part for part in hostname.split(".") if part]
    tld = parts[-1] if len(parts) > 1 else ""
    reg_domain = ".".join(parts[-2:]) if len(parts) >= 2 else hostname
    subdomain = ".".join(parts[:-2]) if len(parts) > 2 else ""
    return subdomain, reg_domain, tld


def extract_url_features(url: str) -> dict[str, float]:
    parsed = _parse_url(url)
    hostname = (parsed.hostname or "").lower()
    path = parsed.path or ""
    query = parsed.query or ""
    lowered_url = url.lower()
    lowered_path_query = f"{path}?{query}".lower() if query else path.lower()
    try:
        has_port = int(parsed.port is not None)
    except ValueError:
        has_port = 0
    dot_count = hostname.count(".")
    subdomain, reg_domain, tld = _split_host_parts(hostname)
    url_digits = sum(character.isdigit() for character in url)
    host_digits = sum(character.isdigit() for character in hostname)
    after_scheme = url.split("://", maxsplit=1)[-1]
    if url.strip().startswith("//"):
        after_scheme = url.strip()[2:]

    return {
        "url_length": float(len(url)),
        "hostname_length": float(len(hostname)),
        "path_length": float(len(path)),
        "query_length": float(len(query)),
        "dot_count": float(dot_count),
        "subdomain_count": float(max(0, dot_count - 1)),
        "hyphen_count": float(url.count("-")),
        "digit_count": float(url_digits),
        "at_count": float(url.count("@")),
        "percent_count": float(url.count("%")),
        "equals_count": float(url.count("=")),
        "ampersand_count": float(url.count("&")),
        "slash_count": float(url.count("/")),
        "suspicious_token_count": float(
            sum(token in lowered_url for token in SUSPICIOUS_TOKENS)
        ),
        "is_https": float(parsed.scheme.lower() == "https"),
        "has_ip_address": float(_has_ip_address(hostname)),
        "has_port": float(has_port),
        "has_punycode": float("xn--" in hostname),
        "host_entropy": float(_shannon_entropy(hostname)),
        "path_entropy": float(_shannon_entropy(path)),
        "query_entropy": float(_shannon_entropy(query)),
        "digit_ratio_url": float(url_digits / max(1, len(url))),
        "digit_ratio_host": float(host_digits / max(1, len(hostname))),
        "suspicious_tld": float(tld in SUSPICIOUS_TLDS),
        "is_shortener": float(reg_domain in URL_SHORTENERS or hostname in URL_SHORTENERS),
        "brand_in_subdomain": float(
            any(brand in subdomain and brand not in reg_domain for brand in IMPERSONATED_BRANDS)
        ),
        "brand_in_path": float(
            any(brand in path.lower() and brand not in reg_domain for brand in IMPERSONATED_BRANDS)
        ),
        "suspicious_token_in_host": float(
            sum(token in hostname for token in EXTENDED_SUSPICIOUS_TOKENS)
        ),
        "suspicious_token_in_path": float(
            sum(token in lowered_path_query for token in EXTENDED_SUSPICIOUS_TOKENS)
        ),
        "prefix_suffix_host": float("-" in reg_domain),
        "path_segment_count": float(len([seg for seg in path.split("/") if seg])),
        "query_param_count": float(len([param for param in query.split("&") if param])),
        "has_double_slash_redirect": float("//" in after_scheme),
    }


def build_feature_frame(urls: list[str]) -> pd.DataFrame:
    rows = []
    for url in urls:
        parsed = _parse_url(url)
        row = extract_url_features(url)
        row["host"] = (parsed.hostname or "").lower()
        row["path_query"] = f"{parsed.path or ''}{('?' + parsed.query) if parsed.query else ''}"
        rows.append(row)
    return pd.DataFrame(rows)


def risk_level(phishing_probability: float) -> str:
    if phishing_probability >= 0.7:
        return "High"
    if phishing_probability >= 0.5:
        return "Medium"
    return "Low"


@lru_cache(maxsize=1)
def _load_model(model_path: str):
    path = Path(model_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    import joblib

    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or bundle.get("features") != FEATURE_NAMES:
        raise RuntimeError(f"URL model at {path} has incompatible feature metadata.")
    model = bundle.get("model")
    if not callable(getattr(model, "predict_proba", None)):
        raise RuntimeError(f"URL model at {path} does not support probability predictions.")
    return model


def _build_indicators(url: str, features: dict[str, float]) -> list[str]:
    lowered_url = url.lower()
    indicators = [
        f"Suspicious token: {token}"
        for token in SUSPICIOUS_TOKENS
        if token in lowered_url
    ]
    if features["has_ip_address"]:
        indicators.append("IP address used as host")
    if features["has_port"]:
        indicators.append("URL specifies a custom port")
    if features["suspicious_tld"]:
        indicators.append("Suspicious top-level domain")
    if features["is_shortener"]:
        indicators.append("URL shortening service")
    if features["brand_in_subdomain"]:
        indicators.append("Brand name in subdomain")
    if features["subdomain_count"] >= 3:
        indicators.append("Many subdomains")
    if len(url) > 100:
        indicators.append("Unusually long URL")
    return indicators


def classify_url(url: str) -> tuple[str, float, float, str, list[str]]:
    features = extract_url_features(url)
    model_path = Path(settings.URL_CLASSIFIER_MODEL)
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    if model_path.is_file():
        model = _load_model(str(model_path))
        probability = float(model.predict_proba(build_feature_frame([url]))[0][1])
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise RuntimeError("The URL model must return a finite phishing probability from 0 to 1.")
        prediction = "PHISHING" if probability >= 0.5 else "LEGITIMATE"
        confidence = probability if prediction == "PHISHING" else 1 - probability
        indicators = _build_indicators(url, features)
        return prediction, confidence, probability, MODEL_VERSION, indicators

    indicators = []
    score = 0
    for token in ("@", "-verify", "login", "secure", "account", "update"):
        if token in url.lower():
            indicators.append(f"Suspicious token: {token}")
            score += 12
    normalized_url = url.lower().split("://", maxsplit=1)[-1]
    if "//" in normalized_url:
        indicators.append("Suspicious token: //")
        score += 12
    if features["has_port"]:
        indicators.append("URL specifies a custom port")
        score += 15
    if len(url) > 75:
        indicators.append("Unusually long URL")
        score += 10
    if features["dot_count"] >= 4:
        indicators.append("Many subdomains")
        score += 12
    if not features["hostname_length"] or _parse_url(url).scheme.lower() not in ("http", "https"):
        indicators.append("Invalid or unsupported URL")
        score += 25
    risk_score = min(95.0, max(5.0, score)) / 100
    prediction = "PHISHING" if risk_score >= 0.5 else "LEGITIMATE"
    confidence = risk_score
    return prediction, confidence, risk_score, "heuristic-v1", indicators
