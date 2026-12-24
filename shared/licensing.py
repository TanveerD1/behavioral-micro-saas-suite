"""Server-side LemonSqueezy license verification for micro-SaaS MVPs.

Reads configuration exclusively from ``st.secrets`` (Streamlit Cloud / local
``.streamlit/secrets.toml``) or environment variables. Contains zero hardcoded
license keys, demo bypasses, or API credentials. When required configuration is
missing or the validation server cannot be reached, access safely falls back to
the Free tier.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
import re
from typing import Any, Dict, Optional
import urllib.error
import urllib.parse
import urllib.request

LEMONSQUEEZY_VALIDATE_URL = "https://api.lemonsqueezy.com/v1/licenses/validate"
DEFAULT_TIMEOUT_SECONDS = 8


@dataclass(frozen=True)
class LicenseStatus:
    """Normalized result returned by server-side license verification."""

    valid: bool
    tier: str
    message: str
    mode: str
    key_masked: str = ""
    customer_email: str = ""
    product_name: str = ""
    activations_used: int = 0
    activations_limit: int = 0

    @property
    def is_pro(self) -> bool:
        return bool(self.valid and self.tier.lower() in {"pro", "supporter", "enterprise"})

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable status dictionary."""
        return asdict(self)


def sanitize_key(license_key: Optional[str]) -> str:
    """Normalize user-entered license keys."""
    if not license_key:
        return ""
    return license_key.strip()


def _mask_key(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 8:
        return "*" * len(key)
    return f"{key[:4]}...{key[-4:]}"


def _app_env_suffix(app_key: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", app_key).strip("_").upper()


def _get_secret(key: str, section: str = "lemonsqueezy") -> str:
    """Read a secret from ``st.secrets`` (top-level or section) or ``os.environ``."""
    try:
        import streamlit as st

        secrets = st.secrets
        if key in secrets:
            val = secrets[key]
            if val is not None and str(val).strip():
                return str(val).strip()
        if section in secrets:
            sec = secrets[section]
            if isinstance(sec, dict) or hasattr(sec, "__contains__"):
                if key in sec and sec[key] is not None and str(sec[key]).strip():
                    return str(sec[key]).strip()
                lower_key = key.lower()
                if lower_key in sec and sec[lower_key] is not None and str(sec[lower_key]).strip():
                    return str(sec[lower_key]).strip()
    except Exception:
        # Missing secrets.toml or non-Streamlit execution context
        pass
    return os.environ.get(key, "").strip()


def _resolve_store_and_product(
    instance_name: str,
    expected_store_id: Optional[str] = None,
    expected_product_id: Optional[str] = None,
) -> tuple[str, str]:
    """Resolve expected LemonSqueezy store and product IDs from secrets/env."""
    store_id = (expected_store_id or _get_secret("LEMONSQUEEZY_STORE_ID")).strip()
    if expected_product_id:
        product_id = expected_product_id.strip()
    else:
        suffix = _app_env_suffix(instance_name)
        product_id = (
            _get_secret(f"LEMONSQUEEZY_PRODUCT_ID_{suffix}")
            or _get_secret("LEMONSQUEEZY_PRODUCT_ID")
        ).strip()
    return store_id, product_id


def verify_license(
    license_key: Optional[str],
    instance_name: str = "micro-saas-web",
    expected_product: Optional[str] = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    api_key: Optional[str] = None,
    expected_store_id: Optional[str] = None,
    expected_product_id: Optional[str] = None,
) -> LicenseStatus:
    """Validate a license key server-side against the LemonSqueezy Licenses API.

    Args:
        license_key: Raw key entered by the user.
        instance_name: App identifier used for activation tracking and secret scoping.
        expected_product: Human-readable product label for metadata/UI fallback.
        timeout: HTTP request timeout in seconds.
        api_key: Optional override for ``LEMONSQUEEZY_API_KEY``.
        expected_store_id: Optional override for ``LEMONSQUEEZY_STORE_ID``.
        expected_product_id: Optional override for app-specific product ID.

    Returns:
        LicenseStatus reflecting validation outcome. Always defaults to Free tier
        if credentials/config are absent or validation fails.
    """
    cleaned = sanitize_key(license_key)
    if not cleaned:
        return LicenseStatus(
            valid=False,
            tier="free",
            message="No license key entered. Running on Free tier.",
            mode="free",
            key_masked="",
            product_name=expected_product or "",
        )

    resolved_api_key = (api_key or _get_secret("LEMONSQUEEZY_API_KEY")).strip()
    store_id, product_id = _resolve_store_and_product(
        instance_name=instance_name,
        expected_store_id=expected_store_id,
        expected_product_id=expected_product_id,
    )

    if not store_id:
        return LicenseStatus(
            valid=False,
            tier="free",
            message="Pro licensing is not configured in this environment. Running on Free tier.",
            mode="unconfigured",
            key_masked=_mask_key(cleaned),
            product_name=expected_product or "",
        )

    payload = urllib.parse.urlencode(
        {
            "license_key": cleaned,
            "instance_name": instance_name,
        }
    ).encode("utf-8")

    headers = {
        "Accept": "application/json",
        "Content-Type": "application/x-www-form-urlencoded",
        "User-Agent": "micro-saas-licensing/2.0",
    }
    if resolved_api_key:
        headers["Authorization"] = f"Bearer {resolved_api_key}"

    request = urllib.request.Request(
        LEMONSQUEEZY_VALIDATE_URL,
        data=payload,
        headers=headers,
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body_raw = response.read().decode("utf-8", errors="replace")
            data = json.loads(body_raw)
    except urllib.error.HTTPError as exc:
        error_detail = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")
            parsed = json.loads(err_body)
            error_detail = str(parsed.get("error") or parsed.get("message") or "").strip()
        except (ValueError, OSError):
            error_detail = ""
        if exc.code in {400, 404, 422}:
            return LicenseStatus(
                valid=False,
                tier="free",
                message=error_detail or "Invalid or expired license key.",
                mode="live_api",
                key_masked=_mask_key(cleaned),
                product_name=expected_product or "",
            )
        return LicenseStatus(
            valid=False,
            tier="free",
            message=f"License server returned HTTP {exc.code}. Running on Free tier.",
            mode="offline_fallback",
            key_masked=_mask_key(cleaned),
            product_name=expected_product or "",
        )
    except (urllib.error.URLError, TimeoutError, OSError):
        return LicenseStatus(
            valid=False,
            tier="free",
            message="License verification server unreachable. Running on Free tier.",
            mode="offline_fallback",
            key_masked=_mask_key(cleaned),
            product_name=expected_product or "",
        )
    except json.JSONDecodeError:
        return LicenseStatus(
            valid=False,
            tier="free",
            message="Unreadable response from license server. Running on Free tier.",
            mode="offline_fallback",
            key_masked=_mask_key(cleaned),
            product_name=expected_product or "",
        )

    is_valid = data.get("valid") is True
    license_obj = data.get("license_key") or {}
    meta_obj = data.get("meta") or {}
    status_label = str(license_obj.get("status", "")).lower()

    if not is_valid or status_label not in {"active", "inactive", ""}:
        error_msg = str(data.get("error") or f"License key is {status_label or 'invalid'}.").strip()
        return LicenseStatus(
            valid=False,
            tier="free",
            message=error_msg,
            mode="live_api",
            key_masked=_mask_key(cleaned),
            product_name=str(meta_obj.get("product_name") or expected_product or ""),
        )

    # Enforce store_id scope (mandatory when configured)
    actual_store = str(meta_obj.get("store_id") or "").strip()
    if actual_store != store_id:
        return LicenseStatus(
            valid=False,
            tier="free",
            message="License key does not belong to this store.",
            mode="live_api",
            key_masked=_mask_key(cleaned),
            product_name=str(meta_obj.get("product_name") or expected_product or ""),
        )

    # Enforce product_id scope when configured for this app
    if product_id:
        actual_product = str(meta_obj.get("product_id") or "").strip()
        if actual_product != product_id:
            return LicenseStatus(
                valid=False,
                tier="free",
                message="License key is not valid for this product.",
                mode="live_api",
                key_masked=_mask_key(cleaned),
                product_name=str(meta_obj.get("product_name") or expected_product or ""),
            )

    return LicenseStatus(
        valid=True,
        tier="pro",
        message="Pro License (Active)",
        mode="live_api",
        key_masked=_mask_key(cleaned),
        customer_email=str(meta_obj.get("customer_email") or ""),
        product_name=str(meta_obj.get("product_name") or expected_product or ""),
        activations_used=int(license_obj.get("activation_usage") or 0),
        activations_limit=int(license_obj.get("activation_limit") or 0),
    )


def render_license_sidebar(
    app_key: str,
    product_name: str,
    price_label: str,
    unlocked_perks: str,
) -> LicenseStatus:
    """Render a consistent Streamlit sidebar LemonSqueezy license-unlock widget."""
    import streamlit as st

    session_key = f"license_key_{app_key}"
    if session_key not in st.session_state:
        st.session_state[session_key] = ""

    suffix = _app_env_suffix(app_key)
    checkout_url = _get_secret(f"LEMONSQUEEZY_CHECKOUT_URL_{suffix}")
    store_configured = bool(_get_secret("LEMONSQUEEZY_STORE_ID"))

    with st.sidebar:
        st.markdown("---")
        st.markdown("### Pro License Unlock")
        st.caption(f"{price_label} - Unlocks {unlocked_perks}")

        entered = st.text_input(
            "License key",
            value=st.session_state[session_key],
            type="password",
            placeholder="Paste your LemonSqueezy license key",
            key=f"input_{session_key}",
            help="Validated securely server-side against the LemonSqueezy Licenses API.",
        )
        st.session_state[session_key] = entered

        status = verify_license(
            entered,
            instance_name=app_key,
            expected_product=product_name,
        )

        if status.is_pro:
            st.success(status.message)
        elif entered.strip():
            st.error(status.message)
        elif store_configured:
            st.info("Free tier active. Enter a LemonSqueezy key to unlock Pro features.")
        else:
            st.info("Free tier active. Pro licensing is not yet configured on this deployment.")

        if checkout_url and not status.is_pro:
            st.link_button("Get Pro License", checkout_url, width="stretch")

    return status
