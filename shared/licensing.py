"""Modular LemonSqueezy license verification for micro-SaaS MVPs.

Supports live LemonSqueezy License API validation, a built-in demo Pro bypass
key for evaluation and sales walkthroughs, and graceful offline fallback.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from typing import Any, Dict, Optional
import urllib.error
import urllib.parse
import urllib.request

LEMONSQUEEZY_VALIDATE_URL = "https://api.lemonsqueezy.com/v1/licenses/validate"
DEMO_PRO_KEY = "SPACETANK-PRO-2026"
DEFAULT_TIMEOUT_SECONDS = 8


@dataclass(frozen=True)
class LicenseStatus:
    """Normalized result returned by license verification."""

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
    return license_key.strip().upper()


def _mask_key(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 8:
        return "*" * len(key)
    return f"{key[:4]}...{key[-4:]}"


def verify_license(
    license_key: Optional[str],
    instance_name: str = "micro-saas-web",
    expected_product: Optional[str] = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    api_key: Optional[str] = None,
) -> LicenseStatus:
    """Verify a license key against the LemonSqueezy License API.

    Args:
        license_key: Raw key entered by the user.
        instance_name: Optional instance identifier for activation tracking.
        expected_product: Optional product name hint recorded in metadata.
        timeout: Network timeout in seconds.
        api_key: Optional explicit LemonSqueezy API key; falls back to the
            ``LEMONSQUEEZY_API_KEY`` environment variable. Never hardcoded.

    Returns:
        LicenseStatus describing validity, tier, message, and verification mode.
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

    if cleaned == DEMO_PRO_KEY:
        return LicenseStatus(
            valid=True,
            tier="pro",
            message="Demo Pro License (Active)",
            mode="demo",
            key_masked=_mask_key(cleaned),
            customer_email="demo@spacetankplays.local",
            product_name=expected_product or "Demo Suite Pro",
            activations_used=1,
            activations_limit=999,
        )

    resolved_api_key = (api_key or os.environ.get("LEMONSQUEEZY_API_KEY", "")).strip()
    payload = urllib.parse.urlencode(
        {
            "license_key": cleaned,
            "instance_name": instance_name,
        }
    ).encode("utf-8")

    headers = {
        "Accept": "application/json",
        "Content-Type": "application/x-www-form-urlencoded",
        "User-Agent": "micro-saas-licensing/1.0",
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
            msg = error_detail or "Invalid or expired license key."
            return LicenseStatus(
                valid=False,
                tier="free",
                message=msg,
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
            message=(
                "License verification server unreachable (offline or timeout). "
                "Use your offline fallback or retry when connected."
            ),
            mode="offline_fallback",
            key_masked=_mask_key(cleaned),
            product_name=expected_product or "",
        )
    except json.JSONDecodeError:
        return LicenseStatus(
            valid=False,
            tier="free",
            message="Received an unreadable response from the license server.",
            mode="offline_fallback",
            key_masked=_mask_key(cleaned),
            product_name=expected_product or "",
        )

    is_valid = bool(data.get("valid", False))
    license_obj = data.get("license_key") or {}
    meta_obj = data.get("meta") or {}
    status_label = str(license_obj.get("status", "")).lower()

    if is_valid and status_label in {"active", "inactive", ""}:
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

    error_msg = str(data.get("error") or f"License key is {status_label or 'invalid'}.").strip()
    return LicenseStatus(
        valid=False,
        tier="free",
        message=error_msg,
        mode="live_api",
        key_masked=_mask_key(cleaned),
        product_name=str(meta_obj.get("product_name") or expected_product or ""),
    )


def render_license_sidebar(
    app_key: str,
    product_name: str,
    price_label: str,
    unlocked_perks: str,
) -> LicenseStatus:
    """Render a consistent Streamlit sidebar license-unlock widget."""
    import streamlit as st

    session_key = f"license_key_{app_key}"
    if session_key not in st.session_state:
        st.session_state[session_key] = ""

    with st.sidebar:
        st.markdown("---")
        st.markdown(f"### Pro License Unlock")
        st.caption(f"{price_label} - Unlocks {unlocked_perks}")

        entered = st.text_input(
            "License key",
            value=st.session_state[session_key],
            type="password",
            placeholder="Paste LemonSqueezy key",
            key=f"input_{session_key}",
            help=f"For demo walkthroughs, enter {DEMO_PRO_KEY}.",
        )
        st.session_state[session_key] = entered

        status = verify_license(
            entered,
            instance_name=app_key,
            expected_product=product_name,
        )

        if status.is_pro:
            st.success(f"{status.message}")
            if status.mode == "demo":
                st.caption("Evaluation mode active. Live billing uses LemonSqueezy.")
        elif entered.strip():
            st.error(status.message)
        else:
            st.info(f"Free tier active. Demo key: `{DEMO_PRO_KEY}`")

        return status
