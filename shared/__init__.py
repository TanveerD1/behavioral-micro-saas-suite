"""Shared utilities for the micro-saas product suite."""

from .licensing import (
    DEMO_PRO_KEY,
    LicenseStatus,
    render_license_sidebar,
    sanitize_key,
    verify_license,
)

__all__ = [
    "DEMO_PRO_KEY",
    "LicenseStatus",
    "render_license_sidebar",
    "sanitize_key",
    "verify_license",
]
