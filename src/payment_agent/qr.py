"""QR rendering for ERC-681 payment-request URIs."""

from __future__ import annotations

from typing import Any


def uri_to_qr_image(uri: str) -> Any:
    """Return a PIL image encoding ``uri``. The URI is an unsigned request, never a transaction."""
    import qrcode

    return qrcode.make(uri, box_size=8, border=2).get_image()
