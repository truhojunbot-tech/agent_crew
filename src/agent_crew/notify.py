"""Server-side telegram notification helper (Issue #79).

Provides non-blocking, exception-safe notification functions for server lifecycle events.
"""
import os
import sys
from enum import Enum
from typing import Optional

import httpx


class DeliveryOutcome(Enum):
    CONFIRMED = "CONFIRMED"
    NOT_SENT = "NOT_SENT"
    AMBIGUOUS = "AMBIGUOUS"


def _post_telegram(message: str, chat_id: Optional[str] = None) -> httpx.Response | None:
    bot_token = os.getenv("TELEGRAM_BOT_TOKEN")
    resolved_chat_id = chat_id if chat_id is not None else os.getenv("TELEGRAM_CHAT_ID")
    if not bot_token or not resolved_chat_id:
        return None
    return httpx.post(
        f"https://api.telegram.org/bot{bot_token}/sendMessage",
        json={"chat_id": resolved_chat_id, "text": message},
        timeout=5,
    )


def conflict_telegram_outcome(message: str) -> DeliveryOutcome:
    """Only a failure before sending the request permits another attempt."""
    try:
        response = _post_telegram(message)
    except (httpx.ConnectError, httpx.InvalidURL, ConnectionRefusedError):
        return DeliveryOutcome.NOT_SENT
    except Exception:
        return DeliveryOutcome.AMBIGUOUS
    if response is None:
        return DeliveryOutcome.NOT_SENT
    try:
        if response.status_code == 200 and response.json().get("ok") is True:
            return DeliveryOutcome.CONFIRMED
    except (ValueError, AttributeError):
        pass
    return DeliveryOutcome.AMBIGUOUS


def notify_telegram(message: str, chat_id: Optional[str] = None) -> bool:
    """Send a message to Telegram via Bot API.

    Args:
        message: The message text to send.
        chat_id: Telegram chat ID. If None, reads from TELEGRAM_CHAT_ID env var.

    Returns:
        True if message was sent successfully (HTTP 200), False otherwise.
        Never raises exceptions.
    """
    try:
        response = _post_telegram(message, chat_id)
        return response is not None and response.status_code == 200
    except Exception:
        return False


def notify_console(message: str) -> bool:
    """Write a message to stderr as a fallback notification channel.

    Args:
        message: The message text to write.

    Returns:
        Always returns True.
    """
    try:
        print(message, file=sys.stderr)
    except Exception:
        pass
    return True
