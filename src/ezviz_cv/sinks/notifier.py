"""Cooldown-aware Event Dispatcher: JSONL event log, Webhook, and Telegram alerts."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path

import httpx

from ezviz_cv.sinks.clip_saver import EventPayload

logger = logging.getLogger(__name__)


class EventDispatcher:
    """Deduplicates events with per-(stream, zone, type) cooldown and dispatches sinks."""

    def __init__(
        self,
        jsonl_path: Path | None = None,
        cooldown_sec: float = 15.0,
        webhook_url: str | None = None,
        telegram_token: str | None = None,
        telegram_chat_id: str | None = None,
    ) -> None:
        self.jsonl_path = Path(jsonl_path) if jsonl_path else None
        if self.jsonl_path:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self.cooldown_sec = cooldown_sec
        self.webhook_url = webhook_url or os.getenv("EZVIZ_WEBHOOK_URL") or None
        self.telegram_token = telegram_token or os.getenv("TELEGRAM_BOT_TOKEN") or None
        self.telegram_chat_id = telegram_chat_id or os.getenv("TELEGRAM_CHAT_ID") or None

        self._lock = threading.Lock()
        self._last_sent: dict[tuple[str, str, str], float] = {}
        self.sent_count = 0
        self.suppressed_count = 0

    def should_dispatch(self, stream_id: str, zone_name: str, event_type: str) -> bool:
        now = time.monotonic()
        key = (stream_id, zone_name, event_type)
        with self._lock:
            last = self._last_sent.get(key, -1e9)
            if (now - last) < self.cooldown_sec:
                self.suppressed_count += 1
                return False
            self._last_sent[key] = now
            self.sent_count += 1
            return True

    def dispatch(self, payload: EventPayload) -> bool:
        """Persist EventPayload to JSONL and fire optional async Webhook / Telegram alerts."""
        if self.jsonl_path is not None:
            with self._lock:
                with self.jsonl_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(payload.to_dict()) + "\n")

        if self.webhook_url:
            threading.Thread(
                target=self._send_webhook, args=(payload,), daemon=True
            ).start()

        if self.telegram_token and self.telegram_chat_id:
            threading.Thread(
                target=self._send_telegram, args=(payload,), daemon=True
            ).start()
        return True

    def _send_webhook(self, payload: EventPayload) -> None:
        assert self.webhook_url is not None
        try:
            httpx.post(self.webhook_url, json=payload.to_dict(), timeout=5.0)
        except Exception as exc:
            logger.warning("Webhook delivery failed: %s", exc)

    def _send_telegram(self, payload: EventPayload) -> None:
        assert self.telegram_token and self.telegram_chat_id
        caption = (
            f"[{payload.stream_id}] {payload.event_type.upper()} in '{payload.zone_name}'\n"
            f"Target: #{payload.track_id} ({payload.label}) | Dwell: {payload.dwell_sec:.1f}s\n"
            f"Time: {payload.timestamp_iso}"
        )
        kf = Path(payload.keyframe_path)
        try:
            if kf.exists():
                url = f"https://api.telegram.org/bot{self.telegram_token}/sendPhoto"
                with kf.open("rb") as fh:
                    httpx.post(
                        url,
                        data={"chat_id": self.telegram_chat_id, "caption": caption},
                        files={"photo": fh},
                        timeout=10.0,
                    )
            else:
                url = f"https://api.telegram.org/bot{self.telegram_token}/sendMessage"
                httpx.post(
                    url,
                    json={"chat_id": self.telegram_chat_id, "text": caption},
                    timeout=10.0,
                )
        except Exception as exc:
            logger.warning("Telegram alert delivery failed: %s", exc)
