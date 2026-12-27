"""J6 provider budget — Qouta's quota cache + the #308 cooldown, read-only (G16 as input, O9).

``budget_class`` per provider:

* cooldown active (``{provider: until_epoch}`` in the cooldown file) ⇒ EXHAUSTED;
* ``five_hour.utilization`` / ``seven_day.utilization`` or Gemini bucket usage,
  whichever is higher, ≥ 1.0 ⇒ EXHAUSTED,
  ≥ ``constrained_at`` ⇒ CONSTRAINED, else OK.

O9 fail direction when the observation is **stale or missing** (``fetched_at``
older than ``max_age_seconds``, unreadable, or an ``error`` body):

* ``paid`` / ``overage`` credit ⇒ UNVERIFIED (fail closed: unobserved spend is refused);
* ``plan`` credit ⇒ CONSTRAINED with the stale ``observed_at`` kept, so the work is
  admitted and the receipt says the budget was not current (fail open *with receipt*).

A missing cooldown file means "no cooldown recorded"; an unreadable one is
treated like a stale observation.

For Codex, an absent current-account identity or a cache fingerprint mismatch
means there is no observation for this account and is always UNVERIFIED.
"""
from __future__ import annotations

import json
import os
import time
import base64
import binascii
import hashlib
import math
from typing import Optional

from agent_crew.cea.receipt import BudgetClass, ProviderBudget, ProviderBudgetState

DEFAULT_QUOTA_DIR = "/home/truhojun/alfred/quota"
PLAN, PAID, OVERAGE = "plan", "paid", "overage"


class QuotaBudgetProvider:
    def __init__(self, quota_dir: Optional[str] = None, *, cooldown_file: Optional[str] = None,
                 credit_class: Optional[dict] = None, max_age_seconds: float = 900.0,
                 constrained_at: float = 0.9, clock=time.time, env: Optional[dict] = None):
        e = os.environ if env is None else env
        self.quota_dir = quota_dir or (e.get("AGENT_CREW_CEA_QUOTA_CACHE_DIR") or "").strip() \
            or DEFAULT_QUOTA_DIR
        self.cooldown_file = cooldown_file or (e.get("AGENT_CREW_CEA_COOLDOWN_FILE") or "").strip() or None
        self.credit_class = dict(credit_class or {})
        self.max_age_seconds = max_age_seconds
        self.constrained_at = constrained_at
        self._clock = clock
        self.codex_auth_path = (e.get("AGENT_CREW_CEA_CODEX_AUTH_PATH") or "").strip() \
            or os.path.expanduser("~/.codex/auth.json")

    def _stale(self, provider: str, observed_at: Optional[float]) -> ProviderBudget:
        cls = self.credit_class.get(provider, PAID)     # unknown credit class = the costly one
        state = BudgetClass.CONSTRAINED if cls == PLAN else ProviderBudgetState.UNVERIFIED
        return ProviderBudget(provider=provider, state=state, observed_at=observed_at)

    def _codex_fingerprint(self) -> Optional[str]:
        """Read the current account identity without retaining credential material."""
        try:
            with open(self.codex_auth_path, "r", encoding="utf-8") as fh:
                auth = json.load(fh)
            tokens = auth["tokens"]
            account_id = tokens.get("account_id")
            id_token = tokens.get("id_token")
            claim_id = None
            if id_token is not None:
                payload = id_token.split(".")[1]
                payload += "=" * (-len(payload) % 4)
                claims = json.loads(base64.urlsafe_b64decode(payload))
                nested_claims = claims.get("https://api.openai.com/auth", {})
                if not isinstance(nested_claims, dict):
                    return None
                claim_id = (claims.get("chatgpt_account_id"),
                            nested_claims.get("chatgpt_account_id"))
            if not isinstance(account_id, str) or not account_id:
                return None
            if claim_id is not None and any(claim is not None and claim != account_id
                                            for claim in claim_id):
                return None
            return "sha256:" + hashlib.sha256(account_id.encode("utf-8")).hexdigest()[:16]
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, binascii.Error):
            return None

    def _cooldown_until(self, provider: str) -> Optional[float]:
        if not self.cooldown_file:
            return None
        if not os.path.exists(self.cooldown_file):
            return None
        with open(self.cooldown_file, "r", encoding="utf-8") as fh:
            doc = json.load(fh)
        if not isinstance(doc, dict):
            raise ValueError("cooldown file must contain a provider mapping")
        from agent_crew.role_mapping import is_gemini_family

        keys = (
            dict.fromkeys(("gemini", provider, str(provider or "").strip().lower()))
            if is_gemini_family(provider)
            else (provider,)
        )
        strictest: Optional[float] = None
        for key in keys:
            if not key:
                continue
            v = doc.get(key)
            if isinstance(v, dict):
                v = v.get("until")
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                val = float(v)
                if math.isnan(val):
                    raise ValueError(f"cooldown timestamp for {key!r} is NaN")
                if strictest is None or val > strictest:
                    strictest = val
        return strictest

    def active_cooldown_until(self, provider: str) -> Optional[float]:
        """Read the authoritative cooldown at dispatch time, without quota-cache lag.

        A malformed configured file cannot prove that a previous cooldown was
        cleared. Hold until the operator repairs or clears that file.
        """
        if not self.cooldown_file:
            return None
        try:
            until = self._cooldown_until(provider)
        except (OSError, ValueError, TypeError):
            return math.inf
        return until if until is not None and until > self._clock() else None

    def budget(self, provider: str) -> ProviderBudget:
        now = self._clock()
        try:
            until = self._cooldown_until(provider)
        except (OSError, ValueError, TypeError):
            return self._stale(provider, None)
        path = os.path.join(self.quota_dir, f"{provider}_monitor", "quota_cache.json")
        try:
            with open(path, "r", encoding="utf-8") as fh:
                cache = json.load(fh)
            observed = float(cache["fetched_at"])
        except (OSError, ValueError, KeyError, TypeError):
            return self._stale(provider, None)
        if until is not None and until > now:
            return ProviderBudget(provider=provider, state=BudgetClass.EXHAUSTED, observed_at=observed)
        if provider == "codex":
            fingerprint = self._codex_fingerprint()
            if not fingerprint or cache.get("account_fingerprint") != fingerprint:
                return ProviderBudget(provider=provider, state=ProviderBudgetState.UNVERIFIED,
                                      observed_at=observed)
        if cache.get("error") or now - observed > self.max_age_seconds:
            return self._stale(provider, observed)
        util = 0.0
        observed_utilization = False
        for window in ("five_hour", "seven_day"):
            w = cache.get(window) or {}
            if isinstance(w, dict) and isinstance(w.get("utilization"), (int, float)):
                observed_utilization = True
                util = max(util, float(w["utilization"]))
        buckets = cache.get("buckets")
        if isinstance(buckets, list):
            for bucket in buckets:
                if not isinstance(bucket, dict):
                    continue
                remaining = bucket.get("remainingFraction")
                if (isinstance(remaining, (int, float)) and not isinstance(remaining, bool)
                        and 0 <= remaining <= 1):
                    observed_utilization = True
                    util = max(util, 1 - remaining)
        if not observed_utilization:
            return self._stale(provider, observed)
        if util >= 1.0:
            state = BudgetClass.EXHAUSTED
        elif util >= self.constrained_at:
            state = BudgetClass.CONSTRAINED
        else:
            state = BudgetClass.OK
        return ProviderBudget(provider=provider, state=state, observed_at=observed)
