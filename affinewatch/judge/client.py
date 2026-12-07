"""Chat calls to an OpenAI-compatible endpoint with strict JSON output, retries, timeouts and a hard daily cap.

The endpoint, key and models come from the config file (``affinewatch.settings``). OpenRouter gets a few extras it
understands (provider routing, usage accounting, reasoning effort, the public price list); any other endpoint gets
the plain OpenAI request.

The API key is kept only in memory: never printed, logged, cached or written to a derived file. Every message that
could carry it passes through ``redact``.

The cap is hard: before each call the worst-case cost (prompt estimate plus ``max_tokens`` at the model's output
price) is reserved; the call waits while other calls' reservations are in flight and is refused when even alone it
would cross the cap. After the call the reservation is replaced by the cost the endpoint reports (``usage.cost``,
else OpenRouter's ``GET /generation``, else tokens x price). Prices come from OpenRouter's public model list; for a
model not on it, from ``llm.price_*_per_mtok`` in the config, else ``PRICE_MAX`` (deliberately high, so the cap
holds while spend is over-counted). Each settled call is appended to ``state/judge/ledger.jsonl`` straight away, so
a crashed run still counts toward the day.
"""

from __future__ import annotations

import datetime as dt
import json
import random
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import orjson
from pydantic import BaseModel, ValidationError

from .. import config

OPENROUTER_API = "https://openrouter.ai/api/v1"
KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{20,}")  # anything shaped like a common API key, for redaction
TIMEOUT_S = 600  # thinking models can take minutes on a hard problem
MAX_ATTEMPTS = 4
RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529})
CHARS_PER_TOKEN = 3.0  # conservative prompt-size estimate for the reservation
RESERVE_FACTOR = 1.5  # reservation headroom over list price; providers are also capped at this (provider.max_price)

KEYS_SEEN: set[str] = set()  # every key value loaded in this process, for redaction


class NoKey(RuntimeError):
    pass


class BudgetExhausted(RuntimeError):
    """The next call would cross the daily cap."""


class CallFailed(RuntimeError):
    def __init__(self, msg: str, cost_usd: float = 0.0, cost_source: str = "none") -> None:
        super().__init__(msg)
        self.cost_usd = cost_usd  # spent on the failed attempts (an empty reply is still billed)
        self.cost_source = cost_source


def redact(text: str) -> str:
    """Remove every key value (and anything shaped like one) from a message."""
    for k in KEYS_SEEN:
        text = text.replace(k, "***")
    return KEY_RE.sub("***", text)


def remember_key(key: str) -> str:
    """Register a key for redaction and return it."""
    key = key.strip()
    if not key:
        raise NoKey("llm.api_key is empty in the config file")
    KEYS_SEEN.add(key)
    return key


def utc_day(t: float | None = None) -> str:
    return dt.datetime.fromtimestamp(time.time() if t is None else t, dt.timezone.utc).strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------------------------------------
# Prices


class Price(BaseModel):
    prompt: float  # USD per token
    completion: float


PRICE_MAX = Price(prompt=10e-6, completion=40e-6)  # for a model we know nothing about: reserve generously


def configured_price(prompt_per_mtok: float | None, completion_per_mtok: float | None) -> Price | None:
    """The price set in the config (USD per million tokens), or None when either half is unset."""
    if prompt_per_mtok is None or completion_per_mtok is None:
        return None
    return Price(prompt=prompt_per_mtok * 1e-6, completion=completion_per_mtok * 1e-6)


def endpoint_price(cache_dir: Path, model: str, tag: str, fetch: Callable[[str], bytes] | None = None,
                   max_age_s: int = 86400) -> Price | None:
    """List price of one provider endpoint (``GET /api/v1/models/<id>/endpoints``), cached for a day."""
    f = cache_dir / f"endpoints_{model.replace('/', '_')}.json"
    try:
        if f.exists() and time.time() - f.stat().st_mtime < max_age_s:
            raw = f.read_bytes()
        else:
            raw = (fetch or _get_public)(f"{OPENROUTER_API}/models/{model}/endpoints")
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(raw)
        for e in (orjson.loads(raw).get("data") or {}).get("endpoints") or []:
            if e.get("tag") == tag:
                p = e.get("pricing") or {}
                return Price(prompt=float(p["prompt"]), completion=float(p["completion"]))
    except (OSError, ValueError, KeyError, TypeError, urllib.error.URLError) as exc:
        print(f"judge: endpoint price of {model} ({tag}) unavailable ({redact(str(exc))[:120]})")
    return None


def load_prices(cache_file: Path, fetch: Callable[[str], bytes] | None = None, max_age_s: int = 86400) -> dict[str, Price]:
    """Current list prices from OpenRouter's ``GET /api/v1/models`` (public, no key), cached for a day. Empty when it
    cannot be read; models not in it use the configured price or ``PRICE_MAX``."""
    try:
        if cache_file.exists() and time.time() - cache_file.stat().st_mtime < max_age_s:
            raw = cache_file.read_bytes()
        else:
            raw = (fetch or _get_public)(f"{OPENROUTER_API}/models")
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_bytes(raw)
        out: dict[str, Price] = {}
        for m in orjson.loads(raw).get("data", []):
            p = m.get("pricing") or {}
            try:
                out[m["id"]] = Price(prompt=float(p["prompt"]), completion=float(p["completion"]))
            except (KeyError, TypeError, ValueError):
                continue
        return out
    except (OSError, ValueError, urllib.error.URLError) as exc:
        print(f"judge: price list unavailable ({redact(str(exc))}); using the configured price")
        return {}


def _get_public(url: str) -> bytes:
    req = urllib.request.Request(url, headers=dict(config.HTTP_HEADERS))
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


# ---------------------------------------------------------------------------------------------------------
# Budget


class LedgerLine(BaseModel):
    at: int
    day: str
    model: str
    cost_usd: float
    cost_source: str  # "usage" / "generation" / "estimate"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    task: str = ""
    ok: bool = True


class Budget:
    """A hard daily cap shared by the worker threads."""

    def __init__(self, cap_usd: float, ledger: Path | None = None, day: str | None = None) -> None:
        self.cap = float(cap_usd)
        self.ledger = ledger
        self.day = day or utc_day()
        self.spent_before = self._spent_today()
        self.spent = 0.0  # this run, settled
        self.reserved = 0.0  # in flight
        self.in_flight = 0
        self.exhausted = False
        self.by_model: dict[str, float] = {}
        self._cv = threading.Condition()

    def _spent_today(self) -> float:
        if self.ledger is None or not self.ledger.exists():
            return 0.0
        total = 0.0
        for line in self.ledger.read_text(encoding="utf-8").splitlines():
            try:
                x = LedgerLine.model_validate_json(line)
            except ValidationError:
                continue
            if x.day == self.day:
                total += x.cost_usd
        return total

    @property
    def today(self) -> float:
        return self.spent_before + self.spent

    def reserve(self, amount: float) -> None:
        with self._cv:
            while True:
                if self.exhausted:
                    raise BudgetExhausted("daily cap reached")
                if self.today + self.reserved + amount <= self.cap:
                    self.reserved += amount
                    self.in_flight += 1
                    return
                if self.in_flight == 0:  # alone it would still cross the cap
                    self.exhausted = True
                    self._cv.notify_all()
                    raise BudgetExhausted(f"daily cap ${self.cap:.2f} reached (spent ${self.today:.4f} today)")
                self._cv.wait()

    def settle(self, reserved: float, line: LedgerLine, write: bool = True) -> None:
        """Replace a reservation by the real cost. ``write=False`` leaves the ledger line to a later ``record``
        (the classifier batches its many tiny calls into one line)."""
        with self._cv:
            self.reserved -= reserved
            self.in_flight -= 1
            self.spent += line.cost_usd
            self.by_model[line.model] = self.by_model.get(line.model, 0.0) + line.cost_usd
            if write:
                self.record(line)
            self._cv.notify_all()

    def record(self, line: LedgerLine) -> None:
        """Append a ledger line for spend already counted."""
        if self.ledger is not None:
            self.ledger.parent.mkdir(parents=True, exist_ok=True)
            with open(self.ledger, "a", encoding="utf-8") as f:
                f.write(line.model_dump_json() + "\n")


# ---------------------------------------------------------------------------------------------------------
# Calls


class Reply(BaseModel):
    content: str
    model: str
    cost_usd: float
    cost_source: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    generation_id: str | None = None


class Transport:
    """POST/GET with the key against ``base_url``. Replaced by a fake in tests."""

    def __init__(self, key: str, base_url: str = OPENROUTER_API) -> None:
        self._key = remember_key(key)
        self.base_url = base_url.rstrip("/")
        self.openrouter = "openrouter.ai" in self.base_url

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json",
                "User-Agent": config.USER_AGENT, "X-Title": "affine-watch"}

    def post(self, path: str, body: dict, timeout: float) -> tuple[int, bytes]:
        req = urllib.request.Request(f"{self.base_url}{path}", data=orjson.dumps(body), headers=self._headers(),
                                     method="POST")
        return self._send(req, timeout)

    def get(self, path: str, timeout: float) -> tuple[int, bytes]:
        return self._send(urllib.request.Request(f"{self.base_url}{path}", headers=self._headers()), timeout)

    @staticmethod
    def _send(req: urllib.request.Request, timeout: float) -> tuple[int, bytes]:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read() or b""


def strict_schema(model: type[BaseModel]) -> dict:
    """The model's JSON schema with references inlined and titles dropped (what strict structured output wants)."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def walk(x: Any) -> Any:
        if isinstance(x, dict):
            if "$ref" in x:
                return walk(defs[x["$ref"].rsplit("/", 1)[-1]])
            return {k: walk(v) for k, v in x.items() if k not in ("title", "default")}
        if isinstance(x, list):
            return [walk(v) for v in x]
        return x

    return walk(schema)


def parse_json_object(text: str) -> dict:
    """The JSON object in a reply: the whole text, or the outermost {...} (tolerates code fences and preambles)."""
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", t)
    try:
        v = json.loads(t)
    except ValueError:
        i, j = t.find("{"), t.rfind("}")
        if i < 0 or j <= i:
            raise ValueError("no JSON object in the reply") from None
        v = json.loads(t[i:j + 1])
    if not isinstance(v, dict):
        raise ValueError("the reply is not a JSON object")
    return v


SOFT_DEFAULTS: dict[str, Any] = {"confidence": "low", "my_answer": "", "evidence": [], "notes": ""}


def fill_soft_fields(out: type[BaseModel], d: dict) -> dict:
    """Some endpoints drop a field the schema requires. Fill only fields that carry no ruling (confidence, own
    answer, an empty evidence list); a missing verdict, reason or agreement still fails validation."""
    for k, v in SOFT_DEFAULTS.items():
        if k in out.model_fields and k not in d:
            d[k] = v
    return d


def last_json_object(text: str) -> str | None:
    """The last complete JSON object in a text (reasoning may hold LaTeX braces before it)."""
    end = text.rfind("}")
    if end < 0:
        return None
    for start in [m.start() for m in re.finditer(r'\{\s*"', text[: end + 1])][::-1]:
        try:
            if isinstance(json.loads(text[start: end + 1]), dict):
                return text[start: end + 1]
        except ValueError:
            continue
    return None


def shape_hint(out: type[BaseModel]) -> str:
    """The reply's JSON shape in words, for endpoints that do not enforce the schema."""
    sch = strict_schema(out)
    parts = []
    for k, v in sch.get("properties", {}).items():
        if "enum" in v:
            parts.append(f'"{k}": one of {", ".join(json.dumps(e) for e in v["enum"])}')
        elif v.get("type") == "array":
            item = v.get("items", {}).get("properties", {})
            parts.append(f'"{k}": a list of objects with keys {", ".join(item)}')
        else:
            parts.append(f'"{k}": {v.get("type", "string")}')
    return "Reply with only a JSON object with exactly these keys: " + "; ".join(parts) + "."


class Client:
    def __init__(self, transport: Transport, budget: Budget, prices: dict[str, Price], *,
                 reasoning_effort: str | None = "medium", sleep: Callable[[float], None] = time.sleep,
                 timeout_s: float = TIMEOUT_S, generation_wait_s: float = 1.5,
                 pins: dict[str, str] | None = None, default_price: Price | None = None) -> None:
        self.t = transport
        self.openrouter = bool(getattr(transport, "openrouter", True))  # OpenRouter's extras in the request
        self.budget = budget
        self.prices = prices
        self.effort = reasoning_effort
        self.sleep = sleep
        self.timeout = timeout_s
        self.generation_wait_s = generation_wait_s
        self.pins = dict(pins or {})  # model -> the one provider endpoint tag to use (prices must be that endpoint's)
        self.default_price = default_price  # for models without a listed price (config llm.price_*_per_mtok)
        self.calls = 0
        self.failed = 0
        self._lock = threading.Lock()

    def price(self, model: str) -> Price:
        return self.prices.get(model) or self.default_price or PRICE_MAX

    def reservation(self, model: str, prompt_chars: int, max_tokens: int) -> float:
        p = self.price(model)
        return RESERVE_FACTOR * (prompt_chars / CHARS_PER_TOKEN * p.prompt + max_tokens * p.completion)

    def ask(self, model: str, system: str, user: str, out: type[BaseModel], *, max_tokens: int, task: str = "",
            strict: bool = True, effort: str | None = "default", pinned: bool = True) -> tuple[BaseModel, Reply]:
        """One call validated against ``out``; one more call if the reply does not fit the schema. The JSON shape is
        also stated in the prompt, since some endpoints accept a schema without enforcing it. ``strict=False`` sends
        no schema at all (for models whose endpoints reject one)."""
        last: Exception | None = None
        for attempt in range(2):
            msgs = [{"role": "system", "content": system}, {"role": "user", "content": f"{user}\n\n{shape_hint(out)}"}]
            if attempt and last is not None:
                msgs.append({"role": "user", "content": "Your previous reply was not valid JSON for the schema "
                             f"({str(last)[:200]}). Reply with only the JSON object."})
            reply = self.chat(model, msgs, out, max_tokens=max_tokens, task=task, strict=strict, effort=effort,
                              pinned=pinned)
            try:
                return out.model_validate(fill_soft_fields(out, parse_json_object(reply.content))), reply
            except (ValueError, ValidationError) as exc:
                last = exc
        with self._lock:
            self.failed += 1
        raise CallFailed(f"{model}: reply did not fit the schema: {redact(str(last))[:300]}")

    def chat(self, model: str, messages: list[dict], out: type[BaseModel], *, max_tokens: int, task: str = "",
             strict: bool = True, effort: str | None = "default", pinned: bool = True) -> Reply:
        """``effort``: "default" = the client's setting; None = reasoning off (short outputs such as labels).
        ``pinned``: use the model's pinned endpoint, if it has one."""
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.2,
        }
        if self.openrouter:  # OpenRouter's routing and usage accounting; other endpoints get the plain request
            body["provider"] = self._provider(model, strict, pinned)
            body["usage"] = {"include": True}
        if strict:
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": out.__name__, "strict": True, "schema": strict_schema(out)}}
        eff = self.effort if effort == "default" else effort
        if not self.openrouter:
            pass  # reasoning controls differ between servers: the model's default
        elif eff:  # not excluded: some endpoints put the final JSON in the reasoning field and leave content empty
            body["reasoning"] = {"effort": eff}
        elif effort is None:
            body["reasoning"] = {"enabled": False}
        chars = sum(len(m["content"]) for m in messages)
        hold = self.reservation(model, chars, max_tokens)
        self.budget.reserve(hold)
        line = LedgerLine(at=int(time.time()), day=self.budget.day, model=model, cost_usd=0.0, cost_source="none",
                          task=task, ok=False)
        try:
            reply = self._post_with_retries(body)
            line = line.model_copy(update=dict(cost_usd=reply.cost_usd, cost_source=reply.cost_source,
                                               prompt_tokens=reply.prompt_tokens,
                                               completion_tokens=reply.completion_tokens, ok=True))
            with self._lock:
                self.calls += 1
            return reply
        except BaseException as exc:
            if isinstance(exc, CallFailed) and exc.cost_usd:
                line = line.model_copy(update=dict(cost_usd=exc.cost_usd, cost_source=exc.cost_source))
            with self._lock:
                self.failed += 1
            raise
        finally:
            self.budget.settle(hold, line)

    def _provider(self, model: str, strict: bool = True, pinned: bool = True) -> dict:
        """Only providers that honour the JSON schema, and none dearer than the reservation assumes."""
        if pinned and model in self.pins:  # one known endpoint, no silent fallback to another host or quantisation
            return {"order": [self.pins[model]], "allow_fallbacks": False}
        p = self.price(model)
        out: dict[str, Any] = {"require_parameters": strict}
        if model in self.prices:
            out["max_price"] = {"prompt": round(p.prompt * 1e6 * RESERVE_FACTOR, 6),
                                "completion": round(p.completion * 1e6 * RESERVE_FACTOR, 6)}
        return out

    def _post_with_retries(self, body: dict) -> Reply:
        model = body["model"]
        err = ""
        billed, src = 0.0, "none"  # cost of attempts that were billed but unusable (empty reply)
        empties = 0
        for attempt in range(MAX_ATTEMPTS):
            if attempt:
                self.sleep(min(60.0, 2.0 * 2 ** (attempt - 1)) * (0.75 + 0.5 * random.random()))
            try:
                status, raw = self.t.post("/chat/completions", body, self.timeout)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                err = f"network: {type(exc).__name__}: {exc}"
                continue
            if status in RETRY_STATUS:
                err = f"HTTP {status}: {raw[:300]!r}"
                continue
            if status != 200:
                raise CallFailed(redact(f"{model}: HTTP {status}: {raw[:300]!r}"), billed, src)
            try:
                data = orjson.loads(raw)
            except ValueError:
                err = "unreadable response body"
                continue
            if data.get("error"):
                code = (data["error"] or {}).get("code")
                err = f"error {code}: {str(data['error'].get('message', ''))[:300]}"
                if isinstance(code, int) and code not in RETRY_STATUS:
                    raise CallFailed(redact(f"{model}: {err}"), billed, src)
                continue
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            content = (msg.get("content") or "").strip()
            if not content:  # the answer sometimes ends up at the end of the reasoning field
                content = last_json_object(str(msg.get("reasoning") or "")) or ""
            cost, csrc = self._cost(data, model)
            if not content:  # billed; one more try, then give up (an empty reply usually repeats)
                err = f"empty reply (finish_reason {choice.get('finish_reason')})"
                billed, src = billed + cost, csrc
                empties += 1
                if empties >= 2:
                    break
                continue
            u = data.get("usage") or {}
            return Reply(content=content, model=data.get("model") or model, cost_usd=cost + billed, cost_source=csrc,
                         prompt_tokens=int(u.get("prompt_tokens") or 0),
                         completion_tokens=int(u.get("completion_tokens") or 0), generation_id=data.get("id"))
        raise CallFailed(redact(f"{model}: gave up after {MAX_ATTEMPTS} attempts: {err}"), billed, src)

    def _cost(self, data: dict, model: str) -> tuple[float, str]:
        u = data.get("usage") or {}
        if isinstance(u.get("cost"), (int, float)):
            return float(u["cost"]), "usage"
        gid = data.get("id") if self.openrouter else None
        if gid:
            for _ in range(3):
                self.sleep(self.generation_wait_s)
                try:
                    status, raw = self.t.get(f"/generation?id={gid}", 30)
                    if status == 200:
                        g = (orjson.loads(raw) or {}).get("data") or {}
                        if isinstance(g.get("total_cost"), (int, float)):
                            return float(g["total_cost"]), "generation"
                except (urllib.error.URLError, TimeoutError, OSError, ValueError):
                    pass
        p = self.price(model)
        return (int(u.get("prompt_tokens") or 0) * p.prompt + int(u.get("completion_tokens") or 0) * p.completion,
                "estimate")
