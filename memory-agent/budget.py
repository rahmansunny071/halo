"""Check sponsor credit spend, keep a local spend ledger, and refuse jobs past a threshold.

Usage (from ``memory-agent/``):

    python budget.py status                 # provider, how checked, spent, credit, left
    python budget.py log nebius 1.25 --note "augmentation v1, 50 users"
    python budget.py guard modal --cost 12  # exit 1 if spent + cost > 98% of the credit
    python budget.py guard openai --cost 5 --purpose baseline   # also checks the purpose earmark

Providers with a usage API are queried live (Modal, OpenRouter, Firecrawl, Tavily). For the rest
there is no API a normal key can read, so their spend comes from the ledger that our own scripts
append to with ``log`` (or ``record()`` from Python). Keys are read from ``halo-private/.env`` and
never printed.

The ledger lives outside the repo (``~/.halo-budget/ledger.jsonl``, or ``$HALO_BUDGET_LEDGER``), so
spend records never end up in the public fork.

Every spend carries a purpose (`PURPOSES`). Earmarks keep comparison runs from eating credit that
critical work needs: `CAPS` limit what one purpose may spend at a provider, `RESERVES` hold back an
amount that only the named purposes may use, and `ALLOWED` restricts a provider to some purposes.
Ledger rows written before purposes existed count as "other".
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
LEDGER = Path(os.environ.get("HALO_BUDGET_LEDGER", Path.home() / ".halo-budget" / "ledger.jsonl"))
THRESHOLD = float(os.environ.get("HALO_BUDGET_THRESHOLD", "0.9"))
# Providers with no hard cap in their own console get a stricter guard: ours is the only protection.
STRICT_THRESHOLD = float(os.environ.get("HALO_BUDGET_STRICT_THRESHOLD", "0.8"))


@dataclass(frozen=True)
class Provider:
    name: str
    credit: float
    unit: str  # "$" or "credits"
    how: str  # "api" or "ledger"
    note: str = ""
    # Hard spend limit set in the provider's own console (Dec 3). None = same as the credit.
    console_limit: float | None = None
    # False where the console offers no hard cap: the guard is then stricter (STRICT_THRESHOLD).
    console_cap: bool = True
    # This provider's own guard threshold, where the user set one; None = the defaults above.
    guard_threshold: float | None = None

    @property
    def threshold(self) -> float:
        if self.guard_threshold is not None:
            return self.guard_threshold
        return THRESHOLD if self.console_cap else STRICT_THRESHOLD


# Credit amounts are config, as received (see halo-private issue #3): update when a grant lands.
PROVIDERS: dict[str, Provider] = {
    p.name: p
    for p in [
        # $30 + the $200 grant (landed Dec 4: $229 left after $0.44 spent). Spend is this month's
        # metered cost, which covers the whole competition. Console spend limit $229 (Dec 4).
        # Guard at 98% (225.40), below the console limit (user, Dec 5).
        Provider(
            "modal", 230, "$", "api", "$30 + $200 grant", console_limit=229, guard_threshold=0.98
        ),
        Provider("openrouter", 15, "$", "api", "GET /api/v1/credits"),
        Provider("firecrawl", 11_400, "credits", "api", "GET /v1/team/credit-usage"),
        # 50,000 per the Tavily dashboard (Sajjadur, Dec 4); pay-as-you-go is off, so no overage.
        Provider("tavily", 50_000, "credits", "api", "GET /usage; pay-as-you-go off"),
        Provider("hf", 150, "$", "ledger", "no billing API, no console cap", console_cap=False),
        # Guard at 100%: the user wants no Nebius margin left (Dec 6, 11:21 PM PT) and the console
        # has a hard limit, so a miss stops the calls instead of overspending.
        Provider("nebius", 100, "$", "ledger", "no balance API for API keys", guard_threshold=1.0),
        Provider("openai", 100, "$", "ledger", "no console cap", console_cap=False),
        # The $100/month console limit is not what pauses the API: an "included API usage" allowance
        # (~$30: the 80% email at $25, the pause at ~$30.05 ledger) paused it until Jan 1, 2027
        # (Dec 7, 8:28 PM PT). Guard 0: refuse every Mistral job until then.
        Provider("mistral", 31.25, "$", "ledger", "PAUSED until Jan 1 2027 (included usage used up)",
                 guard_threshold=0.0),
        Provider("meta", 100, "$", "ledger", "no balance API"),
        # One $100 pool shared by Model APIs and sandboxes (Sajjadur, Dec 4): log both here.
        Provider("baseten", 100, "$", "ledger", "APIs + sandboxes; no balance API for API keys"),
        Provider("whitecircle", 500, "$", "ledger", "no balance API"),
        Provider("nvidia", 100, "$", "ledger", "not claimed yet", console_cap=False),
    ]
}


PURPOSES = ("data", "teacher", "training", "baseline", "final-eval", "judge", "serving", "other")
# (provider, purpose) -> most that purpose may spend, in the provider's unit.
CAPS: dict[tuple[str, str], float] = {
    ("nebius", "baseline"): 10,  # data generation and teacher trajectories get first claim
    ("openai", "baseline"): 60,  # GPT baselines; 20 -> 25 Dec 5 (Luna), -> 60 Dec 7 (user: Luna + gpt-5-mini re-score)
    # Demo hosting of the trained model: at most $45 in all, so $40+ stays for backup teacher work;
    # the guard refuses at 90% of it (Dec 5).
    ("baseten", "serving"): 0.9 * 45,
    # The demo's HF Inference Endpoint: a $3 test cap (user, Dec 7), refused at 80% of it since HF
    # has no console cap. It goes up for the live demo only with the user's OK (HF_SERVING_CAP).
    ("hf", "serving"): 0.8 * float(os.environ.get("HF_SERVING_CAP", "3")),
}
# provider -> (amount, purposes that may use it): kept out of reach of every other purpose.
RESERVES: dict[str, tuple[float, frozenset[str]]] = {
    "openai": (10, frozenset({"final-eval", "judge"})),  # judging moved to OpenRouter; 50 -> 10 Dec 7 (user)
}
# provider -> the only purposes it may be spent on.
ALLOWED: dict[str, frozenset[str]] = {
    # eval only for the trained model; serving is the demo endpoint, under its own cap
    "hf": frozenset({"training", "final-eval", "serving"}),
}


def load_env(path: Path = ENV_FILE) -> dict[str, str]:
    env: dict[str, str] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return {k: v for k, v in {**env, **os.environ}.items() if v}


def _get_json(url: str, key: str) -> dict:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=20) as r:  # noqa: S310 (fixed https URLs)
        return json.load(r)


def live_spend(name: str, env: dict[str, str]) -> tuple[float | None, str]:
    """Return (spent, detail) from the provider's API, or (None, reason)."""
    try:
        if name == "modal":
            out = subprocess.run(
                ["modal", "billing", "summary", "--json"],
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
            ).stdout
            s = json.loads(out)
            credits = -float(s.get("adjustments", {}).get("credits", 0))
            return float(
                s["metered_cost"]
            ), f"billed ${float(s['billed_cost']):.2f}, credits applied ${credits:.2f}"
        if name == "openrouter":
            key = env.get("OPENROUTER_API_KEY")
            if not key:
                return None, "OPENROUTER_API_KEY not set"
            d = _get_json("https://openrouter.ai/api/v1/credits", key)["data"]
            k = _get_json("https://openrouter.ai/api/v1/key", key)["data"]
            return float(d["total_usage"]), (
                f"account balance ${float(d['total_credits']):.2f}; key limit {k.get('limit')}, "
                f"key left {k.get('limit_remaining')}"
            )
        if name == "firecrawl":
            key = env.get("FIRECRAWL_API_KEY")
            if not key:
                return None, "FIRECRAWL_API_KEY not set"
            d = _get_json("https://api.firecrawl.dev/v1/team/credit-usage", key)["data"]
            left = float(d["remaining_credits"])
            # The account can hold more than the grant (free tier); count spend from the grant.
            return max(0.0, PROVIDERS["firecrawl"].credit - left), f"{left:,.0f} left per Firecrawl"
        if name == "tavily":
            key = env.get("TAVILY_API_KEY")
            if not key:
                return None, "TAVILY_API_KEY not set"
            a = _get_json("https://api.tavily.com/usage", key)["account"]
            used = float(a.get("plan_usage") or 0) + float(a.get("paygo_usage") or 0)
            return used, (
                f"plan {a.get('current_plan')}, plan limit {a.get('plan_limit')}, "
                f"pay-as-you-go limit {a.get('paygo_limit')}"
            )
    except (urllib.error.URLError, subprocess.SubprocessError, KeyError, ValueError, OSError) as e:
        return None, f"live check failed: {type(e).__name__}"
    return None, "no live check"


def ledger_spend(name: str, purpose: str | None = None) -> float:
    """Ledger total for a provider, or for one purpose at it."""
    if not LEDGER.exists():
        return 0.0
    total = 0.0
    for line in LEDGER.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            if row["provider"] == name and purpose in (None, row.get("purpose", "other")):
                total += float(row["amount"])
    return total


def record(provider: str, amount: float, note: str = "", purpose: str = "other") -> None:
    """Append a spend to the ledger. Call this from any script that spends a sponsor credit."""
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}; one of {sorted(PROVIDERS)}")
    if purpose not in PURPOSES:
        raise ValueError(f"unknown purpose {purpose!r}; one of {PURPOSES}")
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "provider": provider,
        "amount": amount,
        "purpose": purpose,
        "note": note,
    }
    with LEDGER.open("a") as f:
        f.write(json.dumps(row) + "\n")


def reconcile(name: str, left: float, note: str = "") -> float:
    """Set a ledger provider's spend to what its console shows: `left` of its credit remains.
    Appends one correcting row (purpose "other") and returns its amount (negative = the ledger
    had over-counted). Per-call estimates drift from the bill (cached input billed at full price,
    old prices), so plans should cite a console figure checked this way."""
    p = PROVIDERS[name]
    if p.how != "ledger":
        raise ValueError(f"{name} is read live from its API; nothing to reconcile")
    delta = (p.credit - left) - ledger_spend(name)
    record(name, delta, f"reconcile to console: {left:g} {p.unit} left of {p.credit:g}. {note}".strip())
    return delta


def spent(name: str, env: dict[str, str]) -> tuple[float, str, str]:
    """Return (spent, source, detail): live where possible, else (or on failure) the ledger."""
    p = PROVIDERS[name]
    if p.how == "api":
        value, detail = live_spend(name, env)
        if value is not None:
            return value, "api", detail
        return ledger_spend(name), "ledger (fallback)", detail
    return ledger_spend(name), "ledger", p.note


def headroom(name: str, purpose: str, used: float) -> tuple[float, str]:
    """What `purpose` may still spend at a provider whose total spend is `used`, and the binding
    limit: the threshold, less any reserve held for other purposes, and the purpose's own cap."""
    if purpose not in PURPOSES:
        raise ValueError(f"unknown purpose {purpose!r}; one of {PURPOSES}")
    p = PROVIDERS[name]
    if name in ALLOWED and purpose not in ALLOWED[name]:
        return 0.0, f"{name} is earmarked for {', '.join(sorted(ALLOWED[name]))} only"
    room = p.credit * p.threshold - used
    why = f"{p.threshold:.0%} of {p.credit:g} {p.unit}"
    if name in RESERVES and purpose not in RESERVES[name][1]:
        amount, owners = RESERVES[name]
        room -= amount
        why += f", less {amount:g} reserved for {', '.join(sorted(owners))}"
    if (name, purpose) in CAPS:
        cap_room = CAPS[name, purpose] - ledger_spend(name, purpose)
        if cap_room < room:
            room, why = cap_room, f"{purpose} cap of {CAPS[name, purpose]:g} {p.unit}"
    return room, why


def guard(name: str, cost: float, env: dict[str, str], purpose: str = "other") -> bool:
    used, source, _ = spent(name, env)
    room, why = headroom(name, purpose, used)
    ok = cost <= room
    verb = "OK" if ok else "REFUSED"
    print(
        f"{verb}: {name} {purpose} job {cost:.2f} {'<=' if ok else '>'} {max(room, 0):.2f} left "
        f"(spent {used:.2f} from {source}; limit: {why})"
    )
    return ok


class BudgetExceeded(RuntimeError):
    pass


# API hosts by provider, for metering model calls. Local hosts (vLLM) cost no sponsor credit.
PROVIDER_HOSTS = {
    "api.openai.com": "openai",
    "openrouter.ai": "openrouter",
    "nebius": "nebius",
    "api.mistral.ai": "mistral",
    "api.llama.com": "meta",
    "api.meta.ai": "meta",  # Meta Model API (Muse); the key 401s on api.llama.com
    "baseten.co": "baseten",
}
LOCAL_HOSTS = ("localhost", "127.0.0.1", "0.0.0.0", "[::1]")


def provider_for_url(base_url: str | None) -> str | None:
    """The sponsor a base URL bills, None for a local server; raises for an unknown remote host."""
    if not base_url:
        return "openai"  # the OpenAI client's default endpoint
    host = urllib.parse.urlparse(base_url).hostname or ""
    if host in LOCAL_HOSTS or host.endswith(".local"):
        return None
    for needle, name in PROVIDER_HOSTS.items():
        if needle in host:
            return name
    raise BudgetExceeded(f"unknown API host {host!r}: name its provider with --budget-provider")


class SpendMeter:
    """Guards each model call and logs its cost: call `check()` before and `add()` after."""

    def __init__(
        self,
        provider: str,
        price_in: float,
        price_out: float,
        env: dict[str, str] | None = None,
        purpose: str = "other",
        run_cap: float | None = None,
    ) -> None:
        if provider not in PROVIDERS:
            raise ValueError(f"unknown provider {provider!r}")
        self.provider = PROVIDERS[provider]
        self.purpose = purpose
        self.run_cap = run_cap  # the most this one run may spend, on top of the provider limits
        self.run_spent = 0.0
        self.price_in = price_in  # $ per 1M prompt tokens
        self.price_out = price_out  # $ per 1M completion tokens
        self.spent, self.source, _ = spent(provider, env if env is not None else load_env())
        self.room, self.why = headroom(provider, purpose, self.spent)
        self._lock = threading.Lock()  # eval runs episodes on threads
        self.check()

    def check(self) -> None:
        if self.run_cap is not None and self.run_spent >= self.run_cap:
            raise BudgetExceeded(
                f"{self.provider.name} {self.purpose}: this run reached its cap of "
                f"{self.run_cap:.2f} ({self.run_spent:.2f} spent); stopping before the next call"
            )
        if self.room <= 0:
            raise BudgetExceeded(
                f"{self.provider.name} {self.purpose}: no room left under the {self.why} "
                f"(provider spent {self.spent:.2f}); stopping before the next call"
            )

    def add(self, prompt_tokens: int | None, completion_tokens: int | None) -> float:
        cost = (
            (prompt_tokens or 0) * self.price_in + (completion_tokens or 0) * self.price_out
        ) / 1e6
        if cost:
            self.add_cost(cost)
        return cost

    def add_cost(self, cost: float) -> float:
        """Log a charge the provider reported itself (OpenRouter's `usage.cost`)."""
        if cost:
            with self._lock:
                record(self.provider.name, cost, "model call", self.purpose)
                self.run_spent += cost
                self.spent += cost
                self.room -= cost
        return cost


def status(env: dict[str, str]) -> None:
    rows = []
    for name, p in PROVIDERS.items():
        used, source, detail = spent(name, env)
        left = p.credit - used
        credit = f"{p.credit:,.0f} {p.unit}"
        cap = (p.credit if p.console_limit is None else p.console_limit) if p.console_cap else None
        cap_s = "none" if cap is None else f"{cap:,.0f}"
        row = (
            name,
            source,
            f"{used:,.2f}",
            credit,
            cap_s,
            f"{p.threshold:.0%}",
            f"{left:,.2f}",
            detail,
        )
        rows.append(row)
    head = ("provider", "spent from", "spent", "credit", "console limit", "guard", "left", "detail")
    widths = [max(len(str(r[i])) for r in [head, *rows]) for i in range(len(head))]
    for r in [head, *rows]:
        print("  ".join(str(c).ljust(w) for c, w in zip(r, widths, strict=True)))
    print(
        "\ncredit and console limit are config in budget.py; left = credit - spent"
        " (spent: live API where marked, else the ledger)"
    )
    print(f"ledger: {LEDGER}")
    print("\nearmarks (purpose: spent / limit)")
    for (name, purpose), cap in CAPS.items():
        print(f"  {name:<10} {purpose:<11} {ledger_spend(name, purpose):8.2f} / cap {cap:g}")
    for name, (amount, owners) in RESERVES.items():
        print(f"  {name:<10} reserve     {amount:g} held for {', '.join(sorted(owners))}")
    for name, owners in ALLOWED.items():
        print(f"  {name:<10} only for    {', '.join(sorted(owners))}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    lg = sub.add_parser("log", help="append a spend to the ledger")
    lg.add_argument("provider", choices=sorted(PROVIDERS))
    lg.add_argument("amount", type=float)
    lg.add_argument("--note", default="")
    lg.add_argument("--purpose", choices=PURPOSES, default="other")
    rc = sub.add_parser("reconcile", help="set a ledger provider's spend to its console figure")
    rc.add_argument("provider", choices=sorted(PROVIDERS))
    rc.add_argument("--left", type=float, required=True, help="what the console shows as left")
    rc.add_argument("--note", default="")
    gd = sub.add_parser("guard", help="exit 1 if this job would pass the threshold")
    gd.add_argument("provider", choices=sorted(PROVIDERS))
    gd.add_argument("--cost", type=float, required=True, help="estimated cost of the job")
    gd.add_argument("--purpose", choices=PURPOSES, default="other")
    a = ap.parse_args(argv)
    env = load_env()
    if a.cmd == "status":
        status(env)
    elif a.cmd == "reconcile":
        delta = reconcile(a.provider, a.left, a.note)
        print(f"{a.provider}: logged {delta:+.2f}; ledger now {ledger_spend(a.provider):.2f} spent")
    elif a.cmd == "log":
        record(a.provider, a.amount, a.note, a.purpose)
        print(f"logged {a.amount:g} to {a.provider} ({a.purpose})")
    else:
        return 0 if guard(a.provider, a.cost, env, a.purpose) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
