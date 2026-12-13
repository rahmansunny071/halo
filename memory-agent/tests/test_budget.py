import json
from pathlib import Path

import pytest

import budget


@pytest.fixture
def ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(budget, "LEDGER", path)
    return path


def test_ledger_sums_per_provider(ledger: Path) -> None:
    budget.record("nebius", 1.5, "a")
    budget.record("nebius", 2.0, "b")
    budget.record("openai", 9.0)
    assert budget.ledger_spend("nebius") == pytest.approx(3.5)
    assert budget.ledger_spend("mistral") == 0.0


def test_unknown_provider_refused(ledger: Path) -> None:
    with pytest.raises(ValueError):
        budget.record("aws", 1.0)


def test_guard_refuses_past_threshold(ledger: Path) -> None:
    budget.record("meta", 85.0)  # credit 100, threshold 90% = 90
    assert budget.guard("meta", 4.0, {})
    assert not budget.guard("meta", 6.0, {})


def test_api_provider_falls_back_to_ledger(ledger: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(budget, "live_spend", lambda name, env: (None, "offline"))
    budget.record("openrouter", 2.0)
    used, source, _ = budget.spent("openrouter", {})
    assert used == 2.0 and source == "ledger (fallback)"


def test_env_parsing_skips_comments_and_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("# c\nA=1\nB=\nC='x'\n")
    for k in ("A", "B", "C"):
        monkeypatch.delenv(k, raising=False)
    env = budget.load_env(env_file)
    assert env["A"] == "1" and env["C"] == "x" and "B" not in env


def test_no_console_cap_guards_at_80_percent(ledger: Path) -> None:
    budget.record("openai", 75.0)  # credit 100, no console cap: guard at 80
    # final-eval may use the reserve, so only the threshold binds
    assert budget.guard("openai", 4.0, {}, "final-eval")
    assert not budget.guard("openai", 6.0, {}, "final-eval")
    assert budget.PROVIDERS["hf"].threshold == budget.STRICT_THRESHOLD


def test_modal_guards_at_98_percent_below_its_console_limit() -> None:
    modal = budget.PROVIDERS["modal"]
    assert modal.threshold == 0.98
    assert modal.console_limit is not None and modal.credit * modal.threshold < modal.console_limit
    room, why = budget.headroom("modal", "training", 200.0)
    assert abs(room - 25.4) < 1e-9 and why.startswith("98%")


def test_provider_for_url() -> None:
    assert budget.provider_for_url("http://localhost:8000/v1") is None
    assert budget.provider_for_url("https://api.openai.com/v1") == "openai"
    assert budget.provider_for_url("https://openrouter.ai/api/v1") == "openrouter"
    with pytest.raises(budget.BudgetExceeded):
        budget.provider_for_url("https://example.com/v1")


def test_meter_logs_cost_and_stops_at_guard(ledger: Path) -> None:
    budget.record("openai", 79.0)
    meter = budget.SpendMeter(
        "openai", price_in=1_000_000.0, price_out=0.0, env={}, purpose="final-eval"
    )
    assert meter.add(1, 0) == pytest.approx(1.0)  # 1 token at $1M per 1M tokens = $1
    assert budget.ledger_spend("openai") == pytest.approx(80.0)
    with pytest.raises(budget.BudgetExceeded):
        meter.check()


def test_eval_refuses_paid_endpoint_without_prices(ledger: Path) -> None:
    import eval as eval_cli

    with pytest.raises(SystemExit):
        eval_cli.main(["--model", "gpt-x", "--base-url", "https://api.openai.com/v1"])


def test_purpose_cap_limits_baselines_only(ledger: Path) -> None:
    budget.record("nebius", 9.5, purpose="baseline")
    assert not budget.guard("nebius", 1.0, {}, "baseline")  # cap 10
    assert budget.guard("nebius", 1.0, {}, "data")
    assert budget.ledger_spend("nebius", "baseline") == pytest.approx(9.5)
    assert budget.ledger_spend("nebius") == pytest.approx(9.5)


def test_reserve_kept_for_final_eval(ledger: Path) -> None:
    budget.record("openai", 65.0, purpose="other")  # threshold 80% of 100 = 80; 10 reserved
    assert not budget.guard("openai", 6.0, {}, "other")
    assert budget.guard("openai", 6.0, {}, "final-eval")


def test_provider_restricted_to_purposes(ledger: Path) -> None:
    assert not budget.guard("hf", 1.0, {}, "baseline")
    assert budget.guard("hf", 1.0, {}, "training")


def test_meter_stops_at_purpose_cap(ledger: Path) -> None:
    budget.record("openai", 59.99, purpose="baseline")
    meter = budget.SpendMeter("openai", 1e6, 0, env={}, purpose="baseline")
    meter.add(1, 0)  # $1, past the $60 baseline cap
    with pytest.raises(budget.BudgetExceeded):
        meter.check()
    rows = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert rows[-1]["purpose"] == "baseline"


def test_old_ledger_rows_count_as_other(ledger: Path) -> None:
    ledger.write_text(json.dumps({"provider": "nebius", "amount": 2.0, "note": ""}) + "\n")
    assert budget.ledger_spend("nebius", "other") == pytest.approx(2.0)
    assert budget.ledger_spend("nebius", "baseline") == 0.0


def test_eval_reports_finished_episodes_when_the_guard_stops_it(
    ledger: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import eval as eval_cli

    real = eval_cli.run_episode

    def run_episode(agent, episode, **kwargs):
        if episode.id == "fx-update":
            raise budget.BudgetExceeded("cap reached")
        return real(agent, episode, **kwargs)

    monkeypatch.setattr(eval_cli, "run_episode", run_episode)
    summary = eval_cli.main(["--model", "heuristic"])
    assert summary["episodes"] == 3


def test_eval_provider_preset_fills_endpoint_and_prices() -> None:
    import argparse

    import eval as eval_cli

    args = argparse.Namespace(
        provider="baseten",
        base_url="http://localhost:8000/v1",
        api_key_env=None,
        price_in=None,
        price_out=0.7,
    )
    eval_cli.apply_provider(args)
    assert budget.provider_for_url(args.base_url) == "baseten"
    assert args.api_key_env == "BASETEN_API_KEY"
    assert (args.price_in, args.price_out) == (0.10, 0.7)  # an explicit price wins
    for name, (url, *_rest) in eval_cli.PROVIDERS.items():
        assert budget.provider_for_url(url) == name


def test_meter_stops_at_the_runs_own_cap(ledger: Path) -> None:
    """--max-spend: one run stops at its own cap long before the provider's limit."""
    meter = budget.SpendMeter("nebius", 1e6, 0, env={}, purpose="teacher", run_cap=2.0)
    meter.add(1, 0)
    meter.check()  # $1 of $2
    meter.add(1, 0)
    with pytest.raises(budget.BudgetExceeded, match="this run reached its cap"):
        meter.check()
    assert budget.ledger_spend("nebius", "teacher") == pytest.approx(2.0)


def test_meta_model_api_bills_meta() -> None:
    assert budget.provider_for_url("https://api.meta.ai/v1") == "meta"


def test_reconcile_sets_ledger_to_console(ledger: Path) -> None:
    budget.record("meta", 22.76, purpose="baseline")
    delta = budget.reconcile("meta", left=84)
    assert round(delta, 2) == -6.76
    assert round(budget.ledger_spend("meta"), 2) == 16.0
    with pytest.raises(ValueError):
        budget.reconcile("modal", left=10)


def test_nebius_guards_at_full_credit() -> None:
    assert budget.PROVIDERS["nebius"].threshold == 1.0
