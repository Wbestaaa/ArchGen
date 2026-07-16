from pathlib import Path


def test_bootstrap_claims_only_no_api_readiness() -> None:
    root = Path(__file__).resolve().parents[2]
    script = (root / "scripts" / "bootstrap_environment.sh").read_text(encoding="utf-8")

    assert "ArchGen no-API environment is ready" in script
    assert "This does not claim formal-run readiness" in script
    assert "ArchGen environment is ready. No paid API request was made." not in script
