"""Every LLM client has a request timeout, so a hung provider cannot hold an eval run for minutes."""
import pytest
from pydantic import ValidationError

from src.core.config import Settings
from src.evaluation.adversarial.red_team import AdversarialTester
from src.evaluation.judge.llm_judge import LLMJudge
from src.evaluation.runner import ModelRunner

# the openai SDK default is 600 seconds
SDK_DEFAULT = 600


@pytest.mark.parametrize("factory", [ModelRunner, LLMJudge, AdversarialTester])
def test_client_timeout_is_far_below_the_sdk_default(factory):
    timeout = factory().client.timeout
    assert 0 < timeout <= 120
    assert timeout != SDK_DEFAULT


@pytest.mark.parametrize("factory", [ModelRunner, LLMJudge, AdversarialTester])
def test_client_timeout_follows_the_setting(factory, monkeypatch):
    from src.core import config
    monkeypatch.setattr(config.get_settings(), "llm_timeout_seconds", 7.5, raising=False)
    # the modules hold the same cached settings object
    assert factory().client.timeout == 7.5


def test_the_default_setting_is_sixty_seconds():
    assert Settings(_env_file=None).llm_timeout_seconds == 60.0


def test_the_setting_can_be_set_from_the_environment(monkeypatch):
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "15")
    assert Settings(_env_file=None).llm_timeout_seconds == 15.0


@pytest.mark.parametrize("bad", ["0", "-5"])
def test_a_zero_or_negative_timeout_is_rejected(bad, monkeypatch):
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", bad)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
