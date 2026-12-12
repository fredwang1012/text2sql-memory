import anthropic
import httpx2 as httpx  # the HTTP library the SDK itself uses
import pytest

from app import llm as llm_mod
from app.config import Settings, settings
from app.llm import AnthropicLLM, LLMTransient, LLMUnavailable

SECRET = "sk-ant-test-secret-value"


def test_settings_read_the_key_from_a_dotenv_and_never_show_it(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text(f"ANTHROPIC_API_KEY={SECRET}\n", encoding="utf-8")
    s = Settings(_env_file=env)
    assert s.anthropic_api_key.get_secret_value() == SECRET
    assert SECRET not in repr(s) and SECRET not in str(s)
    assert Settings(_env_file=None).anthropic_api_key is None


def _capture_client(monkeypatch):
    calls = []

    class Client:
        def __init__(self, *args, **kwargs):
            calls.append(kwargs)

    monkeypatch.setattr(llm_mod.anthropic, "Anthropic", Client)
    return calls


def test_key_is_passed_to_the_client_only_when_set(monkeypatch):
    calls = _capture_client(monkeypatch)
    monkeypatch.setattr(settings, "anthropic_api_key", Settings(anthropic_api_key=SECRET).anthropic_api_key)
    AnthropicLLM().client
    assert calls == [{"api_key": SECRET}]
    calls.clear()
    monkeypatch.setattr(settings, "anthropic_api_key", None)
    AnthropicLLM().client
    assert calls == [{}]  # the SDK's own credential lookup stays in charge


class _Failing:
    def __init__(self, exc):
        self.messages = self
        self.exc = exc

    def parse(self, **kwargs):
        raise self.exc


def _llm_raising(exc):
    obj = AnthropicLLM()
    obj._client = _Failing(exc)
    return obj


def _request():
    return httpx.Request("POST", "https://api.anthropic.com/v1/messages")


def test_timeout_and_connection_errors_are_transient():
    for exc in (anthropic.APITimeoutError(request=_request()), anthropic.APIConnectionError(request=_request())):
        with pytest.raises(LLMTransient):
            _llm_raising(exc).generate("q", "schema", [])


def test_authentication_errors_are_fatal():
    response = httpx.Response(401, request=_request())
    exc = anthropic.AuthenticationError("bad key", response=response, body=None)
    with pytest.raises(LLMUnavailable):
        _llm_raising(exc).generate("q", "schema", [])


def _status_error(cls, status, body=None):
    """An HTTP error reply as the SDK raises it once its own retries are used up."""
    return cls(f"Error code: {status}", response=httpx.Response(status, request=_request()), body=body)


@pytest.mark.parametrize("cls, status", [
    (anthropic.RateLimitError, 429),
    (anthropic.InternalServerError, 500),
    (anthropic.OverloadedError, 529),
    (anthropic.BadRequestError, 400),
    (anthropic.NotFoundError, 404),
])
def test_an_http_error_reply_is_transient_and_names_the_status(cls, status):
    with pytest.raises(LLMTransient, match=f"HTTP {status}"):
        _llm_raising(_status_error(cls, status)).generate("q", "schema", [])


def test_a_rate_limit_is_called_a_rate_limit():
    with pytest.raises(LLMTransient, match="rate limit"):
        _llm_raising(_status_error(anthropic.RateLimitError, 429)).generate("q", "schema", [])


def test_an_http_error_reply_carries_the_reason_the_api_gave():
    body = {"type": "error", "error": {"type": "not_found_error", "message": "model: claude-nope"}}
    with pytest.raises(LLMTransient, match="HTTP 404: model: claude-nope"):
        _llm_raising(_status_error(anthropic.NotFoundError, 404, body)).generate("q", "schema", [])


def test_permission_errors_are_fatal():
    with pytest.raises(LLMUnavailable):
        _llm_raising(_status_error(anthropic.PermissionDeniedError, 403)).generate("q", "schema", [])


def test_real_client_without_credentials_is_unavailable(no_credentials):
    with pytest.raises(LLMUnavailable):
        AnthropicLLM().generate("how many?", "CREATE TABLE t (id INTEGER)", [])


def test_other_type_errors_are_not_swallowed(monkeypatch):
    class Boom:
        class messages:
            @staticmethod
            def parse(**kwargs):
                raise TypeError("something else")

    llm = AnthropicLLM()
    llm._client = Boom()
    with pytest.raises(TypeError, match="something else"):
        llm.generate("q", "s", [])


def test_anthropic_token_usage_is_kept(monkeypatch):
    from types import SimpleNamespace

    from app.llm import Draft

    draft = Draft(sql="SELECT 1", items_used=[], assumptions="")
    usage = SimpleNamespace(input_tokens=5100, output_tokens=220, cache_read_input_tokens=None)

    class Client:
        messages = SimpleNamespace(parse=lambda **kw: SimpleNamespace(stop_reason="end_turn", parsed_output=draft,
                                                                      usage=usage))

    obj = AnthropicLLM()
    obj._client = Client()
    assert obj.generate("q", "s", []) == draft
    assert obj.usage_log == [{"prompt_tokens": 5100, "completion_tokens": 220}]
    assert obj.num_ctx is None
