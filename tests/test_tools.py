"""날씨 도구가 일시적인 시간 초과에 한 번 더 시도하는지 확인한다(외부 API는 부르지 않는다)."""
import httpx

from app import tools

DAILY = {"daily": {"time": ["2026-12-01"] * 7, "weather_code": [0] * 7, "temperature_2m_max": [10] * 7,
                   "temperature_2m_min": [1] * 7, "precipitation_probability_max": [0] * 7}}


def ctx():
    return tools.Context(store=None, user_id="u1", location="서울", timezone="Asia/Seoul")


def fake_get(failures, error=httpx.ConnectTimeout):
    calls = []

    def get(url, timeout=None, params=None):
        calls.append(timeout)
        if len(calls) <= failures:
            raise error("느림")
        return httpx.Response(200, json=DAILY, request=httpx.Request("GET", url))
    return get, calls


def test_weather_retries_once_after_timeout(monkeypatch):
    get, calls = fake_get(failures=1)
    monkeypatch.setattr(tools.httpx, "get", get)
    result = tools.run_tool("get_weather", {"location": "서울"}, ctx())
    assert result.ok and len(calls) == 2
    assert calls[0].connect == 5.0


def test_weather_gives_up_after_retry_and_asks_to_try_again(monkeypatch):
    get, calls = fake_get(failures=5, error=httpx.ReadTimeout)
    monkeypatch.setattr(tools.httpx, "get", get)
    result = tools.run_tool("get_weather", {"location": "서울"}, ctx())
    assert not result.ok and len(calls) == 2
    assert "다시 물어봐" in result.summary


def test_weather_does_not_retry_other_errors(monkeypatch):
    calls = []

    def get(url, timeout=None, params=None):
        calls.append(1)
        raise httpx.ConnectError("거절")
    monkeypatch.setattr(tools.httpx, "get", get)
    assert not tools.run_tool("get_weather", {"location": "서울"}, ctx()).ok
    assert len(calls) == 1
