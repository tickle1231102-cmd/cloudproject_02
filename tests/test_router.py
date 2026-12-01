"""도구 선택기가 모델의 형식 어긋난 응답을 어떻게 다루는지 본다. 실제 AI는 부르지 않는다."""
from datetime import datetime, timezone

from app.router import choose


class ScriptedLLM:
    """complete_json 이 정해 둔 dict 를 그대로 돌려주는 가짜 모델."""
    can_reason = True

    def __init__(self, reply):
        self.reply = reply

    def complete_json(self, system, user):
        return self.reply


NOW = datetime(2026, 11, 30, 9, 0, tzinfo=timezone.utc)


def pick(reply, message="내일 날씨 어때?"):
    return choose(message, [], NOW, "서울", ScriptedLLM(reply))


def test_missing_confidence_falls_back_to_keyword_rule():
    result = pick({"tools": [], "reason": ""})
    assert result.decided_by == "rule"
    assert result.action == "answer"
    assert [t["name"] for t in result.tools] == ["get_weather"]
    assert result.tools[0]["args"] == {"location": "서울", "date": "2026-12-01"}
    assert "모델 응답을 읽지 못해 키워드 규칙으로 골랐습니다." in result.guards


def test_non_number_confidence_falls_back_to_keyword_rule():
    for bad in (None, "높음", True, [0.9]):
        result = pick({"tools": [], "confidence": bad})
        assert result.decided_by == "rule", bad
        assert [t["name"] for t in result.tools] == ["get_weather"], bad


def test_explicit_low_confidence_still_clarifies():
    result = pick({"tools": [{"name": "get_weather", "args": {"location": "서울", "date": "2026-12-01"}}],
                   "confidence": 0.3, "reason": "애매함"})
    assert result.decided_by == "model"
    assert result.action == "clarify"
    assert result.tools == []


def test_model_choice_with_confidence_is_used():
    result = pick({"tools": [{"name": "get_weather", "args": {"location": "서울", "date": "2026-12-01"}}],
                   "confidence": "0.9", "reason": "날씨 질문"})
    assert result.decided_by == "model"
    assert result.action == "answer"
    assert result.confidence == 0.9
    assert [t["name"] for t in result.tools] == ["get_weather"]
