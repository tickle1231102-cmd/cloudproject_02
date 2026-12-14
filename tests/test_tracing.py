"""LLM 호출 기록(app/tracing.py)을 확인한다. 실제 Langfuse나 AI는 부르지 않는다.

가장 중요한 것: 기록에 대화 원문이 들어가지 않는다.
"""
import json
from types import SimpleNamespace

import pytest

from app.llm import ClaudeLLM, OpenAICompatibleLLM
from app.tracing import (LangfuseTracer, NullTracer, client_options, make_tracer, mask_long_strings,
                         mask_personal_patterns, pseudonym, raw_text_allowed, redact_patterns, safe_args)

SECRET_TEXT = "내 비밀 일기 내용"


class RecordingCall:
    def __init__(self, record):
        self.record = record

    def finish(self, output_chars, **fields):
        self.record["finish"] = {"output_chars": output_chars, **fields}

    def fail(self, error):
        self.record["fail"] = type(error).__name__


class RecordingTracer:
    def __init__(self):
        self.calls = []

    def start(self, kind, model, summary):
        record = {"kind": kind, "model": model, "summary": summary}
        self.calls.append(record)
        return RecordingCall(record)


def decoded(value):
    """SDK 는 값을 JSON 문자열로 저장하고 한글을 \\uXXXX 로 바꿔 둔다. 그대로는 원문을 찾을 수 없어서 풀어서 본다."""
    if isinstance(value, str):
        try:
            return decoded(json.loads(value))
        except ValueError:
            return value
    if isinstance(value, dict):
        return {k: decoded(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [decoded(v) for v in value]
    return value


def exported_text(exporter):
    """Langfuse 로 나갈 모든 span 속성을 사람이 읽는 글자로 풀어 한 문자열로 만든다."""
    return json.dumps([decoded(dict(s.attributes)) for s in exporter.get_finished_spans()], ensure_ascii=False)


def no_raw_text(tracer):
    dumped = json.dumps(tracer.calls, ensure_ascii=False, default=str)  # 첫 글자 시각(datetime)이 들어 있다
    return SECRET_TEXT not in dumped and "비밀" not in dumped


def openai_llm(tracer, response=None, chunks=None, error=None):
    def create(**kwargs):
        if error:
            raise error
        if kwargs.get("stream"):
            return iter(SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=c))]) for c in chunks)
        return response

    llm = OpenAICompatibleLLM(api_key="test-key", model="gpt-test", tracer=tracer)
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return llm


def openai_response(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                           usage=SimpleNamespace(prompt_tokens=11, completion_tokens=5))


def test_openai_complete_text_records_counts_not_text():
    tracer = RecordingTracer()
    llm = openai_llm(tracer, response=openai_response(f"  {SECRET_TEXT} 답  "))
    assert llm.complete_text([{"role": "user", "content": SECRET_TEXT}]) == f"{SECRET_TEXT} 답"
    call = tracer.calls[0]
    assert call["kind"] == "complete_text" and call["model"] == "gpt-test"
    assert call["summary"] == {"messages": 1, "roles": {"user": 1}, "chars": len(SECRET_TEXT)}
    assert call["finish"]["input_tokens"] == 11 and call["finish"]["output_tokens"] == 5
    assert no_raw_text(tracer)


def test_openai_stream_records_chars_and_early_stop():
    tracer = RecordingTracer()
    llm = openai_llm(tracer, chunks=["안녕", "하세요"])
    assert "".join(llm.chat_stream([{"role": "user", "content": SECRET_TEXT}])) == "안녕하세요"
    assert tracer.calls[0]["finish"]["output_chars"] == 5

    stream = llm.chat_stream([{"role": "user", "content": SECRET_TEXT}])
    next(stream)
    stream.close()  # 받는 쪽이 중간에 끊음
    early = tracer.calls[1]["finish"]
    assert early.pop("first_token_at") is not None  # 첫 글자는 이미 나왔다
    assert early == {"output_chars": 2, "stopped": True}
    assert no_raw_text(tracer)


def test_openai_error_records_only_error_type():
    tracer = RecordingTracer()
    llm = openai_llm(tracer, error=RuntimeError(SECRET_TEXT))
    with pytest.raises(RuntimeError):
        llm.complete_json("시스템", SECRET_TEXT)
    assert tracer.calls[0]["fail"] == "RuntimeError"
    assert no_raw_text(tracer)


class FakeClaudeStream:
    def __init__(self, chunks):
        self.text_stream = iter(chunks)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def get_final_message(self):
        return SimpleNamespace(stop_reason="end_turn", model="claude-fallback",
                               usage=SimpleNamespace(input_tokens=20, output_tokens=3))


def test_claude_stream_records_usage_and_actual_model():
    tracer = RecordingTracer()
    llm = ClaudeLLM(api_key="test-key", model="claude-opus-5-5", tracer=tracer)
    llm.client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(
        stream=lambda **kwargs: FakeClaudeStream(["안녕", "!"]))))
    assert "".join(llm.chat_stream([{"role": "user", "content": SECRET_TEXT}])) == "안녕!"
    finish = tracer.calls[0]["finish"]
    assert finish["input_tokens"] == 20 and finish["output_tokens"] == 3
    assert finish["model"] == "claude-fallback" and finish["refusal"] is False
    assert no_raw_text(tracer)


def test_mask_hides_long_strings():
    masked = mask_long_strings(data={"short": "gpt-test", "long": "가" * 100, "list": ["나" * 100], "n": 3})
    assert masked == {"short": "gpt-test", "long": "[가림]", "list": ["[가림]"], "n": 3}


def test_tracer_off_without_keys():
    settings = SimpleNamespace(langfuse_public_key="", langfuse_secret_key="")
    assert isinstance(make_tracer(settings), NullTracer)


def test_tracer_failure_does_not_break_chat():
    class Broken:
        def start_observation(self, **kwargs):
            raise RuntimeError("network down")

    tracer = LangfuseTracer(Broken())
    llm = openai_llm(tracer, response=openai_response("답"))
    assert llm.complete_text([{"role": "user", "content": "안녕"}]) == "답"


# ── 실제 Langfuse SDK 로 trace 모양 확인(네트워크 없이 메모리에 받는다) ─────────

def sdk_tracer(capture_text=False):
    """SDK 는 public key 하나에 클라이언트 하나를 재사용하므로 테스트마다 다른 키를 쓴다."""
    import uuid

    from langfuse import Langfuse
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    client = Langfuse(public_key=f"pk-lf-test-{uuid.uuid4().hex}", secret_key="sk-lf-test", base_url="http://127.0.0.1:9",
                      span_exporter=exporter, tracer_provider=provider, environment="test",
                      **client_options(capture_text))  # 앱과 같은 설정으로 만든다
    exporter.provider = provider  # 다른 라이브러리가 만든 span 을 흉내 낼 때 쓴다
    return LangfuseTracer(client, capture_text=capture_text), client, exporter


def scripted_openai(tracer, tool="get_weather", args=None):
    """도구 선택 → 답 스트리밍 → 기억 정리 순서로 정해진 답을 돌려준다."""
    replies = iter([json.dumps({"tools": [{"name": tool, "args": {"city": "서울"} if args is None else args}],
                                "confidence": 0.9, "reason": "날씨"}),
                    json.dumps({"add": [], "update": [], "remove": []})])

    def create(**kwargs):
        if kwargs.get("stream"):
            return iter(SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=c))])
                        for c in ["맑아", "요"])
        return openai_response(next(replies))

    llm = OpenAICompatibleLLM(api_key="test-key", model="gpt-test", tracer=tracer)
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return llm


def test_chat_turn_is_one_trace_with_named_steps(monkeypatch):
    from app import agent, tools
    from app.store.memory_store import MemoryStore

    monkeypatch.setitem(tools.TOOLS["get_weather"], "run",
                        lambda args, ctx: tools.ToolResult("get_weather", True, "맑음", {}))
    tracer, client, exporter = sdk_tracer()
    events = list(agent.run_turn(f"{SECRET_TEXT} 서울 날씨 어때?", "user-1", scripted_openai(tracer),
                                 MemoryStore(), False))
    assert events[-1]["type"] == "done"
    client.flush()
    spans = exporter.get_finished_spans()
    by_name = {s.name: s for s in spans}

    root = by_name["chat-turn"]
    assert root.parent is None
    assert {"safety", "choose-tools", "tool:get_weather", "reply", "memory-update"} <= set(by_name)
    for span in spans:
        assert span.context.trace_id == root.context.trace_id  # 한 턴 = 한 trace
        assert span.attributes.get("user.id") == pseudonym("user-1")  # 원래 user_id 는 보내지 않는다
        assert span.attributes.get("session.id", "").startswith(pseudonym("user-1"))
        if span is not root:
            assert span.parent.span_id == root.context.span_id
    assert by_name["choose-tools"].attributes["langfuse.observation.type"] == "generation"
    assert by_name["tool:get_weather"].attributes["langfuse.observation.type"] == "tool"
    assert by_name["reply"].attributes["langfuse.observation.model.name"] == "gpt-test"
    # 고른 도구, 확신도, 누가 정했는지가 모델 호출 기록(모델 이름, 토큰)과 같은 관찰에 들어 있다
    choice = decoded(dict(by_name["choose-tools"].attributes))["langfuse.observation.output"]
    assert choice["tools"] == ["get_weather"] and choice["confidence"] == 0.9 and choice["decided_by"] == "model"
    assert by_name["choose-tools"].attributes["langfuse.observation.model.name"] == "gpt-test"
    assert "langfuse.observation.usage_details" in by_name["choose-tools"].attributes
    assert decoded(dict(by_name["tool:get_weather"].attributes))["langfuse.observation.output"] == {"ok": True}
    assert "langfuse.observation.completion_start_time" in by_name["reply"].attributes  # 첫 글자가 나온 시각

    dumped = exported_text(exporter)
    assert SECRET_TEXT not in dumped and "user-1" not in dumped and "서울" not in dumped


def test_greeting_trace_and_no_trace_when_silent(monkeypatch):
    from app import agent
    from app.store.memory_store import MemoryStore

    tracer, client, exporter = sdk_tracer()
    store = MemoryStore()
    llm = openai_llm(tracer, response=openai_response("안녕! 나는 너의 친구야"))
    assert agent.greet("user-2", llm, store)["text"]
    assert agent.greet("user-2", llm, store) is None  # 방금 말했으니 조용히 있는다 → trace 없음
    client.flush()
    names = [s.name for s in exporter.get_finished_spans()]
    assert sorted(names) == ["greeting", "reply"]


# ── 개발 환경 전용 원문 스위치 ──────────────────────────────────────────

def capture_settings(env, capture=True):
    import uuid

    return SimpleNamespace(langfuse_public_key=f"pk-lf-test-{uuid.uuid4().hex}", langfuse_secret_key="sk-lf-test",
                           langfuse_base_url="http://127.0.0.1:9", env=env, commit="test", langfuse_capture_text=capture)


def test_raw_text_allowed_only_in_dev_environments():
    assert all(raw_text_allowed(capture_settings(env)) for env in ("local", "dev", "Development"))
    assert not any(raw_text_allowed(capture_settings(env)) for env in ("production", "staging", "test", ""))
    assert not raw_text_allowed(capture_settings("local", capture=False))  # 스위치를 켜지 않으면 개발 환경이어도 안 보낸다


def test_make_tracer_ignores_switch_outside_dev():
    for env, expected in (("production", False), ("staging", False), ("local", True)):
        tracer = make_tracer(capture_settings(env))
        assert isinstance(tracer, LangfuseTracer) and tracer.capture_text is expected
        tracer.shutdown()


def test_raw_text_reaches_langfuse_only_when_switch_is_on():
    long_text = SECRET_TEXT * 10  # 64자를 넘어서 기본 가림 대상이 되는 길이
    for on in (False, True):
        tracer, client, exporter = sdk_tracer(capture_text=on)
        llm = openai_llm(tracer, response=openai_response(f"{long_text} 답"))
        llm.complete_text([{"role": "user", "content": long_text}])
        client.flush()
        assert (long_text in exported_text(exporter)) is on


def test_raw_stream_reply_is_recorded_when_switch_is_on():
    tracer, client, exporter = sdk_tracer(capture_text=True)
    llm = openai_llm(tracer, chunks=["안녕", "하세요"])
    assert "".join(llm.chat_stream([{"role": "user", "content": SECRET_TEXT}])) == "안녕하세요"
    client.flush()
    dumped = exported_text(exporter)
    assert "안녕하세요" in dumped and SECRET_TEXT in dumped


def run_weather_turn(monkeypatch, capture_text):
    """날씨 도구를 고르고 실행하는 한 턴. 결과 문장에 전화번호를 넣어 가림도 함께 본다."""
    from app import agent, tools
    from app.store.memory_store import MemoryStore

    monkeypatch.setitem(tools.TOOLS["get_weather"], "run",
                        lambda args, ctx: tools.ToolResult("get_weather", True, "서울 맑음 연락처 010-1234-5678", {}))
    tracer, client, exporter = sdk_tracer(capture_text=capture_text)
    list(agent.run_turn("서울 날씨 어때?", "user-6", scripted_openai(tracer), MemoryStore(), False))
    client.flush()
    return {s.name: s for s in exporter.get_finished_spans()}, exporter


def test_tool_args_and_result_are_recorded_only_when_switch_is_on(monkeypatch):
    # 스위치가 꺼져 있으면(staging, production 포함) 지역 같은 글 인자와 결과 문장은 나가지 않고 개수와 성공 여부만 나간다
    by_name, exporter = run_weather_turn(monkeypatch, capture_text=False)
    assert attrs(by_name["tool:get_weather"])["langfuse.observation.input"] == {"args": {"hidden_args": 1}}
    assert attrs(by_name["tool:get_weather"])["langfuse.observation.output"] == {"ok": True}
    assert attrs(by_name["choose-tools"])["langfuse.observation.output"]["calls"] == [
        {"tool": "get_weather", "args": {"hidden_args": 1}}]
    assert "서울" not in exported_text(exporter) and "연락처" not in exported_text(exporter)

    # 개발 환경에서 스위치를 켜면 고른 도구와 인자, 실행 인자와 결과 문장이 나간다. 전화번호는 그래도 가린다
    by_name, exporter = run_weather_turn(monkeypatch, capture_text=True)
    choice = attrs(by_name["choose-tools"])["langfuse.observation.output"]
    assert choice["tools"] == ["get_weather"]
    assert choice["calls"] == [{"tool": "get_weather", "args": {"city": "서울"}}]
    tool = attrs(by_name["tool:get_weather"])
    assert tool["langfuse.observation.input"] == {"args": {"city": "서울"}}
    assert tool["langfuse.observation.output"] == {"ok": True, "summary": "서울 맑음 연락처 [전화번호]"}
    assert "010-1234-5678" not in exported_text(exporter)


def test_safe_args_keeps_only_well_formed_time_values():
    assert safe_args({"text": "병원 가기", "due_at": "2026-12-15T09:00:00+09:00"}) == {
        "due_at": "2026-12-15T09:00:00+09:00", "hidden_args": 1}
    assert safe_args({"from": "2026-01-01", "to": "2026-12-31"}) == {"from": "2026-01-01", "to": "2026-12-31"}
    assert safe_args({"date": "2026-12-15", "location": "서울"}) == {"date": "2026-12-15", "hidden_args": 1}
    # 모델이 시각 자리에 글을 넣으면 내용을 버린다. 값이 문자열이 아니어도 마찬가지
    assert safe_args({"due_at": "내일 병원 갈 때"}) == {"due_at": "[형식 아님]"}
    assert safe_args({"due_at": 12345, "to": ["2026-12-31"]}) == {"due_at": "[형식 아님]", "to": "[형식 아님]"}
    assert safe_args({}) == {} and safe_args(None) == {}


def test_reminder_time_is_recorded_in_every_environment_but_text_is_not(monkeypatch):
    from app import agent, tools
    from app.store.memory_store import MemoryStore

    monkeypatch.setitem(tools.TOOLS["create_reminder"], "run",
                        lambda args, ctx: tools.ToolResult("create_reminder", True, "약속을 저장했습니다: '병원 가기'", {}))
    due = "2026-12-15T09:00:00+09:00"
    tracer, client, exporter = sdk_tracer(capture_text=False)  # staging, production 과 같은 상태
    llm = scripted_openai(tracer, "create_reminder", {"text": "병원 가기", "due_at": due})
    list(agent.run_turn("내일 아침 9시 병원 약속 잡아 줘", "user-7", llm, MemoryStore(), False))
    client.flush()
    by_name = {s.name: s for s in exporter.get_finished_spans()}
    expected = {"due_at": due, "hidden_args": 1}  # 시각 값은 보이고, 약속 내용(text)은 개수로만
    assert attrs(by_name["tool:create_reminder"])["langfuse.observation.input"] == {"args": expected}
    assert attrs(by_name["choose-tools"])["langfuse.observation.output"]["calls"] == [
        {"tool": "create_reminder", "args": expected}]
    assert "병원" not in exported_text(exporter)  # 약속 내용과 결과 문장은 나가지 않는다


# ── fake, choose-tools 합치기, flush, 자동 기록 제외, 패턴 가림, 요구사항 ─────────────

def attrs(span):
    return decoded(dict(span.attributes))


def stub_weather(monkeypatch):
    from app import tools

    monkeypatch.setitem(tools.TOOLS["get_weather"], "run", lambda args, ctx: tools.ToolResult("get_weather", True, "맑음", {}))


def test_fake_llm_records_same_shape_with_model_fake(monkeypatch):
    from app import agent
    from app.llm import FakeLLM
    from app.store.memory_store import MemoryStore

    stub_weather(monkeypatch)
    tracer, client, exporter = sdk_tracer()
    list(agent.run_turn("서울 날씨 어때?", "user-4", FakeLLM(delay=0, tracer=tracer), MemoryStore(), False))
    client.flush()
    by_name = {s.name: s for s in exporter.get_finished_spans()}
    assert {"chat-turn", "safety", "choose-tools", "tool:get_weather", "reply"} <= set(by_name)
    for name in ("choose-tools", "reply"):  # 모델을 부르지 않고 규칙으로 정했어도 generation 이 있고 모델 이름은 fake
        assert attrs(by_name[name])["langfuse.observation.type"] == "generation"
        assert attrs(by_name[name])["langfuse.observation.model.name"] == "fake"
    choice = attrs(by_name["choose-tools"])["langfuse.observation.output"]
    assert choice["decided_by"] == "rule" and choice["tools"] == ["get_weather"] and choice["confidence"] > 0
    assert "langfuse.observation.completion_start_time" in by_name["reply"].attributes


def test_choose_tools_failure_and_rule_fallback_are_one_observation():
    from app import agent
    from app.store.memory_store import MemoryStore

    tracer, client, exporter = sdk_tracer()
    llm = openai_llm(tracer, error=RuntimeError(SECRET_TEXT))  # 모델 호출이 전부 실패한다
    with pytest.raises(RuntimeError):
        list(agent.run_turn("ㅎㅇ", "user-5", llm, MemoryStore(), False))
    client.flush()
    found = [s for s in exporter.get_finished_spans() if s.name == "choose-tools"]
    assert len(found) == 1  # 실패한 모델 호출과 규칙으로 고친 결과가 한 관찰이고, 열린 채로 남지 않는다
    assert attrs(found[0])["langfuse.observation.level"] == "ERROR"
    assert attrs(found[0])["langfuse.observation.output"]["decided_by"] == "rule"
    assert SECRET_TEXT not in exported_text(exporter)


def test_turn_end_flushes_without_holding_the_response_long(monkeypatch):
    import time

    from app import agent, tracing
    from app.llm import FakeLLM
    from app.store.memory_store import MemoryStore

    tracer, client, exporter = sdk_tracer()
    calls = []
    real_flush = client.flush
    client.flush = lambda: (calls.append(1), real_flush())[-1]
    list(agent.run_turn("ㅎㅇ", "user-6", FakeLLM(delay=0, tracer=tracer), MemoryStore(), False))
    assert calls == [1]  # 응답을 닫기 전, 턴이 끝날 때 한 번 비운다

    monkeypatch.setattr(tracing, "FLUSH_WAIT_SECONDS", 0.2)
    client.flush = lambda: time.sleep(5)  # Langfuse 가 응답하지 않는 상황
    started = time.monotonic()
    list(agent.run_turn("ㅎㅇ", "user-6", FakeLLM(delay=0, tracer=tracer), MemoryStore(), False))
    assert time.monotonic() - started < 2  # 기다리는 시간에 상한이 있다


def test_spans_made_by_other_libraries_are_not_exported():
    tracer, client, exporter = sdk_tracer()
    llm_span = exporter.provider.get_tracer("opentelemetry.instrumentation.anthropic")  # 기본 필터가 내보내는 범위
    with llm_span.start_as_current_span("anthropic.chat") as span:
        span.set_attribute("gen_ai.request.model", "claude")  # gen_ai.* 속성이 있어도 우리 것이 아니면 내보내지 않는다
    with exporter.provider.get_tracer("fastapi").start_as_current_span("GET /health"):
        pass
    tracer.start("complete_text", "gpt-test", {"messages": 1}).finish(1)
    client.flush()
    assert [s.name for s in exporter.get_finished_spans()] == ["llm-complete-text"]


def test_redact_patterns_masks_phone_email_card_only():
    text = ("전화 010-1234-5678, 01012345678, +82 10-1234-5678, 02-123-4567, 031 123 4567, "
            "메일 a.b+c@mail.example.co.kr, 카드 4111-1111-1111-1111 / 3782 822463 10005")
    masked = redact_patterns(text)
    assert not any(ch.isdigit() for ch in masked.replace("[전화번호]", "").replace("[카드번호]", ""))
    assert masked.count("[전화번호]") == 5 and masked.count("[이메일]") == 1 and masked.count("[카드번호]") == 2
    ordinary = "3시 30분에 만나, 2026-12-13, 12345, 가격 15000원, 약속 12개"
    assert redact_patterns(ordinary) == ordinary  # 평범한 숫자는 그대로


def test_mask_hook_only_touches_input_output_metadata():
    from langfuse.types import MaskOtelSpansParams, OtelSpanData, OtelSpanIdentifier

    def span(attributes):
        return OtelSpanData(trace_id="t", span_id="s", parent_span_id=None, name="x",
                            instrumentation_scope_name="langfuse-sdk", instrumentation_scope_version=None,
                            attributes=attributes, resource_attributes={})

    ident = OtelSpanIdentifier(trace_id="t", span_id="s")
    # user.id 는 숫자만 17자리여도 식별자이므로 건드리지 않는다
    mixed = span({"langfuse.observation.input": '"010-1234-5678"', "user.id": "u_01234567890123456",
                  "langfuse.observation.type": "generation"})
    result = mask_personal_patterns(params=MaskOtelSpansParams(spans={ident: mixed}))
    patched = result.span_patches[ident].set_attributes
    assert list(patched) == ["langfuse.observation.input"]  # user.id, type 은 건드리지 않는다
    assert json.loads(patched["langfuse.observation.input"]) == "[전화번호]"  # SDK 와 같은 JSON 문자열이라 한글은 \uXXXX 로 쓰인다
    clean = span({"user.id": "u_01234567890123456", "langfuse.observation.input": '"안녕"'})
    assert mask_personal_patterns(params=MaskOtelSpansParams(spans={ident: clean})) is None


def test_personal_patterns_are_masked_before_export_even_when_text_is_on():
    pii = "010-1234-5678 / kim.min@example.com / 4111 1111 1111 1111"
    tracer, client, exporter = sdk_tracer(capture_text=True)
    llm = openai_llm(tracer, response=openai_response(f"답 {pii}"))
    llm.complete_text([{"role": "user", "content": f"내 연락처는 {pii}"}])
    client.flush()
    dumped = exported_text(exporter)
    for secret in ("010-1234-5678", "kim.min@example.com", "4111 1111 1111 1111"):
        assert secret not in dumped
    assert "[전화번호]" in dumped and "[이메일]" in dumped and "[카드번호]" in dumped
    assert "내 연락처는" in dumped  # 개발 환경에서는 나머지 원문은 남는다
    # 한글 바로 뒤에 숫자가 이어져도(는 + 010…) 기록이 깨지지 않고 JSON 으로 다시 읽힌다
    stored = next(s for s in exporter.get_finished_spans()).attributes["langfuse.observation.input"]
    assert json.loads(stored)[0]["content"].startswith("내 연락처는 [전화번호]")


def test_requirements_pin_langfuse_and_require_fastapi_with_telemetry():
    from importlib.metadata import version
    from pathlib import Path

    lines = (Path(__file__).resolve().parent.parent / "requirements.txt").read_text().split()
    pinned = next(line for line in lines if line.startswith("langfuse")).removeprefix("langfuse==")
    assert pinned and not pinned.startswith(("<", ">", "~")) and version("langfuse") == pinned  # 고정이고, 지금 깔린 버전과 같다
    fastapi = next(line for line in lines if line.startswith("fastapi>="))  # main.py 의 FastAPI(telemetry=...) 인자가 없는 옛 버전 방지
    assert tuple(int(part) for part in fastapi.removeprefix("fastapi>=").split(".")) >= (0, 143, 0)


def test_failed_turn_marks_root_as_error():
    from app import agent
    from app.store.memory_store import MemoryStore

    tracer, client, exporter = sdk_tracer()
    llm = openai_llm(tracer, error=RuntimeError(SECRET_TEXT))
    with pytest.raises(RuntimeError):
        list(agent.run_turn("ㅎㅇ", "user-3", llm, MemoryStore(), False))
    client.flush()
    root = next(s for s in exporter.get_finished_spans() if s.name == "chat-turn")
    assert root.attributes["langfuse.observation.level"] == "ERROR"
    assert SECRET_TEXT not in exported_text(exporter)
