"""LLM 호출 기록(app/tracing.py)을 확인한다. 실제 Langfuse나 AI는 부르지 않는다.

가장 중요한 것: 기록에 대화 원문이 들어가지 않는다.
"""
import json
from types import SimpleNamespace

import pytest

from app.llm import ClaudeLLM, OpenAICompatibleLLM
from app.tracing import LangfuseTracer, NullTracer, make_tracer, mask_long_strings, pseudonym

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


def no_raw_text(tracer):
    dumped = json.dumps(tracer.calls, ensure_ascii=False)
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
    assert tracer.calls[1]["finish"] == {"output_chars": 2, "stopped": True}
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

def sdk_tracer():
    """SDK 는 public key 하나에 클라이언트 하나를 재사용하므로 테스트마다 다른 키를 쓴다."""
    import uuid

    from langfuse import Langfuse
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    client = Langfuse(public_key=f"pk-lf-test-{uuid.uuid4().hex}", secret_key="sk-lf-test", base_url="http://127.0.0.1:9",
                      span_exporter=exporter, tracer_provider=TracerProvider(), environment="test",
                      mask=mask_long_strings)
    return LangfuseTracer(client), client, exporter


def scripted_openai(tracer):
    """도구 선택 → 답 스트리밍 → 기억 정리 순서로 정해진 답을 돌려준다."""
    replies = iter([json.dumps({"tools": [{"name": "get_weather", "args": {"city": "서울"}}],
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
    assert {"check-safety", "choose-tools", "get_weather", "generate-reply", "extract-memories"} <= set(by_name)
    for span in spans:
        assert span.context.trace_id == root.context.trace_id  # 한 턴 = 한 trace
        assert span.attributes.get("user.id") == pseudonym("user-1")  # 원래 user_id 는 보내지 않는다
        assert span.attributes.get("session.id", "").startswith(pseudonym("user-1"))
        if span is not root:
            assert span.parent.span_id == root.context.span_id
    assert by_name["choose-tools"].attributes["langfuse.observation.type"] == "generation"
    assert by_name["get_weather"].attributes["langfuse.observation.type"] == "tool"
    assert by_name["generate-reply"].attributes["langfuse.observation.model.name"] == "gpt-test"

    dumped = json.dumps([dict(s.attributes) for s in spans], ensure_ascii=False)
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
    assert sorted(names) == ["generate-greeting", "greet-user"]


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
    assert SECRET_TEXT not in json.dumps(dict(root.attributes), ensure_ascii=False)
