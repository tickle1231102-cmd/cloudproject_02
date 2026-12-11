"""LLM 호출 기록(Langfuse).

LANGFUSE_PUBLIC_KEY 와 LANGFUSE_SECRET_KEY 가 있을 때만 켜진다. 없으면 아무것도 보내지 않는다.

기록 구조(Langfuse 권장 방식: 한 턴 = 한 trace, 한 사용자의 하루 대화 = 한 session)
    chat-turn (agent)            ← /api/chat 메시지 한 턴
      ├ check-safety (guardrail)
      ├ choose-tools (generation)
      ├ get_weather … (tool)     ← 도구 이름 그대로
      ├ generate-reply (generation)
      ├ extract-memories (generation)
      └ summarize-conversation (generation)
    greet-user (agent)           ← /api/greeting 이 실제로 말을 걸 때만
      └ generate-greeting (generation)

대화는 개인정보라서 프롬프트와 답의 원문은 보내지 않는다(AGENTS.md).
보내는 것: 단계 이름, 모델 이름, 메시지 개수, 글자 수, 토큰 수, 걸린 시간, 오류 종류, 도구 이름과 성공 여부.
user_id 는 그대로 보내지 않고 해시로 바꾼 가명을 보낸다.

스트리밍 응답은 요청 처리 중에 여러 스레드를 오갈 수 있다. 그래서 OpenTelemetry 의 '현재 span' 문맥을
yield 너머로 붙잡지 않고, 부모 관찰(observation)을 직접 들고 다니며 자식을 만든다.
"""
import hashlib
import threading
from datetime import datetime, timezone

from app.logs import log

SHUTDOWN_WAIT_SECONDS = 5
MAX_VALUE_CHARS = 64  # 이보다 긴 문자열은 원문일 수 있으니 보내기 직전에 가린다


def mask_long_strings(*, data, **kwargs):
    """마지막 안전장치. 실수로 원문이 들어가도 긴 문자열은 Langfuse로 나가기 전에 가린다."""
    if isinstance(data, str):
        return data if len(data) <= MAX_VALUE_CHARS else "[가림]"
    if isinstance(data, dict):
        return {k: mask_long_strings(data=v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [mask_long_strings(data=v) for v in data]
    return data


def describe_messages(messages):
    """메시지 목록을 원문 없이 개수와 글자 수로만 요약한다."""
    roles, chars = {}, 0
    for m in messages:  # 기록 때문에 대화가 깨지면 안 되므로 형식이 달라도 오류를 내지 않는다
        role = str(m.get("role", "?"))
        roles[role] = roles.get(role, 0) + 1
        content = m.get("content")
        chars += len(content) if isinstance(content, str) else 0
    return {"messages": len(messages), "roles": roles, "chars": chars}


def pseudonym(user_id):
    """로그인 user_id 를 되돌릴 수 없는 짧은 가명으로 바꾼다. 같은 사용자는 늘 같은 가명이 된다."""
    return "u_" + hashlib.sha256(str(user_id).encode()).hexdigest()[:16]


def session_of(user_id, now=None):
    """한 사용자의 하루(UTC) 대화를 한 session 으로 묶는다. 대화가 끝나는 시점을 알 수 없어서 날짜로 자른다."""
    day = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%d")
    return f"{pseudonym(user_id)}-{day}"


# ── 기록을 끈 상태 ──────────────────────────────────────────────────

class NullCall:
    def finish(self, *args, **kwargs):
        pass

    def fail(self, error):
        pass


class NullTurn:
    """기록을 끈 상태의 턴. LLM 과 에이전트 코드는 켜졌는지 신경 쓰지 않고 똑같이 부른다."""

    def label(self, name):
        pass

    def start(self, kind, model, summary):
        return NullCall()

    def step(self, name, as_type, summary=None):
        return NullCall()

    def end(self, **output):
        pass

    def fail(self, error):
        pass


class NullTracer:
    def start(self, kind, model, summary):
        return NullCall()

    def turn(self, name, user_id, summary):
        return NullTurn()

    def shutdown(self):
        pass


# ── Langfuse ────────────────────────────────────────────────────────

class LangfuseCall:
    """관찰 하나(generation, tool, guardrail). 한 번만 닫힌다."""

    def __init__(self, observation):
        self.observation = observation
        self.done = False

    def _end(self, **fields):
        if self.done:
            return
        self.done = True
        try:
            self.observation.update(**fields).end()
        except Exception as error:
            log("WARNING", "Langfuse 기록을 마치지 못했습니다.", error=type(error).__name__)

    def finish(self, output_chars=None, input_tokens=None, output_tokens=None, model=None, **extra):
        usage = {}
        if input_tokens is not None:
            usage["input"] = input_tokens
        if output_tokens is not None:
            usage["output"] = output_tokens
        output = dict(extra)
        if output_chars is not None:
            output["chars"] = output_chars
        fields = {"output": output}
        if usage:
            fields["usage_details"] = usage  # Langfuse 가 모델 가격표로 비용을 계산한다
        if model:
            fields["model"] = model  # Claude 대체 모델이 답한 경우 실제 모델 이름
        self._end(**fields)

    def fail(self, error):
        # 오류 메시지에는 원문 일부가 들어 있을 수 있어 오류 종류 이름만 남긴다
        self._end(level="ERROR", status_message=type(error).__name__)


class LangfuseTurn:
    """한 턴의 뿌리 관찰. 자식 관찰을 만들 때마다 user_id, session_id 를 잠깐 붙여 만든다."""

    def __init__(self, root, attributes, propagate):
        self.root = root
        self.attributes = attributes
        self.propagate = propagate
        self.current = None
        self.done = False

    def label(self, name):
        """다음 LLM 호출이 어떤 단계인지 정한다(예: choose-tools). trace 에서 이 이름으로 보인다."""
        self.current = name

    def _child(self, **fields):
        try:
            with self.propagate(**self.attributes):  # 문맥은 만드는 순간에만 쓰고 바로 푼다
                return LangfuseCall(self.root.start_observation(**fields))
        except Exception as error:  # 기록이 실패해도 대화는 계속되어야 한다
            log("WARNING", "Langfuse 기록을 시작하지 못했습니다.", error=type(error).__name__)
            return NullCall()

    def start(self, kind, model, summary):
        """LLM 호출 하나(generation). 단계 이름이 없으면 호출 방식 이름을 쓴다."""
        name = self.current or f"llm-{kind.replace('_', '-')}"
        return self._child(as_type="generation", name=name, model=model, input=summary, metadata={"call": kind})

    def step(self, name, as_type, summary=None):
        """LLM 이 아닌 단계(도구 실행, 안전장치)."""
        return self._child(as_type=as_type, name=name, input=summary)

    def _end(self, **fields):
        if self.done:
            return
        self.done = True
        try:
            self.root.update(**fields).end()
        except Exception as error:
            log("WARNING", "Langfuse 기록을 마치지 못했습니다.", error=type(error).__name__)

    def end(self, **output):
        self._end(output=output)  # 뿌리의 output 이 trace 의 output 이 된다

    def fail(self, error):
        self._end(level="ERROR", status_message=type(error).__name__)


class LangfuseTracer:
    def __init__(self, client, propagate=None):
        self.client = client
        if propagate is None:
            from langfuse import propagate_attributes as propagate
        self.propagate = propagate

    def start(self, kind, model, summary):
        """턴 밖에서 부른 LLM 호출. 단독 trace 가 된다."""
        return LangfuseTurn(self.client, {}, self.propagate).start(kind, model, summary)

    def turn(self, name, user_id, summary):
        attributes = {"user_id": pseudonym(user_id), "session_id": session_of(user_id), "trace_name": name}
        try:
            with self.propagate(**attributes):
                root = self.client.start_observation(as_type="agent", name=name, input=summary)
        except Exception as error:
            log("WARNING", "Langfuse 기록을 시작하지 못했습니다.", error=type(error).__name__)
            return NullTurn()
        return LangfuseTurn(root, attributes, self.propagate)

    def shutdown(self):
        """남은 기록을 보내고 닫는다. Cloud Run 이 인스턴스를 내릴 때(SIGTERM) 부른다.

        Langfuse 에 닿지 않으면 재시도로 오래 걸릴 수 있어, 종료 유예 시간(약 10초) 안에서 최대 5초만 기다린다.
        """
        def close():
            try:
                self.client.shutdown()
            except Exception as error:
                log("WARNING", "Langfuse 기록을 닫지 못했습니다.", error=type(error).__name__)

        worker = threading.Thread(target=close, daemon=True)
        worker.start()
        worker.join(SHUTDOWN_WAIT_SECONDS)


def start_turn(llm, name, user_id, summary):
    """턴 하나를 연다. (턴, 이 턴에 기록되는 LLM) 을 돌려준다. 가짜 LLM 이면 기록 없이 그대로 쓴다."""
    tracer = getattr(llm, "tracer", None) or NullTracer()
    turn = tracer.turn(name, user_id, summary)
    bind = getattr(llm, "with_tracer", None)
    return turn, (bind(turn) if bind else llm)


def make_tracer(settings):
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return NullTracer()
    try:
        from langfuse import Langfuse

        client = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            base_url=settings.langfuse_base_url or None,
            environment=settings.env.lower(),
            release=settings.commit,
            mask=mask_long_strings,
        )
    except Exception as error:  # 기록 설정이 잘못돼도 앱은 켜져야 한다
        log("WARNING", "Langfuse 기록을 켜지 못해 끈 채로 시작합니다.", error=type(error).__name__)
        return NullTracer()
    log("INFO", "Langfuse 기록을 켭니다. 원문은 보내지 않습니다.")
    return LangfuseTracer(client)
