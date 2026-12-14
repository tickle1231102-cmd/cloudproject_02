"""LLM 호출 기록(Langfuse).

LANGFUSE_PUBLIC_KEY 와 LANGFUSE_SECRET_KEY 가 있을 때만 켜진다. 없으면 아무것도 보내지 않는다.

기록 구조(Langfuse 권장 방식: 한 턴 = 한 trace, 한 사용자의 하루 대화 = 한 session)
    chat-turn (agent)            ← /api/chat 메시지 한 턴
      ├ safety (guardrail)
      ├ choose-tools (generation)  ← 고른 도구, 확신도, 누가 정했는지(decided_by)
      ├ tool:get_weather … (tool)  ← tool:<도구 이름>
      ├ reply (generation)         ← 답의 첫 글자가 나온 시각(completion_start_time)
      ├ memory-update (generation)
      └ memory-summary (generation)
    greeting (agent)             ← /api/greeting 이 실제로 말을 걸 때만
      └ reply (generation)

대화는 개인정보라서 프롬프트와 답의 원문은 보내지 않는다(AGENTS.md).
보내는 것: 단계 이름, 모델 이름, 메시지 개수, 글자 수, 토큰 수, 걸린 시간, 오류 종류, 도구 이름과 성공 여부.
user_id 는 그대로 보내지 않고 해시로 바꾼 가명을 보낸다.

예외: 개발 환경(ENV 가 local, dev, development)에서 LANGFUSE_CAPTURE_TEXT=true 이면 generation 의 입력과 출력 원문도 보낸다.
그 밖의 환경(production, staging 포함)에서는 이 값을 켜도 무시한다. 판단은 raw_text_allowed() 한 곳에서만 한다.

스트리밍 응답은 요청 처리 중에 여러 스레드를 오갈 수 있다. 그래서 OpenTelemetry 의 '현재 span' 문맥을
yield 너머로 붙잡지 않고, 부모 관찰(observation)을 직접 들고 다니며 자식을 만든다.
"""
import hashlib
import json
import re
import threading
from datetime import datetime, timezone

from app.logs import log

SHUTDOWN_WAIT_SECONDS = 5
FLUSH_WAIT_SECONDS = 3  # 턴이 끝날 때 기록을 비우는 데 기다리는 최대 시간. 이보다 오래 응답을 붙잡지 않는다
MAX_VALUE_CHARS = 64  # 이보다 긴 문자열은 원문일 수 있으니 보내기 직전에 가린다
RAW_TEXT_ENVS = ("local", "dev", "development")  # 원문을 보내도 되는 환경. staging 은 실제 사용자가 쓸 수 있어 뺐다


def raw_text_allowed(settings):
    """원문 전송은 스위치를 켰고 개발 환경일 때만 허용한다."""
    return bool(settings.langfuse_capture_text) and settings.env.strip().lower() in RAW_TEXT_ENVS


def mask_long_strings(*, data, **kwargs):
    """마지막 안전장치. 실수로 원문이 들어가도 긴 문자열은 Langfuse로 나가기 전에 가린다."""
    if isinstance(data, str):
        return data if len(data) <= MAX_VALUE_CHARS else "[가림]"
    if isinstance(data, dict):
        return {k: mask_long_strings(data=v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [mask_long_strings(data=v) for v in data]
    return data


# 원문을 보내는 개발 환경에서 전화번호, 이메일, 카드 번호가 그대로 나가지 않게 가리는 패턴.
CARD_PATTERN = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")                          # 13~19자리 숫자
MOBILE_PATTERN = re.compile(r"(?<!\d)(?:\+82[ -]?|0)1[016-9][ .-]?\d{3,4}[ .-]?\d{4}(?!\d)")  # 010-1234-5678, +82 10-1234-5678
LANDLINE_PATTERN = re.compile(r"(?<!\d)0(?:2|[3-6]\d)[ .-]?\d{3,4}[ .-]?\d{4}(?!\d)")       # 02-123-4567, 031-123-4567
EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# 입력, 출력, 메타데이터 속성만 가린다. user.id, session.id 같은 식별 속성은 건드리지 않는다
MASKED_ATTRIBUTE_PREFIXES = ("langfuse.observation.input", "langfuse.observation.output", "langfuse.observation.metadata",
                             "langfuse.trace.input", "langfuse.trace.output", "langfuse.trace.metadata")


def redact_patterns(text):
    text = CARD_PATTERN.sub("[카드번호]", text)  # 자리가 가장 긴 카드 번호부터
    text = MOBILE_PATTERN.sub("[전화번호]", text)
    text = LANDLINE_PATTERN.sub("[전화번호]", text)
    return EMAIL_PATTERN.sub("[이메일]", text)


def redact_values(data):
    """JSON 으로 푼 값에서 문자열 값에만 패턴을 적용한다."""
    if isinstance(data, str):
        return redact_patterns(data)
    if isinstance(data, dict):
        return {key: redact_values(value) for key, value in data.items()}
    if isinstance(data, list):
        return [redact_values(value) for value in data]
    return data


def redact_attribute(value):
    """SDK 는 입력, 출력, 메타데이터를 JSON 문자열로 저장하고 한글을 \\uXXXX 로 바꿔 둔다.

    그 글자 그대로에 패턴을 쓰면 \\ub294 같은 이스케이프 끝의 숫자가 뒤따르는 전화번호와 한 덩어리로 보여 JSON 이 깨진다.
    그래서 값을 풀어서 문자열 값에만 적용한 뒤 다시 JSON 으로 만든다. 바뀐 것이 없으면 None.
    """
    try:
        data = json.loads(value)
    except ValueError:  # JSON 이 아닌 값은 글자 그대로 본다
        masked = redact_patterns(value)
        return masked if masked != value else None
    redacted = redact_values(data)
    return json.dumps(redacted) if redacted != data else None


def mask_personal_patterns(*, params):
    """Langfuse 로 내보내기 직전(mask_otel_spans, Python SDK 권장 방식)에 입력, 출력, 메타데이터의 개인 정보 패턴을 가린다."""
    from langfuse.types import MaskOtelSpansResult, OtelSpanPatch

    patches = {}
    for identifier, span in params.spans.items():
        replaced = {}
        for key, value in span.attributes.items():
            if isinstance(value, str) and key.startswith(MASKED_ATTRIBUTE_PREFIXES):
                masked = redact_attribute(value)
                if masked is not None:
                    replaced[key] = masked
        if replaced:
            patches[identifier] = OtelSpanPatch(set_attributes=replaced)
    return MaskOtelSpansResult(span_patches=patches) if patches else None


def describe_messages(messages):
    """메시지 목록을 원문 없이 개수와 글자 수로만 요약한다."""
    roles, chars = {}, 0
    for m in messages:  # 기록 때문에 대화가 깨지면 안 되므로 형식이 달라도 오류를 내지 않는다
        role = str(m.get("role", "?"))
        roles[role] = roles.get(role, 0) + 1
        content = m.get("content")
        chars += len(content) if isinstance(content, str) else 0
    return {"messages": len(messages), "roles": roles, "chars": chars}


# 도구 인자 중 시각과 날짜 값은 어느 환경에서든 남긴다(trace 에서 due_at 같은 값을 직접 보려고).
# 지역(location), 약속 내용(text), 취소할 약속(query)처럼 글이 들어가는 인자는 개발 환경 스위치가 켜졌을 때만 남는다.
TIME_ARG_KEYS = ("due_at", "from", "to", "date")
TIME_VALUE = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?")


def safe_args(args):
    """도구 인자에서 시각과 날짜 값만 골라 낸다. 모델이 키 이름과 값을 정하므로 값이 날짜 형식이 아니면 내용을 버린다.

    가린 인자(지역, 약속 내용 등)는 개수만 hidden_args 로 남긴다.
    """
    if not isinstance(args, dict):
        return {}
    shown = {}
    for key in TIME_ARG_KEYS:
        if key in args:
            value = args[key]
            shown[key] = value if isinstance(value, str) and TIME_VALUE.fullmatch(value) else "[형식 아님]"
    hidden = sum(1 for key in args if key not in TIME_ARG_KEYS)
    if hidden:
        shown["hidden_args"] = hidden
    return shown


def pseudonym(user_id):
    """로그인 user_id 를 되돌릴 수 없는 짧은 가명으로 바꾼다. 같은 사용자는 늘 같은 가명이 된다."""
    return "u_" + hashlib.sha256(str(user_id).encode()).hexdigest()[:16]


def session_of(user_id, now=None):
    """한 사용자의 하루(UTC) 대화를 한 session 으로 묶는다. 대화가 끝나는 시점을 알 수 없어서 날짜로 자른다."""
    day = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%d")
    return f"{pseudonym(user_id)}-{day}"


def utc_now():
    return datetime.now(timezone.utc)


def run_bounded(action, wait, message):
    """action 을 따로 돌리고 wait 초까지만 기다린다. Langfuse 에 닿지 않아도 응답이나 종료가 오래 막히지 않게 한다."""
    def work():
        try:
            action()
        except Exception as error:
            log("WARNING", message, error=type(error).__name__)

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    worker.join(wait)


# ── 기록을 끈 상태 ──────────────────────────────────────────────────

class NullCall:
    def finish(self, *args, **kwargs):
        pass

    def fail(self, error):
        pass

    def settle(self, output=None):
        pass


class NullTurn:
    """기록을 끈 상태의 턴. LLM 과 에이전트 코드는 켜졌는지 신경 쓰지 않고 똑같이 부른다."""

    capture_text = False

    def label(self, name, hold=False):
        pass

    def settle(self, model=None, summary=None, **output):
        pass

    def start(self, kind, model, summary, raw_input=None):
        return NullCall()

    def step(self, name, as_type, summary=None):
        return NullCall()

    def end(self, **output):
        pass

    def fail(self, error):
        pass


class NullTracer:
    capture_text = False

    def start(self, kind, model, summary, raw_input=None):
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
        self.hold = False    # True 면 finish/fail 이 바로 닫지 않고 settle() 이 올 때까지 기다린다(choose-tools)
        self.pending = {}
        self.done = False

    def _end(self, **fields):
        if self.done:
            return
        if self.hold:
            self.pending = self.pending or fields  # 먼저 온 쪽(성공 또는 실패)을 기억해 두었다가 settle 에서 합쳐 닫는다
            return
        self.done = True
        try:
            self.observation.update(**fields).end()
        except Exception as error:
            log("WARNING", "Langfuse 기록을 마치지 못했습니다.", error=type(error).__name__)

    def settle(self, output=None):
        """붙잡아 둔 관찰에 뒤늦게 알게 된 결과를 합쳐서 닫는다."""
        if self.done:
            return
        self.hold = False
        fields = dict(self.pending)
        merged = {**(fields.get("output") or {}), **(output or {})}
        if merged:
            fields["output"] = merged
        self._end(**fields)

    def finish(self, output_chars=None, input_tokens=None, output_tokens=None, model=None, raw_output=None,
               first_token_at=None, **extra):
        usage = {}
        if input_tokens is not None:
            usage["input"] = input_tokens
        if output_tokens is not None:
            usage["output"] = output_tokens
        output = dict(extra)
        if output_chars is not None:
            output["chars"] = output_chars
        if raw_output is not None:  # 개발 환경 스위치가 켜졌을 때만 호출하는 쪽이 넘겨 준다
            output["text"] = raw_output
        fields = {"output": output}
        if usage:
            fields["usage_details"] = usage  # Langfuse 가 모델 가격표로 비용을 계산한다
        if model:
            fields["model"] = model  # Claude 대체 모델이 답한 경우 실제 모델 이름
        if first_token_at is not None:
            fields["completion_start_time"] = first_token_at  # 스트리밍 답의 첫 글자가 나온 시각(TTFT)
        self._end(**fields)

    def fail(self, error):
        # 오류 메시지에는 원문 일부가 들어 있을 수 있어 오류 종류 이름만 남긴다
        self._end(level="ERROR", status_message=type(error).__name__)


class LangfuseTurn:
    """한 턴의 뿌리 관찰. 자식 관찰을 만들 때마다 user_id, session_id 를 잠깐 붙여 만든다."""

    def __init__(self, root, attributes, propagate, capture_text=False, flush=None):
        self.root = root
        self.attributes = attributes
        self.propagate = propagate
        self.capture_text = capture_text
        self.flush = flush
        self.current = None
        self.hold = False
        self.held = None   # hold 로 열어 둔 단계의 LLM 호출 기록
        self.done = False

    def label(self, name, hold=False):
        """다음 LLM 호출이 어떤 단계인지 정한다(예: choose-tools). trace 에서 이 이름으로 보인다.

        hold=True 면 그 단계의 기록을 settle() 로 결과를 붙일 때까지 닫지 않는다. 도구를 고른 결과는 모델 호출이
        끝난 뒤에야 알 수 있어서, 같은 관찰에 남기려면 닫는 시점을 늦춰야 한다.
        """
        self._release()
        self.current = name
        self.hold = hold

    def _release(self):
        """settle() 을 잊어도 기록이 열린 채 남지 않게, 붙잡아 둔 관찰을 지금 있는 그대로 닫는다."""
        held, self.held, self.hold = self.held, None, False
        if held:
            held.settle()

    def settle(self, model=None, summary=None, **output):
        """hold 로 열어 둔 단계를 결과와 함께 닫는다.

        LLM 을 부르지 않고 규칙으로 정했으면(fake 모드 등) 모델 호출 기록이 없으므로, 같은 이름의 generation 을 여기서 만든다.
        """
        call, self.held, self.hold = self.held, None, False
        if call is None:
            call = self._child(as_type="generation", name=self.current, model=model, input=summary,
                               metadata={"call": "rule"})
        call.settle(output)

    def _child(self, **fields):
        try:
            with self.propagate(**self.attributes):  # 문맥은 만드는 순간에만 쓰고 바로 푼다
                return LangfuseCall(self.root.start_observation(**fields))
        except Exception as error:  # 기록이 실패해도 대화는 계속되어야 한다
            log("WARNING", "Langfuse 기록을 시작하지 못했습니다.", error=type(error).__name__)
            return NullCall()

    def start(self, kind, model, summary, raw_input=None):
        """LLM 호출 하나(generation). 단계 이름이 없으면 호출 방식 이름을 쓴다."""
        name = self.current or f"llm-{kind.replace('_', '-')}"
        shown = raw_input if (self.capture_text and raw_input is not None) else summary
        if self.hold:
            self._release()  # 같은 단계에서 모델을 또 부르면 앞의 것은 먼저 닫는다
            self.hold = True
        call = self._child(as_type="generation", name=name, model=model, input=shown, metadata={"call": kind})
        if self.hold and isinstance(call, LangfuseCall):
            call.hold = True
            self.held = call
        return call

    def step(self, name, as_type, summary=None):
        """LLM 이 아닌 단계(도구 실행, 안전장치)."""
        return self._child(as_type=as_type, name=name, input=summary)

    def _end(self, **fields):
        if self.done:
            return
        self.done = True
        self._release()  # 자식이 열려 있으면 먼저 닫는다
        try:
            self.root.update(**fields).end()
        except Exception as error:
            log("WARNING", "Langfuse 기록을 마치지 못했습니다.", error=type(error).__name__)
        if self.flush:
            # Cloud Run 은 응답이 끝나면 CPU 를 거의 주지 않는다. 기록은 모아서 나중에 보내므로,
            # 응답을 닫기 전에 비워야 이 턴의 trace 가 늦거나 빠지지 않는다.
            self.flush()

    def end(self, **output):
        self._end(output=output)  # 뿌리의 output 이 trace 의 output 이 된다

    def fail(self, error):
        self._end(level="ERROR", status_message=type(error).__name__)


class LangfuseTracer:
    def __init__(self, client, propagate=None, capture_text=False):
        self.client = client
        self.capture_text = capture_text
        if propagate is None:
            from langfuse import propagate_attributes as propagate
        self.propagate = propagate

    def start(self, kind, model, summary, raw_input=None):
        """턴 밖에서 부른 LLM 호출. 단독 trace 가 된다."""
        return LangfuseTurn(self.client, {}, self.propagate, self.capture_text).start(kind, model, summary, raw_input)

    def turn(self, name, user_id, summary):
        attributes = {"user_id": pseudonym(user_id), "session_id": session_of(user_id), "trace_name": name}
        try:
            with self.propagate(**attributes):
                root = self.client.start_observation(as_type="agent", name=name, input=summary)
        except Exception as error:
            log("WARNING", "Langfuse 기록을 시작하지 못했습니다.", error=type(error).__name__)
            return NullTurn()
        return LangfuseTurn(root, attributes, self.propagate, self.capture_text, flush=self.flush)

    def flush(self):
        """지금까지 쌓인 기록을 보낸다. Langfuse 에 닿지 않아도 최대 FLUSH_WAIT_SECONDS 만 기다린다."""
        run_bounded(self.client.flush, FLUSH_WAIT_SECONDS, "Langfuse 기록을 비우지 못했습니다.")

    def shutdown(self):
        """남은 기록을 보내고 닫는다. Cloud Run 이 인스턴스를 내릴 때(SIGTERM) 부른다.

        Langfuse 에 닿지 않으면 재시도로 오래 걸릴 수 있어, 종료 유예 시간(약 10초) 안에서 최대 5초만 기다린다.
        """
        run_bounded(self.client.shutdown, SHUTDOWN_WAIT_SECONDS, "Langfuse 기록을 닫지 못했습니다.")


def start_turn(llm, name, user_id, summary):
    """턴 하나를 연다. (턴, 이 턴에 기록되는 LLM) 을 돌려준다. 가짜 LLM 이면 기록 없이 그대로 쓴다."""
    tracer = getattr(llm, "tracer", None) or NullTracer()
    turn = tracer.turn(name, user_id, summary)
    bind = getattr(llm, "with_tracer", None)
    return turn, (bind(turn) if bind else llm)


def client_options(capture_text):
    """Langfuse 클라이언트에 주는 기록 범위 설정. 테스트도 같은 설정으로 클라이언트를 만들어 확인한다."""
    from langfuse.span_filter import is_langfuse_span

    options = {
        # 우리가 만든 관찰만 보낸다. 기본 필터는 gen_ai.* 속성이 있는 span 과 Anthropic 같은 계측 라이브러리의
        # span 도 내보내므로, 라이브러리가 스스로 만든 기록은 따로 막는다(공식 문서: should_export_span).
        "should_export_span": is_langfuse_span,
        # 입력, 출력의 전화번호, 이메일, 카드 번호는 어느 환경에서든 가린다(Python SDK 권장 방식: mask_otel_spans)
        "mask_otel_spans": mask_personal_patterns,
    }
    if not capture_text:
        options["mask"] = mask_long_strings  # 원문을 보내는 개발 환경에서는 긴 문자열 가림을 풀어야 원문이 읽힌다
    return options


def make_tracer(settings):
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return NullTracer()
    capture_text = raw_text_allowed(settings)
    if settings.langfuse_capture_text and not capture_text:
        log("WARNING", "LANGFUSE_CAPTURE_TEXT 는 개발 환경에서만 켤 수 있어 무시합니다.", env=settings.env)
    try:
        from langfuse import Langfuse

        client = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            base_url=settings.langfuse_base_url or None,
            environment=settings.env.lower(),
            release=settings.commit,
            **client_options(capture_text),
        )
    except Exception as error:  # 기록 설정이 잘못돼도 앱은 켜져야 한다
        log("WARNING", "Langfuse 기록을 켜지 못해 끈 채로 시작합니다.", error=type(error).__name__)
        return NullTracer()
    if capture_text:
        log("WARNING", "개발 환경이라 대화 원문도 Langfuse로 보냅니다. 실제 사용자 데이터가 있는 곳에서는 켜지 마세요.", env=settings.env)
    else:
        log("INFO", "Langfuse 기록을 켭니다. 원문은 보내지 않습니다.")
    return LangfuseTracer(client, capture_text=capture_text)
