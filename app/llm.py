"""LLM 호출을 한곳에 모아 둔다.

OpenAI와 Gemini는 같은 OpenAI SDK로 부르고, 주소(base_url)와 모델 이름만 다르다.
Claude는 Anthropic SDK로 따로 부른다. 앱 안에서 쓰는 메시지 형식은 OpenAI 형식이라서, ClaudeLLM이 Claude 형식으로 바꿔 보낸다.
fake 는 키 없이 화면과 흐름을 확인하거나 테스트할 때 쓰는 가짜 응답이다.

모든 호출은 tracer 로 기록한다(app/tracing.py). Langfuse 키가 없으면 기록하지 않는다. 원문은 보내지 않는다.
"""
import copy
import json
import re
import time

from app.tracing import NullTracer, describe_messages, utc_now


class Traced:
    def with_tracer(self, tracer):
        """같은 연결을 쓰되, 호출 기록만 이 턴(tracer)의 자식으로 남기는 복사본을 돌려준다."""
        bound = copy.copy(self)
        bound.tracer = tracer
        return bound

    # 개발 환경 스위치(LANGFUSE_CAPTURE_TEXT)가 켜졌을 때만 원문을 기록 쪽에 넘긴다. 꺼져 있으면 아무것도 넘기지 않는다.
    def raw_in(self, messages):
        return {"raw_input": messages} if getattr(self.tracer, "capture_text", False) else {}

    def raw_out(self, text):
        return {"raw_output": text} if getattr(self.tracer, "capture_text", False) else {}


def openai_usage(response):
    usage = getattr(response, "usage", None)
    return {"input_tokens": getattr(usage, "prompt_tokens", None),
            "output_tokens": getattr(usage, "completion_tokens", None)}


def claude_usage(response):
    usage = getattr(response, "usage", None)
    return {"input_tokens": getattr(usage, "input_tokens", None),
            "output_tokens": getattr(usage, "output_tokens", None),
            "model": getattr(response, "model", None)}


class OpenAICompatibleLLM(Traced):
    can_reason = True  # 도구 선택, 기억 정리를 모델에게 맡길 수 있다

    def __init__(self, api_key, model, base_url=None, tracer=None):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=60)
        self.model = model
        self.tracer = tracer or NullTracer()

    def complete_json(self, system, user):
        """도구 선택처럼 정해진 형식의 답이 필요할 때. JSON 하나를 받아 dict로 돌려준다."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        call = self.tracer.start("complete_json", self.model, describe_messages(messages), **self.raw_in(messages))
        try:
            response = self.client.chat.completions.create(
                model=self.model, messages=messages, response_format={"type": "json_object"})
            content = response.choices[0].message.content
            result = json.loads(content)
        except BaseException as error:  # 취소(CancelledError)도 기록을 닫는다
            call.fail(error)
            raise
        call.finish(len(content), **openai_usage(response), **self.raw_out(content))
        return result

    def complete_text(self, messages):
        call = self.tracer.start("complete_text", self.model, describe_messages(messages), **self.raw_in(messages))
        try:
            response = self.client.chat.completions.create(model=self.model, messages=messages)
            text = response.choices[0].message.content.strip()
        except BaseException as error:  # 취소(CancelledError)도 기록을 닫는다
            call.fail(error)
            raise
        call.finish(len(text), **openai_usage(response), **self.raw_out(text))
        return text

    def chat_stream(self, messages):
        """답을 만들어지는 대로 조금씩 돌려준다(스트리밍)."""
        call = self.tracer.start("chat_stream", self.model, describe_messages(messages), **self.raw_in(messages))
        chars = 0
        parts = []
        first = None  # 첫 글자가 나온 시각
        try:
            response = self.client.chat.completions.create(model=self.model, messages=messages, stream=True)
            for event in response:
                if event.choices and event.choices[0].delta.content:
                    if first is None:
                        first = utc_now()
                    chars += len(event.choices[0].delta.content)
                    parts.append(event.choices[0].delta.content)
                    yield event.choices[0].delta.content
        except GeneratorExit:  # 받는 쪽이 중간에 그만 읽음(연결 끊김 등)
            call.finish(chars, stopped=True, first_token_at=first, **self.raw_out("".join(parts)))
            raise
        except BaseException as error:  # 취소(CancelledError)도 기록을 닫는다
            call.fail(error)
            raise
        call.finish(chars, first_token_at=first, **self.raw_out("".join(parts)))


class ClaudeLLM(Traced):
    can_reason = True

    # 안전 분류기가 요청을 거절하면, 같은 요청을 다른 Claude 모델이 이어서 답하게 한다.
    BETAS = ["server-side-fallback-2026-07-01"]
    # 대화 앱이라 생각 깊이(effort)를 낮게 둔다. 답이 빨라지고 비용이 줄어든다.
    OUTPUT_CONFIG = {"effort": "low"}
    MAX_TOKENS = 16000
    REFUSAL_NOTICE = "이 요청에는 답을 만들지 못했어요. 다른 말로 다시 보내 주세요."

    def __init__(self, api_key, model, tracer=None):
        import anthropic

        self.client = anthropic.Anthropic(api_key=api_key, timeout=60)
        self.model = model
        self.tracer = tracer or NullTracer()

    @staticmethod
    def to_claude(messages):
        """OpenAI 형식 메시지를 (system, messages)로 나눈다.

        Claude는 시스템 지시문을 messages 밖의 system 으로 받고, 대화가 user 차례로 시작해야 한다.
        같은 차례가 이어지면 하나로 합친다.
        """
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = []
        for m in messages:
            if m["role"] == "system":
                continue
            if turns and turns[-1]["role"] == m["role"]:
                turns[-1]["content"] += "\n\n" + m["content"]
            else:
                turns.append({"role": m["role"], "content": m["content"]})
        if not turns or turns[0]["role"] != "user":
            turns.insert(0, {"role": "user", "content": "(대화를 이어 갑니다)"})
        return system, turns

    def _request(self, system, turns):
        return dict(model=self.model, max_tokens=self.MAX_TOKENS, system=system, messages=turns,
                    output_config=self.OUTPUT_CONFIG, betas=self.BETAS, fallbacks="default")

    def _text(self, response):
        if response.stop_reason == "refusal":
            return self.REFUSAL_NOTICE
        return "".join(block.text for block in response.content if block.type == "text").strip()

    def complete_json(self, system, user):
        """정해진 형식의 답이 필요할 때. 답에서 JSON 객체 하나를 찾아 dict로 돌려준다."""
        system = system + "\n\n반드시 JSON 객체 하나만 출력한다. 설명이나 코드 블록 표시는 붙이지 않는다."
        turns = [{"role": "user", "content": user}]
        sent = [{"role": "system", "content": system}, *turns]
        call = self.tracer.start("complete_json", self.model, describe_messages(sent), **self.raw_in(sent))
        try:
            response = self.client.beta.messages.create(**self._request(system, turns))
            if response.stop_reason == "refusal":
                raise ValueError("Claude가 요청을 거절했습니다.")
            text = self._text(response)
            result = parse_json_object(text)
        except BaseException as error:  # 취소(CancelledError)도 기록을 닫는다
            call.fail(error)
            raise
        call.finish(len(text), **claude_usage(response), **self.raw_out(text))
        return result

    def complete_text(self, messages):
        system, turns = self.to_claude(messages)
        call = self.tracer.start("complete_text", self.model, describe_messages(messages), **self.raw_in(messages))
        try:
            response = self.client.beta.messages.create(**self._request(system, turns))
            text = self._text(response)
        except BaseException as error:  # 취소(CancelledError)도 기록을 닫는다
            call.fail(error)
            raise
        call.finish(len(text), refusal=response.stop_reason == "refusal", **claude_usage(response), **self.raw_out(text))
        return text

    def chat_stream(self, messages):
        """답을 만들어지는 대로 조금씩 돌려준다(스트리밍)."""
        system, turns = self.to_claude(messages)
        call = self.tracer.start("chat_stream", self.model, describe_messages(messages), **self.raw_in(messages))
        chars = 0
        parts = []
        first = None  # 첫 글자가 나온 시각
        try:
            with self.client.beta.messages.stream(**self._request(system, turns)) as stream:
                for text in stream.text_stream:
                    if first is None:
                        first = utc_now()
                    chars += len(text)
                    parts.append(text)
                    yield text
                final = stream.get_final_message()
                refused = final.stop_reason == "refusal"
                if refused and not chars:
                    yield self.REFUSAL_NOTICE
        except GeneratorExit:  # 받는 쪽이 중간에 그만 읽음(연결 끊김 등)
            call.finish(chars, stopped=True, first_token_at=first, **self.raw_out("".join(parts)))
            raise
        except BaseException as error:  # 취소(CancelledError)도 기록을 닫는다
            call.fail(error)
            raise
        call.finish(chars, refusal=refused, first_token_at=first, **claude_usage(final), **self.raw_out("".join(parts)))


def parse_json_object(text):
    """모델 답에서 첫 번째 JSON 객체를 꺼낸다. 없으면 ValueError."""
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("JSON 응답을 찾지 못했습니다.")
    return json.loads(match.group(0))


class FakeLLM(Traced):
    """AI를 부르지 않는다. 도구 선택과 기억 정리는 키워드 규칙이 맡고(can_reason=False),
    답은 지시문에 들어 있는 도구 결과와 캐릭터 이름으로 짧게 만든다.

    비용이 들지 않고 같은 입력에는 늘 같은 답을 돌려주므로, 키 없이 화면을 확인하거나 테스트할 때 쓴다.
    진짜 모델과 같은 모양으로 기록해서, 키 없이도 Langfuse 에서 trace 모양을 확인할 수 있다(모델 이름은 fake).
    """

    can_reason = False
    model = "fake"

    def __init__(self, delay=0.02, tracer=None):
        self.delay = delay
        self.tracer = tracer or NullTracer()

    def _reply(self, messages):
        system = messages[0]["content"]
        polite = "존댓말" in system
        name = re.search(r"이름: (.+)", system)
        name = name.group(1).strip() if name else "친구"
        tool_lines = []
        if "[도구 결과]" in system:
            block = system.split("[도구 결과]", 1)[1].split("\n\n", 1)[0]
            tool_lines = [line[2:] for line in block.splitlines() if line.startswith("- ")]
        user = messages[-1]["content"] if messages[-1]["role"] == "user" else ""

        if "[되묻기]" in system:
            body = "무슨 말인지 조금 더 알려 줄래요?" if polite else "무슨 말인지 조금만 더 알려 줄래?"
        elif tool_lines:
            body = " ".join(tool_lines)
        elif user.startswith("(앱을 열었다"):  # 먼저 말 걸기
            body = f"안녕하세요, {name}예요. 오늘은 어떻게 지내요?" if polite else f"안녕, 나 {name}! 오늘은 어떻게 지냈어?"
        else:
            body = "그랬군요. 조금 더 이야기해 줄래요?" if polite else "그랬구나. 조금 더 얘기해 줄래?"
        return f"(가짜 응답) {body}"

    def complete_text(self, messages):
        call = self.tracer.start("complete_text", self.model, describe_messages(messages), **self.raw_in(messages))
        text = self._reply(messages)
        call.finish(len(text), **self.raw_out(text))  # 토큰 수는 세지 않는다(가짜 응답이라 비용이 없다)
        return text

    def chat_stream(self, messages):
        call = self.tracer.start("chat_stream", self.model, describe_messages(messages), **self.raw_in(messages))
        text = self._reply(messages)
        sent = 0
        first = None  # 첫 글자가 나온 시각
        try:
            for i in range(0, len(text), 4):
                time.sleep(self.delay)
                if first is None:
                    first = utc_now()
                sent += len(text[i:i + 4])
                yield text[i:i + 4]
        except GeneratorExit:  # 받는 쪽이 중간에 그만 읽음(연결 끊김 등)
            call.finish(sent, stopped=True, first_token_at=first, **self.raw_out(text[:sent]))
            raise
        except BaseException as error:
            call.fail(error)
            raise
        call.finish(sent, first_token_at=first, **self.raw_out(text))


def make_llm(settings, tracer=None):
    if settings.provider == "fake":
        return FakeLLM(tracer=tracer)
    if settings.provider == "claude":
        return ClaudeLLM(settings.api_key, settings.model, tracer)
    return OpenAICompatibleLLM(settings.api_key, settings.model, settings.base_url, tracer)
