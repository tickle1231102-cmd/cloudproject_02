"""메시지 하나를 처리하는 흐름(한 턴).

① 안전장치: 위기 표현이면 정해진 안전 응답으로 끝낸다(코드 규칙).
② 도구 선택: 모델이 도구를 0~2개 고른다. 확신이 낮으면 되묻는다(router.py).
③ 도구 실행: 날씨, 미세먼지, 공휴일, 약속(tools.py).
④ 답 생성: 캐릭터 지시문 + 기억 + 도구 결과 + 최근 대화로 답을 스트리밍한다.
⑤ 기억 정리: 답을 다 보낸 뒤 같은 요청 안에서 기억 메모와 대화 요약을 갱신한다(memory.py).
   Cloud Run 기본 설정(요청 기반 과금)에서는 응답이 끝난 뒤 CPU가 거의 주어지지 않아서,
   응답 뒤 백그라운드로 돌리면 기억 정리가 멈추거나 늦어진다. 그래서 응답을 닫기 전에 처리한다.

결과는 이벤트(dict)로 하나씩 내보낸다. show_panel 이 꺼져 있으면(production) 개발용 이벤트는 아예 만들지 않는다.
"""
from datetime import timedelta

from app import memory, when
from app.logs import log
from app.persona import DEFAULT_CHARACTER, build_persona
from app.router import choose
from app.safety import CRISIS_REPLY, is_crisis
from app.tools import TOOLS, Context, run_tool
from app.tracing import safe_args, start_turn

GREETING_GAP = timedelta(hours=6)  # 마지막 대화 뒤 이만큼 지나면 앱을 열 때 먼저 말을 건다
TOOL_RESULT_NOTE = ("(방금 가져온 최신 정보다. 이전 대화에서 모른다고 답했더라도, "
                    "아래 결과가 있으면 이전 답이 아니라 이 결과로 답한다.)")


def system_prompt(character, now, location, memories, summary, tool_lines=(), clarify=False):
    parts = [build_persona(character),
             f"[지금] {when.label(now)} ({now.tzinfo}), 사용자 지역: {location}\n[달력]\n{when.calendar_hint(now)}"]
    block = memory.memory_block(memories, summary)
    if block:
        parts.append(block)
    if tool_lines:
        # 앞선 대화에서 "모른다"고 답한 적이 있어도 모델이 그 말투를 따라 하지 않고 방금 가져온 결과로 답하게 한다
        parts.append("[도구 결과]\n" + TOOL_RESULT_NOTE + "\n" + "\n".join(f"- {line}" for line in tool_lines))
    if clarify:
        parts.append("[되묻기]\n사용자가 무엇을 원하는지 확실하지 않다. 짧게 되물어서 확인한다.")
    return "\n\n".join(parts)


def run_turn(message, uid, llm, store, show_panel):
    """한 턴을 Langfuse trace 하나로 기록한다(app/tracing.py). 원문 대신 글자 수와 결과 종류만 남긴다."""
    turn, llm = start_turn(llm, "chat-turn", uid, {"message_chars": len(message)})
    outcome = {}
    try:
        yield from _run_turn(message, uid, llm, store, show_panel, turn, outcome)
    except GeneratorExit:  # 받는 쪽이 중간에 그만 읽음(연결 끊김 등)
        turn.end(stopped=True, **outcome)
        raise
    except BaseException as error:
        turn.fail(error)
        raise
    turn.end(**outcome)


def _run_turn(message, uid, llm, store, show_panel, turn, outcome):
    settings = store.get_settings(uid)
    character = store.get_character(uid) or DEFAULT_CHARACTER
    now = when.now_in(settings["timezone"])
    memories, summary, recent = memory.build_context(store, uid)
    history = [{"role": m["role"], "content": m["content"]} for m in recent]
    store.add_message(uid, "user", message)

    # ① 위기 표현
    check = turn.step("safety", "guardrail")
    crisis = is_crisis(message)
    check.finish(crisis=crisis)
    if crisis:
        outcome.update(action="safety")
        guards = ["위기 표현이 있어 캐릭터 설정과 상관없이 정해진 안전 응답을 보냈습니다."]
        if show_panel:
            yield {"type": "turn", "tools": [], "confidence": None, "reason": "", "decided_by": "rule",
                   "action": "safety", "guards": guards}
        yield {"type": "delta", "text": CRISIS_REPLY}
        saved = store.add_message(uid, "assistant", CRISIS_REPLY, {"action": "safety", "guards": guards})
        log("WARNING", "위기 표현 안전 응답")
        yield {"type": "done", "message_id": saved["id"]}
        return

    # ② 도구 선택
    turn.label("choose-tools", hold=True)  # 무엇을 골랐는지는 모델 호출이 끝난 뒤에 알 수 있어 같은 관찰에 늦게 붙인다
    choice = choose(message, history, now, settings["location"], llm)
    # 인자에는 약속 내용 같은 개인정보가 있다. 시각과 날짜 값만 어느 환경에서든 남기고(safe_args),
    # 나머지 인자는 원문 스위치가 켜진 개발 환경에서만 그대로 남긴다
    chosen = {"tools": [t["name"] for t in choice.tools], "confidence": round(choice.confidence, 2),
              "decided_by": choice.decided_by, "action": choice.action,
              "calls": [{"tool": t["name"], "args": t["args"] if turn.capture_text else safe_args(t["args"])}
                        for t in choice.tools]}
    turn.settle(model=getattr(llm, "model", None), summary={"message_chars": len(message)}, **chosen)
    outcome.update(action=choice.action, decided_by=choice.decided_by, tools=[t["name"] for t in choice.tools])
    if show_panel:
        yield {"type": "turn", "tools": [{"name": t["name"], "label": TOOLS[t["name"]]["label"], "args": t["args"]}
                                         for t in choice.tools],
               "confidence": choice.confidence, "reason": choice.reason, "decided_by": choice.decided_by,
               "action": choice.action, "guards": choice.guards}

    # ③ 도구 실행
    ctx = Context(store, uid, settings["location"], settings["timezone"])
    results = []
    for t in choice.tools:
        # 인자와 결과 문장에는 약속 내용 같은 개인정보가 있을 수 있다(키 이름도 모델이 정한다).
        # 인자는 시각과 날짜 값만 어느 환경에서든 남기고, 전부 그대로 남기는 것과 결과 문장은 원문 스위치가 켜진 개발 환경에서만 한다
        step = turn.step(f"tool:{t['name']}", "tool", {"args": t["args"] if turn.capture_text else safe_args(t["args"])})
        try:
            result = run_tool(t["name"], t["args"], ctx)
        except BaseException as error:
            step.fail(error)
            raise
        step.finish(ok=result.ok, **({"summary": result.summary} if turn.capture_text else {}))
        results.append(result)
    for r in results:
        if show_panel:
            yield {"type": "tool", "name": r.name, "label": TOOLS[r.name]["label"], "ok": r.ok,
                   "summary": r.summary, "data": r.data}
        if r.ok and r.name in ("create_reminder", "cancel_reminder"):
            yield {"type": "reminder", "action": r.name, "summary": r.summary}

    # ④ 답 생성
    system = system_prompt(character, now, settings["location"], memories, summary,
                           [r.summary for r in results], clarify=choice.action == "clarify")
    if show_panel:
        yield {"type": "context", "memories": [m["text"] for m in memories],
               "summary": summary["text"] if summary else None, "recent_messages": len(history)}
    reply = ""
    turn.label("reply")
    for chunk in llm.chat_stream([{"role": "system", "content": system}, *history, {"role": "user", "content": message}]):
        reply += chunk
        yield {"type": "delta", "text": chunk}
    meta = {"tools": [t["name"] for t in choice.tools], "confidence": choice.confidence,
            "action": choice.action, "guards": choice.guards}
    saved = store.add_message(uid, "assistant", reply, meta)
    outcome.update(reply_chars=len(reply))

    # ⑤ 기억 정리
    yield {"type": "memory_start"}
    turn.label("memory-update")
    changes = memory.update_memories(store, uid, message, reply, now, llm)
    turn.label("memory-summary")
    summarized = memory.maybe_summarize(store, uid, llm)
    outcome.update(memories={k: len(v) for k, v in changes.items()}, summarized=summarized)
    yield {"type": "memory", "added": [m["text"] for m in changes["added"]],
           "updated": [m["text"] for m in changes["updated"]], "removed": [m["text"] for m in changes["removed"]]}
    yield {"type": "done", "message_id": saved["id"]}


def greet(uid, llm, store):
    """앱을 열 때 먼저 말을 건다. 때가 된 약속이 있거나, 대화가 처음이거나, 오래 쉬었을 때만.

    약속은 '전달됨'으로 바꾸는 데 성공한 것만 전한다. 창을 두 개 열어도 같은 약속을 두 번 전하지 않는다.
    """
    settings = store.get_settings(uid)
    character = store.get_character(uid) or DEFAULT_CHARACTER
    now = when.now_in(settings["timezone"])
    due = store.claim_due_reminders(uid, now)
    last = store.recent_messages(uid, 1)
    if not due and last and now - last[-1]["created_at"] < GREETING_GAP:
        return None

    memories, summary, _ = memory.build_context(store, uid)
    lines = [f"약속 알림: '{r['text']}' ({when.label(r['due_at'].astimezone(now.tzinfo))} 예정이었음)" for r in due]
    system = system_prompt(character, now, settings["location"], memories, summary, lines)
    guide = ["사용자가 방금 앱을 열었다. 네가 먼저 1~2문장으로 말을 건다."]
    guide.append("[도구 결과]의 약속 알림을 꼭 전한다." if due else "전할 약속은 없다. 약속이나 알림 이야기를 꺼내지 않는다.")
    guide.append("기억 메모에 오늘이거나 이미 지난 일정이 있으면 어땠는지 물어본다.")
    if not last:
        guide.append("처음 만난 사이다. 이름을 넣어 짧게 자기소개를 한다.")
    system += "\n\n[먼저 말 걸기]\n" + " ".join(guide)
    # 실제로 말을 걸 때만 trace 를 만든다(앱을 열 때마다 빈 trace 가 쌓이지 않게)
    turn, llm = start_turn(llm, "greeting", uid, {"reminders": len(due), "first_meeting": not last})
    turn.label("reply")
    try:
        text = llm.complete_text([{"role": "system", "content": system},
                                  {"role": "user", "content": "(앱을 열었다. 먼저 말을 걸어 줘)"}])
    except BaseException as error:
        turn.fail(error)
        raise
    turn.end(reply_chars=len(text))
    saved = store.add_message(uid, "assistant", text, {"action": "greeting", "reminders": [r["id"] for r in due]})
    log("INFO", "먼저 말 걸기", reminders=len(due))
    return {"id": saved["id"], "text": text, "reminders": [r["text"] for r in due]}
