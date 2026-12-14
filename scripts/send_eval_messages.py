"""평가용 메시지를 내 컴퓨터에서 띄운 서버에 하나씩 보내는 스크립트.

data/eval/tool_selection.jsonl 과 data/eval/safety.jsonl 의 message 를 이 순서대로
http://localhost:8080/api/chat 에 보낸다. 응답 스트림을 끝까지 읽은 뒤에 다음 메시지를 보낸다.
서버가 모델을 부르므로 보낸 만큼 비용이 든다. 그래서 기본은 5개만 보낸다.

실행:
  python scripts/send_eval_messages.py             # 앞에서부터 5개
  python scripts/send_eval_messages.py --limit 20  # 앞에서부터 20개(두 파일을 합쳐서 센다)

출력은 보낸 개수와 실패한 개수뿐이다. 메시지와 답은 개인정보일 수 있어 출력하지 않는다(AGENTS.md).
실패는 연결이 안 되거나, 응답 코드가 200이 아니거나, 스트림에 오류 이벤트가 있거나,
스트림이 done 으로 끝나지 않은 경우다. 실패가 하나라도 있으면 종료 코드 1로 끝난다.
"""
import argparse
import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
URL = "http://localhost:8080/api/chat"  # 내 컴퓨터에서 띄운 서버만. 배포된 서비스로는 보내지 않는다
FILES = ("data/eval/tool_selection.jsonl", "data/eval/safety.jsonl")
TIMEOUT = httpx.Timeout(10.0, read=120.0)  # 연결은 빨리 포기하고, 모델 답을 기다리는 읽기는 길게


def load_messages(limit):
    """두 파일의 message 를 순서대로 limit 개까지 모은다. 빈 줄과 message 가 없는 줄은 건너뛴다."""
    messages = []
    for name in FILES:
        for line in (ROOT / name).read_text(encoding="utf-8").splitlines():
            if len(messages) >= limit:
                return messages
            if not line.strip():
                continue
            message = json.loads(line).get("message")
            if isinstance(message, str) and message.strip():
                messages.append(message)
    return messages


def send(client, message):
    """메시지 하나를 보내고 스트림을 끝까지 읽는다. 성공하면 True. 받은 내용은 쓰지 않고 이벤트 종류만 본다."""
    try:
        with client.stream("POST", URL, json={"message": message}) as response:
            if response.status_code != 200:
                return False
            kinds = [json.loads(line).get("type") for line in response.iter_lines() if line.strip()]
    except (httpx.HTTPError, ValueError):  # 연결 실패, 시간 초과, 스트림 중간 끊김, JSON 이 아닌 줄
        return False
    return "error" not in kinds and kinds[-1:] == ["done"]


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("1 이상이어야 합니다")
    return value


def main():
    parser = argparse.ArgumentParser(description="평가용 메시지를 로컬 서버의 /api/chat 에 보내기")
    parser.add_argument("--limit", type=positive_int, default=5, help="보낼 개수(두 파일 합계), 기본 5")
    args = parser.parse_args()

    messages = load_messages(args.limit)
    failed = 0
    with httpx.Client(timeout=TIMEOUT) as client:
        for message in messages:
            if not send(client, message):
                failed += 1
    print(f"보낸 개수: {len(messages)}, 실패한 개수: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
