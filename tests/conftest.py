"""테스트는 실제 AI를 부르지 않는다. 가짜 응답(fake)과 서버 메모리 저장소로 실행한다.

실제 AI 호출은 비용이 들고, 느리고, 같은 질문에도 답이 달라서 통과와 실패를 판정할 수 없다.
"""
import os

os.environ.update({"LLM_PROVIDER": "fake", "LLM_API_KEY": "", "STORAGE": "memory", "AUTH": "none",
                   "LANGFUSE_PUBLIC_KEY": "", "LANGFUSE_SECRET_KEY": ""})  # 테스트 중에는 Langfuse로 보내지 않는다
# 앱은 .env 를 읽는데 환경변수가 이미 있으면 그 값을 먼저 쓴다. 노트북의 .env 에 따라 테스트 결과가 달라지지 않게 고정한다.
os.environ["OCR_ENABLED"] = "false"
os.environ.setdefault("ENV", "test")
