"""텔레그램 알림 설정: .env 의 TELEGRAM_BOT_TOKEN 으로 내 채팅 ID를 찾아 .env 에 저장하고 시험 메시지 전송.

순서: ① @BotFather 에서 봇 만들기 → 토큰을 .env 의 TELEGRAM_BOT_TOKEN= 에 붙여넣기
      ② 텔레그램에서 내 봇을 열고 [시작] 또는 아무 메시지 보내기
      ③ python scripts/telegram_setup.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from firechain import notify as N   # noqa: E402

e = N.env()
tok = e.get("TELEGRAM_BOT_TOKEN")
if not tok:
    sys.exit(".env 에 TELEGRAM_BOT_TOKEN 을 먼저 넣어 주세요.")
me = N.api(tok, "getMe")
if not me.get("ok"):
    sys.exit("토큰이 올바르지 않습니다.")
ups = N.api(tok, "getUpdates").get("result", [])
chats = [u["message"]["chat"]["id"] for u in ups if "message" in u]
if not chats:
    sys.exit(f"@{me['result']['username']} 봇에게 텔레그램에서 먼저 아무 메시지나 보내 주세요.")
chat = chats[-1]
env_p = N.ROOT / ".env"
lines = [l for l in env_p.read_text(encoding="utf-8").splitlines() if not l.startswith("TELEGRAM_CHAT_ID=")]
out = []
for l in lines:
    out.append(l)
    if l.startswith("TELEGRAM_BOT_TOKEN="):
        out.append(f"TELEGRAM_CHAT_ID={chat}")
env_p.write_text("\n".join(out) + "\n", encoding="utf-8")
N.send("✅ FireChain 알림 연결 완료\n주의 이상(24시간 예측 면적 5km² 이상) 산불이 확인되면 이 대화로 알려 드립니다.\n※ 연구용 시스템, 공식 경보 아님")
print(f"연결 완료: @{me['result']['username']} → 시험 메시지를 보냈습니다.")
