"""백엔드 WebSocket 클라이언트 — 양방향, 단일 스레드.

송신 (Isaac → backend): send_queue 에 push, IO 루프가 비울 때 socket.send
수신 (backend → Isaac): IO 루프가 짧은 timeout 으로 recv, "cmd" 필드 있으면 cmd_queue 에 push

main.py 는 매 step poll_command() 호출해서 명령을 꺼낸다.
"""

from __future__ import annotations

import json
import threading
import time
from queue import Queue, Empty
from typing import Optional

try:
    import websocket
    HAS_WS = True
except ImportError:
    HAS_WS = False


class BackendClient:
    def __init__(self, url: str):
        self.url = url
        self.send_queue: Queue = Queue(maxsize=200)
        self.cmd_queue: Queue = Queue(maxsize=100)
        self.connected = False
        self.stop_flag = False
        self.ws = None
        self.thread: Optional[threading.Thread] = None

    def start(self):
        if not HAS_WS:
            print("[ws] websocket-client 미설치. broadcast/명령수신 비활성화.")
            return
        self.thread = threading.Thread(target=self._io_loop, daemon=True)
        self.thread.start()

    def send(self, msg: dict):
        """non-blocking 송신 큐 push. 큐가 가득 차면 가장 오래된 메시지 폐기."""
        if not HAS_WS:
            return
        try:
            if self.send_queue.full():
                try:
                    self.send_queue.get_nowait()
                except Exception:
                    pass
            self.send_queue.put_nowait(msg)
        except Exception:
            pass

    def poll_command(self) -> Optional[dict]:
        """non-blocking — 받은 명령 1개 꺼냄. 없으면 None.

        호출자는 매 step (또는 idle 루프에서) 자주 호출해야 함.
        """
        try:
            return self.cmd_queue.get_nowait()
        except Empty:
            return None

    def stop(self):
        self.stop_flag = True
        if self.ws:
            try:
                self.ws.close()
            except Exception:
                pass

    def _connect(self) -> bool:
        try:
            self.ws = websocket.create_connection(self.url, timeout=2.0)
            self.connected = True
            print(f"[ws] 백엔드 연결: {self.url}")
            return True
        except Exception as e:
            print(f"[ws] 연결 실패 (재시도): {e}")
            return False

    def _disconnect(self):
        self.connected = False
        if self.ws:
            try:
                self.ws.close()
            except Exception:
                pass
            self.ws = None

    def _io_loop(self):
        """단일 스레드 — recv (50ms timeout) ↔ send (non-blocking) 번갈아.

        한 스레드에서 양 방향을 다루므로 락 불필요.
        recv 가 short timeout 으로 빠르게 양보 → send 도 같은 주기로 진행됨.

        Heartbeat: 5초 간격으로 작은 메시지 송신 → backend 측 ws 가 stale 이면
        send 실패 → _disconnect → 다음 iteration 에서 _connect 재시도.
        backend 의 ws_internal handler 가 _heartbeat 명령을 무시하도록 설계.
        """
        last_heartbeat_t = 0.0
        HEARTBEAT_INTERVAL_S = 5.0
        while not self.stop_flag:
            if not self.connected:
                if not self._connect():
                    time.sleep(2.0)
                    continue
                last_heartbeat_t = time.time()  # 새 연결 직후 카운터 리셋
            # 1) 수신 — 짧은 timeout
            try:
                self.ws.settimeout(0.05)
                raw = self.ws.recv()
                if raw:
                    try:
                        msg = json.loads(raw)
                    except Exception:
                        msg = None
                    if isinstance(msg, dict) and "cmd" in msg:
                        try:
                            if self.cmd_queue.full():
                                try:
                                    self.cmd_queue.get_nowait()
                                except Exception:
                                    pass
                            self.cmd_queue.put_nowait(msg)
                        except Exception:
                            pass
            except websocket.WebSocketTimeoutException:
                pass
            except Exception as e:
                print(f"[ws] 수신 실패: {e}")
                self._disconnect()
                time.sleep(1.0)
                continue
            # 2) 송신 — 큐 1개씩 (큐 비면 heartbeat 체크)
            try:
                msg = self.send_queue.get_nowait()
            except Empty:
                # 큐 비어있음 — heartbeat 시간 됐는지 확인
                now = time.time()
                if now - last_heartbeat_t > HEARTBEAT_INTERVAL_S:
                    try:
                        self.ws.send(json.dumps({"_heartbeat": now}))
                        last_heartbeat_t = now
                    except Exception as e:
                        # heartbeat 실패 → ws stale. 강제 disconnect → 다음 loop 에서 reconnect.
                        print(f"[ws] heartbeat 실패 (stale 감지) — 재연결 시도: {e}")
                        self._disconnect()
                        time.sleep(0.5)
                continue
            try:
                self.ws.send(json.dumps(msg, ensure_ascii=False))
                last_heartbeat_t = time.time()  # 실제 전송도 heartbeat 카운터 갱신
            except Exception as e:
                print(f"[ws] 송신 실패: {e}")
                self._disconnect()
                time.sleep(1.0)
