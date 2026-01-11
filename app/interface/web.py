import argparse
import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from app.agent.manus import Manus
from app.config import config
from app.flow.flow_factory import FlowFactory, FlowType
from app.logger import logger


Mode = Literal["manus", "flow"]


def _load_index_html() -> str:
    html_path = Path(__file__).parent / "static" / "index.html"
    return html_path.read_text(encoding="utf-8")


@dataclass
class _RunContext:
    queue: "asyncio.Queue[Optional[str]]"
    sink_id: int


class _Runner:
    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._active: Optional[_RunContext] = None
        self._task: Optional[asyncio.Task[None]] = None

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    async def start(self, *, prompt: str, mode: Mode) -> _RunContext:
        async with self._lock:
            if self.running:
                raise RuntimeError("Already running a request. Open a new tab once it finishes.")

            loop = asyncio.get_running_loop()
            q: asyncio.Queue[Optional[str]] = asyncio.Queue()

            def _sink(message: Any) -> None:
                # Loguru passes a Message object here.
                try:
                    record = message.record  # type: ignore[attr-defined]
                    formatted = (
                        f"{record['time'].strftime('%H:%M:%S')} | "
                        f"{record['level'].name:<8} | {record['message']}"
                    )
                except Exception:
                    formatted = str(message).rstrip("\n")
                loop.call_soon_threadsafe(q.put_nowait, formatted)

            sink_id = logger.add(_sink, level="INFO")
            ctx = _RunContext(queue=q, sink_id=sink_id)
            self._active = ctx

            self._task = asyncio.create_task(self._run(prompt=prompt, mode=mode))
            return ctx

    async def _run(self, *, prompt: str, mode: Mode) -> None:
        assert self._active is not None
        ctx = self._active
        try:
            prompt = (prompt or "").strip()
            if not prompt:
                raise ValueError("Prompt vacío.")

            logger.info(f"Starting run (mode={mode})")

            if mode == "manus":
                agent = await Manus.create()
                result = await agent.run(prompt)
            else:
                agents = {"manus": Manus()}
                if config.run_flow_config.use_data_analysis_agent:
                    # Lazy import to avoid requiring optional dependencies
                    # unless the config enables it.
                    from app.agent.data_analysis import DataAnalysis

                    agents["data_analysis"] = DataAnalysis()
                flow = FlowFactory.create_flow(flow_type=FlowType.PLANNING, agents=agents)
                result = await flow.execute(prompt)

            # Send final result as a log line too (keeps UI simple).
            logger.info("=== FINAL RESULT ===")
            for line in str(result).splitlines() or ["(no output)"]:
                logger.info(line)
        except Exception as e:
            logger.exception(f"Run failed: {e}")
        finally:
            # Signal stream completion, then remove the sink.
            try:
                await ctx.queue.put(None)
            finally:
                try:
                    logger.remove(ctx.sink_id)
                except Exception:
                    pass
                self._active = None


runner = _Runner()
app = FastAPI(title="OpenManus Local UI")


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse(_load_index_html())


@app.websocket("/ws")
async def ws(websocket: WebSocket) -> None:
    await websocket.accept()
    await websocket.send_text(json.dumps({"type": "ready"}))

    try:
        while True:
            raw = await websocket.receive_text()
            payload = json.loads(raw or "{}")
            action = payload.get("action")

            if action != "run":
                await websocket.send_text(
                    json.dumps({"type": "error", "error": "Unknown action"})
                )
                continue

            prompt = payload.get("prompt", "")
            mode: Mode = payload.get("mode", "manus")
            if mode not in ("manus", "flow"):
                mode = "manus"

            try:
                ctx = await runner.start(prompt=prompt, mode=mode)
            except Exception as e:
                await websocket.send_text(json.dumps({"type": "error", "error": str(e)}))
                continue

            await websocket.send_text(json.dumps({"type": "started"}))

            # Stream logs until sentinel None is received.
            while True:
                line = await ctx.queue.get()
                if line is None:
                    break
                await websocket.send_text(json.dumps({"type": "log", "line": line}))

            await websocket.send_text(json.dumps({"type": "finished"}))
    except WebSocketDisconnect:
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenManus local web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()

