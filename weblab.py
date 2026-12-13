"""Build a one-project web app from a field list and one handler."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

import ui

ROOT = Path(__file__).parent


def _control(field: dict, values: dict) -> str:
    value = values.get(field["name"], field.get("value", ""))
    kind = field.get("type", "text")
    if kind == "select":
        return ui.select(field["label"], field["name"], field["options"], str(value))
    if kind == "textarea":
        return ui.textarea(field["label"], field["name"], str(value),
                           rows=field.get("rows", 4), placeholder=field.get("placeholder", ""))
    return ui.field(field["label"], field["name"], value, type=kind,
                    min=field.get("min"), max=field.get("max"), step=field.get("step"),
                    placeholder=field.get("placeholder", ""), hint=field.get("hint", ""))


def build_app(*, number: str, level: str, title: str, summary: str, stack: list[str],
              repo: str, fields: list[dict], handler: Callable[[dict], Any],
              evidence: list[tuple[str, str]], note: str = "", action: str = "Run",
              intro: Callable[[], str] | None = None, port: int = 8790) -> FastAPI:
    app = FastAPI(title=title)
    app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
    defaults = {field["name"]: field.get("value", "") for field in fields}

    def page(values: dict, result: str = "", rows=None, page_note: str = "") -> str:
        controls = "".join(_control(field, values) for field in fields)
        body = (intro() if intro else "") + f"""
        <form class="form" method="post" action="/run">
          {controls}
          {ui.submit(action)}
        </form>"""
        return ui.layout(number=number, level=level, title=title, summary=summary,
                         stack=stack, body=body, result=result,
                         evidence=rows or evidence, note=page_note or note, repo=repo)

    @app.get("/", response_class=HTMLResponse)
    def index():
        return page(defaults)

    @app.post("/run", response_class=HTMLResponse)
    async def run(request: Request):
        form = await request.form()
        values = {**defaults, **{key: str(value) for key, value in form.items()}}
        try:
            output = handler(values)
            if inspect.isawaitable(output):
                output = await output
            rows = output.get("evidence") if isinstance(output, dict) else None
            result = output.get("result", "") if isinstance(output, dict) else str(output)
            note_text = output.get("note", "") if isinstance(output, dict) else ""
        except Exception as exc:
            result = f'<p class="note warn" role="alert">{ui.esc(exc)}</p>'
            rows, note_text = None, ""
        return page(values, result, rows, note_text)

    return app


def serve(app: FastAPI, port: int) -> None:
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
