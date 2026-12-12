"""Tiny Persian RTL web UI on the standard-library ``http.server``.

White/orange, right-to-left, no JavaScript and no dependencies: pick a
synthetic dataset and hyper-parameters, train in the browser, and see the
measured metrics plus an inline SVG loss curve.  ``/api/train?...`` returns
the same run as JSON (summary + per-epoch history).
"""

from __future__ import annotations

import html
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .chart import loss_curve_svg
from .data import DATASETS
from .train import train_dataset

_CSS = """
*{box-sizing:border-box}
body{margin:0;font-family:Tahoma,'Segoe UI',sans-serif;background:#fff7ed;color:#1f2937}
header{background:#fff;border-bottom:3px solid #f97316;padding:20px 16px;text-align:center}
header h1{margin:0;color:#ea580c;font-size:24px}
header p{margin:6px 0 0;color:#6b7280;font-size:14px;line-height:1.9}
main{max-width:820px;margin:24px auto;padding:0 16px 40px}
form{display:flex;flex-wrap:wrap;gap:10px;align-items:end;background:#fff;
  border:1px solid #ffedd5;border-radius:12px;padding:16px 18px;
  box-shadow:0 1px 4px rgba(249,115,22,.12)}
label{display:flex;flex-direction:column;gap:4px;font-size:13px;color:#9a3412}
select,input{padding:9px;border:2px solid #fed7aa;border-radius:8px;font:inherit;background:#fff}
select:focus,input:focus{outline:none;border-color:#f97316}
button{padding:11px 24px;border:0;border-radius:10px;background:#f97316;color:#fff;
  font:inherit;cursor:pointer}
button:hover{background:#ea580c}
.card{background:#fff;border:1px solid #ffedd5;border-radius:12px;padding:16px 18px;
  margin-top:18px;box-shadow:0 1px 4px rgba(249,115,22,.12);overflow-x:auto}
.card h2{margin:0 0 10px;font-size:16px;color:#ea580c}
table{border-collapse:collapse;width:100%}
td,th{border-bottom:1px dashed #fed7aa;padding:7px 8px;text-align:right}
td.num{font-variant-numeric:tabular-nums;direction:ltr;text-align:left}
.note{color:#b91c1c;font-size:13px;line-height:1.9}
footer{text-align:center;color:#9ca3af;font-size:13px;padding:0 16px 28px;line-height:1.9}
footer a{color:#ea580c}
"""

_DATASET_LABELS = {
    "moons": "دو ماه (two-moons)",
    "xor": "XOR",
    "digits": "الگوهای ۸×۸ شبیه ارقام فارسی",
}


def _parse_params(query: dict[str, list[str]]) -> dict[str, object]:
    """Validate/clamp form parameters (training runs in-process, keep it small)."""
    dataset = query.get("dataset", ["moons"])[0]
    if dataset not in DATASETS:
        dataset = "moons"
    activation = query.get("activation", ["relu"])[0]
    if activation not in ("relu", "tanh", "sigmoid"):
        activation = "relu"

    def bounded_int(name: str, default: int, low: int, high: int) -> int:
        try:
            value = int(query.get(name, [str(default)])[0])
        except ValueError:
            value = default
        return max(low, min(high, value))

    try:
        lr = float(query.get("lr", ["0.01"])[0])
    except ValueError:
        lr = 0.01
    lr = max(0.0001, min(0.5, lr))
    params = {
        "dataset": dataset,
        "activation": activation,
        "hidden": bounded_int("hidden", 16, 2, 64),
        "epochs": bounded_int("epochs", 60, 1, 300),
        "seed": bounded_int("seed", 42, 0, 999999),
        "lr": lr,
    }
    if dataset == "digits":
        # 64 inputs in pure Python: keep an in-browser run to seconds.
        params["hidden"] = min(int(params["hidden"]), 32)  # type: ignore[arg-type]
        params["epochs"] = min(int(params["epochs"]), 60)  # type: ignore[arg-type]
    return params


def render_page(params: dict[str, object] | None = None) -> str:
    """Render the page; when ``params`` is given, train and show results."""
    params = params or {
        "dataset": "moons", "activation": "relu", "hidden": 16,
        "epochs": 60, "seed": 42, "lr": 0.01,
    }
    options = "".join(
        f'<option value="{name}"{" selected" if params["dataset"] == name else ""}>'
        f"{html.escape(_DATASET_LABELS[name])}</option>"
        for name in DATASETS
    )
    act_options = "".join(
        f'<option value="{name}"{" selected" if params["activation"] == name else ""}>'
        f"{name}</option>"
        for name in ("relu", "tanh", "sigmoid")
    )

    result_html = ""
    if params.get("_train"):
        result = train_dataset(
            str(params["dataset"]),
            hidden=int(params["hidden"]),  # type: ignore[arg-type]
            epochs=int(params["epochs"]),  # type: ignore[arg-type]
            lr=float(params["lr"]),  # type: ignore[arg-type]
            activation=str(params["activation"]),
            seed=int(params["seed"]),  # type: ignore[arg-type]
        )
        rows = [
            ("معماری شبکه", " × ".join(str(s) for s in result.layer_sizes)),
            ("پارامترها", str(result.model.parameter_count())),
            ("نمونهٔ آموزش / اعتبارسنجی", f"{result.n_train} / {result.n_val}"),
            ("زیان آغازین آموزش", f"{result.initial_train_loss:.4f}"),
            ("زیان پایانی آموزش", f"{result.final_train_loss:.4f}"),
            ("دقت آموزش", f"{result.final_train_accuracy:.3f}"),
            ("زیان اعتبارسنجی", f"{result.final_val_loss:.4f}"),
            ("دقت اعتبارسنجی", f"{result.final_val_accuracy:.3f}"),
        ]
        table = "".join(
            f'<tr><td>{html.escape(k)}</td><td class="num">{html.escape(v)}</td></tr>'
            for k, v in rows
        )
        svg = loss_curve_svg(result.history, title="Train / validation loss")
        result_html = (
            f'<section class="card"><h2>نتیجهٔ آموزش (دادهٔ مصنوعی، بذر {result.seed})</h2>'
            f"<table>{table}</table>"
            f'<p class="note">همهٔ اعداد بالا خروجی واقعی همین اجرا روی دادهٔ '
            f"مصنوعی‌اند و با همین بذر دقیقاً تکرار می‌شوند.</p></section>"
            f'<section class="card"><h2>منحنی زیان</h2>{svg}</section>'
        )

    return f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>شبکهٔ عصبی از صفر | AtillAI</title><style>{_CSS}</style></head>
<body>
<header><h1>شبکهٔ عصبی از صفر</h1>
<p>MLP با پس‌انتشار خطا و بهینه‌ساز Adam، فقط با کتابخانهٔ استاندارد پایتون —
بدون NumPy و بدون PyTorch. داده‌ها کاملاً <b>مصنوعی</b>‌اند.</p></header>
<main>
<form method="get" action="/">
<input type="hidden" name="train" value="1">
<label>دادهٔ مصنوعی<select name="dataset">{options}</select></label>
<label>فعال‌ساز<select name="activation">{act_options}</select></label>
<label>نورون لایهٔ پنهان<input type="number" name="hidden" min="2" max="64"
 value="{params["hidden"]}"></label>
<label>دوره (epoch)<input type="number" name="epochs" min="1" max="300"
 value="{params["epochs"]}"></label>
<label>نرخ یادگیری<input type="text" name="lr" value="{params["lr"]}"></label>
<label>بذر<input type="number" name="seed" value="{params["seed"]}"></label>
<button type="submit">آموزش بده</button>
</form>
{result_html}
</main>
<footer>این یک دموی آموزشی است؛ سامانه‌های تولیدی آتیلا با PyTorch ساخته می‌شوند.<br>
نسخهٔ تولیدی: <a href="https://atillai.ir">atillai.ir</a></footer>
</body></html>"""


def make_handler() -> type[BaseHTTPRequestHandler]:
    """Build a request-handler class (stateless, testable)."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 (http.server API)
            parsed = urlparse(self.path)
            query = parse_qs(parsed.query)
            if parsed.path == "/":
                params = _parse_params(query)
                if query.get("train"):
                    params["_train"] = True
                body = render_page(params).encode("utf-8")
                self._send(body, "text/html; charset=utf-8")
            elif parsed.path == "/api/train":
                params = _parse_params(query)
                result = train_dataset(
                    str(params["dataset"]),
                    hidden=int(params["hidden"]),  # type: ignore[arg-type]
                    epochs=int(params["epochs"]),  # type: ignore[arg-type]
                    lr=float(params["lr"]),  # type: ignore[arg-type]
                    activation=str(params["activation"]),
                    seed=int(params["seed"]),  # type: ignore[arg-type]
                )
                payload = result.summary_dict()
                payload["history"] = result.history.to_dict()["epochs"]
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self._send(body, "application/json; charset=utf-8")
            elif parsed.path == "/health":
                self._send(b'{"status": "ok"}', "application/json")
            else:
                self.send_error(404)

        def _send(self, body: bytes, content_type: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:  # keep the console clean
            pass

    return Handler


def make_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler())


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Serve the web UI until interrupted (Ctrl+C)."""
    server = make_server(host, port)
    print(f"Serving on http://{host}:{server.server_address[1]}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
