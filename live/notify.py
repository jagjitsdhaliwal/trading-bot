"""Trade notifications: email (SMTP, e.g. Gmail with an app password) and
Telegram (instant push to your phone). Email alone is too slow to react to
a scalp, so use Telegram (or both) for fills and risk alerts; email suits the
daily report.

Configured from .env (all optional; whatever is configured is used):
  NOTIFY_EMAIL_TO, NOTIFY_SMTP_USER, NOTIFY_SMTP_PASSWORD,
  NOTIFY_SMTP_HOST (default smtp.gmail.com), NOTIFY_SMTP_PORT (default 465)
  TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID

Sending happens on a background thread and never raises: a mail server
hiccup must not stop the trading loop.
"""

from __future__ import annotations

import os
import queue
import smtplib
import threading
from email.message import EmailMessage
from typing import Protocol


class Notifier(Protocol):
    def send(self, subject: str, body: str, html: str | None = None) -> None: ...


class ConsoleNotifier:
    def send(self, subject: str, body: str, html: str | None = None) -> None:
        print(f"[notify] {subject}\n{body}")


class EmailNotifier:
    def __init__(self, to: str, user: str, password: str, host: str = "smtp.gmail.com", port: int = 465):
        self.to, self.user, self.password, self.host, self.port = to, user, password, host, port

    def send(self, subject: str, body: str, html: str | None = None) -> None:
        msg = EmailMessage()
        msg["Subject"], msg["From"], msg["To"] = subject, self.user, self.to
        msg.set_content(body)
        if html:
            msg.add_alternative(html, subtype="html")
        with smtplib.SMTP_SSL(self.host, self.port, timeout=20) as s:
            s.login(self.user, self.password)
            s.send_message(msg)


class TelegramNotifier:
    def __init__(self, token: str, chat_id: str):
        self.url = f"https://api.telegram.org/bot{token}/sendMessage"
        self.chat_id = chat_id

    def send(self, subject: str, body: str, html: str | None = None) -> None:
        import httpx

        httpx.post(self.url, json={"chat_id": self.chat_id, "text": f"{subject}\n{body}"[:4000]}, timeout=10).raise_for_status()


class AsyncMulti:
    """Fans out to several notifiers on a background thread."""

    def __init__(self, notifiers: list[Notifier]):
        self.notifiers = notifiers
        self.q: queue.Queue = queue.Queue()
        self.errors: list[str] = []
        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self) -> None:
        while True:
            subject, body, html, only = self.q.get()
            for n in self.notifiers:
                if only and type(n).__name__ not in only:
                    continue
                try:
                    n.send(subject, body, html)
                except Exception as e:  # noqa: BLE001
                    self.errors.append(f"{type(n).__name__}: {e}")
                    print(f"[notify] {type(n).__name__} failed: {e}")
            self.q.task_done()

    def send(self, subject: str, body: str, html: str | None = None, only: set[str] | None = None) -> None:
        self.q.put((subject, body, html, only))

    def flush(self) -> None:
        self.q.join()


def from_env() -> AsyncMulti:
    ns: list[Notifier] = [ConsoleNotifier()]
    e = os.environ
    if e.get("NOTIFY_EMAIL_TO") and e.get("NOTIFY_SMTP_USER") and e.get("NOTIFY_SMTP_PASSWORD"):
        ns.append(EmailNotifier(e["NOTIFY_EMAIL_TO"], e["NOTIFY_SMTP_USER"], e["NOTIFY_SMTP_PASSWORD"],
                                e.get("NOTIFY_SMTP_HOST", "smtp.gmail.com"), int(e.get("NOTIFY_SMTP_PORT", "465"))))
    if e.get("TELEGRAM_BOT_TOKEN") and e.get("TELEGRAM_CHAT_ID"):
        ns.append(TelegramNotifier(e["TELEGRAM_BOT_TOKEN"], e["TELEGRAM_CHAT_ID"]))
    return AsyncMulti(ns)


def format_event(spec_name: str, e: dict) -> tuple[str, str] | None:
    t = e["time"].tz_convert("America/New_York").strftime("%H:%M:%S")
    match e["type"]:
        case "entry":
            return (f"[{spec_name}] {e['side'].upper()} {e['qty']} @ {e['price']:.2f}",
                    f"{t} ET  setup={e['setup']}  stop={e['stop']:.2f}  target={e['target']:.2f}")
        case "scale":
            return (f"[{spec_name}] scaled out {e['qty']} @ {e['price']:.2f}", f"{t} ET  setup={e['setup']}")
        case "exit":
            sign = "+" if e["pnl"] >= 0 else "-"
            return (f"[{spec_name}] EXIT {e['reason']} {sign}${abs(e['pnl']):.2f}",
                    f"{t} ET  {e['side']} {e['qty']} @ {e['price']:.2f}  ({e['points']:+.2f} pts)  setup={e['setup']}")
        case "halt":
            return (f"[{spec_name}] TRADING HALTED", f"{t} ET  {e['reason']}")
        case "rejected":
            return (f"[{spec_name}] order rejected by risk engine", f"{t} ET  {e['setup']}: {e['reason']}")
    return None
