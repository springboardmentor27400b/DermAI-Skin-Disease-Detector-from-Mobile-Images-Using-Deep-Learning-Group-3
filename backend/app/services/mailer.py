"""Sends email via SMTP when SMTP_HOST is set; otherwise prints it (development) and keeps it in `outbox` for tests."""
import smtplib
from email.message import EmailMessage

from ..config import settings

outbox: list[dict] = []


def send(to: str, subject: str, body: str):
    if not settings.smtp_host:
        outbox.append({"to": to, "subject": subject, "body": body})
        print(f"[mail not configured] to={to} subject={subject}\n{body}")
        return
    m = EmailMessage()
    m["From"], m["To"], m["Subject"] = settings.smtp_from, to, subject
    m.set_content(body)
    with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=15) as s:
        s.starttls()
        if settings.smtp_user:
            s.login(settings.smtp_user, settings.smtp_password or "")
        s.send_message(m)
