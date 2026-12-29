"""Police / ambulance alerts via Twilio.

Police = Number 1: WhatsApp template alert for verification, with SMS
fallback so an alert still arrives if WhatsApp is not approved yet.
Ambulance = Number 2: clear voice call + WhatsApp/SMS location, only
after police verification.

WhatsApp on Twilio trial needs an approved template (ContentSid).
Create the template in Twilio Console (see TWILIO-WHATSAPP-SETUP.md),
then add TWILIO_CONTENT_SID to .env. Until then, SMS is used.
Keys go in .env, never in code. Never share the Auth Token.
"""
import json
import os
import re
import threading

from dotenv import load_dotenv

load_dotenv()


def _twilio_client():
    sid = os.environ.get("TWILIO_ACCOUNT_SID", "").strip()
    token = os.environ.get("TWILIO_AUTH_TOKEN", "").strip()
    if not sid or not token:
        return None
    from twilio.rest import Client
    return Client(sid, token)


def _clean_location(location):
    """Make location easy for text-to-speech to pronounce clearly."""
    text = (location or "").strip()
    if not text:
        return "Bangalore"
    text = re.sub(r"[^A-Za-z0-9 ,.-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" ,.-")
    return text or "Bangalore"


def _maps_link(location):
    from urllib.parse import quote_plus
    return (
        "https://www.google.com/maps/search/?api=1&query="
        + quote_plus(_clean_location(location))
    )


def _spoken_place(location):
    place = _clean_location(location)
    return place.replace("Flyover", "Fly Over").replace("flyover", "fly over")


def _police_voice_message(location):
    place = _spoken_place(location)
    return (
        f"Emergency. Accident is detected near {place}. "
        f"Please verify the WhatsApp message or video of the accident. "
        f"I repeat. Accident is detected near {place}. "
        f"Please verify the WhatsApp message or video of the accident."
    )


def _voice_message(location):
    """Short, clear, repeated message for the ambulance voice call."""
    place = _spoken_place(location)
    return (
        f"Emergency. Police verification is completed. "
        f"Accident is detected near {place}. "
        f"Please reach as soon as possible. "
        f"I will share the Google Maps link and video of the accident. "
        f"I repeat. Police verification is completed. "
        f"Accident is detected near {place}. "
        f"Please reach as soon as possible."
    )


def _send_whatsapp_template(client, number, location, details):
    """Send WhatsApp using an approved template. Returns True if sent."""
    content_sid = os.environ.get("TWILIO_CONTENT_SID", "").strip()
    if not content_sid:
        return False
    whatsapp_from = os.environ.get(
        "TWILIO_WHATSAPP_NUMBER", "whatsapp:+17372508034"
    ).strip()
    if not whatsapp_from.startswith("whatsapp:"):
        whatsapp_from = f"whatsapp:{whatsapp_from}"
    client.messages.create(
        from_=whatsapp_from,
        to=f"whatsapp:{number}",
        content_sid=content_sid,
        content_variables=json.dumps(
            {"1": _clean_location(location), "2": details}
        ),
    )
    print("[Twilio] WhatsApp template alert sent to", number)
    return True


def _send_whatsapp_freeform(client, number, body):
    """Try a free-form WhatsApp session message.

    This can work within 24 hours of the receiver messaging the
    Twilio WhatsApp sandbox number. If Twilio trial blocks it with
    ContentSid Required, the caller falls back to SMS.
    """
    whatsapp_from = os.environ.get(
        "TWILIO_WHATSAPP_NUMBER", "whatsapp:+17372508034"
    ).strip()
    if not whatsapp_from.startswith("whatsapp:"):
        whatsapp_from = f"whatsapp:{whatsapp_from}"
    client.messages.create(
        from_=whatsapp_from,
        to=f"whatsapp:{number}",
        body=body,
    )
    print("[Twilio] WhatsApp message sent to", number)
    return True


def _send_sms(client, number, body):
    client.messages.create(
        from_=os.environ.get("TWILIO_NUMBER", "").strip(),
        to=number,
        body=body,
    )
    print("[Twilio] SMS alert sent to", number)
    return True


def _meta_whatsapp(number, body, clip_path=None):
    """Send WhatsApp text + accident video via Meta Cloud API.

    Free test-number route: set WHATSAPP_TOKEN and
    WHATSAPP_PHONE_NUMBER_ID in .env. The receiver must message the
    Meta test number first, which opens a 24-hour session window.
    Returns True only if Meta accepts the message.
    """
    token = os.environ.get("WHATSAPP_TOKEN", "").strip()
    phone_id = os.environ.get("WHATSAPP_PHONE_NUMBER_ID", "").strip()
    if not token or not phone_id:
        return False
    import mimetypes
    import urllib.request
    import uuid

    to = re.sub(r"\D", "", number or "")
    base = f"https://graph.facebook.com/v21.0/{phone_id}"

    def post_json(url, payload):
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode())

    media_id = None
    if clip_path and os.path.exists(clip_path):
        boundary = uuid.uuid4().hex
        filename = os.path.basename(clip_path)
        mime = mimetypes.guess_type(filename)[0] or "video/mp4"
        with open(clip_path, "rb") as f:
            file_bytes = f.read()
        parts = []
        for name, value in [
            ("messaging_product", "whatsapp"),
            ("type", mime),
        ]:
            parts.append(
                f"--{boundary}\r\nContent-Disposition: form-data; "
                f'name="{name}"\r\n\r\n{value}\r\n'.encode()
            )
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; "
            f'name="file"; filename="{filename}"\r\n'
            f"Content-Type: {mime}\r\n\r\n".encode()
            + file_bytes
            + b"\r\n"
        )
        parts.append(f"--{boundary}--\r\n".encode())
        req = urllib.request.Request(
            f"{base}/media",
            data=b"".join(parts),
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            media_id = json.loads(resp.read().decode()).get("id")

    if media_id:
        payload = {
            "messaging_product": "whatsapp",
            "to": to,
            "type": "video",
            "video": {"id": media_id, "caption": body},
        }
    else:
        payload = {
            "messaging_product": "whatsapp",
            "to": to,
            "type": "text",
            "text": {"body": body},
        }
    post_json(f"{base}/messages", payload)
    print("[WhatsApp] Meta message sent to", number)
    return True


def _latest_clip():
    import glob
    clips = sorted(glob.glob("static/clip_*.mp4"), key=os.path.getmtime)
    return clips[-1] if clips else "static/clip.mp4"


def _green_whatsapp(number, body, clip_path=None):
    """Send WhatsApp text, then video, via GREEN-API linked device."""
    instance = os.environ.get("GREEN_API_INSTANCE_ID", "").strip()
    token = os.environ.get("GREEN_API_TOKEN", "").strip()
    if not instance or not token:
        print("[WhatsApp] GREEN-API keys missing in .env")
        return False
    import mimetypes
    import urllib.request
    import uuid

    api_url = os.environ.get(
        "GREEN_API_URL", "https://api.green-api.com"
    ).strip().rstrip("/")
    chat_id = re.sub(r"\D", "", number or "") + "@c.us"
    base = f"{api_url}/waInstance{instance}"

    # 1) Text first, so the alert arrives even if video upload is slow.
    req = urllib.request.Request(
        f"{base}/sendMessage/{token}",
        data=json.dumps({"chatId": chat_id, "message": body}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        result = json.loads(resp.read().decode())
    if not result.get("idMessage"):
        raise RuntimeError(f"GREEN-API text response: {result}")
    print("[WhatsApp] GREEN-API text sent to", number)

    # 2) Video clip with caption.
    if clip_path and os.path.exists(clip_path):
        try:
            boundary = uuid.uuid4().hex
            filename = os.path.basename(clip_path)
            mime = mimetypes.guess_type(filename)[0] or "video/mp4"
            with open(clip_path, "rb") as f:
                file_bytes = f.read()
            print("[WhatsApp] uploading clip", filename, len(file_bytes), "bytes")
            parts = []
            fields = [
                ("chatId", chat_id),
                ("caption", body),
                ("fileName", filename),
            ]
            for name, value in fields:
                parts.append(
                    f"--{boundary}\r\nContent-Disposition: form-data; "
                    f'name="{name}"\r\n\r\n{value}\r\n'.encode()
                )
            parts.append(
                f"--{boundary}\r\nContent-Disposition: form-data; "
                f'name="file"; filename="{filename}"\r\n'
                f"Content-Type: {mime}\r\n\r\n".encode()
                + file_bytes
                + b"\r\n"
            )
            parts.append(f"--{boundary}--\r\n".encode())
            req = urllib.request.Request(
                f"{base}/sendFileByUpload/{token}",
                data=b"".join(parts),
                headers={
                    "Content-Type": f"multipart/form-data; boundary={boundary}"
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                result = json.loads(resp.read().decode())
            if not result.get("idMessage"):
                raise RuntimeError(f"GREEN-API video response: {result}")
            print("[WhatsApp] GREEN-API video sent to", number)
        except Exception as e:
            print("[WhatsApp error] GREEN-API video failed:", e)
    return True


def _voice_call(client, number, message, label):
    """Custom TwiML <Say> call speaking our exact message."""
    twilio_number = os.environ.get("TWILIO_NUMBER", "").strip()
    if not twilio_number:
        return False
    from urllib.parse import urlencode
    twiml_url = "https://twimlets.com/message?" + urlencode(
        {"Message[0]": message}
    )
    client.calls.create(to=number, from_=twilio_number, url=twiml_url)
    print(f"[Twilio] {label} voice call started to", number)
    return True



def _green_base():
    instance = os.environ.get("GREEN_API_INSTANCE_ID", "").strip()
    token = os.environ.get("GREEN_API_TOKEN", "").strip()
    api_url = os.environ.get("GREEN_API_URL", "https://api.green-api.com").strip().rstrip("/")
    return instance, token, f"{api_url}/waInstance{instance}"


def _green_verify_buttons(number, place):
    """Send tappable Verify / Deny reply buttons in WhatsApp."""
    import urllib.request
    instance, token, base = _green_base()
    if not instance or not token:
        return False
    chat_id = re.sub(r"\D", "", number or "") + "@c.us"
    payload = {
        "chatId": chat_id,
        "header": "Police Verification",
        "body": f"Accident detected at {place}. Please verify the video above.",
        "footer": "Tap Verify to call the ambulance, or Deny for false alarm.",
        "buttons": [
            {"buttonId": "verify", "buttonText": "Verify"},
            {"buttonId": "deny", "buttonText": "Deny"},
        ],
    }
    req = urllib.request.Request(
        f"{base}/sendInteractiveButtonsReply/{token}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            result = json.loads(resp.read().decode())
        print("[WhatsApp] Verify/Deny buttons sent:", result.get("idMessage"))
        return bool(result.get("idMessage"))
    except Exception as e:
        print("[WhatsApp error] buttons failed, reply VERIFY/DENY still works:", e)
        return False


def _decision_from_text(text):
    clean = re.sub(r"[^A-Z]", "", (text or "").upper())
    if clean in ("VERIFY", "YES", "CONFIRM"):
        return "verify"
    if clean in ("DENY", "NO", "REJECT", "FALSEALARM"):
        return "deny"
    return None


def _notification_decision(body, police_chat, started):
    """Return (decision, text) only for a fresh reply in the police chat.

    Only the reply's own fields are read. Quoted/original button messages
    are ignored, so their "Verify"/"Deny" labels can never be mistaken
    for the police decision, and a "yes" in some other chat cannot
    trigger the ambulance.
    """
    if body.get("typeWebhook") not in (
            "incomingMessageReceived", "outgoingMessageReceived"):
        return None, ""
    try:
        fresh = int(body.get("timestamp") or 0) >= started
    except (TypeError, ValueError):
        fresh = False
    sender_data = body.get("senderData") or {}
    sender = sender_data.get("chatId", "")
    if not fresh or not police_chat or police_chat not in (
            sender, sender_data.get("sender", "")):
        return None, ""

    candidates = []

    def collect(obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key in ("quotedMessage", "quotedMessageData"):
                    continue
                if key in ("selectedButtonId", "selectedDisplayText",
                           "selectedId", "textMessage") and isinstance(value, str):
                    candidates.append(value)
                elif key == "text" and isinstance(value, str):
                    candidates.append(value)
                else:
                    collect(value)
        elif isinstance(obj, list):
            for value in obj:
                collect(value)

    collect(body.get("messageData") or {})
    for text in candidates:
        decision = _decision_from_text(text)
        if decision:
            return decision, text
    return None, candidates[0] if candidates else ""


def ensure_green_notification_settings():
    """Enable only the GREEN-API notifications the Verify reply needs.

    Self-chat replies arrive as outgoingMessageReceived, so
    outgoingMessageWebhook must be on. Everything else is off:
    outgoing status notifications (outgoingWebhook) and API-message
    copies flooded the queue ahead of the police Verify reply in the
    2026-12-27 live test. Settings take up to 5 minutes to apply, so
    app.py calls this at startup, before any detection is run.
    The v3 flag forces one re-apply on laptops where the old v2 flag
    file already exists but the settings never took effect.
    """
    import urllib.request
    instance, token, base = _green_base()
    if not instance or not token:
        return False
    flag = ".green_settings_done_v3"
    if os.path.exists(flag):
        return True
    try:
        req = urllib.request.Request(
            f"{base}/setSettings/{token}",
            data=json.dumps({
                "incomingWebhook": "yes",
                "outgoingWebhook": "no",
                "outgoingMessageWebhook": "yes",
                "outgoingAPIMessageWebhook": "no",
                "pollMessageWebhook": "no",
                "webhookUrl": "",
            }).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(req, timeout=40) as resp:
            resp.read()
        open(flag, "w").write("done")
        print("[WhatsApp] notification settings v3 saved "
              "(status/API notifications off); they apply within 5 minutes")
        return True
    except Exception as e:
        print("[WhatsApp] could not save notification settings:", e)
        return False


# One receive+delete at a time: the startup drain and the decision
# listener must never pop the same notification twice.
_queue_lock = threading.Lock()


def _pop_notification(base, token, receive_timeout=2, preserve=None):
    """Receive one queued notification and delete it from the queue.

    preserve(body) -> True leaves the notification in the queue (used
    for fresh replies that arrived after detection started, so a
    Verify tap is never drained away). Returns (body, preserved);
    body is None when the queue is empty.
    """
    import urllib.request
    with _queue_lock:
        req = urllib.request.Request(
            f"{base}/receiveNotification/{token}"
            f"?receiveTimeout={receive_timeout}", method="GET")
        with urllib.request.urlopen(req, timeout=receive_timeout + 10) as resp:
            raw = resp.read().decode().strip()
        if not raw or raw == "null":
            return None, False
        note = json.loads(raw)
        receipt = note.get("receiptId")
        body = note.get("body") or {}
        if preserve is not None and preserve(body):
            return body, True
        if receipt is not None:
            try:
                urllib.request.urlopen(urllib.request.Request(
                    f"{base}/deleteNotification/{token}/{receipt}",
                    method="DELETE"), timeout=15).read()
            except Exception:
                pass
        return body, False


def drain_green_notification_queue(before_timestamp=None, max_items=2000,
                                   time_budget_seconds=180):
    """Clear old notifications queued before before_timestamp.

    Old outgoingMessageStatus / other-chat notifications otherwise sit
    ahead of the police Verify reply and delay it for minutes. A
    notification at/after before_timestamp is left in the queue and
    draining stops, so a fresh Verify is never deleted here; the
    decision listener then receives it normally.
    Returns how many old notifications were removed.
    """
    import time
    instance, token, base = _green_base()
    if not instance or not token:
        return 0
    if before_timestamp is None:
        before_timestamp = int(time.time())
    removed = 0
    deadline = time.time() + time_budget_seconds

    def _is_fresh(body):
        try:
            return int(body.get("timestamp") or 0) >= before_timestamp
        except (TypeError, ValueError):
            return False

    while removed < max_items and time.time() < deadline:
        try:
            body, preserved = _pop_notification(
                base, token, receive_timeout=1, preserve=_is_fresh)
        except Exception as e:
            print("[WhatsApp] queue drain error:", e)
            if "429" in str(e):
                time.sleep(10)
                continue
            break
        if body is None:
            break
        if preserved:
            break
        removed += 1
    if removed:
        print(f"[WhatsApp] queue drain: removed {removed} old "
              "notification(s) queued before detection")
    return removed


def wait_for_police_decision(police_number, location, ambulance_number,
                             timeout_seconds=600, maps_link=None,
                             started_at=None, on_decision=None):
    """Wait for police Verify/Deny in WhatsApp, then call ambulance.

    Uses the GREEN-API notification queue only (chat-history polling
    hit GREEN-API's 429 rate limit). Self-chat replies arrive as
    outgoingMessageReceived once outgoingMessageWebhook is enabled.

    started_at is when listening began (app.py starts this listener
    BEFORE sending the police message, so a quick Verify tap during
    the slow video upload is not missed). Backlog queued before
    started_at is drained first; a Verify arriving during the drain
    is preserved, never deleted. on_decision(decision) must return
    True only for the first decision, so the dashboard Verify button
    and a WhatsApp Verify can never call the ambulance twice.
    """
    import time
    instance, token, base = _green_base()
    if not instance or not token:
        return
    police_chat = re.sub(r"\D", "", police_number or "") + "@c.us"
    started = int(started_at) if started_at else int(time.time()) - 5
    deadline = time.time() + timeout_seconds
    print("[WhatsApp] waiting for police Verify/Deny reply...")
    ensure_green_notification_settings()
    # Fast-clear the pre-detection backlog (status/other-chat flood).
    # Anything fresh (>= started) is preserved for the loop below.
    drain_green_notification_queue(before_timestamp=started)

    skipped = 0
    while time.time() < deadline:
        try:
            body, _ = _pop_notification(base, token, receive_timeout=2)
        except Exception as e:
            print("[WhatsApp] reply poll error:", e)
            if "429" in str(e):
                print("[WhatsApp] rate limited, waiting 30 seconds...")
                time.sleep(30)
            else:
                time.sleep(1)
            continue
        if body is None:
            continue  # receiveTimeout already waited; poll again
        # Notification already deleted from queue; handle it now with
        # no sleep, so a flooded queue is processed as fast as possible.
        decision, text = _notification_decision(body, police_chat, started)
        sender = (body.get("senderData") or {}).get("chatId", "")
        if decision or sender == police_chat:
            print("[WhatsApp] police chat reply:",
                  body.get("typeWebhook"), repr(text),
                  "->", decision or "no decision")
        else:
            skipped += 1
            if skipped % 50 == 0:
                print(f"[WhatsApp] skipped {skipped} status/other-chat "
                      "notification(s) while waiting for Verify")
        if decision == "verify":
            if on_decision is not None and not on_decision("verify"):
                print("[WhatsApp] Verify already handled on dashboard; "
                      "ambulance not called again.")
                return
            print("[WhatsApp] Police VERIFIED. Calling ambulance.")
            call_ambulance(ambulance_number=ambulance_number,
                           location=location, maps_link=maps_link)
            return
        if decision == "deny":
            if on_decision is not None:
                on_decision("deny")
            print("[WhatsApp] Police DENIED. Ambulance not called.")
            return
    print("[WhatsApp] police reply wait timed out; "
          "ambulance not called automatically.")


def send_to_police(police_number, clip_path, location, maps_link=None):
    """Step 1: alert Police (Number 1) for verification."""
    client = _twilio_client()
    number = police_number or os.environ.get("POLICE_NUMBER", "")
    place = _clean_location(location)
    if client is None or not number:
        print("[TODO] Twilio not configured — would send to police:", number, clip_path, place)
        return False
    # Location goes to police with the clip (manual location in
    # Phase 1), including a Google Maps link made from it.
    link = maps_link or _maps_link(place)
    details = (
        f"Location: {place}. Google Maps: {link} "
        "Please verify the WhatsApp message or video of the accident. "
        "Tap Verify below, or reply VERIFY. "
        "Tap Deny, or reply DENY if it is a false alarm."
    )
    # Police verification comes first: voice call to police, then
    # WhatsApp/SMS attempt. Ambulance is called only after the
    # Police verified button is clicked on the dashboard.
    voice_ok = False
    try:
        voice_ok = _voice_call(
            client, number, _police_voice_message(place), "Police"
        )
    except Exception as e:
        print("[Twilio error] police voice call failed:", e)
    try:
        if _green_whatsapp(number, f"Accident detected at {place}. {details}", clip_path=clip_path) or _meta_whatsapp(
            number,
            f"Accident detected at {place}. {details}",
            clip_path=clip_path,
        ):
            _green_verify_buttons(number, place)
            return True
    except Exception as e:
        print("[WhatsApp error] GREEN-API police message failed:", e)
    try:
        if _send_whatsapp_template(client, number, place, details):
            return True
        _send_whatsapp_freeform(
            client, number,
            f"Accident detected at {place}. {details} Clip: {clip_path}.",
        )
        return True
    except Exception as e:
        print("[Twilio error] police WhatsApp failed, using SMS:", e)
    try:
        _send_sms(
            client, number,
            f"Accident detected at {place}. Location: {place}. Google Maps: {link} Please verify the WhatsApp message or video of the accident. Clip: {clip_path}.",
        )
        return True
    except Exception as e:
        print("[Twilio error] police SMS failed:", e)
        return voice_ok


def call_ambulance(ambulance_number, location, maps_link=None):
    """Step 2 — only after police verification: voice call + message."""
    client = _twilio_client()
    number = ambulance_number or os.environ.get("AMBULANCE_NUMBER", "")
    twilio_number = os.environ.get("TWILIO_NUMBER", "").strip()
    place = _clean_location(location)
    if client is None or not number:
        print("[TODO] Twilio not configured — would call ambulance:", number, place)
        return False

    # Voice call: custom TwiML <Say> is supported on trial, so point
    # Twilio at a public TwiML URL that speaks our exact message.
    # The Twilio sample template ignores our text and speaks an
    # upgrade message, so it is only a fallback so the phone rings.
    if twilio_number:
        from urllib.parse import urlencode
        twiml_url = "https://twimlets.com/message?" + urlencode(
            {"Message[0]": _voice_message(place)}
        )
        try:
            client.calls.create(
                to=number,
                from_=twilio_number,
                url=twiml_url,
            )
            print("[Twilio] Ambulance voice call started to", number)
        except Exception as e:
            print("[Twilio error] custom voice call failed, using sample:", e)
            try:
                client.calls.create(
                    to=number,
                    from_=twilio_number,
                    url=(
                        "https://webhooks.twilio.com/v1/Voice/Template/"
                        "voice_text_to_speech"
                    ),
                )
                print("[Twilio] Ambulance sample voice call started to", number)
            except Exception as e2:
                print("[Twilio error] ambulance voice call failed:", e2)

    details = (
        "Police verification completed. Reach as soon as possible. "
        f"Google Maps: {maps_link or _maps_link(place)} "
        "Video of the accident: static/clip.mp4"
    )
    try:
        if _green_whatsapp(number, f"Accident is detected near {place}. {details}", clip_path=_latest_clip()) or _meta_whatsapp(
            number,
            f"Accident is detected near {place}. {details}",
            clip_path=_latest_clip(),
        ):
            return True
    except Exception as e:
        print("[WhatsApp error] GREEN-API ambulance message failed:", e)
    try:
        if _send_whatsapp_template(client, number, place, details):
            return True
        return _send_whatsapp_freeform(
            client, number,
            f"Accident is detected near {place}. {details}",
        )
    except Exception as e:
        print("[Twilio error] ambulance WhatsApp failed, using SMS:", e)
    try:
        return _send_sms(
            client, number,
            f"Accident is detected near {place}. Police verification completed. Reach as soon as possible. Google Maps: {maps_link or _maps_link(place)} Video of the accident: static/clip.mp4",
        )
    except Exception as e:
        print("[Twilio error] ambulance SMS failed:", e)
        return False
