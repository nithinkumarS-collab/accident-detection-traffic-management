"""Accident Detection & Traffic Management — beginning (old) method.

Flow:
1. Upload a video file OR give a YouTube link.
2. Enter the accident location manually.
3. Click "Play Video & Run Detection" — YOLOv8 checks the video.
4. If a possible accident is detected, a 10-second clip + snapshot is
   sent to police (Number 1) for verification.
5. Police Decision: Verify -> ambulance (Number 2) is called with the
   manually entered location. Deny -> false alarm, nothing is sent.

Keys/numbers live in .env (see .env.example), never in code.
"""
import os
import threading
import time

from dotenv import load_dotenv
from flask import Flask, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

from alerts import (
    call_ambulance,
    drain_green_notification_queue,
    ensure_green_notification_settings,
    send_to_police,
    wait_for_police_decision,
)
from database import init_db, save_incident
from detection import detect_accident

load_dotenv()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB upload limit

POLICE_NUMBER = os.environ.get("POLICE_NUMBER", "")
AMBULANCE_NUMBER = os.environ.get("AMBULANCE_NUMBER", "")

os.makedirs("uploads", exist_ok=True)
os.makedirs("static", exist_ok=True)
init_db()

# Last detected incident waiting for the police decision.
pending = {"location": None, "clip_path": None, "result": None}
state = {"message": None, "result": None}
_decision_lock = threading.Lock()

# GREEN-API notification settings take up to 5 minutes to apply, so
# save them at startup, before the first detection is run. Also drain
# the old notification backlog now (status/other-chat flood), so it
# cannot sit ahead of the police Verify reply later. Only
# notifications queued before startup are removed.
_startup_at = int(time.time())


def _prepare_whatsapp_queue():
    ensure_green_notification_settings()
    drain_green_notification_queue(before_timestamp=_startup_at)


threading.Thread(target=_prepare_whatsapp_queue, daemon=True).start()


def claim_decision(decision):
    """Take the pending incident for the FIRST police decision only.

    Returns True once; a second Verify (dashboard button after a
    WhatsApp Verify, or the other way round) returns False and must
    not call the ambulance again.
    """
    with _decision_lock:
        if not pending["location"]:
            return False
        location = pending["location"]
        pending["location"] = None
        pending["clip_path"] = None
        pending["result"] = None
    if decision == "verify":
        state["message"] = (
            f"Police verified. Ambulance is being called for {location}."
        )
    else:
        state["message"] = "Police denied. False alarm — ambulance not called."
    return True


def _download_youtube(url):
    """Download a YouTube video with yt-dlp. Returns local file path."""
    import yt_dlp

    out_template = os.path.join("uploads", f"youtube_{int(time.time())}.%(ext)s")
    options = {
        "format": "best[ext=mp4][height<=720]/best[height<=720]/best",
        "outtmpl": out_template,
        "noplaylist": True,
        "quiet": True,
    }
    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=True)
        path = ydl.prepare_filename(info)
    if not os.path.exists(path):
        # yt-dlp may have merged/renamed; find the newest upload instead.
        files = sorted(
            (os.path.join("uploads", f) for f in os.listdir("uploads")),
            key=os.path.getmtime,
        )
        if not files:
            raise RuntimeError("YouTube download did not produce a file.")
        path = files[-1]
    return path


def _police_flow(clip_path, location):
    """Listen for the WhatsApp Verify/Deny reply, and send to police.

    The listener starts FIRST, in its own thread: sending the clip
    (voice call + video upload) is slow, and a Verify tap made while
    it uploads must not be missed.
    """
    started_at = int(time.time()) - 5

    def _listen():
        try:
            wait_for_police_decision(
                police_number=POLICE_NUMBER, location=location,
                ambulance_number=AMBULANCE_NUMBER,
                started_at=started_at, on_decision=claim_decision,
            )
        except Exception as e:
            print("[Alert error] wait_for_police_decision failed:", e)

    threading.Thread(target=_listen, daemon=True).start()
    try:
        send_to_police(police_number=POLICE_NUMBER, clip_path=clip_path,
                       location=location)
    except Exception as e:
        print("[Alert error] send_to_police failed:", e)


@app.route("/")
def index():
    return render_template("index.html", message=state["message"],
                           result=state["result"], pending=pending)


@app.route("/detect", methods=["POST"])
def detect():
    location = (request.form.get("location") or "").strip()
    youtube_url = (request.form.get("youtube_url") or "").strip()
    upload = request.files.get("video")

    if not location:
        state["message"] = "Please enter the location manually first."
        state["result"] = None
        return redirect(url_for("index"))

    video_path = None
    if upload and upload.filename:
        filename = f"{int(time.time())}_{secure_filename(upload.filename)}"
        video_path = os.path.join("uploads", filename)
        upload.save(video_path)
    elif youtube_url:
        try:
            video_path = _download_youtube(youtube_url)
        except Exception as e:
            state["message"] = f"Could not download YouTube video: {e}"
            state["result"] = None
            return redirect(url_for("index"))
    else:
        state["message"] = "Please upload a video or give a YouTube link."
        state["result"] = None
        return redirect(url_for("index"))

    result = detect_accident(video_path)
    result["location"] = location
    state["result"] = result
    state["message"] = result.get("message")

    if result.get("detected"):
        pending["location"] = location
        pending["clip_path"] = result.get("clip_path")
        pending["result"] = result
        save_incident({
            "time": result.get("time"),
            "location": location,
            "confidence": result.get("confidence"),
            "clip_range": result.get("clip_range"),
        })
        # Police first: voice call + WhatsApp clip for verification.
        # Ambulance is called only after police Verify.
        threading.Thread(
            target=_police_flow,
            args=(result.get("clip_path"), location),
            daemon=True,
        ).start()
    else:
        pending["location"] = None
        pending["clip_path"] = None
        pending["result"] = None

    return redirect(url_for("index"))


@app.route("/verify", methods=["POST"])
def verify():
    location = pending["location"]
    if not claim_decision("verify"):
        state["message"] = "No accident is waiting for police verification."
        return redirect(url_for("index"))
    threading.Thread(
        target=call_ambulance,
        kwargs={"ambulance_number": AMBULANCE_NUMBER, "location": location},
        daemon=True,
    ).start()
    return redirect(url_for("index"))


@app.route("/deny", methods=["POST"])
def deny():
    if not claim_decision("deny"):
        state["message"] = "No accident is waiting for police verification."
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
