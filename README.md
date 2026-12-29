# Accident Detection & Traffic Management System

AI-based mini project that detects road accidents from video and alerts police and ambulance automatically.

Road accidents need quick response. Many times, police and ambulance reach late because information reaches them late. This system detects a possible accident from CCTV / uploaded video and sends the alert immediately, with police verification before calling the ambulance.

## Screenshots

### Dashboard
![Dashboard](images/dashboard.jpg)

### Accident Detection Output
![Accident detection output](images/accident-detection-output.jpg)

### WhatsApp Police Verification
![WhatsApp police verification](images/whatsapp-police-verification.jpg)

### Twilio
![Twilio](images/twilio.jpg)

## How It Works

1. User uploads a video or pastes a YouTube CCTV video link and enters the location.
2. **YOLOv8** detects vehicles and persons in the video frames.
3. If two vehicles overlap strongly, or a person overlaps with a vehicle, the system flags a possible accident.
4. Accident screenshot and a short video clip are generated.
5. **Twilio** makes an automatic voice call to the police.
6. **GREEN-API** sends the WhatsApp video clip, location and Google Maps link to the police with Verify / Deny buttons.
7. Police taps **Verify**.
8. Ambulance gets an automatic Twilio voice call and WhatsApp location.
9. Police reaches the spot fast using the Maps link and clears traffic, so the ambulance is not delayed. This is the traffic management part.

## Techniques Used and Why

| Technique | Why it is used |
|---|---|
| YOLOv8 object detection | Detects car, motorcycle, bus, truck and person fast, in real time |
| OpenCV video processing | Reads video frame by frame and draws detection boxes |
| Vehicle overlap detection | Strong overlap of two vehicle boxes indicates a possible crash |
| Person-vehicle hit detection | Person box overlapping a car/bus/truck indicates a person-hit accident |
| False alarm reduction | Rider-on-motorcycle pairs are ignored, duplicate boxes are removed, and 2 hits are required |
| Flask web dashboard | Connects the user interface, detection and alert system |
| yt-dlp | Downloads the video when a YouTube link is given |
| FFmpeg clip generation | Creates a WhatsApp-playable H.264 accident clip |
| Twilio voice calls | Computer has no SIM, so Twilio makes automatic police and ambulance calls over the internet |
| GREEN-API WhatsApp | Sends video, location, Maps link and Verify/Deny buttons to police WhatsApp |
| Police verification | Ambulance is called only after police verification, avoiding false ambulance calls |
| Google Maps location sharing | Police reaches the exact spot fast and clears traffic |
| SQLite database | Stores accident incident records |

## Technologies

- Python
- Flask
- YOLOv8 (Ultralytics, pretrained `yolov8n.pt`)
- OpenCV
- HTML, CSS, JavaScript
- SQLite
- Twilio (voice calls)
- GREEN-API (WhatsApp)
- yt-dlp
- FFmpeg / imageio-ffmpeg

## Tested Result

Tested with 10 signal CCTV sample videos: 7 accident videos and 3 normal videos. All 7 accidents were detected and the 3 normal videos gave no false alert in this test. The WhatsApp Verify flow and Twilio voice calls were live-tested.

Note: this is a college mini-project demo using sample CCTV videos and a pretrained YOLOv8 model with an overlap rule. It is not a custom-trained accident classifier.

## Setup

```bash
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in your own Twilio and GREEN-API details. Never commit your real `.env` file.

```bash
python app.py
```

Open `http://127.0.0.1:5000` in the browser.

## Future Scope

Smart AI camera at traffic signals: the AI chip inside the camera detects the accident while live video goes to police booth software. Nearby police station verifies, then the nearby hospital is alerted automatically, with automatic camera location, battery backup and offline saving.

## Team

- S Gunashree (1AM24AI101)
- Lakshmi (1AM24AI051)
- Nithin Kumar S (1AM24AI069)
- P Krishna Das Nair (1AM24AI072)

Guide: Prof. Meghana Kavuri, Department of AI & ML, AMC Engineering College, Bengaluru.
