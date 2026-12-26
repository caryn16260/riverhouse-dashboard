import asyncio
import os
import sys
import tempfile
import json
from datetime import datetime, timezone
from aiohttp import ClientSession
from blinkpy.blinkpy import Blink
from blinkpy.auth import Auth, BlinkTwoFARequiredError
from blinkpy.helpers.util import json_load
from ultralytics import YOLO

OUTPUT_IMG = "channel_cam.jpg"
TEMP_IMG = "temp_cam.jpg"
PERSON_CONFIDENCE = 0.35  # Lower = more cautious about skipping people


def contains_person(image_path: str) -> bool:
    """Returns True if YOLOv8 detects any person (COCO class 0) in the image."""
    model = YOLO("yolov8n.pt")
    results = model.predict(
        source=image_path,
        classes=[0],
        conf=PERSON_CONFIDENCE,
        verbose=False,
    )
    boxes = results[0].boxes
    if boxes is not None and len(boxes) > 0:
        confs = [round(float(c), 2) for c in boxes.conf]
        print(f"Person detected (confidence: {confs}) — skipping upload.")
        return True
    print("No person detected — safe to publish.")
    return False


async def grab_snapshot():
    creds_json = os.environ.get("BLINK_CREDS")
    camera_name = os.environ.get("BLINK_CAMERA_NAME")

    if not creds_json or not camera_name:
        print("Error: BLINK_CREDS and BLINK_CAMERA_NAME secrets must be set.")
        sys.exit(1)

    # Write secret JSON to a temporary file outside the repo
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
        tmp.write(creds_json)
        creds_path = tmp.name

    try:
        async with ClientSession() as session:
            blink = Blink(session=session)
            auth = Auth(await json_load(creds_path), no_prompt=True, session=session)
            blink.auth = auth

            try:
                await blink.start()
            except BlinkTwoFARequiredError:
                print("Blink requested 2FA again. Re-run login_blink.py on your PC and update BLINK_CREDS.")
                sys.exit(1)

            camera = blink.cameras.get(camera_name)
            if not camera:
                available = ", ".join(blink.cameras.keys())
                print(f"Camera '{camera_name}' not found. Available cameras: {available}")
                sys.exit(1)

            print(f"Requesting fresh snapshot from '{camera_name}'...")
            await camera.snap_picture()
            await asyncio.sleep(5)
            await blink.refresh(force=True)
            await camera.image_to_file(TEMP_IMG)

        # Run local person-detection check before replacing channel_cam.jpg
        if contains_person(TEMP_IMG):
            os.remove(TEMP_IMG)
            return

        os.replace(TEMP_IMG, OUTPUT_IMG)
         with open("channel_cam_meta.json", "w") as f:
         json.dump({"captured_at": datetime.now(timezone.utc).isoformat()}, f)
        print(f"Updated {OUTPUT_IMG} successfully.")

    finally:
        if os.path.exists(creds_path):
            os.remove(creds_path)
        if os.path.exists(TEMP_IMG):
            os.remove(TEMP_IMG)


if __name__ == "__main__":
    asyncio.run(grab_snapshot())
