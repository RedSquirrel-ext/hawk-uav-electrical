import os
import sys
import argparse
import glob
import time

import cv2
import numpy as np
from ultralytics import YOLO


# ============================================================
# ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description="Optimized YOLO26 Raspberry Pi 5 Camera Detector"
)

parser.add_argument(
    "--model",
    required=True,
    help='Path to YOLO model, e.g. "yolo26n.pt" or NCNN model folder'
)

parser.add_argument(
    "--source",
    required=True,
    help='Source: picamera0, usb0, video.mp4, image.jpg, or folder'
)

parser.add_argument(
    "--thresh",
    type=float,
    default=0.5,
    help="Minimum detection confidence"
)

parser.add_argument(
    "--resolution",
    default="640x360",
    help="Camera/display resolution, e.g. 640x360"
)

parser.add_argument(
    "--imgsz",
    default="320x576",
    help="YOLO inference resolution HEIGHTxWIDTH, e.g. 320x576"
)

parser.add_argument(
    "--display",
    action="store_true",
    help="Show OpenCV display"
)

parser.add_argument(
    "--record",
    action="store_true",
    help="Record annotated video"
)

args = parser.parse_args()


# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = args.model
SOURCE = args.source
CONF_THRESHOLD = args.thresh

# Camera/display resolution
RES_W, RES_H = map(int, args.resolution.lower().split("x"))

# YOLO inference resolution
IMG_H, IMG_W = map(int, args.imgsz.lower().split("x"))

DISPLAY = args.display
RECORD = args.record


# ============================================================
# CHECK MODEL
# ============================================================

if not os.path.exists(MODEL_PATH):
    print("ERROR: Model was not found:")
    print(MODEL_PATH)
    sys.exit(1)


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading YOLO model...")
model = YOLO(MODEL_PATH, task="detect")

labels = model.names

print("Model loaded.")
print(f"Camera resolution: {RES_W}x{RES_H}")
print(f"YOLO inference size: {IMG_W}x{IMG_H}")
print(f"Confidence threshold: {CONF_THRESHOLD}")


# ============================================================
# DETERMINE SOURCE TYPE
# ============================================================

img_ext_list = [
    ".jpg", ".JPG",
    ".jpeg", ".JPEG",
    ".png", ".PNG",
    ".bmp", ".BMP"
]

vid_ext_list = [
    ".avi", ".mov",
    ".mp4", ".mkv",
    ".wmv"
]


if os.path.isdir(SOURCE):

    source_type = "folder"

elif os.path.isfile(SOURCE):

    _, ext = os.path.splitext(SOURCE)

    if ext in img_ext_list:
        source_type = "image"

    elif ext in vid_ext_list:
        source_type = "video"

    else:
        print(f"Unsupported file type: {ext}")
        sys.exit(1)

elif SOURCE.startswith("usb"):

    source_type = "usb"
    usb_idx = int(SOURCE[3:])


elif SOURCE.startswith("picamera"):

    source_type = "picamera"

else:

    print("Invalid source.")
    print("Examples:")
    print("  picamera0")
    print("  usb0")
    print("  test.mp4")
    print("  test.jpg")
    sys.exit(1)


# ============================================================
# INITIALIZE IMAGE SOURCES
# ============================================================

if source_type == "image":

    imgs_list = [SOURCE]


elif source_type == "folder":

    imgs_list = []

    filelist = glob.glob(SOURCE + "/*")

    for file in filelist:

        _, file_ext = os.path.splitext(file)

        if file_ext in img_ext_list:
            imgs_list.append(file)


elif source_type == "video":

    cap = cv2.VideoCapture(SOURCE)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, RES_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, RES_H)


elif source_type == "usb":

    cap = cv2.VideoCapture(usb_idx)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, RES_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, RES_H)


elif source_type == "picamera":

    from picamera2 import Picamera2

    print("Starting Raspberry Pi Camera Module 3...")

    picam2 = Picamera2()

    # RGB888 is more efficient for OpenCV than
    # capturing XRGB8888 and converting BGRA -> BGR.
    camera_config = picam2.create_video_configuration(
        main={
            "format": "RGB888",
            "size": (RES_W, RES_H)
        },
        buffer_count=4
    )

    picam2.configure(camera_config)

    picam2.start()

    # Give camera a moment to initialize
    time.sleep(1)

    print("Camera started.")


# ============================================================
# VIDEO RECORDING
# ============================================================

if RECORD:

    if not DISPLAY:
        print("Recording enabled.")

    record_name = "yolo_output.avi"

    record_fps = 30

    recorder = cv2.VideoWriter(
        record_name,
        cv2.VideoWriter_fourcc(*"MJPG"),
        record_fps,
        (RES_W, RES_H)
    )


# ============================================================
# COLORS
# ============================================================

bbox_colors = [
    (164, 120, 87),
    (68, 148, 228),
    (93, 97, 209),
    (178, 182, 133),
    (88, 159, 106),
    (96, 202, 231),
    (159, 124, 168),
    (169, 162, 241),
    (98, 118, 150),
    (172, 176, 184)
]


# ============================================================
# FPS VARIABLES
# ============================================================

pipeline_times = []
inference_times = []

FPS_WINDOW = 30

frame_count = 0
image_count = 0


# ============================================================
# MAIN LOOP
# ============================================================

try:

    while True:

        pipeline_start = time.perf_counter()


        # ----------------------------------------------------
        # CAPTURE FRAME
        # ----------------------------------------------------

        if source_type in ["image", "folder"]:

            if image_count >= len(imgs_list):

                print("Finished processing images.")
                break

            frame = cv2.imread(imgs_list[image_count])

            image_count += 1


        elif source_type == "video":

            ret, frame = cap.read()

            if not ret:
                print("End of video.")
                break


        elif source_type == "usb":

            ret, frame = cap.read()

            if not ret or frame is None:

                print("Unable to read USB camera.")
                break


        elif source_type == "picamera":

            # RGB888 directly from Picamera2
            frame_rgb = picam2.capture_array()

            if frame_rgb is None:

                print("Unable to read Raspberry Pi camera.")
                break

            # OpenCV expects BGR.
            # This is the only color conversion needed.
            frame = cv2.cvtColor(
                frame_rgb,
                cv2.COLOR_RGB2BGR
            )


        # ----------------------------------------------------
        # RESIZE ONLY IF NECESSARY
        # ----------------------------------------------------

        if frame.shape[1] != RES_W or frame.shape[0] != RES_H:

            frame = cv2.resize(
                frame,
                (RES_W, RES_H),
                interpolation=cv2.INTER_LINEAR
            )


        # ----------------------------------------------------
        # YOLO INFERENCE
        # ----------------------------------------------------

        inference_start = time.perf_counter()

        results = model.predict(
            source=frame,

            # Explicit rectangular inference resolution
            imgsz=(IMG_H, IMG_W),

            conf=CONF_THRESHOLD,

            # Limit unnecessary detections
            max_det=20,

            # Keep rectangular input instead of forcing square
            rect=True,

            verbose=False
        )

        inference_end = time.perf_counter()

        inference_time = inference_end - inference_start

        inference_times.append(inference_time)

        if len(inference_times) > FPS_WINDOW:
            inference_times.pop(0)


        # ----------------------------------------------------
        # GET DETECTIONS
        # ----------------------------------------------------

        result = results[0]

        boxes = result.boxes

        object_count = 0


        if boxes is not None and len(boxes) > 0:

            # Convert tensors to NumPy once.
            xyxy = boxes.xyxy.cpu().numpy().astype(np.int32)
            confidences = boxes.conf.cpu().numpy()
            class_ids = boxes.cls.cpu().numpy().astype(np.int32)


            for i in range(len(boxes)):

                conf = float(confidences[i])

                if conf < CONF_THRESHOLD:
                    continue


                xmin, ymin, xmax, ymax = xyxy[i]

                classidx = int(class_ids[i])

                classname = labels[classidx]


                # Count object
                object_count += 1


                # ------------------------------------------------
                # DRAW BOUNDING BOX
                # ------------------------------------------------

                color = bbox_colors[classidx % len(bbox_colors)]

                cv2.rectangle(
                    frame,
                    (xmin, ymin),
                    (xmax, ymax),
                    color,
                    2
                )


                # ------------------------------------------------
                # DRAW LABEL
                # ------------------------------------------------

                label = f"{classname}: {conf * 100:.0f}%"

                label_size, base_line = cv2.getTextSize(
                    label,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    1
                )

                label_ymin = max(
                    ymin,
                    label_size[1] + 10
                )

                cv2.rectangle(
                    frame,
                    (
                        xmin,
                        label_ymin - label_size[1] - 10
                    ),
                    (
                        xmin + label_size[0],
                        label_ymin + base_line - 10
                    ),
                    color,
                    cv2.FILLED
                )

                cv2.putText(
                    frame,
                    label,
                    (
                        xmin,
                        label_ymin - 7
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 0),
                    1,
                    cv2.LINE_AA
                )


        # ----------------------------------------------------
        # CALCULATE FPS
        # ----------------------------------------------------

        pipeline_end = time.perf_counter()

        pipeline_time = pipeline_end - pipeline_start

        pipeline_times.append(pipeline_time)

        if len(pipeline_times) > FPS_WINDOW:
            pipeline_times.pop(0)


        pipeline_fps = 1.0 / np.mean(pipeline_times)

        inference_fps = 1.0 / np.mean(inference_times)


        # ----------------------------------------------------
        # DISPLAY INFORMATION
        # ----------------------------------------------------

        if DISPLAY:

            cv2.putText(
                frame,
                f"Pipeline FPS: {pipeline_fps:.1f}",
                (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"YOLO FPS: {inference_fps:.1f}",
                (10, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Objects: {object_count}",
                (10, 68),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2
            )

            cv2.imshow(
                "YOLO26 Raspberry Pi 5",
                frame
            )


        # ----------------------------------------------------
        # RECORDING
        # ----------------------------------------------------

        if RECORD:

            recorder.write(frame)


        # ----------------------------------------------------
        # KEYBOARD
        # ----------------------------------------------------

        if DISPLAY:

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):

                break

            elif key == ord("p"):

                cv2.imwrite(
                    "capture.png",
                    frame
                )

                print("Saved capture.png")

            elif key == ord("s"):

                print("Paused. Press any key to continue.")

                cv2.waitKey(0)


        frame_count += 1


# ============================================================
# CLEANUP
# ============================================================

except KeyboardInterrupt:

    print("\nStopped by user.")


finally:

    if source_type in ["video", "usb"]:

        cap.release()


    elif source_type == "picamera":

        picam2.stop()


    if RECORD:

        recorder.release()


    cv2.destroyAllWindows()


# ============================================================
# FINAL STATISTICS
# ============================================================

if pipeline_times:

    final_pipeline_fps = 1.0 / np.mean(pipeline_times)

else:

    final_pipeline_fps = 0


if inference_times:

    final_inference_fps = 1.0 / np.mean(inference_times)

else:

    final_inference_fps = 0


print()
print("==============================")
print("YOLO26 PERFORMANCE")
print("==============================")
print(f"Frames processed: {frame_count}")
print(f"Pipeline FPS:     {final_pipeline_fps:.2f}")
print(f"YOLO FPS:         {final_inference_fps:.2f}")
print("==============================")
