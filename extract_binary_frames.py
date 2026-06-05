import cv2
from pathlib import Path

# ==========================
# CONFIG
# ==========================

INPUT_DATASET = Path("binary_videos")
OUTPUT_DATASET = Path("binary_processed_dataset")

FRAME_INTERVAL = 15
RESIZE_WIDTH = 224
RESIZE_HEIGHT = 224

VIDEO_EXTENSIONS = [
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".webm"
]

# ==========================
# HELPERS
# ==========================

def create_directory(path):
    path.mkdir(parents=True, exist_ok=True)


def extract_frames(video_path, output_folder):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Could not open: {video_path}")
        return 0

    frame_count = 0
    saved_count = 0

    video_name = video_path.stem

    while True:

        success, frame = cap.read()

        if not success:
            break

        if frame_count % FRAME_INTERVAL == 0:

            frame = cv2.resize(
                frame,
                (RESIZE_WIDTH, RESIZE_HEIGHT)
            )

            filename = (
                f"{video_name}_{saved_count:05d}.jpg"
            )

            output_path = output_folder / filename

            cv2.imwrite(
                str(output_path),
                frame
            )

            saved_count += 1

        frame_count += 1

    cap.release()

    return saved_count


# ==========================
# MAIN
# ==========================

def process_split(split_name):

    print(f"\nProcessing {split_name.upper()}")

    split_input = INPUT_DATASET / split_name
    split_output = OUTPUT_DATASET / split_name

    total_frames = 0
    total_videos = 0

    for class_name in ["real", "deepfake"]:

        class_input = split_input / class_name
        class_output = split_output / class_name

        create_directory(class_output)

        if not class_input.exists():

            print(
                f"Missing folder: {class_input}"
            )

            continue

        videos = []

        for ext in VIDEO_EXTENSIONS:
            videos.extend(
                class_input.rglob(f"*{ext}")
            )

        print(
            f"{class_name}: {len(videos)} videos"
        )

        for video_path in videos:

            frames_saved = extract_frames(
                video_path,
                class_output
            )

            total_frames += frames_saved
            total_videos += 1

            print(
                f"Processed: {video_path.name}"
                f" | Frames: {frames_saved}"
            )

    print("\nFinished")
    print("Videos:", total_videos)
    print("Frames:", total_frames)


if __name__ == "__main__":

    create_directory(
        OUTPUT_DATASET
    )

    process_split("train")
    process_split("validation")
    process_split("test")

    print("\nFrame extraction complete.")