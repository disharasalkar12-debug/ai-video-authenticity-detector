from pathlib import Path
import cv2

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

SOURCE = Path("dataset")
DEST = Path("processed_dataset")

FRAME_INTERVAL = 30

for split in ["train", "validation", "test"]:

    split_dir = SOURCE / split

    if not split_dir.exists():
        continue

    for category in split_dir.iterdir():

        if not category.is_dir():
            continue

        output_dir = DEST / split / category.name
        output_dir.mkdir(parents=True, exist_ok=True)

        for video_file in category.iterdir():

            if video_file.suffix.lower() not in VIDEO_EXTENSIONS:
                continue

            cap = cv2.VideoCapture(str(video_file))

            frame_count = 0
            saved_count = 0

            while True:

                success, frame = cap.read()

                if not success:
                    break

                if frame_count % FRAME_INTERVAL == 0:

                    filename = (
                        f"{video_file.stem}_{saved_count:04d}.jpg"
                    )

                    cv2.imwrite(
                        str(output_dir / filename),
                        frame
                    )

                    saved_count += 1

                frame_count += 1

            cap.release()

            print(
                f"{video_file.name} -> {saved_count} frames"
            )

print("Finished.")