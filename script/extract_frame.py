import os
import cv2


def extract_frames(video_path, out_dir, frame_interval=1, time_interval=None):
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("can't open the video")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if time_interval is not None:
        frame_interval = int(fps * time_interval)

    print(f"视频总帧数：{total_frames},帧率：{fps},抽帧间隔：{frame_interval}")

    count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if count % frame_interval == 0:
            frame_path = os.path.join(out_dir, f"frame_{saved_count:04d}.jpg")
            cv2.imwrite(frame_path, frame)
            saved_count += 1
        count += 1

    cap.release()
    print(f"抽帧完成，共保存{saved_count}张图片到{out_dir}")


if __name__ == "__main__":
    video_path = "/the path to the video.mp4"
    output_dir = "extract_frames"
    extract_frames(video_path, output_dir, frame_interval=10)

    # extract_frames(video_path, output_dir, time_interval=0.5)
