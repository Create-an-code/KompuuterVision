import cv2
import argparse
import os
from datetime import datetime

def main(server_url):
    cap = cv2.VideoCapture(server_url)
    if not cap.isOpened():
        print(f"Failed to connect to stream at {server_url}")
        return

    # 🔹 Set fixed save directory
    save_dir = "/home/user/pyv/photos"
    os.makedirs(save_dir, exist_ok=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        cv2.imshow("Webcam Stream", frame)

        key = cv2.waitKey(1) & 0xFF

        # Press SPACE to save a photo
        if key == ord(' '):
            filename = datetime.now().strftime("%Y%m%d_%H%M%S") + ".jpg"
            filepath = os.path.join(save_dir, filename)
            cv2.imwrite(filepath, frame)
            print(f"Saved {filepath}")

        # Press ESC to exit
        elif key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://192.168.0.199:8080/video',
                        help='URL of the webcam stream server')
    args = parser.parse_args()
    main(args.url)
