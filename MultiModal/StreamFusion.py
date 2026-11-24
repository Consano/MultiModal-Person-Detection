"""PC debug tool for MultiModal.ino.

Sends 'd' to start the board's debug output, saves every CSV row to a log file and shows a
one-line live summary. If the sketch was built with PC_DEBUG_VIDEO 1, the camera frames are
shown in a window as well (needs opencv-python and numpy).

Stop with Ctrl+C, or 'q' in the video window ('s' there saves a snapshot).
"""
import os
import sys
import time

import serial

# ----------------------------------------------------------------------------- settings
SERIAL_PORT = "COM11"
BAUD_RATE = 921600
LOG_DIR = r"C:\Users\jackk\Desktop\SeniorProject"   # CSV logs and snapshots go here
DISPLAY_SCALE = 3                                     # video window size multiplier


def open_log():
    """Create stream_log_<time>.csv in LOG_DIR (or next to this script if that fails)."""
    name = f"stream_log_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    for folder in (LOG_DIR, os.path.dirname(os.path.abspath(__file__))):
        try:
            os.makedirs(folder, exist_ok=True)
            return open(os.path.join(folder, name), "w", newline="")
        except OSError:
            continue
    sys.exit("Could not create a log file.")


class VideoWindow:
    """Shows grayscale frames with the latest result drawn on top. Created on the first frame."""

    def __init__(self):
        import cv2
        import numpy as np
        self.cv2, self.np = cv2, np
        self.last = None

    def show(self, w, h, data, row):
        cv2 = self.cv2
        img = self.np.frombuffer(data, dtype=self.np.uint8).reshape(h, w)
        img = cv2.resize(img, (w * DISPLAY_SCALE, h * DISPLAY_SCALE), interpolation=cv2.INTER_NEAREST)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if row:
            person = row["person"] == "1"
            color = (0, 200, 0) if person else (0, 0, 220)
            cv2.putText(img, "PERSON" if person else "no person", (8, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            cv2.putText(img, f"cam {row['camera'] or '-'}  mic {row['audio'] or '-'}  fused {row['fused']}"
                             f"  ({row['rule']})  {row['fps']} fps",
                        (8, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        self.last = img
        cv2.imshow("MultiModal debug", img)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            path = os.path.join(LOG_DIR, f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}.png")
            print("\nSaved" if cv2.imwrite(path, img) else "\nCould not save", path)
        return key != ord("q")

    def close(self):
        self.cv2.destroyAllWindows()


def read_exact(ser, n):
    data = bytearray()
    deadline = time.time() + 2.0
    while len(data) < n and time.time() < deadline:
        data.extend(ser.read(n - len(data)))
    return bytes(data)


def main():
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1.0)
    except serial.SerialException as e:
        sys.exit(f"Could not open {SERIAL_PORT}: {e}")
    ser.dtr = True                       # the board only sends while DTR is set (port open)

    ser.write(b"x")                      # stop any earlier debug session
    time.sleep(0.3)
    ser.reset_input_buffer()
    ser.write(b"d")

    log = open_log()
    print("Logging to", log.name)
    columns, row, video = None, None, None
    rows = persons = 0
    try:
        while True:
            line = ser.readline().decode(errors="replace").strip()
            if not line:
                continue
            if line.startswith("#"):                          # status from the board
                print(line[1:].strip())
            elif line.startswith("frame,"):                   # CSV header
                columns = line.split(",")
                if log.tell() == 0:
                    log.write(line + "\n")
            elif line.startswith("IMG,"):                     # a frame follows
                _, w, h, n = line.split(",")
                data = read_exact(ser, int(n))
                if len(data) == int(n):
                    if video is None:
                        video = VideoWindow()
                    if not video.show(int(w), int(h), data, row):
                        break
            elif columns and line[0].isdigit():               # CSV row
                values = line.split(",")
                if len(values) != len(columns):
                    continue                                  # partial line after a resync
                log.write(line + "\n")
                row = dict(zip(columns, values))
                rows += 1
                persons += row["person"] == "1"
                print(f"\rframe {row['frame']:>6}  {row['fps']:>5} fps  cam {row['camera'] or '-':>3}  "
                      f"mic {row['audio'] or '-':>3}  fused {row['fused']:>3}  {row['rule']:<10}  "
                      f"{'PERSON' if row['person'] == '1' else 'no person'}   ", end="", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        ser.write(b"x")
        ser.close()
        log.close()
        if video is not None:
            video.close()
    print(f"\n{rows} rows logged ({persons} with a person) to {log.name}")


if __name__ == "__main__":
    main()
