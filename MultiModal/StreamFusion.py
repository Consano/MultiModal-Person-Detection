"""PC debug tool for MultiModal.ino.

Sends 'd' to start the board's debug output, saves every CSV row to a log file and shows a
one-line live summary. If the sketch was built with PC_DEBUG_VIDEO 1, the camera frames are
shown in a window as well (needs opencv-python and numpy).

Ground-truth labelling for accuracy tests: press these keys while the script runs (in the
console window, or in the video window if video is on). Each CSV row is saved with the label
and trial that are active when it arrives; analyze_logs.py then scores the logs.

    p   a person is present          n   no person present
    u   unlabelled (left out of the accuracy results, e.g. while setting up)
    t   start the next trial

Stop with Ctrl+C, or 'q' in the video window ('s' there saves a snapshot).

Audio recording: with --audio the board also streams the raw microphone audio (after
AUDIO_GAIN, the same samples the model sees). It is saved as <log>.wav (16 kHz, 16-bit mono),
with <log>_audio.csv giving the label and trial for each block of samples, so the recording can
be cut into labelled clips (e.g., for Edge Impulse) or replayed through the model.

Requirements:  pip install pyserial              (always)
               pip install opencv-python numpy   (only for the video window)

Set SERIAL_PORT below (or pass --port) before running, and close the Arduino Serial Monitor
first, as only one program can have the port open at a time.
"""
import argparse
import os
import sys
import time
import wave

import serial

# ----------------------------------------------------------------------------- settings
SERIAL_PORT = "COM11"                                 # e.g. "COM5" on Windows, "/dev/ttyACM0" on Linux
BAUD_RATE = 921600                                    # USB serial: any value works, kept to match the sketch
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")   # CSV logs and snapshots
DISPLAY_SCALE = 3                                     # video window size multiplier

# Label written to the log for each key. "" (unlabelled) rows are left out by analyze_logs.py.
LABEL_KEYS = {"p": "person", "n": "none", "u": ""}


class Labels:
    """The ground truth applied to incoming rows: label and trial number."""

    def __init__(self, label=""):
        self.label, self.trial = label, 1

    def key(self, ch):
        """Handle one key press. Returns True if it changed something."""
        if ch in LABEL_KEYS:
            self.label = LABEL_KEYS[ch]
        elif ch == "t":
            self.trial += 1
        else:
            return False
        print(f"\n>> label: {self.label or 'unlabelled'}   trial: {self.trial}")
        return True

    def fields(self):
        return [self.label, str(self.trial)]


def console_keys():
    """Key presses waiting in the console (Windows only; elsewhere use the video window)."""
    try:
        import msvcrt
    except ImportError:
        return []
    keys = []
    while msvcrt.kbhit():
        keys.append(msvcrt.getwch().lower())
    return keys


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
        # Imported here so the CSV logging works on a PC without OpenCV installed.
        import cv2
        import numpy as np
        self.cv2, self.np = cv2, np
        self.last = None
        self.pressed = []                # label keys pressed in this window, read by main()

    def show(self, w, h, data, row):
        cv2 = self.cv2
        img = self.np.frombuffer(data, dtype=self.np.uint8).reshape(h, w)
        # Nearest-neighbour scaling keeps the pixels sharp, which makes the 160x120 frame readable.
        img = cv2.resize(img, (w * DISPLAY_SCALE, h * DISPLAY_SCALE), interpolation=cv2.INTER_NEAREST)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if row:                                       # latest CSV row: draw the result on top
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
        if key not in (0xFF, ord("q"), ord("s")):     # 0xFF = no key pressed
            self.pressed.append(chr(key).lower())
        if key == ord("s"):
            path = os.path.join(LOG_DIR, f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}.png")
            print("\nSaved" if cv2.imwrite(path, img) else "\nCould not save", path)
        return key != ord("q")                        # False ends the session

    def close(self):
        self.cv2.destroyAllWindows()


def read_exact(ser, n):
    """Read exactly n bytes, or fewer if the board stops sending for 2 seconds."""
    data = bytearray()
    deadline = time.time() + 2.0
    while len(data) < n and time.time() < deadline:
        data.extend(ser.read(n - len(data)))
    return bytes(data)


def main():
    """Start the debug stream, then read and sort the board's lines until the user stops."""
    parser = argparse.ArgumentParser(description="MultiModal PC debug viewer and logger")
    parser.add_argument("--port", default=SERIAL_PORT)
    parser.add_argument("--label", choices=["person", "none"], default="",
                        help="label to start with (default: unlabelled)")
    parser.add_argument("--audio", action="store_true",
                        help="also record the raw microphone audio to a .wav file")
    args = parser.parse_args()
    labels = Labels(args.label)

    try:
        # The short timeout lets the loop check for label keys at least five times a second.
        ser = serial.Serial(args.port, BAUD_RATE, timeout=0.2)
    except serial.SerialException as e:
        sys.exit(f"Could not open {args.port}: {e}")
    ser.dtr = True                       # the board only sends while DTR is set (port open)

    ser.write(b"x")                      # stop any earlier debug session
    time.sleep(0.3)
    ser.reset_input_buffer()
    ser.write(b"d")
    if args.audio:
        time.sleep(0.2)
        ser.write(b"a")

    log = open_log()
    status = open(os.path.splitext(log.name)[0] + "_status.txt", "w")   # board status + memory
    print("Logging to", log.name)
    print("Keys: p person, n no person, u unlabelled, t next trial")
    columns, row, video = None, None, None             # CSV column names, latest row, video window
    rows = persons = 0
    wav = audio_map = None                            # opened on the first audio block
    audio_next, audio_samples, audio_gaps = None, 0, 0
    try:
        while True:
            # Apply the label keys pressed since the last line, so the next row carries them.
            for ch in console_keys() + (video.pressed if video else []):
                labels.key(ch)
            if video:
                video.pressed.clear()

            line = ser.readline().decode(errors="replace").strip()
            if not line:
                continue
            if line.startswith("#"):                          # status from the board
                print(line[1:].strip())
                status.write(line[1:].strip() + "\n")
                status.flush()
            elif line.startswith("frame,"):                   # CSV header
                columns = line.split(",")
                if log.tell() == 0:
                    log.write(line + ",label,trial\n")
            elif line.startswith("IMG,"):                     # a frame follows
                _, w, h, n = line.split(",")
                data = read_exact(ser, int(n))
                if len(data) == int(n):
                    if video is None:
                        video = VideoWindow()
                    if not video.show(int(w), int(h), data, row):
                        break
            elif line.startswith("AUD,"):                     # raw audio samples follow
                _, first, count = line.split(",")
                first, count = int(first), int(count)
                data = read_exact(ser, count * 2)
                if len(data) != count * 2:
                    continue
                if wav is None:
                    base = os.path.splitext(log.name)[0]
                    wav = wave.open(base + ".wav", "wb")
                    wav.setnchannels(1)
                    wav.setsampwidth(2)
                    wav.setframerate(16000)
                    audio_map = open(base + "_audio.csv", "w")
                    audio_map.write("wav_sample,count,board_sample,label,trial\n")
                if audio_next is not None and first != audio_next:
                    audio_gaps += 1                           # the PC fell behind; samples skipped
                audio_map.write(f"{audio_samples},{count},{first},{labels.label},{labels.trial}\n")
                wav.writeframesraw(data)
                audio_samples += count
                audio_next = first + count
            elif columns and line[0].isdigit():               # CSV row
                values = line.split(",")
                if len(values) != len(columns):
                    continue                                  # partial line after a resync
                log.write(",".join([line] + labels.fields()) + "\n")
                row = dict(zip(columns, values))
                rows += 1
                persons += row["person"] == "1"
                print(f"\rframe {row['frame']:>6}  {row['fps']:>5} fps  cam {row['camera'] or '-':>3}  "
                      f"mic {row['audio'] or '-':>3}  fused {row['fused']:>3}  {row['rule']:<10}  "
                      f"{'PERSON' if row['person'] == '1' else 'no person':<9}  "
                      f"[{labels.label or 'unlabelled'}]   ", end="", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        ser.write(b"x")
        ser.close()
        log.close()
        status.close()
        if wav is not None:
            wav.close()
            audio_map.close()
        if video is not None:
            video.close()
    # The board keeps detecting after 'x' and goes back to printing only the result changes.
    print(f"\n{rows} rows logged ({persons} with a person) to {log.name}")
    if wav is not None:
        print(f"{audio_samples / 16000:.1f} s of audio saved to {os.path.splitext(log.name)[0]}.wav"
              + (f" ({audio_gaps} gaps where audio was dropped)" if audio_gaps else ""))


if __name__ == "__main__":
    main()
