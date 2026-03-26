import json
import os
import threading
import time

import serial

from robot.sensor.sensor import Sensor
from robot.utils.base.data_handler import debug_print


class GloveSensor(Sensor):
    MARKER = b"\xAA\x55\x03\x99"
    TOTAL_LEN = 284  # 130 + 4 + 146 + 4

    def __init__(self, name="glove"):
        super().__init__()
        self.name = name
        self.type = "glove_sensor"
        self.collect_info = None

        self.left_port = None
        self.right_port = None
        self.baud_rate = None

        self.left_ser = None
        self.right_ser = None
        self._running = False
        self._threads = []

        self._left_raw = bytearray()
        self._right_raw = bytearray()
        self._lock = threading.Lock()

        self._left_calib = None
        self._right_calib = None
        self._episode_valid_frame_count = 0
        self._episode_start_monotonic = None
        self._drop_pending_on_next_get = True
        self._left_pending_frames = []
        self._right_pending_frames = []

        # Per-hand stream start latch: wait for first marker+hand header, then parse continuously.
        self._left_started = False
        self._right_started = False

        self._pair_mode = "bluetooth"

    @staticmethod
    def _frame_to_hex(frame_bytes):
        return " ".join(f"{x:02X}" for x in frame_bytes) + " AA 55 03 99"

    @staticmethod
    def _clamped_subtract(raw_slice, calib_slice):
        return bytes(max(0, raw_slice[i] - calib_slice[i]) for i in range(len(raw_slice)))

    def _clear_stream_state(self):
        self._left_raw.clear()
        self._right_raw.clear()
        self._left_started = False
        self._right_started = False
        self._left_pending_frames = []
        self._right_pending_frames = []

    def set_up(
        self,
        left_port,
        right_port,
        baud_rate,
        calibration_path=None,
        pair_mode="bluetooth",
    ):
        if baud_rate is None or baud_rate <= 0:
            raise ValueError("baud_rate must be configured and > 0")
        self.left_port = left_port
        self.right_port = right_port
        self.baud_rate = baud_rate
        pair_mode = str(pair_mode).strip().lower()
        self._pair_mode = pair_mode if pair_mode in {"bluetooth", "usb"} else "bluetooth"

        self._left_calib, self._right_calib = self._load_calibration(calibration_path)

        self.cleanup()
        self._running = True

        self._threads = [
            threading.Thread(target=self._read_serial, args=(self.left_port, "left"), daemon=True),
            threading.Thread(target=self._read_serial, args=(self.right_port, "right"), daemon=True),
        ]
        for thread in self._threads:
            thread.start()

        debug_print(
            self.name,
            f"set_up success: left={left_port}, right={right_port}, baud={baud_rate}, pair_mode={self._pair_mode}",
            "INFO",
        )

    def _load_calibration(self, calibration_path):
        left_calib, right_calib = None, None

        if calibration_path is None:
            debug_print(self.name, "calibration_path is None, will use raw glove data", "WARNING")
            return left_calib, right_calib

        if not os.path.exists(calibration_path):
            debug_print(self.name, f"calibration file not found: {calibration_path}, will use raw glove data", "WARNING")
            return left_calib, right_calib

        try:
            with open(calibration_path, "r", encoding="utf-8") as f:
                calib = json.load(f)
            if "left_hand" in calib:
                left_calib = [int(x, 16) for x in calib["left_hand"]]
            if "right_hand" in calib:
                right_calib = [int(x, 16) for x in calib["right_hand"]]
            debug_print(self.name, f"load calibration from {calibration_path}", "INFO")
        except Exception as e:
            debug_print(self.name, f"parse calibration failed: {e}, will use raw glove data", "WARNING")
            left_calib, right_calib = None, None

        return left_calib, right_calib

    def _read_serial(self, port, hand):
        try:
            ser = serial.Serial(port, self.baud_rate, timeout=0.1)
            if hand == "left":
                self.left_ser = ser
            else:
                self.right_ser = ser
        except Exception as e:
            debug_print(self.name, f"[{hand}] serial open failed on {port}: {e}", "ERROR")
            return

        while self._running:
            try:
                chunk = ser.read(ser.in_waiting or 1024)
                if not chunk:
                    continue

                with self._lock:
                    if hand == "left":
                        self._left_raw.extend(chunk)
                    else:
                        self._right_raw.extend(chunk)
            except Exception as e:
                debug_print(self.name, f"[{hand}] serial read failed: {e}", "ERROR")
                break

    def reset_stream(self):
        with self._lock:
            self._clear_stream_state()
            self._episode_valid_frame_count = 0
            self._episode_start_monotonic = None
            # reset() is called before waiting Enter; drop any bytes accumulated during waiting
            # at the first post-start get_information() call.
            self._drop_pending_on_next_get = True

    def get_episode_valid_frame_count(self):
        with self._lock:
            return self._episode_valid_frame_count

    def get_episode_elapsed_seconds(self):
        with self._lock:
            if self._episode_start_monotonic is None:
                return 0.0
            return max(0.0, time.monotonic() - self._episode_start_monotonic)

    def _extract_frames(self, raw_bytes, hand, calib_data, started):
        header1 = b"\x01\x01" if hand == "left" else b"\x01\x02"
        header2 = b"\x02\x01" if hand == "left" else b"\x02\x02"
        sync = self.MARKER + header1

        buf = bytes(raw_bytes)
        valid_frames = []

        if not started:
            sync_idx = buf.find(sync)
            if sync_idx < 0:
                # Keep tail bytes for possible cross-chunk sync marker match.
                keep = max(0, len(sync) - 1)
                return valid_frames, bytearray(buf[-keep:] if keep > 0 else b""), started
            # Discard marker itself; first valid frame starts at header1.
            buf = buf[sync_idx + len(self.MARKER) :]
            started = True

        while len(buf) >= self.TOTAL_LEN:
            c1 = buf[0:130]
            m1 = buf[130:134]
            c2 = buf[134:280]
            m2 = buf[280:284]

            if c1.startswith(header1) and m1 == self.MARKER and c2.startswith(header2) and m2 == self.MARKER:
                if calib_data and len(calib_data) == 256:
                    p1_raw = c1[2:130]
                    p2_raw = c2[2:130]

                    p1_cal = self._clamped_subtract(p1_raw, calib_data[0:128])
                    # Only calibrate the 128 glove bytes in second half; keep last 16 gyro bytes raw.
                    p2_cal = self._clamped_subtract(p2_raw, calib_data[128:256])
                    gyro = c2[130:146]

                    f1 = self._frame_to_hex(c1[:2] + p1_cal)
                    f2 = self._frame_to_hex(c2[:2] + p2_cal + gyro)
                else:
                    f1 = self._frame_to_hex(c1)
                    f2 = self._frame_to_hex(c2)

                valid_frames.append(f"{f1} {f2}")
                buf = buf[self.TOTAL_LEN:]
            else:
                # Byte-shift resync inside stream on corruption/noise.
                buf = buf[1:]

        return valid_frames, bytearray(buf), started

    def get_information(self):
        with self._lock:
            if self._drop_pending_on_next_get:
                self._clear_stream_state()
                self._episode_start_monotonic = time.monotonic()
                self._drop_pending_on_next_get = False

            left_frames, left_remainder, self._left_started = self._extract_frames(
                self._left_raw, "left", self._left_calib, self._left_started
            )
            right_frames, right_remainder, self._right_started = self._extract_frames(
                self._right_raw, "right", self._right_calib, self._right_started
            )

            self._left_raw = left_remainder
            self._right_raw = right_remainder

            # Keep unmatched frames across cycles to avoid frame loss at lower save_freq.
            if self._left_pending_frames:
                left_frames = self._left_pending_frames + left_frames
            if self._right_pending_frames:
                right_frames = self._right_pending_frames + right_frames

            if self._pair_mode == "usb":
                if len(left_frames) > len(right_frames):
                    drop_n = len(left_frames) - len(right_frames)
                    left_frames = left_frames[drop_n:]
                elif len(right_frames) > len(left_frames):
                    drop_n = len(right_frames) - len(left_frames)
                    right_frames = right_frames[drop_n:]

            frame_count = min(len(left_frames), len(right_frames))
            paired_left_frames = left_frames[:frame_count]
            paired_right_frames = right_frames[:frame_count]

            self._left_pending_frames = left_frames[frame_count:]
            self._right_pending_frames = right_frames[frame_count:]

        data = {
            # Return bytes instead of Python str to keep HDF5 dtype compatible.
            "left_glove": (" ".join(paired_left_frames) + (" " if len(paired_left_frames) > 0 else "")).encode("ascii", errors="ignore"),
            "right_glove": (" ".join(paired_right_frames) + (" " if len(paired_right_frames) > 0 else "")).encode("ascii", errors="ignore"),
            "frame_count": frame_count,
        }

        with self._lock:
            self._episode_valid_frame_count += frame_count

        return data

    def cleanup(self):
        self._running = False

        if self.left_ser is not None:
            try:
                self.left_ser.close()
            except Exception:
                pass
            self.left_ser = None

        if self.right_ser is not None:
            try:
                self.right_ser.close()
            except Exception:
                pass
            self.right_ser = None
