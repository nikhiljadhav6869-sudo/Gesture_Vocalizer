"""Interactive Windows installer for the dedicated ESP32 reference board."""

import os
from pathlib import Path
import re
import subprocess
import sys

from serial.tools.list_ports import comports


def usb_ports():
    return {
        p.device.upper(): p
        for p in comports()
        if p.vid is not None and re.fullmatch(r"COM[1-9]\d*", p.device, re.I)
    }


def main():
    print("Gesture Vocalizer | ESP32-WROOM-32 (4 MB) glove setup")
    print("Connect the board by USB. Close serial monitors and disconnect it in the app.")
    ports = usb_ports()
    if not ports:
        print("No USB serial port found. Check the data cable and USB driver, then try again.")
        return 1
    for device, port in ports.items():
        print(f"  {device}  {port.description}")
    print("Use a dedicated ESP32 board. Upload replaces its firmware and partition table.")
    print("The port list may include other USB devices. Press Enter without a choice to exit.")
    selected = input("Enter your board's USB port, e.g. COM5 > ").strip().upper()
    if selected not in ports:
        print("No listed port selected. Nothing uploaded.")
        return 1
    choice = input("Choose the app connection (1 = USB, 2 = Bluetooth Classic) > ").strip()
    transport = {"1": "usb", "2": "bluetooth"}.get(choice)
    if not transport or input(f"Type UPLOAD to install {transport} on {selected} > ").strip() != "UPLOAD":
        print("Nothing uploaded.")
        return 1
    current = usb_ports().get(selected)
    if current is None or current.hwid != ports[selected].hwid:
        print("The selected device changed. Nothing uploaded.")
        return 1
    env = os.environ.copy()
    env["PLATFORMIO_CORE_DIR"] = str(Path(env["LOCALAPPDATA"]) / "GestureVocalizer" / "pio")
    code = subprocess.run(
        [sys.executable, "-m", "platformio", "run", "-d", "hardware", "-j", "4",
         "-e", transport, "-t", "upload", "--upload-port", selected],
        cwd=Path(__file__).resolve().parents[1], env=env, check=False,
    ).returncode
    if code:
        print("Upload failed. Check the board, port and cable. See hardware/README.md.")
        return code
    if transport == "bluetooth":
        print("Pair Gesture-Vocalizer in Windows Bluetooth settings.")
    print("Open Live recognition in Edge or Chrome and select Connect hardware.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyboardInterrupt, EOFError):
        sys.exit("Setup interrupted.")
