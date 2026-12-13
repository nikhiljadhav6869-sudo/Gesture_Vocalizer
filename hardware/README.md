# Gesture Vocalizer glove

The laptop's built-in webcam supplies the video. Select it as the default camera in your browser. The laptop handles recognition, captions and speech. Choose a laptop, USB or Bluetooth speaker in Windows. The ESP32 sends sensor readings to the app and receives confirmed English captions. The app still runs with the glove disconnected.

This reference build uses **one classic ESP32-WROOM-32 development board with 4 MB flash**, programmed with the Arduino framework. Start with USB. Bluetooth uses a separate build for the [ESP32 Classic Serial Port Profile](https://docs.espressif.com/projects/arduino-esp32/en/latest/api/bluetooth.html). The build does not target ESP32-C3/S3, Bluetooth LE gloves or Arduino Uno boards. No external camera, second microcontroller or cloud service is required.

## Parts and wiring

Use a USB data cable, glove, insulated wires and the parts below. Disconnect power while wiring. Confirm pin labels against the [DevKitC pin guide](https://docs.espressif.com/projects/esp-dev-kits/en/latest/esp32/esp32-devkitc/user_guide.html). Use 3.3 V logic, common ground and 3.3 V compatible I²C modules. Keep 5 V off the ESP32 signal pins.

| Component | ESP32 GPIO | Wiring |
| --- | --- | --- |
| Five resistive flex sensors and five fixed resistors | 32 thumb, 33 index, 34 middle, 35 ring, 36 (VP) little | Each finger gets its own divider. Connect 3V3 → flex sensor → junction → fixed resistor → GND. Connect the junction to its GPIO. Choose the resistor for the sensor range, e.g. 10 kΩ for a 10 kΩ flat sensor. |
| MPU6050 wrist accelerometer and gyroscope | 21 SDA, 22 SCL | 3V3, GND, address `0x68`. Mount on the back of the hand. See the [module guide](https://learn.adafruit.com/mpu6050-6-dof-accelerometer-and-gyro/arduino). |
| SSD1306 128 × 64 I²C OLED | 21 SDA, 22 SCL | Share the I²C bus. Use 3V3, GND, address `0x3C`. |
| Optional status LED | 26 | GPIO → 330 Ω resistor → LED anode. Connect cathode to GND. |
| Optional vibration motor and driver | 25 | Connect to the enable input of an active-high 3.3 V compatible driver with flyback protection. Use a pull-down for a defined off state at boot. Follow the driver's specified motor supply and share ground. **Never connect a motor directly to a GPIO.** See [motor driver guidance](https://learn.adafruit.com/adafruit-arduino-lesson-13-dc-motors/breadboard-layout). |

Repeat this circuit once per finger. Only the power and ground rails are shared.

```text
3V3 ─── flex sensor ───┬─── fixed resistor ─── GND
                      │
                  finger GPIO
              (32, 33, 34, 35 or 36)

GPIO 21 (SDA) ───┬── MPU6050 SDA
                 └── OLED SDA
GPIO 22 (SCL) ───┬── MPU6050 SCL
                 └── OLED SCL
```

Start with just the USB board to test communication. Open analog pins can report arbitrary values. Wire all five dividers before calibration. The OLED and motion sensor are detected at boot, so restart the board after wiring changes.

## Build and install on Windows

Run PowerShell in the project root. The tools are already installed in this workspace. For a fresh checkout, install PlatformIO once with internet access.

```powershell
py -3.12 -m venv .local/board-tools
.\.local\board-tools\Scripts\python.exe -m pip install platformio==6.2.0
```

**Quick installation** — Connect your dedicated ESP32 with a USB data cable, close any serial monitor and double-click [Setup-Glove.cmd](Setup-Glove.cmd). Select the USB port and choose USB or Bluetooth Classic. Verify your board before typing `UPLOAD`. This replaces its firmware and partition table. Back up any existing firmware and data first. Skip the manual commands below if you used the shortcut.

### Manual installation

Set the tool paths in each new terminal. These commands build both variants and list ports without writing to any device. The first build downloads the compiler and libraries.

```powershell
$env:PLATFORMIO_CORE_DIR = Join-Path $env:LOCALAPPDATA 'GestureVocalizer\pio'
$python = '.\.local\board-tools\Scripts\python.exe'
& $python -m platformio run -d hardware -j 4
& $python -m platformio device list
```

Plug in the ESP32 over USB and identify its port in Device Manager. Close serial monitors and disconnect it from the app. The upload **replaces the firmware and partition table** on the selected board. Use a dedicated board or back up existing firmware and data first. Replace `COM5` with the verified USB port. Run only the command for the desired connection.

```powershell
# USB serial
& $python -m platformio run -d hardware -e usb -t upload --upload-port COM5
```

```powershell
# Bluetooth Classic serial, also installed over USB
& $python -m platformio run -d hardware -e bluetooth -t upload --upload-port COM5
```

### Pair the Bluetooth build

For Bluetooth, keep the board powered and pair **Gesture-Vocalizer** in Windows. Choose its Bluetooth serial service or outgoing COM port in the browser. The Bluetooth build sends data over Bluetooth only. If the port is unavailable, use the USB build. Connect only to your own device. The protocol has no additional application-level authentication.

## First check

1. Run `.\Start-GestureVocalizer.cmd` and open [the local app](http://127.0.0.1:8765/) in desktop Edge or Chrome with [Web Serial](https://developer.chrome.com/docs/capabilities/serial). Choose ISL or ASL and go to **Live recognition → Glove & display → Connect hardware**. Choose the board in the browser prompt. The camera stays off.
2. Wait for **Connected**. Select **Test board**. Verify the OLED shows “Display test” and the LED flashes. Acknowledgement only confirms the firmware accepted the command. Enable **Vibrate on receipt** to test a wired driver. Feedback pulses last about 120 ms, at most twice per second. The display returns to “Ready” after eight seconds.
3. Straighten your fingers, select **Set open hand**, make a fist and select **Set closed hand**. Bend each finger separately and check the corresponding percentage moves. Each channel needs at least 80 ADC counts of change. If it fails, check the divider, pin order and sensor placement. Turn your wrist and check the three acceleration and rotation values.
4. Choose a local voice, unmute and select **Test speaker**. Select **Start camera** only when ready. Check a known sign against the caption on the laptop and the OLED. Disable **Send confirmed captions** to monitor sensors without mirroring. **Include personal shortcuts** and vibration are off by default and reset on disconnect.
5. Select **Disconnect hardware** or leave Live recognition to release the port and clear calibration. The app drops a silent board after 3.5 seconds, allowing eight seconds for the first valid reading. Check the cable, pairing and firmware if the connection times out.

The browser keeps sensor readings in memory. Camera frames, landmarks and audio are never sent to the glove. The glove data is for calibration and monitoring only. No glove classifier has been trained or validated. This integration adds no sign vocabulary.

## Protocol and checks

USB runs at 115200 baud. Both transports use newline-delimited messages. About ten times per second the board sends JSON with `gv` equal to 1, `flex` containing five integers from 0 through 4095 in the order above, `imu` containing X/Y/Z acceleration in m/s² followed by X/Y/Z angular velocity in rad/s (or `null`), and `oled` as a boolean.

The app sends five tab-separated fields and a line feed. They are `GV1`, a positive sequence number up to nine digits, `ASL` or `ISL`, vibration flag `0` or `1`, and up to 100 printable ASCII characters. Unsupported characters become `?`. The board replies with `{"gv":1,"ack":1}` for sequence 1. The app waits two seconds for acknowledgement. The board cannot trigger recognition or speech.

With the app running, run `pnpm --dir tests install` once, then `node tests/hardware.cjs`. The test uses simulated streams, recognition and voices. Run `.\.local\board-tools\Scripts\python.exe -m unittest hardware.test_setup_glove` to test the installer with simulated ports and uploads. The checks above need a real assembled glove for physical verification.
