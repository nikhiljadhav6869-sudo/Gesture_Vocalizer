// Gesture Vocalizer reference glove. Target: classic ESP32 DevKit (ESP32-WROOM-32).
#include <Arduino.h>
#include <Wire.h>
#include <esp_timer.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_SSD1306.h>
#ifdef GV_BLUETOOTH
#include <BluetoothSerial.h>
BluetoothSerial radio;
Stream &linkPort = radio;
#else
Stream &linkPort = Serial;
#endif

constexpr uint8_t flexPins[] = {32, 33, 34, 35, 36};
constexpr uint8_t feedbackPin = 25; // Motor DRIVER input only
constexpr uint8_t ledPin = 26;
constexpr uint8_t oledAddress = 0x3C;
Adafruit_SSD1306 screen(128, 64, &Wire, -1);
Adafruit_MPU6050 motion;
bool displayReady = false, imuReady = false, showing = false;
uint32_t lastMessage = 0, lastReading = 0;
esp_timer_handle_t pulseTimer = nullptr;
int64_t nextPulse = 0;
char command[144];
size_t received = 0;
bool overflow = false;

void stopPulse(void *) {
  digitalWrite(feedbackPin, LOW);
  digitalWrite(ledPin, LOW);
}

void pulse(bool vibrate) {
  // A slow I2C transaction or blocked serial write must not hold the driver on.
  int64_t now = esp_timer_get_time();
  if (!pulseTimer || now < nextPulse) return;
  nextPulse = now + 500000;
  digitalWrite(ledPin, HIGH);
  digitalWrite(feedbackPin, vibrate ? HIGH : LOW);
  if (esp_timer_start_once(pulseTimer, 120000) != ESP_OK) stopPulse(nullptr);
}

bool responds(uint8_t address) {
  Wire.beginTransmission(address);
  return Wire.endTransmission() == 0;
}

void show(const char *title, const char *text) {
  if (!displayReady) return;
  screen.clearDisplay();
  screen.setTextColor(SSD1306_WHITE);
  screen.setTextSize(1);
  screen.setCursor(0, 0);
  screen.print(title);
  screen.drawLine(0, 11, 127, 11, SSD1306_WHITE);
  screen.setCursor(0, 16);
  screen.setTextSize(strlen(text) <= 30 ? 2 : 1);
  screen.print(text);
  screen.display();
}

void acceptMessage() {
  // GV1, positive sequence, language, feedback flag, ASCII caption (tab delimited).
  char *parts[5] = {command};
  for (int i = 0; i < 4; i++) {
    char *separator = strchr(parts[i], '\t');
    if (!separator) return;
    *separator = '\0';
    parts[i + 1] = separator + 1;
  }
  if (strcmp(parts[0], "GV1") || !parts[1][0] || parts[1][0] == '0' ||
      strlen(parts[1]) > 9 || strspn(parts[1], "0123456789") != strlen(parts[1]) ||
      (strcmp(parts[2], "ASL") && strcmp(parts[2], "ISL")) ||
      (strcmp(parts[3], "1") && strcmp(parts[3], "0")) ||
      !parts[4][0] || strlen(parts[4]) > 100) return;
  for (const char *p = parts[4]; *p; ++p) if (*p < 32 || *p > 126) return;
  show(parts[2], parts[4]);
  lastMessage = millis();
  showing = true;
  pulse(parts[3][0] == '1');
  linkPort.print("{\"gv\":1,\"ack\":");
  linkPort.print(parts[1]);
  linkPort.println("}");
}

void readCommands() {
  for (int i = 0; i < 192 && linkPort.available(); i++) {
    int c = linkPort.read();
    if (c < 0) break;
    if (c == '\n') {
      command[received] = '\0';
      if (!overflow) acceptMessage();
      received = 0;
      overflow = false;
    } else if (c == 0 || received >= sizeof(command) - 1) {
      overflow = true;
    } else {
      command[received++] = char(c);
    }
  }
}

void sendReading() {
  sensors_event_t accel{}, gyro{}, temp{};
  bool valid = imuReady && responds(0x68) && motion.getEvent(&accel, &gyro, &temp);
  linkPort.print("{\"gv\":1,\"flex\":[");
  for (int i = 0; i < 5; i++) {
    if (i) linkPort.print(',');
    linkPort.print(analogRead(flexPins[i]));
  }
  linkPort.print("],\"imu\":");
  if (valid) {
    linkPort.print('[');
    for (int i = 0; i < 3; i++) {
      linkPort.print(accel.acceleration.v[i], 3);
      linkPort.print(',');
    }
    for (int i = 0; i < 3; i++) {
      if (i) linkPort.print(',');
      linkPort.print(gyro.gyro.v[i], 3);
    }
    linkPort.print(']');
  } else {
    linkPort.print("null");
  }
  linkPort.println(displayReady && responds(oledAddress) ? ",\"oled\":true}" : ",\"oled\":false}");
}

void setup() {
  pinMode(feedbackPin, OUTPUT);
  pinMode(ledPin, OUTPUT);
  digitalWrite(feedbackPin, LOW);
  digitalWrite(ledPin, LOW);
  esp_timer_create_args_t timerArgs{};
  timerArgs.callback = stopPulse;
  timerArgs.name = "feedback";
  if (esp_timer_create(&timerArgs, &pulseTimer) != ESP_OK) pulseTimer = nullptr;
  Serial.begin(115200);
  analogReadResolution(12);
  Wire.begin(21, 22);
  Wire.setTimeOut(30);
  displayReady = responds(oledAddress) && screen.begin(SSD1306_SWITCHCAPVCC, oledAddress, false, false);
  imuReady = responds(0x68) && motion.begin(0x68, &Wire);
  if (imuReady) {
    motion.setAccelerometerRange(MPU6050_RANGE_8_G);
    motion.setGyroRange(MPU6050_RANGE_500_DEG);
  }
#ifdef GV_BLUETOOTH
  radio.begin("Gesture-Vocalizer");
#endif
  show("Gesture Vocalizer", "Ready");
}

void loop() {
  uint32_t now = millis();
  if (showing && now - lastMessage >= 8000) {
    show("Gesture Vocalizer", "Ready");
    showing = false;
  }
#ifdef GV_BLUETOOTH
  if (!radio.hasClient()) {
    received = 0;
    overflow = false;
    delay(5);
    return;
  }
#endif
  readCommands();
  if (now - lastReading >= 100) {
    lastReading = now;
    sendReading();
  }
  delay(1);
}
