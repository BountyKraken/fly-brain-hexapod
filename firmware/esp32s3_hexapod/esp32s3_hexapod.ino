// fly-brain-hexapod :: ESP32-S3 receiver
//
// Listens for UDP JSON motor commands from the brain and drives 18 servos
// through two PCA9685 boards. The gait clock runs here, not on the host: a
// dropped packet then costs one update instead of making the legs stutter.
//
// See README.md in this directory for wiring and calibration.

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>

// ---------------------------------------------------------------- configuration

static const char *WIFI_SSID = "";            // empty -> host an access point
static const char *WIFI_PASS = "";
static const char *AP_SSID   = "flybrain-hex";
static const char *AP_PASS   = "flyflyfly";

static const uint16_t UDP_PORT      = 8888;
static const uint32_t CMD_TIMEOUT_MS = 500;   // no command -> stand still
static const uint8_t  SDA_PIN = 8;
static const uint8_t  SCL_PIN = 9;

static const uint16_t SERVO_FREQ_HZ = 50;
static const uint16_t NEUTRAL_US    = 1500;   // neutral stance, per joint below
static const float    US_PER_DEG    = 10.0f;  // ~1000 us over 100 degrees
static const uint16_t MIN_US        = 800;
static const uint16_t MAX_US        = 2200;

// Gait geometry; keep in step with [robot] in configs/default.toml.
static const float STRIDE_DEG     = 22.0f;
static const float LIFT_DEG       = 18.0f;
static const float STANCE_DEG     = 12.0f;
static const float BASE_STEP_HZ   = 1.6f;
static const float ESCAPE_STEP_HZ = 3.2f;

// Legs: 0 front-left, 1 mid-left, 2 rear-left, 3 front-right, 4 mid-right,
// 5 rear-right. Tripod A = {0, 4, 2}. Joints per leg: coxa, femur, tibia.
static const bool  LEG_IS_LEFT[6] = {true, true, true, false, false, false};
static const bool  LEG_IN_TRIPOD_A[6] = {true, false, true, false, true, false};
static const int8_t JOINT_SIGN[18] = {
    +1, +1, +1,  +1, +1, +1,  +1, +1, +1,   // left legs
    -1, -1, -1,  -1, -1, -1,  -1, -1, -1,   // right legs (mirrored mounting)
};

// ---------------------------------------------------------------- state

Adafruit_PWMServoDriver board0(0x40);
Adafruit_PWMServoDriver board1(0x41);
WiFiUDP udp;

struct Command {
  char  mode[8] = "IDLE";
  float fwd = 0.0f;
  float turn = 0.0f;
  float gain = 0.0f;
  bool  hasJoints = false;
  float joints[18] = {0};
  uint32_t stamp = 0;
};

static Command cmd;
static float gaitPhase = 0.0f;
static uint32_t lastMicros = 0;
static uint32_t packets = 0;

// ---------------------------------------------------------------- helpers

static void writeJoint(uint8_t index, float degrees) {
  const float corrected = degrees * JOINT_SIGN[index];
  long us = (long)(NEUTRAL_US + corrected * US_PER_DEG);
  us = constrain(us, MIN_US, MAX_US);
  if (index < 15) {
    board0.writeMicroseconds(index, us);
  } else {
    board1.writeMicroseconds(index - 15, us);
  }
}

static void standStill() {
  for (uint8_t i = 0; i < 18; ++i) writeJoint(i, 0.0f);
}

// Minimal JSON scraping. A real parser is overkill for six known keys, and this
// cannot allocate or throw in the middle of a gait cycle.
static bool readNumber(const char *body, const char *key, float *out) {
  const char *at = strstr(body, key);
  if (!at) return false;
  at = strchr(at, ':');
  if (!at) return false;
  *out = atof(at + 1);
  return true;
}

static void readMode(const char *body, char *out, size_t size) {
  const char *at = strstr(body, "\"mode\"");
  if (!at) return;
  at = strchr(at, ':');
  if (!at) return;
  const char *start = strchr(at, '"');
  if (!start) return;
  const char *end = strchr(start + 1, '"');
  if (!end) return;
  size_t len = min((size_t)(end - start - 1), size - 1);
  memcpy(out, start + 1, len);
  out[len] = '\0';
}

static bool readJoints(const char *body, float *out) {
  const char *at = strstr(body, "\"joints\"");
  if (!at) return false;
  at = strchr(at, '[');
  if (!at) return false;
  ++at;
  for (uint8_t i = 0; i < 18; ++i) {
    out[i] = atof(at);
    const char *next = strchr(at, ',');
    if (!next) return i == 17;
    at = next + 1;
  }
  return true;
}

// ---------------------------------------------------------------- gait

static void stepGait(float dt) {
  const bool escaping = strcmp(cmd.mode, "ESCAPE") == 0;
  // EXPLORE walks like FORAGE; the host sends a slower fwd and a drifting turn.
  const bool walking = strcmp(cmd.mode, "FORAGE") == 0 || strcmp(cmd.mode, "EXPLORE") == 0;
  float base = escaping ? ESCAPE_STEP_HZ : (walking ? BASE_STEP_HZ : 0.0f);
  const float speed = max(fabsf(cmd.fwd), fabsf(cmd.turn));
  const float stepHz = base * (base == 0.0f ? 0.0f : max(speed, 0.25f));

  if (stepHz <= 0.0f) {
    standStill();
    return;
  }
  gaitPhase = fmodf(gaitPhase + stepHz * dt, 1.0f);

  for (uint8_t leg = 0; leg < 6; ++leg) {
    const float local = fmodf(gaitPhase + (LEG_IN_TRIPOD_A[leg] ? 0.0f : 0.5f), 1.0f);
    const bool swinging = local < 0.5f;
    const float side = LEG_IS_LEFT[leg] ? 1.0f : -1.0f;
    // turn > 0 is a right turn: the left (outside) legs take the longer stride.
    float stride = cmd.fwd + cmd.turn * side * 0.9f;
    stride = constrain(stride, -1.0f, 1.0f);

    const float sweep = cosf(2.0f * PI * local);
    const float coxa = STRIDE_DEG * stride * sweep * side;
    float femur, tibia;
    if (swinging) {
      const float lift = sinf(2.0f * PI * local);
      femur = LIFT_DEG * lift;
      tibia = -LIFT_DEG * 0.5f * lift;
    } else {
      femur = -STANCE_DEG * 0.25f;
      tibia = STANCE_DEG * 0.15f;
    }
    writeJoint(leg * 3 + 0, coxa);
    writeJoint(leg * 3 + 1, femur);
    writeJoint(leg * 3 + 2, tibia);
  }
}

// ---------------------------------------------------------------- lifecycle

void setup() {
  Serial.begin(115200);
  delay(200);

  Wire.begin(SDA_PIN, SCL_PIN);
  board0.begin();
  board0.setPWMFreq(SERVO_FREQ_HZ);
  board1.begin();
  board1.setPWMFreq(SERVO_FREQ_HZ);
  standStill();

  if (strlen(WIFI_SSID) > 0) {
    WiFi.mode(WIFI_STA);
    WiFi.begin(WIFI_SSID, WIFI_PASS);
    Serial.print("joining ");
    Serial.println(WIFI_SSID);
    while (WiFi.status() != WL_CONNECTED) {
      delay(250);
      Serial.print('.');
    }
    Serial.print("\nip ");
    Serial.println(WiFi.localIP());
  } else {
    WiFi.mode(WIFI_AP);
    WiFi.softAP(AP_SSID, AP_PASS);
    Serial.print("ap ");
    Serial.print(AP_SSID);
    Serial.print(" at ");
    Serial.println(WiFi.softAPIP());
  }

  udp.begin(UDP_PORT);
  Serial.print("listening on udp ");
  Serial.println(UDP_PORT);
  lastMicros = micros();
}

void loop() {
  static char buffer[768];

  int size = udp.parsePacket();
  while (size > 0) {
    const int read = udp.read(buffer, sizeof(buffer) - 1);
    if (read > 0) {
      buffer[read] = '\0';
      readMode(buffer, cmd.mode, sizeof(cmd.mode));
      readNumber(buffer, "\"fwd\"", &cmd.fwd);
      readNumber(buffer, "\"turn\"", &cmd.turn);
      readNumber(buffer, "\"gain\"", &cmd.gain);
      cmd.hasJoints = readJoints(buffer, cmd.joints);
      cmd.stamp = millis();
      ++packets;
    }
    size = udp.parsePacket();  // always act on the newest packet
  }

  const uint32_t now = micros();
  const float dt = (now - lastMicros) / 1e6f;
  lastMicros = now;

  if (millis() - cmd.stamp > CMD_TIMEOUT_MS) {
    // The brain went away. Stand still rather than walk into a wall.
    standStill();
  } else if (cmd.hasJoints) {
    for (uint8_t i = 0; i < 18; ++i) writeJoint(i, cmd.joints[i]);
  } else {
    stepGait(dt);
  }

  static uint32_t lastLog = 0;
  if (millis() - lastLog > 2000) {
    lastLog = millis();
    Serial.printf("mode=%s fwd=%.2f turn=%.2f packets=%lu\n", cmd.mode, cmd.fwd,
                  cmd.turn, (unsigned long)packets);
  }
  delay(5);  // ~200 Hz servo update
}
