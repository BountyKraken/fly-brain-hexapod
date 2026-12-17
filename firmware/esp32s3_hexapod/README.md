# ESP32-S3 hexapod receiver

Listens for the brain's UDP JSON commands and drives 18 servos through two
PCA9685 boards.

## Wiring

| ESP32-S3 | To |
|---|---|
| GPIO 8 (SDA) | PCA9685 #1 and #2 SDA |
| GPIO 9 (SCL) | PCA9685 #1 and #2 SCL |
| GND | PCA9685 GND **and** the servo supply ground |
| 3V3 | PCA9685 VCC (logic only) |

Boards are addressed `0x40` (legs 0–4, channels 0–14) and `0x41` (leg 5,
channels 0–2). Bridge the A0 solder jumper on the second board.

**Servo power is separate.** Eighteen hobby servos draw several amps and will
brown out the ESP32 if you feed them from it. Use a 5–6 V supply on the PCA9685
V+ terminals, grounds tied together.

## Build

Arduino IDE or `arduino-cli`, with the `esp32` board package and the
**Adafruit PWM Servo Driver** library.

```bash
arduino-cli lib install "Adafruit PWM Servo Driver Library"
arduino-cli compile --fqbn esp32:esp32:esp32s3 esp32s3_hexapod
arduino-cli upload  --fqbn esp32:esp32:esp32s3 -p /dev/ttyACM0 esp32s3_hexapod
```

Set `WIFI_SSID` / `WIFI_PASS` at the top of the sketch. Leave `WIFI_SSID` empty
to host an access point instead (`flybrain-hex`, password `flyflyfly`), in which
case the board is at `192.168.4.1` — the default in `configs/default.toml`.

## Protocol

Newline-delimited JSON on UDP port 8888:

```json
{"seq": 412, "t": 13.7, "mode": "ESCAPE", "fwd": -1.0, "turn": 0.3, "gain": 1.0}
```

* `mode` — `IDLE`, `FORAGE` or `ESCAPE`
* `fwd`, `turn` — −1..1
* `gain` — 0..1, the strength of the winning drive
* `joints` — optional, 18 angles in degrees, present when
  `robot.send_joint_angles = true`

The sketch parses the high-level form and runs its own gait clock, so a dropped
packet costs one update rather than making the legs stutter. If `joints` is
present it is used directly instead.

Commands older than `CMD_TIMEOUT_MS` (500 ms) stop the legs: if the brain dies,
the robot stands still rather than walking into a wall.

## Calibration

`NEUTRAL_US` is the pulse width for a leg's neutral stance; `US_PER_DEG` converts
the brain's degrees of deflection. `JOINT_SIGN` flips individual servos — the
right-hand legs are usually mirrored. Get the robot standing with all angles at
zero *before* plugging the brain in.

The sign convention for turning assumes mirrored mounting (see `gait.py`):
`turn > 0` is a right turn, made by lengthening the left legs' stride. Check it
with the legs off the ground: with `turn` positive the left coxas should sweep
further than the right ones. If a leg sweeps backwards while the others on its
side sweep forwards, flip that leg's `JOINT_SIGN` entry. Flipping a whole side
does not fix a turn: it makes the robot spin instead of walking straight.
