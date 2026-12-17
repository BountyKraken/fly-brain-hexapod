# Hardware

## Host

Developed against an RTX 3060 Laptop GPU (6 GB VRAM) with 16 GB system RAM, on
Windows. Everything also runs on CPU, slower.

The 6 GB ceiling is the design constraint, not an afterthought:

| What | Size |
|---|---|
| CSR indices, 50M synapses, int32 | ~200 MB |
| CSR weights, 50M synapses, fp16 | ~100 MB |
| Neuron state (v, g, refractory, counters) | ~3 MB per 139k neurons |
| Delay ring, 18 steps × 139k bits | ~2.5 MB |
| PyTorch CUDA context | ~300–600 MB |

`connectome.vram_budget_mb` (default 512) refuses to load a cache bigger than
that, so a mis-built cache fails at startup rather than halfway through a run.
`flybrain bench` prints the peak allocation on CUDA.

CPU-only runs keep weights in fp32: fp16 arithmetic on CPU is emulated and
slower than fp32, so the engine promotes them at load time.

## Robot

Any 18-servo hexapod: 6 legs × (coxa, femur, tibia). The gait engine emits
**degrees of deflection from the neutral stance**, so the firmware only has to
add its own trim and sign convention.

Leg order in the packet (`joints`, 18 floats):

```
index  0  1  2    3  4  5    6  7  8    9 10 11   12 13 14   15 16 17
leg    front_left   mid_left   rear_left  front_right mid_right rear_right
joint  coxa femur tibia  (repeated per leg)
```

Tripod A is front-left, mid-right, rear-left; tripod B is the other three.

### Wire protocol

Newline-delimited JSON over UDP, fire-and-forget, 30 Hz by default:

```json
{"seq": 412, "t": 13.7, "mode": "ESCAPE", "fwd": -1.0, "turn": 0.3, "gain": 1.0}
```

With `robot.send_joint_angles = true` the packet also carries
`"joints": [18 floats]`. Prefer the high-level form: let the microcontroller run
the gait clock, so a dropped packet does not make the legs stutter.

A dropped packet is not an error here. The brain never waits for the robot, and
the next command is 33 ms away.

### ESP32-S3

See [`firmware/esp32s3_hexapod/`](../firmware/esp32s3_hexapod). It joins your
Wi-Fi (or hosts its own AP), listens on UDP 8888, and drives two PCA9685 boards
over I²C (16 channels each, 18 used).

```toml
[robot]
link = "udp"
host = "192.168.4.1"   # the ESP32's address
port = 8888
send_hz = 30.0
```

Servo power does not come from the ESP32. 18 hobby servos pull several amps;
feed them from a separate 5–6 V supply with the grounds tied together.

## Camera

Any webcam OpenCV can open. The vision thread resizes to
`vision.process_width` (320 px by default) before detection — person-sized blobs,
green objects and lamps do not need more, and the brain wants the cycles.

The light detector wants a camera that is not fighting it. Most webcams
auto-expose, so a torch pointed at the lens makes the whole frame dark and the
lamp a white disc, which is exactly what it looks for: near-white, low
saturation, and well above the frame's own median brightness. A bright room with
no light source in view registers nothing, which is the intent. If a window
behind you keeps reading as a light, raise `vision.light.above_median`; if a
torch at arm's length is ignored, lower `vision.light.min_area_frac`.

The default person detector is MOG2 background subtraction, which needs no model
file and works on every OpenCV version. **OpenCV 5 removed `HOGDescriptor` and
`CascadeClassifier`**, so `vision.person.backend = "hog"` silently falls back to
motion there; it still works on OpenCV 4.x. For a face-based trigger, download a
YuNet ONNX model and set:

```toml
[vision.person]
backend = "yunet"
model_path = "models/face_detection_yunet_2023mar.onnx"
```

A fixed camera sees a moving person as a moving blob, which is what the looming
cue needs. A camera on the robot sees everything move when the robot moves; if
you mount it on the hexapod, expect the escape reflex to trigger on its own gait
and either gate injection on a standing mode or switch to a detector that does
not key off motion. (The robot now walks while exploring, so "not moving" is no
longer a mode it spends much time in.)
