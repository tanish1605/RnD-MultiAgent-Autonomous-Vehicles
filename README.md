# Multi-Agent Autonomous Vehicles — Perception Stack

ROS 2 Humble software for a scaled autonomous vehicle (NVIDIA Jetson Orin, OAK-D
stereo camera, 2D LiDAR) driving on a lab track with lane markings and miniature
traffic signs.

This repository holds **Phase 1: Foundation & Perception**: lane detection,
traffic-sign detection and localisation, LiDAR obstacle detection, semantic
segmentation, a process watchdog, and the tools used to build and evaluate them.

> Department of Electrical Engineering, IIT Bombay — R&D project.

---

## Contents

1. [What's new](#1-whats-new)
2. [System overview](#2-system-overview)
3. [Repository layout](#3-repository-layout)
4. [Getting started](#4-getting-started)
5. [Running the nodes](#5-running-the-nodes)
6. [Configuration](#6-configuration)
7. [Monitoring: latency monitor and watchdog](#7-monitoring-latency-monitor-and-watchdog)
8. [Semantic segmentation](#8-semantic-segmentation)
9. [Traffic-sign detection and localisation](#9-traffic-sign-detection-and-localisation)
10. [Results on the vehicle](#10-results-on-the-vehicle)
11. [Tests](#11-tests)
12. [Contributing](#12-contributing)

---

## 1. What's new

| Area | Change | Where |
|---|---|---|
| **Configuration** | Every hard-coded value of the nodes (topics, thresholds, geometry, frames) moved into YAML parameter files loaded by launch files. Tune on the car without editing code. | `*/config/*.yaml`, `*/launch/*.launch.py` |
| **Monitoring** | `latency_monitor` node measures capture-to-output latency (p50 / p95 / p99) of any stamped topic. `ros_watchdog` supervises nodes through heartbeats and restarts them on failure. | `object_detection/latency_monitor.py`, `ros_watchdog/` |
| **Latency fix** | Detection and segmentation nodes now process only the **newest** camera frame (best-effort QoS, depth 1). Detection latency dropped from **238 ms to 96 ms** (p50). | `inference_node.py`, `segmentation_node.py` |
| **Semantic segmentation** | New package: a LR-ASPP / MobileNetV3 network labels every pixel as background, drivable, yellow line, centre dash or obstacle. Full toolchain: recording, SAM 2 auto-labelling, training, ONNX export, ROS 2 node. | `6 - Semantic Segmentation/` |
| **Sign detection** | YOLO26 detection and segmentation models supported; label audit and leakage-free dataset split; robustness tests. | `3 - Traffic Sign Detection/` |
| **Sign localisation** | Shape-aware distance: the sign's outline is fitted with its known shape and size and fused with stereo depth, with a consistency check. Median error **0.6 %** at 38–67 cm. | `sign_geometry.py`, `sign_localizer.py`, `config/sign_geometry.yaml` |

Details of each are in the sections below.

---

## 2. System overview

```mermaid
flowchart LR
    CAM["OAK-D camera driver<br/>640x400 @ ~28 fps"]
    LIDAR["2D LiDAR"]

    CAM -- /oak/rgb/image_raw --> LANE["lane_detection<br/>(thresholds)"]
    CAM -- /oak/rgb/image_raw --> SEG["segmentation_node<br/>LR-ASPP"]
    CAM -- "/oak/rgb/image_raw<br/>/oak/stereo/image_raw<br/>camera_info" --> DET["inference_node<br/>YOLO + sign geometry"]
    LIDAR -- /scan --> OBS["obstacle_detector"]

    LANE -- "/lane/pixel_error<br/>/lane/left_lane_centre_path" --> CTRL["Control / planning"]
    DET -- "/detections" --> CTRL
    OBS -- "/front_obstacle" --> CTRL
    SEG -- "/segmentation/mask" --> NEXT["lane fit (next step)"]

    DET -. "/detections" .-> MON["latency_monitor"]
    SEG -. "/segmentation/mask" .-> MON
```

Every output message keeps the **capture timestamp** of the camera frame it was
computed from, so latency can be measured end to end.

| Node | Package | Input | Output |
|---|---|---|---|
| `lane_detection` | `lane_detection` | colour image | lane-centre pixel error, polynomial coefficients, path, status, debug image |
| `inference_node` | `object_detection` | colour + depth image, camera info | `DetectionArray` (class, confidence, box, distance), annotated image |
| `segmentation_node` | `semantic_segmentation` | colour image | class mask, colour overlay, class list |
| `obstacle_detector` | `lidar_obstacle_detector` | laser scan | nearest front obstacle, RViz markers |
| `latency_monitor` | `object_detection` | any stamped topic | latency statistics (log + CSV) |
| `watchdog` | `ros_watchdog` | heartbeats over a UNIX socket | starts / restarts supervised nodes |

---

## 3. Repository layout

```text
Phase 1 - Foundation & Perception/
├── 1 - Hardware Setup and ROS 2 environment setup on vehicles/   # hardware guide (PDF)
├── 2 - Lane detection algorithm/
│   └── lane_detection/                  # ROS 2 package: threshold lane detection
│       ├── config/                      # lane_detection_params.yaml, camera_calibration.yaml
│       ├── launch/lane_detection.launch.py
│       └── lane_detection/tools/        # bird's-eye calibration and recording tools
├── 3 - Traffic Sign Detection/
│   ├── object_detection/                # ROS 2 package: sign detection + localisation
│   │   ├── config/                      # object_detection_params.yaml, sign_geometry.yaml
│   │   ├── object_detection/            # nodes and libraries (see section 9)
│   │   ├── tools/                       # dataset preparation, audit, robustness, simulation
│   │   ├── models/                      # default weights (last.pt)
│   │   └── test/
│   └── object_detection_msgs/           # Detection.msg, DetectionArray.msg
├── 4 - 2D-LiDAR interface - Obstacle - Detection/
│   └── lidar_obstacle_detector/         # ROS 2 package: front obstacle from /scan
├── 5 - Proper mapping and localization with waypoints for navigation/
│   └── ...                              # IMU, indoor positioning, VO, sensor-fusion docs + tools
├── 6 - Semantic Segmentation/
│   ├── tools/                           # recording, SAM 2 labelling, mask conversion, split
│   ├── training/                        # train, evaluate, export to ONNX
│   ├── semantic_segmentation/           # ROS 2 package: segmentation_node
│   └── README.md                        # full segmentation guide
├── ros_watchdog/                        # ROS 2 package: heartbeat watchdog
└── watchdog_dummy/                      # ROS 2 package: test node for the watchdog
```

---

## 4. Getting started

### Requirements

| | Vehicle (Jetson Orin) | Laptop / training PC |
|---|---|---|
| OS / ROS | Ubuntu 22.04, ROS 2 Humble | any; ROS not needed for tools and training |
| Camera driver | `depthai_ros_driver_v3` | — |
| Python packages | `ultralytics`, `opencv-python`, `numpy`, `pyyaml`, `onnxruntime` (or PyTorch) | `pip install -r "6 - Semantic Segmentation/requirements.txt"`, `ultralytics` |

### Build

The packages sit in nested folders; `colcon` finds them recursively.

```bash
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone https://github.com/tanish1605/RnD-MultiAgent-Autonomous-Vehicles.git
cd ~/ros2_ws
rosdep install --from-paths src --ignore-src -y
colcon build --symlink-install
source install/setup.bash
```

Build a single package with `colcon build --packages-select <name>`. Build
`object_detection_msgs` before `object_detection`.

### Models

| Node | Default model | Override |
|---|---|---|
| `inference_node` | `object_detection/models/last.pt` | `model_path:=/path/to/weights.pt` |
| `inference_node` with `sign_geometry:=true` | needs a **segmentation** model (e.g. YOLO26n-seg) | `model_path:=/path/to/yolo26n-seg.pt` |
| `segmentation_node` | `semantic_segmentation/models/seg.onnx` | `model_path:=/path/to/seg.onnx` or `.pt` |

Large model files are not tracked by git; copy them onto the vehicle and point
`model_path` at them.

---

## 5. Running the nodes

Each package has a launch file that loads its parameter file.

```bash
# camera driver + traffic-sign detection
ros2 launch object_detection object_detection.launch.py

# lane detection (threshold method)
ros2 launch lane_detection lane_detection.launch.py

# semantic segmentation
ros2 launch semantic_segmentation segmentation.launch.py

# LiDAR obstacle detection
ros2 launch lidar_obstacle_detector obstacle_detector.launch.py
```

Override any parameter at run time without editing files:

```bash
# shape-aware sign localisation with a segmentation model, logging every estimate
ros2 run object_detection inference_node --ros-args \
  --params-file install/object_detection/share/object_detection/config/object_detection_params.yaml \
  -p sign_geometry:=true -p model_path:=/home/user/models/yolo26n-seg.pt \
  -p geometry_log:=/tmp/sign_geometry.csv
```

Check that it works:

```bash
ros2 topic hz /detections            # detection rate
ros2 topic echo /detections --once   # class, confidence, box, distance (m, -1 = unknown)
ros2 topic hz /segmentation/mask
rqt_image_view /detections/image     # or /segmentation/overlay, /lane/debug_image
```

---

## 6. Configuration

All tunable values live in YAML files next to each package and are loaded by
its launch file. Edit the file (rebuild not needed with `--symlink-install`) or
override single values with `-p name:=value`.

> **Keep decimals on float parameters** (`30.0`, not `30`). ROS 2 rejects an
> override whose type differs from the declared one.

| File | Node | What you tune there |
|---|---|---|
| `lane_detection/config/lane_detection_params.yaml` | `lane_detection` | topics; bird's-eye warp points and sizes; region of interest; yellow HSV range and filters; dash CLAHE, adaptive threshold, Canny and shape limits; tracking windows and smoothing; metres per pixel |
| `lane_detection/config/camera_calibration.yaml` | `lane_detection` | camera matrix and distortion |
| `object_detection/config/object_detection_params.yaml` | `inference_node` | model path, confidence, NMS IoU, input size, device, FP16; depth patch size; debug output; topics |
| `object_detection/config/sign_geometry.yaml` | `inference_node` (geometry mode) | camera and stereo calibration; shape and measured size of every sign class; size uncertainty |
| `semantic_segmentation/config/segmentation_params.yaml` | `segmentation_node` | model path, device, 180° rotation, mask resolution, frame skipping, overlay, topics |
| `lidar_obstacle_detector/config/obstacle_detector_params.yaml` | `obstacle_detector` | front sector angle, mounting offset, clustering, frames, topics |
| `ros_watchdog/config/watchdog.yaml` | `watchdog` | socket path, heartbeat timeout, restart policy, supervised nodes |
| `watchdog_dummy/config/loop_node_params.yaml` | `loop_node` | node id, heartbeat period, simulated health |

### Parameters added to `inference_node` for sign localisation

| Parameter | Default | Meaning |
|---|---|---|
| `sign_geometry` | `false` | enable shape-aware localisation (needs a segmentation model) |
| `geometry_config` | `""` | sign catalogue; empty = the package's `config/sign_geometry.yaml` |
| `camera_info_topic` | `""` | calibration source; empty = `<rgb_topic>/../camera_info` |
| `geometry_log` | `""` | CSV file with every method's estimate per detection; empty = off |
| `retina_masks` | `true` | full-resolution outlines for the shape fit |
| `edge_noise_px` | `2.0` | assumed outline edge uncertainty in pixels |
| `rotate_180` | `true` | the OAK-D is mounted upside down |

---

## 7. Monitoring: latency monitor and watchdog

### Latency monitor

Measures how old each perception output is when it arrives:

```
latency = arrival time − header.stamp of the camera frame it was computed from
```

This covers capture, transfer, queuing, inference and publishing.

```bash
ros2 run object_detection latency_monitor --ros-args \
  -p topics:="['/detections', '/segmentation/mask']" -p csv_path:=/tmp/latency.csv
```

It logs rate, mean, p50 / p95 / p99 and maximum latency per topic, and on
Ctrl+C writes every sample to the CSV file. Run `tegrastats --interval 1000`
alongside it to record GPU load.

The monitor found that a 5-frame subscriber queue added about 140 ms of waiting
time when inference is slower than the camera. Both perception nodes now
subscribe **best-effort, depth 1**, so they always process the newest frame.

### Watchdog

`ros_watchdog` starts the nodes listed in `config/watchdog.yaml`, receives
their heartbeats on a UNIX socket and restarts a node that stops sending them
or reports itself unhealthy.

- Heartbeats are newline-delimited JSON: `id`, `timestamp_ns`, `isHealthy`,
  `msg`, plus an FNV-1a checksum.
- Per node: launch command, heartbeat timeout, restart on/off.
- Global: socket path, check period, restart delay, maximum restarts.
- Point `WATCHDOG_CONFIG` at another YAML file to use a different set of nodes.

```bash
ros2 run ros_watchdog watchdog                  # starts and supervises the configured nodes

# test with the dummy node (configured as id 1)
ros2 run watchdog_dummy loop_node --ros-args -p heartbeat_enabled:=false   # simulate a hang
ros2 run watchdog_dummy loop_node --ros-args -p is_healthy:=false          # simulate a fault
```

---

## 8. Semantic segmentation

A learned replacement for the colour and edge thresholds of the lane detector.
The network labels every pixel; the existing bird's-eye warp, curve fit and
lane-centre logic are meant to stay unchanged.

| | |
|---|---|
| Classes | background, drivable, yellow_line, centre_dash, obstacle |
| Network | LR-ASPP head on a MobileNetV3-Large backbone (ImageNet-pretrained), ~3.2 M parameters |
| Input | 512 × 288 |
| Speed | 38–41 ms per frame on the Jetson Orin |

**Workflow:**

```text
record drives ─► extract frames ─► SAM 2 auto-label ─► convert + clean masks ─► split ─► train ─► evaluate ─► export ONNX ─► ROS 2 node
```

| Step | Tool |
|---|---|
| Measure where the classic lane detector fails | `tools/lane_failure_report.py` |
| Extract frames from bags or videos | `tools/extract_frames.py` |
| Label with SAM 2: a few clicks, then tracked through the drive | `tools/auto_label.py` |
| Convert exports to class masks | `tools/convert_masks.py` |
| Split by recording, in blocks of consecutive frames | `tools/split_dataset.py` |
| Train (keeps the best validation mIoU) | `training/train.py` |
| Per-class IoU, speed, comparison images | `training/evaluate.py` |
| Export to ONNX with class metadata | `training/export_onnx.py` |

The class list is defined once, in `training/config/train.yaml`, and travels
with the model into the ONNX file, so the node needs no change when classes
change. Training uses brightness, contrast, small hue, shadow, glare and blur
augmentation, and **no horizontal flip**: the yellow line is always on the left.

The full step-by-step guide is in
[`6 - Semantic Segmentation/README.md`](Phase%201%20-%20Foundation%20%26%20Perception/6%20-%20Semantic%20Segmentation/README.md).

**Status:** the node runs on the vehicle and publishes `/segmentation/mask`.
Feeding the mask into the lane fit is the next step; steering still uses the
threshold detector.

---

## 9. Traffic-sign detection and localisation

### Detection

`inference_node` runs an Ultralytics YOLO model on every newest colour frame and
publishes one `Detection` per sign:

```text
Detection: header, class_name, class_id, confidence, distance (m, -1 = unknown), xmin, ymin, xmax, ymax
```

Both box models (YOLOv8, YOLO26) and segmentation models (YOLO26-seg) are
supported. The annotated image is computed only while something subscribes to
it.

### Shape-aware localisation (`sign_geometry:=true`)

The old method read the stereo depth at the box centre, which fails when the
centre hits the background or the sign is closer than stereo's minimum range.
The new method computes two independent distances and fuses them:

```mermaid
flowchart LR
    IMG["colour image"] --> SEGM["YOLO26-seg:<br/>class + outline"]
    SEGM --> FIT["fit known shape<br/>(ellipse / corners / height)"]
    CAT["sign_geometry.yaml<br/>shape + size"] --> FIT
    FIT --> ZG["distance from size"]
    SEGM --> ST["stereo depth<br/>inside the outline"]
    DEPTH["depth image"] --> ST
    ZG --> FUSE["inverse-variance fusion<br/>+ consistency check"]
    ST --> FUSE
```

- **Round signs:** ellipse fit; the long axis gives the distance, since turning a sign only shrinks the short axis.
- **Squares, diamonds, rectangles:** the outline's corners are matched to the known shape (PnP, IPPE).
- **Triangles:** the sign's height, which does not change when an upright sign turns.
- **Fusion:** each estimate is weighted by the inverse of its variance. Stereo dominates close up; size dominates far away.
- **Check:** χ = |z_size − z_stereo| / √(σ²_size + σ²_stereo). Above 3, the detection is flagged: stereo failed, the class is wrong, or it is a picture of a sign.

Sign sizes in `config/sign_geometry.yaml` were measured on the lab signs; 22 of
26 classes are measured. Unmeasured sizes get a 25 % uncertainty, so the fusion
leans on stereo for them.

### Dataset and evaluation tools

| Tool | Purpose |
|---|---|
| `tools/prepare_sign_dataset.py` | clean a Roboflow export, fix known wrong labels |
| `object_detection/dataset_split.py` | re-split so augmented copies and neighbouring frames never cross between train and test |
| `tools/audit_sign_labels.py` | flag outlines whose shape does not match their class |
| `tools/corrupt_test_set.py` | robustness test: dark, low contrast, glare, motion blur, noise |
| `tools/sign_distance_sim.py` | Monte Carlo comparison of the distance methods |

---

## 10. Results on the vehicle

Jetson Orin (25 W), OAK-D at 640 × 400.

| | Before | After |
|---|---|---|
| Sign detection latency, capture → result (p50 / p99) | 238 / 318 ms | **96 / 124 ms** |
| Sign distance error, median (38–67 cm) | 1.6 % (stereo at box centre) | **0.6 %** (fused) |
| Sign distance at 30 cm, below stereo range | 80 % wrong, no warning | flagged by the consistency check |
| Lane markings: yellow-line IoU (640 validation frames) | 0.45 (colour threshold) | **0.66** (segmentation) |
| Yellow-line IoU in darkened frames | 0.00 | **0.65** |
| Sign detector size at equal accuracy (mAP50-95 0.956) | YOLOv8m, 25.9 M params | **YOLO26s, 9.5 M params** |

Lane segmentation: mIoU 0.80 and pixel accuracy 0.98 on held-out frames.

---

## 11. Tests

```bash
cd ~/ros2_ws
colcon test --packages-select object_detection semantic_segmentation lane_detection
colcon test-result --verbose
```

`object_detection` has unit tests for the sign geometry, localiser, label audit,
dataset split, robustness corruptions and the latency statistics, plus flake8
and pep257 style checks.

---

## 12. Contributing

- Work on **`devel`** or a feature branch made from it, and open pull requests
  into `devel`. `main` is updated from `devel`.
- Check the pull request's **base** branch: GitHub defaults to `main`.
- Put new tunable values in the package's YAML file, not in the code.
- Run `colcon test` for the packages you changed before pushing.

### Authors

Arnav Pandit · Tanish Palsapure — Department of Electrical Engineering, IIT Bombay.
