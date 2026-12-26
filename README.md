# EC463 Team 16: ReflectAR

<p align="center">
<img src="./images/group-photo-5x1.jpg" width="50%">
</p>
<p align="center">
</p>

## Team links
- [Team Google Drive](https://drive.google.com/drive/folders/1N07-bnaPcyUIBm_3vJlsJzrRu5GT7IsA)
- [Team Board]()
- [ReflectAR Code (Arav's repo)](https://github.com/TyagiArav/ReflectAR)

---

# ReflectAR — Code

A virtual try-on mirror. ReflectAR tracks your body through an Intel RealSense depth camera (D415) or a plain webcam and draws simulated garments onto your reflection, rendered from your own eye position so they line up the way a real mirror image would.

v1 is a computer prototype: it runs on the computer's own camera and screen. It runs on Macs (Apple Silicon recommended) and Windows PCs (NVIDIA GPU recommended), and on Linux. The same pipeline is meant to drive a 43" two-way-mirror build later.

The system has two programs that talk over a local TCP socket:

```
 camera ──► perception/ (Python)  ──TCP 127.0.0.1:5566──►  unreal/ (Unreal Engine 5)  ──► screen
            pose, hands, depth,                             off-axis camera, cloth
            gestures, filtering                             garments, occlusion, UI
```

---

## Technologies used

### Perception service (`perception/`)

| Technology | What it's used for |
|---|---|
| **Python 3.11+** | The perception service and its tools |
| **ONNX Runtime** | Runs the neural networks on the best device available: **Core ML** (Apple Neural Engine or GPU) on Macs, **TensorRT / CUDA** on NVIDIA GPUs, **DirectML** on other Windows GPUs (`backend.py`) |
| **OpenVINO** | CPU inference. It's used whenever a model runs on the CPU, because it's about 1.6× faster there than ONNX Runtime's CPU path |
| **OpenCV** (`opencv-python`) | Webcam capture, image warping and resizing, checkerboard calibration |
| **NumPy** | All geometry, filtering and tensor pre/post-processing |
| **MediaPipe BlazePose (full)** | Body detection, 33-joint landmarks and the person segmentation mask. MediaPipe's ROI tracking is re-implemented in `blazepose.py`, so the MediaPipe package itself is **not** needed |
| **MediaPipe Hand Landmarker** | Where the hands and fingers are in every picture, and fist detection on a crop around the raised wrist |
| **Intel RealSense SDK** (`pyrealsense2`; `pyrealsense2-macosx` on macOS) | Colour + measured depth from a D415, aligned to the colour image (`realsense.py`) |
| **Depth Anything V2 Metric-Indoor-Small** | Metric depth from a single camera, when there's no RealSense |
| **One-Euro filter + constant-velocity Kalman filter** | Smoothing joints and predicting pose ahead in time (`filters.py`) |
| **TensorFlow + tf2onnx, ONNX** | Only used by `tools/` to convert the original models to `.onnx`. Not needed to run ReflectAR |
| **SciPy, Triangle** (`triangle` package) | Only used by `garments/make_garments.py` to author the garment FBX files. They are imported by that script but are not listed in `requirements.txt`; install them into the virtual environment before regenerating garments. Not needed to run ReflectAR |

All model files are already committed in `perception/models/`, in two forms: `.onnx` for ONNX Runtime, and the originals (`.tflite`, plus the OpenVINO IR `.xml`/`.bin` for depth) for OpenVINO. The pose and hand models also have a `_fp16.onnx` copy for the Apple Neural Engine. Nothing has to be downloaded.

### Renderer (`unreal/`)

| Technology | What it's used for |
|---|---|
| **Unreal Engine 5.8** | The real-time renderer and app (C++ project, no Blueprints) |
| **C++** | Everything in `Source/ReflectAR/` |
| **Procedural Mesh Component** | The simulated garments, their closures, the body occluders and the camera feed, rebuilt every frame |
| **Cloth shading model, virtual shadow maps, contact shadows** | Fabric with sheen and weave normal maps, soft shadows from a 3000 lux key light |
| **Python Editor Script Plugin** | `Content/Python/reflectar_setup.py` builds the materials, and `reflectar_garments.py` imports the garment FBX files, when they are missing at editor start |
| **Slate HUD** | On-screen prompts and the garment carousel (`SReflectARHud`) |
| **Kooima off-axis projection** | Renders the scene from the tracked eye position, as a mirror would show it (`UMirrorLocalPlayer`) |
| **Signed-distance fields + surface nets** | Generates each garment as one seamless mesh fitted to the user (`GarmentMesher.cpp`) |
| **XPBD cloth simulation** | Custom position-based cloth solver with body-capsule collisions (`ClothGarment.cpp`) |
| **Mask-trimmed occluders** | Hide the garment behind your hands, arms and head, trimmed per pixel to the person mask (`BodyProxy.cpp`, `M_Proxy`) |

The renderer was a Unity 6 project (HDRP / URP) until the port to Unreal (commit `8a50cbe`); the Unity version is in the git history before that commit if you need it. Where this README quotes a measurement taken "with the Unity renderer", it was made before the port.

---

## Repository layout

```
ReflectAR/
├── README.md                    # this file: full reference
├── SETUP.md                     # step-by-step setup for a new machine (macOS and Windows)
├── setup.sh                     # macOS one-time setup: Python env, Xcode + Unreal checks, C++ build
├── setup.bat                    # Windows one-time setup (runs setup_windows.ps1)
├── setup_windows.ps1
├── run_perception.sh            # starts the perception service (macOS / Linux)
├── run_perception.bat           # starts the perception service (Windows)
├── run_mirror.sh                # macOS: perception + the packaged app (lowest CPU / battery)
├── run_mirror_output.sh         # macOS: the picture for the two-way mirror (garments alone on black), a second renderer
├── run_latency_test.sh          # macOS: latency test, perception with per-stage timing + the app, then a report
├── run_shoulder_test.sh         # macOS: shoulder alignment test, BlazePose vs. shoulders you click by hand
├── .mcp.json                    # points Claude Code at the Unreal editor's MCP server (127.0.0.1:8000)
├── .gitattributes               # keeps .bat/.ps1 in CRLF and .sh in LF
├── garments/                    # authors the garments: make_garments.py (+ gp_*.py) writes the five FBX files
│   ├── *.fbx                    # heavyweight_tee, crewneck_sweatshirt, satin_blouse, flannel_overshirt, bomber_jacket
│   └── previews/                # PNG renders of each garment, and body-build / shoulder comparisons
├── perception/                  # Python tracking service: camera → pose/depth → TCP 127.0.0.1:5566
│   ├── requirements.txt         # Python dependencies, with the right runtime per platform
│   ├── server.py                # main service: camera → tracking → TCP stream
│   ├── webcam.py                # webcam / video-file capture
│   ├── transport.py             # the TCP link to the renderers, and its wire format
│   ├── distance.py              # the user's distance: calibration, fusion of the two cues, range check
│   ├── realsense.py             # Intel RealSense capture + aligned depth
│   ├── backend.py               # ONNX Runtime / OpenVINO model loading and device choice
│   ├── bodyshape.py             # measures the user's torso (widths, front mould, shoulder tops) from depth
│   ├── synthbody.py             # synthetic bodies and their depth images, for fake_server.py and the self-test
│   ├── fake_server.py           # synthetic skeleton (and optionally body shape) stream, for testing without a camera
│   ├── calibrate_intrinsics.py  # checkerboard camera calibration
│   ├── blazepose.py             # BlazePose detector + landmarks + person mask + ROI tracking
│   ├── closeup.py               # follows somebody whose head is out of the picture, too close to the camera
│   ├── handpose.py              # hand landmarks, following both hands, fist classifier
│   ├── torso.py                 # the torso's depth, read off its whole front
│   ├── depth.py                 # Depth Anything V2 metric depth (own thread)
│   ├── geometry.py              # back-projection, camera → mirror transform
│   ├── filters.py               # One-Euro / Kalman pose predictor
│   ├── arms.py                  # keeps the arms the length they are when the tracker foreshortens them
│   ├── parts.py                 # tells skin from the user's own clothes in the person mask, by colour
│   ├── gestures.py              # swipe + fist-hold detection
│   ├── recorded.py              # plays a tools/record_spin.py recording back as if it were the RealSense
│   ├── camtilt.py               # measures the camera's pitch from the depth image (--measure-tilt)
│   ├── tests/                   # tests that need no camera
│   ├── calib/                   # config.json (all tuning) + depth_calib.json
│   ├── models/                  # .onnx, .tflite and OpenVINO IR model files (~170 MB, committed)
│   └── tools/                   # model converters (only needed if a model changes), record_spin.py / replay_spin.py /
│                                # replay_shots.sh / tilt_recording.py (recordings), realsense_check.py and
│                                # realsense_specs.py (D415 bench), bodyshape_selftest.py, latency_report.py
│                                # (used by run_latency_test.sh), shoulder_click.py / shoulder_offset.py (shoulder tests)
└── unreal/                      # Unreal Engine 5.8 project (the renderer)
    ├── ReflectAR.uproject       # engine version + plugins
    ├── Config/                  # game mode, local player, renderer settings (DefaultEngine.ini),
    │                            # editor defaults (DefaultEditorSettings.ini, ...PerProjectUserSettings.ini)
    ├── Content/ReflectAR/       # the materials, and Garments/ (the imported FBX meshes), as committed .uasset files
    ├── Content/Python/          # init_unreal.py runs at editor start; reflectar_setup.py builds the materials,
    │                            # reflectar_garments.py imports garments/*.fbx
    └── Source/ReflectAR/
        ├── Public/, Private/    # ReflectARMirror (the app), TrackingClient, BodyRig (body shape, FBodyMould),
        │                        # BodyProxy, GarmentAsset + GarmentFit (FBX garments, fitted to the body),
        │                        # GarmentMesher (generated fallback mesh), ClothGarment, GarmentTrims, GarmentSpec,
        │                        # SReflectARHud (Slate HUD), ReflectARGameMode (spawns the mirror, draws the HUD),
        │                        # MirrorLocalPlayer
        └── ReflectAR.Build.cs
```

---

## Setup

**Quick start:** see [SETUP.md](SETUP.md). `./setup.sh` (macOS) or `setup.bat` (Windows) sets up the Python environment, checks Xcode or Visual Studio and Unreal Engine, and builds the project. The steps below are what they do, by hand.

### 1. Requirements

- **Git**
- **Python 3.11 or newer**, 64-bit (tested with 3.11 and 3.13)
- **Unreal Engine 5.8** (Epic Games Launcher → *Unreal Engine* → *Library*), and a C++ toolchain: **Xcode** with its Metal Toolchain on macOS (`xcodebuild -downloadComponent MetalToolchain`), **Visual Studio 2022 17.14+ or 2026** with the *Game development with C++* workload on Windows. The project is C++, so the editor compiles it on first open.
- A camera, optional: an **Intel RealSense D415** (preferred: it measures depth) on a **USB 3** port and cable, or any webcam. You can test everything without one (see [Running without a camera](#running-without-a-camera)).
- For accelerated inference, one of:
  - a Mac with **macOS 14+** (Apple Silicon) for Core ML,
  - an **NVIDIA GPU with driver 580+**, on Windows or Linux. CUDA and cuDNN are installed as pip packages, so there's no separate CUDA install,
  - any **DirectX 12 GPU** on Windows, via DirectML.

  Without any of these, everything runs on the CPU through OpenVINO. A 4+ core CPU is recommended.

### 2. Clone the repository

```bash
git clone https://github.com/tyagiarav/reflectar.git ReflectAR
cd ReflectAR
```

### 3. Set up the Python environment

The virtual environment must live at `perception/.venv`, because the launch scripts look for it there.

**macOS / Linux**

```bash
cd perception
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
cd ..
```

**Windows (PowerShell)**

```powershell
cd perception
py -3.11 -m venv .venv
.venv\Scripts\pip install --upgrade pip
.venv\Scripts\pip install -r requirements.txt
cd ..
```

`requirements.txt` picks the inference runtime for your platform:

| Platform | Installs | Runs on |
|---|---|---|
| macOS | `onnxruntime` | Core ML (Neural Engine / GPU) |
| Windows / Linux | `onnxruntime-gpu[cuda,cudnn]` | NVIDIA GPU via CUDA (falls back to the CPU without one) |
| All | `openvino`, `opencv-python`, `numpy` | CPU inference, camera, maths |

- **Windows without an NVIDIA GPU:** in `requirements.txt`, replace the `onnxruntime-gpu[cuda,cudnn]` line with `onnxruntime-directml` before installing.
- **Fastest NVIDIA path (optional):** also install TensorRT 10. The first start then builds TensorRT engines, which takes minutes; they're cached after that.
- **CPU-only Linux:** the `onnxruntime-gpu` CUDA wheels are large. To skip them, remove that line; everything then runs on OpenVINO.

Quick check that the models load (run from `perception/`; on Windows use `.venv\Scripts\python`):

```bash
.venv/bin/python -c "import json; from backend import Backend; from blazepose import BlazePose; from handpose import HandPose; from depth import MonoDepth; b = Backend(json.load(open('calib/config.json'))['compute']); BlazePose(b); HandPose(b); MonoDepth(b); print(b.summary())"
```

It prints which device each model ended up on, for example `pose_landmark_full=CoreML`, `=CUDA` or `=OpenVINO CPU`.

### 4. Open the Unreal project

1. Open `unreal/ReflectAR.uproject` (double-click, or *Browse* in the launcher). Unreal asks to build the `ReflectAR` module: choose **Yes**. On macOS you can instead run *Generate Xcode Project* from the `.uproject`'s context menu and build the `ReflectAREditor` target.
2. On the first editor start, `Content/Python/init_unreal.py` runs `reflectar_setup.py`, which writes the materials and the parameter collection to `Content/ReflectAR/` if `M_Proxy` is not there yet (the Output Log shows `ReflectAR setup: materials written to /Game/ReflectAR`). It also imports any missing garment FBX files from `garments/` into `Content/ReflectAR/Garments/`. The `.uasset` files for both are committed, so a fresh clone normally already has them; the scripts only fill in what is missing. To rebuild the materials, run `import importlib, reflectar_setup; importlib.reload(reflectar_setup); reflectar_setup.build()` in the Output Log's Python console.
3. Nothing else needs setting up: the project opens an empty map, and `AReflectARGameMode` spawns the mirror (`AReflectARMirror`), its lights and its HUD when you press Play.

### 5. Camera permissions

- **Intel RealSense on macOS:** macOS only lets root open a RealSense, so with one plugged in `run_perception.sh` and `run_mirror.sh` start perception with `sudo` and ask for your password. Nothing else needs setting up. Use a USB 3 cable plugged straight into the Mac: on a USB 2 link (the startup line says `USB 2.1`) the D415 only runs 640×480 at 15 fps; on USB 3 it runs colour at 960×540 @ 60 fps and depth at 848×480 @ 90 fps (the D415 can't do those rates at 1280×720, which tops out at 30). Quick test: `sudo .venv/bin/python tools/realsense_check.py` from `perception/`.

- **macOS:** grant camera access to the app you start perception from, such as Terminal, iTerm or VS Code: *System Settings → Privacy & Security → Camera*. Turn **Center Stage off** (*Control Centre → Video Effects*). It crops the image and changes the focal length, which breaks the geometry.
- **Windows:** *Settings → Privacy & security → Camera*, and allow desktop apps to use the camera. Close other apps that are using it.

The camera API is chosen automatically (AVFoundation on macOS, Media Foundation on Windows, OpenCV's default on Linux). To force one, set `camera.api` in `perception/calib/config.json` to `avfoundation`, `msmf`, `dshow`, `v4l2` or `any`.

---

## Running

Start the two halves in either order. The Unreal app waits for perception and connects on its own.

**1. Start perception**

```bash
./run_perception.sh          # macOS / Linux
run_perception.bat           # Windows
```

Both run `server.py --log` from inside `perception/`, and pass any extra flags through. To run it by hand, `cd perception` first, because paths are relative.

Startup prints a `[backend] …` line saying which device each model runs on, a `[cam] …` line, and `[net] listening on 127.0.0.1:5566`. The first start also compiles the models (Core ML: seconds; TensorRT: minutes). Later starts use the cache in `perception/models/cache/`.

**2. Start the renderer:** in the Unreal editor press **Play** (*Selected Viewport*, or *New Editor Window* for a window you can resize to the screen).

**Lowest CPU / battery (macOS):** package the app once (*Platforms > Mac > Package Project*, into `unreal/Build/`, which gives `unreal/Build/Mac/ReflectAR.app`), then run `./run_mirror.sh`. It starts perception and the app together, and stops perception when you quit the app with **Esc**. The editor redraws its own windows every frame, so the packaged app uses much less CPU.

**The picture for the two-way mirror:** `./run_mirror_output.sh` starts a second renderer that draws the garments alone on black, from the user's eye point, with no interface: on a two-way mirror black lets the real reflection through, so only the clothing appears, on the reflected body. It runs beside the normal view on the camera image, off the same perception service (which serves it on port 5567 with the pose and person mask but not the camera images), and it is the same program with `-ReflectARMirrorOutput`, so the garment code is shared: what is improved in the camera view shows on the mirror the same way. Swipes change the garment in both. Without arguments it starts full screen on the display whose size matches `screen.res_x` × `res_y` in `perception/calib/config.json` (the main screen if none does), or pass `-windowed -ResX=540 -ResY=960` to try it in a window.

**Calibrating at the mirror:** with the mirror output's window focused, stand in front of the glass and move the clothes onto your reflection: **Up / Down** move them up / down (0.25° of camera tilt a press), **Left / Right** move them sideways (5 mm of camera position), **U / D** make them larger / smaller about the chest (0.5 %); **Shift** multiplies the step by four. The values show at the lower left and are logged as `[ReflectAR calib] …`; put them in `perception/calib/config.json` (`camera_pose.tilt_down_deg`, `camera_pose.pos_m[0]`, `screen.picture_scale`) and restart perception and the mirror output. In this window the garments change with **,** and **.** (and with swipes). `server.py --measure-tilt` prints the camera's pitch measured from the floor, ceiling and walls in the depth image, as a rough cross-check (it wandered by about ±2° on walls alone).

For the garments to land on the reflection, `perception/calib/config.json` must describe the mirror: `screen` is the display's active area in metres (and its resolution), and `camera_pose` is where the camera's colour lens sits relative to the display's lower-left corner (`pos_m`: x to the right, y up, z out of the glass) and how far it is pitched down (`tilt_down_deg`), for a camera on top of the mirror looking down at the user. One degree of tilt error moves the garment about 3.5 cm on a user 2 m away, so measure it carefully. `tools/tilt_recording.py` re-shoots a recording as a pitched-down camera would have seen it, to test a tilt without the mirror.

Stand **1–3 m** from the screen. Outside that range a prompt shows ("Please step back" / "Come a little closer"), the camera picture dims, and gestures are disabled.

### Useful `server.py` flags

| Flag | Effect |
|---|---|
| `--log` | Print tracking state every second, plus a `[swipe?] … reject` line explaining every rejected swipe |
| `--snapshot dbg.jpg` | Write an annotated debug frame every second |
| `--video file.mp4` | Replay a recording instead of the webcam |
| `--recording <dir>` | Play a `tools/record_spin.py` recording (colour + depth) as if it were the RealSense; `--frames A:B` loops part of it |
| `--no-gestures` | Don't send swipe or select events |
| `--no-shape` | Don't measure the body's build; garments are cut for an average one |
| `--measure-tilt` | Print the camera's pitch measured from the depth image every 2 s |
| `--no-image` | Don't stream the camera image to the renderer |
| `--calib-dist <m>` | Distance calibration (see below); exits when done |
| `--ep-log` | Show how much of each model Core ML / TensorRT took and what fell back to the CPU |
| `--latency-log <csv>` | Write each frame's per-stage times (exposure, arrival, pose done, joints ready, sent) to a CSV; used by `run_latency_test.sh` |
| `--config <path>` | Use a different config file (default `calib/config.json`) |

### Test scripts (macOS, RealSense)

Both need the D415 and ask for your password, because macOS only lets root open it. Results go to `test_runs/`, which git ignores.

- `./run_latency_test.sh` starts perception with per-stage timing (`--latency-log`) and the Unreal editor in game mode. In the app, press **L**, move for about 60 s, press **L** again, then quit with Cmd+Q. It then prints a per-stage latency table (`tools/latency_report.py`).
- `./run_shoulder_test.sh [label]` captures 10 frames of you standing still, facing the camera, then opens a window where you click both shoulder joints on each frame, and prints how far BlazePose's shoulders are from your clicks (`tools/shoulder_click.py`). `tools/shoulder_offset.py` is an older version of the same test that uses stickers and tape-measured distances.

### Tests (no camera needed)

```bash
cd perception
.venv/bin/python -m unittest discover tests      # geometry, filters, distance, gestures, the TCP link
.venv/bin/python tools/bodyshape_selftest.py     # the body-shape measurement, on synthetic bodies
```

### Running without a camera

`fake_server.py` streams a synthetic walking and waving skeleton in the same wire format, so you can work on the renderer anywhere (on Windows use `.venv\Scripts\python`):

```bash
cd perception
.venv/bin/python fake_server.py                   # idle skeleton at 1.8 m
.venv/bin/python fake_server.py --script swipe    # repeatedly triggers swipes
.venv/bin/python fake_server.py --script fist     # triggers the fist-hold select
.venv/bin/python fake_server.py --dist 0.8        # stand too close, to test range prompts
.venv/bin/python fake_server.py --script belly --mask   # still pose, hands on the belly, with a person mask (also: --script shoulders)
.venv/bin/python fake_server.py --build belly --shoulders sloped   # also send a measured body shape
```

| Flag | Effect |
|---|---|
| `--script none\|swipe\|fist\|belly\|shoulders` | The motion: `none` walks and waves; `swipe` and `fist` trigger those gestures; `belly` and `shoulders` hold still with the hands resting on the belly or the shoulders, for occlusion tests |
| `--dist <m>` | Distance from the screen (default 1.8) |
| `--port <n>` | Override the port in `config.json` |
| `--mask` | Also send a person mask drawn from the skeleton |
| `--build none\|slender\|average\|heavy\|belly\|chest` | Send a `shape` message for a synthetic body, as the depth camera would (see [Body shape](#how-it-works)). Default `none`: no shape is sent |
| `--shoulders normal\|sloped\|square` | With `--build`: how steeply the shoulders slope |
| `--no-mould` | With `--build`: send only the six widths and depths (`a`, `d`), without the mould (`ga`, `gz`) or the shoulder tops (`sh`) |

Then press Play in Unreal. With `--build`, the garments are cut to the synthetic body. This is the way to check the renderer's body-shape fit on a machine with no RealSense, but it only shows that the renderer follows the numbers it is sent.

To check the measurement itself without a camera, run the self-test from `perception/`:

```bash
.venv/bin/python tools/bodyshape_selftest.py
```

It renders a depth image of each synthetic body in `synthbody.py` (slender, average, heavy, belly and chest builds, and the average one with normal, sloped and square shoulders), adds a little depth noise, runs the same `BodyShape` code that `server.py` uses, and prints how far the measured mould, widths and shoulder tops are from the body that was rendered. It ends with `OK` if the mould is within 12 mm everywhere, or `FAILED` otherwise.

---

## Controls

| Action | Gesture | Key |
|---|---|---|
| Previous / next garment | Swipe a hand to the right / left, above hip height. Like scrolling: the carousel follows your hand (`swipe_direction`) | ← / → |
| Select garment | Raise a hand above the shoulder, make a fist, hold 5 s (the ring fills) | Space |
| Camera-feed ↔ mirror mode | – | M |
| Show body proxy / cube test / debug overlay | – | B / C / D |
| Pose prediction on / off (A/B test) | – | P |
| Occlusion trimmed to the person mask on / off (A/B test) | – | O |
| Prediction lead −5 / +5 ms (Mirror mode) | – | [ / ] |
| Latency test on / off (see `run_latency_test.sh`) | – | L |
| Quit | – | Esc |

There are 5 upper-body garments (`GarmentSpec.cpp`), each made from an FBX mesh in `garments/`: heavyweight tee, crewneck sweatshirt, satin blouse, flannel overshirt and bomber jacket. The same toggles (and the light levels `KeyLux`, `FillLux`, `Ambient`) are properties of `AReflectARMirror`, editable in the *Details* panel while playing.

---

## Configuration and calibration

All tuning lives in `perception/calib/config.json`. Each section has a `_note` explaining its fields.

- **Inference device (`compute`):** `backend` = `auto` | `onnx` | `openvino`, and `pose_device` / `depth_device` = `auto` | `ane` | `gpu` | `cpu`. `auto` means the Neural Engine on Macs, the GPU where an NVIDIA or DirectML GPU is available, and otherwise the CPU. `pose_threads` / `depth_threads` set CPU thread budgets (0 = automatic).
- **RealSense (`camera.source`, `camera.realsense`):** `source` is `auto` (the RealSense when one is connected and can be opened, else the webcam), `realsense` or `webcam`. With a RealSense, intrinsics come from its factory calibration and distance is measured, so the intrinsics and distance calibrations below are webcam-only. Set `camera_pose` to the position of its **colour** lens. The `usb3` / `usb2` entries pick the stream mode per USB link.
- **Distance (webcam only; required on a new machine or camera):** stand exactly at a measured distance and run `./run_perception.sh --calib-dist <metres>`. Do this at two distances, such as 1.0 m and 2.0 m. Each run adds a point to `perception/calib/depth_calib.json`, and two points fit a scale and offset for each depth cue. Without it, the 1–3 m prompts can be off by up to 40 %. The committed file was calibrated on the original MacBook.
- **Camera intrinsics (recommended):** print a 9×6 inner-corner checkerboard, measure one square, then run `.venv/bin/python calibrate_intrinsics.py --square <metres>` from `perception/`. Show the board at 15–25 angles and distances, pressing SPACE for each one, then press Q to solve. This writes `calib/intrinsics.json`. Until you do, the field of view comes from `camera.hfov_deg`.
- **Screen and camera position:** `screen` (physical size in metres and resolution) and `camera_pose` (the camera's position relative to the screen's lower-left corner) default to a 14" MacBook Pro. Measure and change them for any other display, including the 43" mirror build.
- **Camera:** `camera.index` picks the camera if the wrong one opens, and `camera.api` the capture API (see [Camera permissions](#5-camera-permissions)).
- **Body shape (`shape`, RealSense only):** `time_constant_s` is how long the measurements are averaged over (1.5 s), `max_turn` is how far the user may turn from facing the camera before samples are ignored (the difference in the two shoulders' depth divided by the shoulder width), and `min_samples` is how many samples a height or cell needs before it is sent. See [How it works](#how-it-works).
- **Occlusion mask:** `net.mask_width` is the resolution of the person mask sent to the renderer (0 turns it off). At 480 a pixel is about 5 mm on the user, enough to keep fingers apart.
- **Prediction lead (optional, Mirror mode):** wave a hand and press [ / ] until the garment stops trailing or leading the reflection. Then add the shown lead to `camera.latency_s` (or `predict.display_latency_s`).

With a webcam, absolute distance is approximate (±10–20 %); fusion helps. The RealSense measures it (D415: about ±2 % at 2 m).

---

## How it works

- **Inference backends (`backend.py`):** each model loads through ONNX Runtime on the best device it finds, or through OpenVINO on the CPU. On a Mac, the Neural Engine is a good fit because the renderer doesn't use it, so inference neither loads the CPU nor competes with rendering. Given the same input, both backends agree to 0.01 px in float32. The Neural Engine only runs float16, so on `ane` the pose and hand models load from their `_fp16.onnx` copies; Core ML would otherwise run a float32 model on its CPU path. Those copies move pose landmarks by ~0.7–1 px on 1280×720 frames (visible joints) and hand landmarks by ~0.1 px. Set `pose_device` to `gpu` for float32 on the Apple GPU instead. The `.onnx` files were converted from the originals with `tools/convert_models.py` (the MediaPipe `.tflite` models) and `tools/ir_to_onnx.py` (the depth IR); you only need to re-run them if a model changes.
- **Pose:** the stock MediaPipe BlazePose *full* detector and landmark models, with MediaPipe's ROI tracking re-implemented (`blazepose.py`). When someone steps so close that their head leaves the picture, the model alone folds the body up or loses it; `closeup.py` then follows them by optical flow and by the outline seen in the picture, and checks the model's answers against that; an arm that is out of the picture keeps the shape it was last seen in, its elbow no nearer than 0.3 m (`arms.py`). Each joint's 3D position comes from back-projecting its 2D pixel at a fused distance, plus BlazePose's relative per-joint depth, so the skeleton always lands exactly on the person in the image (`geometry.py`, `server.py`).
- **Depth from a RealSense (`realsense.py`):** colour and depth stream together and depth is aligned to the colour pixels on the capture thread. The torso depth sets the distance directly, and each visible joint but the shoulders and hips takes the depth measured at its pixel (the nearest surface within 0.35 m of where BlazePose puts it, so limb edges don't read the wall; a hand may be up to 0.65 m nearer than that, because BlazePose flattens an arm pointed at the camera), pushed back by a surface-to-joint offset (`depth.*_surface_offset_m`). The shoulders' and hips' depth comes from a plane laid through the whole front of the torso, leaving out what the arms and hands cover, plus each joint's own slowly learnt distance from it (`torso.py`): read at their pixels alone, it was that of any forearm passing in front, and the garment shook with it. Of somebody turned side-on the far shoulder and hip, hidden by the near ones, go behind them by as much as BlazePose says. Hidden joints keep BlazePose's relative depth. Frames carry their exposure time on the host clock. On start the camera is reset and the start retried until frames arrive, because on macOS a stopped or refused D415 often streams nothing until it's power-cycled.
- **Depth from one camera (webcam):** Depth Anything V2 *Metric-Indoor-Small*, converted to OpenVINO IR, runs on its own thread, capped at 2 Hz (`compute.depth_max_hz`; 0.5 Hz when nobody is in view) with its own CPU-thread budget so it doesn't slow pose inference. Its torso depth is fused with a skeleton-size cue (70 % mono depth). When the two disagree, mono depth wins, because the skeleton cue is the one that glitches when limbs leave the frame.
- **Gestures:** `gestures.py`. A swipe is one fast, mostly sideways stroke of the hand (wrist, index and pinky combined, so one blurred landmark doesn't break it), measured on the raw 2D image relative to the shoulders, so it's independent of distance and has no filter lag. It fires mid-stroke once the hand has covered 0.8 shoulder widths with a peak speed of 1.8 shoulder widths/s. Moving the hand back is not a swipe: a stroke the other way only counts once the hand has been still for 0.6 s, and within 3 s of a swipe only if it's at least 80 % as fast. `swipe_direction` is `natural` (scrolling: move the hand right to bring in the item on the left) or `pointer`. With `--log`, rejected strokes print a `[swipe?] … reject` line with the reason. On a synthetic benchmark of realistic swipes, returns, double swipes and non-swipe hand motion, 96 % of swipe cases and 98 % of non-swipe cases come out right (previous detector: 86 % / 94 %; its main failure was the way back firing as an opposite swipe). Fist = MediaPipe hand-landmark model on a crop around the raised wrist (`handpose.py`), with finger-curl ratios. A fist held still blocks swipes.
- **Latency / pose prediction:** perception sends each frame's joints *with velocities* at the frame's capture time (`filters.PosePredictor`: One-Euro at rest, a constant-velocity Kalman filter once a joint moves). At rest the filter is slow (0.1 Hz) and ignores speeds under 3 cm/s (`deadband`), which is what the landmarks' noise alone reads as: passed on, that noise tugs the joints against each other and the cloth between them ripples on someone standing still. Joints are filtered along the camera's line of sight and across it separately (`filters.RayPredictor`), because measured depth is several times noisier than a pixel, and the hips as seen from the shoulders (`filters.BodyPredictor`), because the pose model's hips flip about under a shirt and a torso doesn't. The hands' own points (wrist, index, pinky, thumb) come from the hand landmark model whenever it finds them, which is steadier and right where the arms cross (`handpose.HandTracker`, about 1 ms a frame for both hands). Every render frame, `FTrackingClient::Predict` extrapolates them to the moment that frame reaches the screen, so the garment sits on where the body is now, not where it was ~80 ms ago, and moves at the render rate rather than in 30 Hz steps. In *CameraFeed* mode the overlay is instead matched to the capture time of the image shown under it. Clocks are synced from each frame's send time. Measured end to end with a known trajectory and 60 ms latency: fast-motion error halves (110 → 55 mm), slow motion −20 %, rest jitter < 1 mm/frame. The rest of the pipeline was cut too: JSON goes out before the camera image, the fist classifier runs on its own thread, and pose and depth get separate OpenVINO thread budgets. Together these took capture→renderer from 141 ms to 19 ms on a 4-core test box (measured with the Unity renderer). Tuning lives in `predict`, `filters` and `camera.latency_s` in `calib/config.json`. Debug line (D) shows latency and prediction horizon.
- **Occlusion (`BodyProxy.cpp`, `M_Proxy`):** stand-ins for the body hide whatever of the garment is behind it. Parts under the garment (torso, neck, sleeved arm) are fitted capsules. Exposed parts (bare forearms, hands with fingers, head with hair) are drawn oversized, then trimmed per pixel to the person mask that BlazePose's landmark model produces (sent with each frame, `net.mask_width`): each fragment is projected into the camera image and dropped where the mask says there is no person, so the cut-out follows the real silhouette. In Mirror mode the lookup uses where that body part was when the mask was captured, so prediction doesn't tear it; on the camera view the mask was cut from the picture shown, so it is looked up where the part is drawn. Oversized parts are pushed back by their oversize so they can't poke through sleeves or the collar, and are kept off the garment's outline on screen, where the mask can't tell a hand from the torso behind it (a fitted core hides the cloth there). When `parts.py` can tell the user's skin from the shirt they came in (by colour: skin from the face, the shirt from the middle of the torso), the mask says which is which and every part is trimmed to its own pixels instead, over the garment too: hands are cut out finger by finger, and none of the user's own shirt is drawn with them. Skin that is no hand's (an arm's, the throat's) is told from the hands by the hand model's points, so a hand laid on the other arm or held under the chin is drawn without them. What the camera sees of a hand or a bare arm has nothing in front of it, so on the camera view they are drawn 8–12 cm nearer than they are. Where the two colours are too alike, or no face has been seen yet, it falls back to the plain mask. The occluders are one procedural mesh rebuilt each frame; each part's trim flag, depth push and motion since the mask go in its vertices' UV1–UV3. Seen from behind, the neck and head are drawn a little further back, so the collar is in front of the nape; an open neckline (the satin blouse) shows what is really inside it, the user's own collar included. They draw as the camera-feed pixel they cover (CameraFeed mode) or black (Mirror), so they read as the real body, and they cast shadows, so hands, arms and the head shade the garment. B shows them (trimmed parts tinted warm). With the Unity renderer, on the test clip, they covered 99 % of the real hands, forearms and head (capsules alone: 87 %), and occluder pixels off the body dropped from 35 % to 7 %.
- **Wire format:** TCP, with Python as the server. Each message is 1 type byte, a 4-byte big-endian length, then the payload: `J` = JSON tracking frame (when a depth camera is measuring the user's build it includes a `shape` object with `a`, `d`, `ga`, `gz` and `sh`, see *Body shape from depth* below); `R` = float64 capture time + uint16 width + uint16 height + RGB24 camera image (rows bottom first); `M` = float64 capture time + uint16 width + uint16 height + the person mask (uint8, 255 = person; in frames with `parts`, 255 a hand's skin, 235 any other skin, 200 hair and trousers, 165 undecided, 150 the user's own shirt, and under 128 nobody). The image goes raw because on one machine that's far cheaper than a JPEG encode plus a decode.
- **Coordinates:** all body, cloth and garment code works in "body coordinates": metres, x to the right as seen facing the screen, y up, z into the screen (perception's Mirror frame with z flipped; `BodyMath.h`). The `MirrorWorld` component maps them to Unreal space (cm, X forward, Y right, Z up) with a proper rotation and ×100, so geometry keeps its winding; in Mirror mode it also mirrors body z, which is the reflection.
- **Renderer (`ReflectARMirror.cpp`, `MirrorLocalPlayer.cpp`):** two modes. *CameraFeed* places the view at the webcam pose with its intrinsics over the live camera feed, mirrored by flipping the view's x axis (Unreal sees a reflected view and reverses culling itself). *Mirror* renders the reflected `MirrorWorld` with a Kooima off-axis frustum from the tracked eye; this is the mode the two-way-mirror build will use. `UMirrorLocalPlayer::GetProjectionData` hands both to Unreal as a view matrix and a reversed-Z, infinite-far projection.
- **Look:** physical units: a 3000 lux key light with soft shadows (30° light source angle) and contact shadows, of which an arm can only take away `ShadowShare` (15 %, about what the user's own shirt loses under their arms; the rest comes from a light that casts none, as a room's would), a 700 lux fill, and the room's bounce light as an emissive term (`Ambient`), since there is no environment to light the cloth indirectly. The camera exposure is fixed (ISO 100, 1/60 s, f/4, EV100 ~10), with no tone curve, bloom, vignette, motion blur or film grain, so the camera feed passes through unchanged (the feed and occluder materials divide the exposure back out) and black stays black on the mirror. FXAA instead of TSR, because the cloth has no motion vectors and TSR would smear it. Lumen and reflections are off (`Config/DefaultEngine.ini`).
- **Garments (upper body only):** 5 tops in `GarmentSpec.cpp`: heavyweight tee, crewneck sweatshirt, satin blouse, flannel overshirt, bomber jacket.
  - *Authored meshes* (`garments/*.fbx`, `GarmentAsset.cpp`, `GarmentFit.cpp`): each garment is an FBX sewn from pattern pieces and draped on a reference body by `garments/make_garments.py` (about 5 minutes per garment; an artist's FBX with the same conventions works too). `Content/Python/reflectar_garments.py` imports them into `/Game/ReflectAR/Garments` (missing ones automatically at editor start; run `reflectar_garments.import_all()` after regenerating). Vertex colours carry the sewing: R = pinned to the body (yoke, sleeve heads, back of the collar), G = elastic band, B = ribbed knit. At run time `FitGarmentAsset` reshapes the mesh from the reference body to the user (its length to the torso's with the arms hanging, `FBodyRig::CutLen`, and a centimetre to spare): each torso section becomes the user's measured section (the front of it from the mould of their torso, see below) while every vertex keeps its distance off the body, sleeves scale along the arm lengths, and the two blend across the armhole. Free fabric is fitted to the body's front as cloth hung over it lies (it falls from a belly or chest and doesn't tuck back in underneath); ribbed hems grip the body itself. The cloth itself is free from the chest down and along the sleeves (it rests on the body and may not sag more than about a centimetre below its cut), and keeps close to its cut around the armholes and upper chest. The yoke takes the measured slope of the shoulders, but not in the middle of the front and back: there the throat and the nape are no higher than the shoulder points. Collars are widened to go round a neck. If an FBX asset is missing, the garment falls back to the generated mesh below.
  - *Body shape from depth* (`perception/bodyshape.py`): with the D415, perception measures the user's torso and sends it in the `shape` object of each tracking frame, only when the user is in range and facing the camera (`shape.max_turn`). It has five fields. `a` and `d` are the torso's half-width and half-depth in metres at six heights between the hips and the shoulders (a height of -0.05 to 0.72 of the torso length): the edges come from jumps in depth, the half-depth from fitting an ellipse to the curvature of the front surface along a line of depth samples. `ga` and `gz` are the *mould*: a grid of 16 heights by 5 positions across (0 to 0.8 of the half-width, both sides averaged), where `gz` is how far the body's front surface stands forward of the plane through the hip and shoulder joints and `ga` is the half-width at each height. The samples are placed in 3D, so a belly is entered at its true height rather than as a deeper oval. `sh` is the shoulder tops: how high the silhouette rises above the shoulder joints at four points between the neck and each shoulder joint, which is the slope of the shoulders, taken while the arms hang and the user stands upright, because a shoulder goes up with its arm (any other pose only counts until then). A value of 0 means not measured yet. Each value is the plain mean of its first readings, then a slow average over `shape.time_constant_s` (10 s). A reading far from a value built up over ten seconds is dropped unless it lasts for fifteen, and nothing of the front is read while the user bends towards the camera.
    The renderer (`FBodyShape::Apply` and `FBodyShape::ApplyMould` in `BodyRig.cpp`, which fill `FBodyRig::Profile` and `FBodyRig::Mould`, an `FBodyMould`) takes these instead of the mask silhouette. `FitGarmentAsset` (`GarmentFit.cpp`) fits the garment's front to the mould, `FRestSkeleton::TorsoSection` gives the user's section at any height, and the cloth in `ClothGarment.cpp` collides with the same surface. `fake_server.py --build` (see [Running without a camera](#running-without-a-camera)) sends the same message for synthetic bodies from `synthbody.py`, and `tools/bodyshape_selftest.py` checks the measurement against rendered depth images of those bodies.
    Limits that are true today. The mould has only been tested on those synthetic bodies (the self-test and `fake_server.py`), not on a real D415 or a real person, because a RealSense on macOS needs `sudo` and that has not yet been done for this feature. Only the front and the silhouette width are seen: the back of the torso is not measured and stays generic, and the sides are inferred from the width at the silhouette edge and the elliptical fit to the front. The depth camera measures the surface it sees, which is the person in the clothes they are wearing, so a thick jacket gives a larger torso than the body under it.
  - *Body shape from the mask* (`BodyRig.cpp`, `FBodyShape`), used when there is no depth measurement (a webcam): the torso is measured from the person mask at six heights between the hips and the shoulders. It walks the mask outward from the torso's centre line to the silhouette edge, then averages the ratio to the generic body over ~1.5 s into `FBodyRig::Profile`. A side is skipped while its arm touches the torso (that edge would be the arm), so it measures whenever an arm is away from the body, for example while swiping. Nothing is measured unless the user faces the camera (±25°). Wider also means deeper (60 % of the width change), for chest and belly. Garments rebuild in the background when a level changes by more than 8 % for 1.5 s.
  - *Generated mesh* (`GarmentMesher.cpp`), used only when a garment's FBX asset is missing: the garment is generated per user as one seamless surface. A signed-distance field smoothly blends the torso, shoulders, sleeves and collar, so armpits and shoulders have no gaps. It is meshed with surface nets and cut open at the neck, hem and cuffs. The torso cross-section follows the measured body plus ease. Below the chest it hangs from whatever is widest above it (chest or belly) by `Fit` (a per-garment value in `GarmentSpec.cpp`; 1 for all five current garments), the way fabric falls instead of tucking into the waist. Ribbed hem bands pull back in to the hips, and gathered cuffs sit at the wrist with the sleeve bloused over them; both hold to the body in the cloth sim. Built on the thread pool.
  - *UV layout*: the surface is laid out like sewn pattern pieces: front and back panels unrolled around the torso (side seams), a yoke over the shoulder tops, and each sleeve unrolled around the arm (seam underneath). Texture stretch, measured on an earlier set of generated garments (tee, flannel, hoodie): median 1.0, 90th percentile ≤ 1.45, area scale within ±8 % for 90 % of the surface. Vertices are split along the seams only for drawing; the solver keeps the welded mesh, and normals come from it, so seams don't show in the shading.
  - *Closures* (`GarmentTrims.cpp`): real geometry that rides on the cloth. A raised placket with sewn buttons (the flannel overshirt), or a zipper with tape, teeth, slider and pull (the bomber jacket). It hangs off a chain of points found by ray down the centre front of the rest mesh; each point follows its triangle on the simulated cloth and carries a local frame, so the closure bends with the fabric.
  - *Physics* (`ClothGarment.cpp`): an XPBD cloth solver, with near-inextensible stretch, soft compression so the fabric buckles into wrinkles, and bending, gravity, inertia and damping. It collides with capsules fitted to the body. The cloth is tethered to a version of the mesh skinned to six tracked bones; the tether is ~0 at the collar and shoulders and grows toward the hem and cuffs. The collar leans with the user's neck, two fifths of the way to the head. Neighbouring points of the cloth rub on each other (`RubTorso`, `RubSleeve`): part of the difference in their speeds goes in every substep, so a push doesn't run on through the front as waves. The body moves in steps, one for each picture of the camera, and two things keep those steps out of the folds: only a share (`Swing`) of the changes in the body's speed, evened out over `SwingTime`, is left to the cloth as inertia, and a body part that pushes the cloth aside moves it without giving it speed. Where the picture still shows the user's own shirt outside the garment, the nearest cloth is drawn let out just past its edge, by up to 7 cm (`LetOut`); the simulation knows nothing of that. Folds turn with the bone they hang on. Fabric parameters (denim stiff, jersey soft, puffer thick) are per garment.
  - *Letting out* (`FClothGarment::CoverClothes`): where the camera still sees the user's own shirt beside the garment (or a bare arm beside a long sleeve), the nearest cloth is drawn up to 7 cm further out to cover it, easing off over the cloth around. Only what is drawn moves, not the simulation. It works in camera-feed mode only and needs the mask from `parts.py`.
  - *Pressing* (`Iron` in `GarmentSpec.cpp`): rounds of smoothing over the yoke, collar and sleeve heads when an FBX is fitted, for creases that were modelled into it. Only the sweatshirt needs it (60).
  - *Shading* (`M_Fabric`): Unreal's cloth shading model, with per-fabric base colour, a weave normal map and a mask (AO in the weave's valleys, smoothness per fibre: fleece 0.1, denim 0.2, nylon 0.5–0.6), all generated at startup (`FFabricMaps`, 512² with mips), and sheen (fuzz) per garment. Two-sided, lit by the outward normal on both sides, so shading doesn't depend on triangle winding. While a garment fades in or out it switches to a translucent copy of its material (`M_FabricFade`).

---

## Performance and battery

Measured on an M5 Pro while tracking one person (CPU, 100 % = one core), with the Unity renderer; the Unreal renderer hasn't been measured yet. The "before" figures are from the OpenVINO-only build:

| | Before | After |
|---|---|---|
| Perception | ~970 % | ~120–170 % with pose on the CPU; about half that with pose on the Neural Engine |
| Renderer | 85–220 % (Editor, Play mode) | ~55 % (standalone app) |
| Worst frame | up to 533 ms (garment rebuild on the main thread) | ~22 ms |

What made the difference:
- **Depth model:** runs at 2 Hz (`compute.depth_max_hz`), and 0.5 Hz with nobody in view (`depth_idle_hz`). It only feeds the user distance, which is smoothed at < 1 Hz.
- **Pose on the Neural Engine:** the pose and hand models run as float16 on the Neural Engine (pose 9.7 → ~3 ms per frame, hands 6.4 → ~2 ms). Replaying a 1280×720 clip at 30 fps, perception went from 109–114 % to 53–54 % CPU.
- **CPU thread budgets:** 2 threads each for pose and depth when they run on the CPU (`pose_threads`, `depth_threads`); big pools spin and burn power for ~1 ms of latency.
- **Idle mode:** with nobody in view for 3 s, person detection drops to 6 fps (`idle_pose_fps`).
- **Camera image:** sent raw over localhost instead of as JPEG.
- **Garment meshes:** built on a worker thread and pre-built for all 5 garments once someone is tracked. A rebuild needs a sustained change in the user's measurements (3 s cooldown while the profile settles, then 10 s), because each rebuild changes the cut. A garment made from its authored mesh is eased into the new cut from where it hangs; a generated one starts afresh.
- **Cloth:** mesh detail scales with body size and is capped at 4,000 vertices. The cloth inherits 90 % of the body's motion each frame, so it doesn't trail behind the user.
- **Frame rate:** capped at 60 fps while tracking and 30 fps when idle, with vsync off (a 120 Hz panel would otherwise render 120 fps).
- **Diagnostics:** the renderer logs `[ReflectAR stats]` every 3 s (Output Log) with fps, worst frame, cloth cost and rebuild count.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Could not open camera` | macOS: grant camera permission to your terminal app. Windows: check camera privacy settings, close other apps using the camera, or set `"api": "dshow"` in `camera` in `config.json`. Also check `camera.index` |
| `FileNotFoundError` for `calib/config.json` or `models/...` | Run `server.py` from inside `perception/`, or use the launch script |
| `.venv/bin/python: No such file or directory` | The virtual environment must be at `perception/.venv`; redo step 3 |
| Models run on the CPU although you have a GPU | Check the `[backend]` startup line. NVIDIA: update the driver to 580+. Windows without NVIDIA: install `onnxruntime-directml` (step 3). Run with `--ep-log` for details |
| `[backend] … TensorrtExecutionProvider failed … trying without it` | TensorRT isn't fully installed. This is harmless: it falls back to CUDA |
| The app stays on "Starting… Waiting for the perception service" | Check that perception printed `[net] listening on 127.0.0.1:5566` and nothing else uses port 5566. Host and port are set in `net` in `config.json`, and separately in the renderer (`ReflectARMirror.cpp`, or `-ReflectARPort=` for the port) |
| Garments or occluders render with the grey default material | The materials are missing: check the Output Log for `ReflectAR setup` lines, or run `reflectar_setup.build()` (setup step 4) |
| Distance prompts are wrong | Webcam: redo the distance calibration on this machine |
| `a RealSense is connected but macOS only lets root open it` | Start perception through `run_perception.sh`, or with `sudo` |
| `RealSense … started but sent no frames` / `failed to set power state` | Unplug and replug the D415, and quit any app using it as a webcam (FaceTime, Photo Booth, browsers) |
| `[cam] WARNING: RealSense is on a USB 2 link` | Use a USB 3 cable (many USB-C cables are USB 2 only) in a port on the Mac itself, not a hub. The `[state]` line's `cam=` and `depth=` show the rates actually arriving |
| Garments are offset from your body | Set `screen` and `camera_pose` for your display, and run the intrinsics calibration |
| First start is slow | Models are compiled on first run and cached in `perception/models/cache/`. TensorRT can take minutes; later starts are faster |
