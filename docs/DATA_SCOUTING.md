# Data scouting: drone-speed event data with mover ground truth

Scouted 2026-12-27. Only web pages, READMEs and HTTP HEAD sizes were read; nothing was downloaded.
"Unverified" means the page did not state it or would not load (the UZH sites `rpg.ifi.uzh.ch`, `fpv.ifi.uzh.ch` and `dsec.ifi.uzh.ch` timed out). Those values come from search snippets or memory.

**The problem.** EVIMO2 moves at about 0.3 m/s or less. We want several m/s of ego-motion plus per-event or per-pixel labels for movers. **No real dataset has both.** Real drone-speed data (M3ED falcon, UZH-FPV, MVSEC flying) has no mover labels. Real mover-labelled data (EVIMO/EVIMO2, EV-IMO, E-MOTION, MTevent, EED) is indoor and slow, or the labelled thing is the object, not the camera. DSEC-MOS and SPECTRA are fast and labelled, but they are cars. To get both at drone speed you need either a real map/ego-motion test with derived labels, or simulation.

The loader target is `src/liquidmap/evimo.py` (`Sequence`: events `t, xy, p`; `depth_m(i)`; `mask(i)` / `mover_mask(i)`; `T_wc` and per-object poses; IMU; `event_labels`).

## Ranked shortlist

| # | Option | Exact subset | Size | Why |
|---|---|---|---|---|
| 1 | **M3ED falcon, `falcon_outdoor_day_fast_flight_1`** | `_pose_gt.h5` first (0.25 MB) to measure the real speed. Then `_depth_gt.h5` (170 MB), `_semantics.h5` (3.5 GB) and `_data.h5` (30.5 GB) | **34.2 GB** for everything, or ≈0.17 GB plus left-camera events only if you read the HDF5 remotely by range (see notes) | A real drone flying an "aggressive" outdoor route at 1280×720, with LiDAR depth and poses. Tests the map and the classifier's false-positive rate at speed. Its semantics (car/person) give candidate-mover masks |
| 2 | **Isaac Sim (or CARLA) render → events**, our own fast-drone flythrough with scripted movers | Generate it: about 10 s × 2–3 scenes at 640×480, 1 kHz render | 0 download. A few GB on disk | The only route to **exact per-event mover labels at drone speed**. Instance segmentation, depth and pose come free from the renderer |
| 3 | **DSEC + DSEC-MOS** (one MOS sequence) | The matching DSEC `events_left` + `disparity` for one of the 16 DSEC-MOS sequences, plus its MOS masks | ≈2–5 GB per sequence (unverified, the DSEC site timed out) | Real fast ego-motion (car, roughly 5–15 m/s) with **hand-checked pixel masks of moving objects**. The motion is planar driving, not drone |

Cheap extra (not ranked): **UZH-FPV** `indoor_forward_*` DAVIS bag, about 0.5–1 GB, 346×260, up to about 12–15 m/s, Leica position GT, no depth and no movers. It is a pure "the classifier must say *nothing moves*" stress test at extreme speed.

**Order of operations:** pull M3ED `fast_flight_1_pose_gt.h5` (250 KB) and compute ‖v‖. If the peak is well below 3 m/s, switch to `fast_flight_2` (69 GB data; check its pose first too) or go straight to option 2.

---

## Real datasets

### M3ED — Multi-Robot, Multi-Sensor, Multi-Environment Event Dataset (CVPRW 2023)
- **URL:** https://m3ed.io/ , https://github.com/daniilidis-group/m3ed (`dataset_list.yaml`), S3 bucket `m3ed-dist` (us-west-2). Files follow the pattern `https://m3ed-dist.s3.us-west-2.amazonaws.com/processed/<seq>/<seq>_{data,depth_gt,pose_gt,semantics}.h5`, plus `_stats.yaml`.
- **Licence:** CC BY-SA 4.0.
- **Camera:** stereo Prophesee EVK4 HD at 1280×720, plus OVC grayscale/RGB, IMU, Ouster 64-beam LiDAR and RTK GPS.
- **Platform/speed:** car, Spot and the **falcon UAV** (24 sequences: indoor, outdoor day/night, forest). The paper calls the flight "aggressive", but the site gives no m/s. `fast_flight_1/2/3` are the obvious candidates. The speed is **unverified**; measure it from `pose_gt` (0.25 MB).
- **Movers:** the scenes (Penn parking lots, a plaza, "penno_cars") probably contain parked and sometimes moving cars and people. **There are no moving/static labels.** `semantics.h5` (InternImage, outdoor-day falcon sequences only) gives per-pixel classes, so car/person masks serve as *candidate* movers. The derived datasets M3ED-Semantic (11 classes) and 3EED / Pi3DET (3D boxes) exist but are not mover labels either.
- **GT depth/pose:** depth from aggregated LiDAR scans (`depth_scan_aggregation` 40–50 for fast_flight). It is semi-dense, and aggregation smears or drops movers. Pose comes from FasterLIO LiDAR-inertial odometry (APE ≈ 0.1 m on fast_flight). Test files (`fast_flight_3`, `penno_parking_3`, ...) have no GT.
- **Sizes (HTTP HEAD):**

  | Sequence | Duration | data.h5 | depth_gt | pose_gt | semantics |
  |---|---|---|---|---|---|
  | falcon_indoor_flight_1 | 58 s | 15.4 GB | 165 MB | 0.16 MB | – |
  | falcon_outdoor_day_fast_flight_1 | 89 s | 30.5 GB | 170 MB | 0.25 MB | 3.5 GB |
  | falcon_outdoor_day_fast_flight_2 | 163 s | 69.1 GB | 648 MB | 0.45 MB | 6.8 GB |
  | falcon_outdoor_day_penno_cars | 123 s | 56.3 GB | 111 MB | 0.34 MB | 5.8 GB |
  | falcon_outdoor_day_penno_parking_1 | 113 s | 41.9 GB | 413 MB | 0.31 MB | 4.8 GB |

  fast_flight_1 has 4.0 G left events in 89 s (≈45 Mev/s). The whole dataset is multiple TB.
- **Format:** HDF5. The left events live under `/prophesee/left/{x,y,t,p}` with `ms_map_idx`; depth is under `/depth/prophesee/left`; poses are `Cn_T_C0` with `ts`. These key names are from memory of the M3ED loaders, so **verify them** on a few-KB remote read.
- **Loader fit: medium.** One `M3EDSequence` class: h5py datasets are already memory-mappable arrays, the depth units are metres, and poses are 4×4. No IMU remapping is needed beyond the `/ovc/imu` group. `mask()` returns semantics car/person, or a derived "inconsistent with the static map" mask. 1280×720 is 4.4× EVIMO2's pixel count, so expect to downsample. **Size workaround:** `data.h5` holds stereo events, OVC images and LiDAR. Reading `/prophesee/left` remotely with `h5py` + `fsspec` HTTP (or the ros3 driver) fetches only the needed chunks. That is worth trying before pulling 30 GB.

### EVIMO2 (v2) — the faster sequences?
- **URL:** https://better-flow.github.io/evimo/download_evimo_2.html
- **Licence:** CC BY-SA 4.0. **Camera:** 2× Prophesee Gen3 640×480 + Samsung DVS Gen3 + Flea3.
- **Platform/speed:** handheld only. The download page names **no fast-motion subset**: the categories are imo, sfm and sanity (plus `_ll` low light), and "fast" in EVIMO means fast *objects*. **Nothing here reaches drone speed.**
- **Movers/labels:** imo = per-pixel masks + depth + Vicon poses. Sizes for left_camera npz: imo 1.8 GB, imo_ll 0.2–0.3 GB, sfm 22 GB, sanity 7 GB.
- **Loader fit:** native. It is what we already use.

### DSEC (+ DSEC-Detection / DSEC-Semantic / DSEC-MOS)
- **URL:** https://dsec.ifi.uzh.ch/ (timed out during scouting); DSEC-MOS at https://github.com/ZZY-Zhou/DSEC-MOS (arXiv 2305.00126).
- **Licence:** CC BY-SA 4.0 (unverified, from memory).
- **Camera:** stereo Prophesee Gen3.1 640×480 + FLIR RGB 1440×1080, VLP-16 LiDAR, RTK GPS.
- **Platform/speed:** car in urban and rural Swiss driving, roughly 5–20 m/s, forward-planar motion.
- **Movers:** **DSEC-MOS: 16 sequences, 13,314 frames, 8 moving-object classes, pixel masks** (SAM prompted by DSEC-MOD boxes, then manually revised). The masks are on the RGB frames, so they must be warped to the event camera with the DSEC calibration plus disparity. DSEC-Detection has boxes, not moving/static.
- **GT depth/pose:** disparity GT from LiDAR at 10 Hz. **No official 6-DoF pose GT** (unverified; I believe none was released), which hurts our map test.
- **Size:** about 0.5–5 GB per sequence for events; the whole dataset is hundreds of GB (unverified). Format: HDF5 events (`events/{x,y,t,p}`, `ms_to_idx`) + 16-bit PNG disparity.
- **Loader fit: medium-hard.** Events and disparity are easy. Masks need RGB→event reprojection and poses must be synthesised (LiDAR odometry or IMU), so the classifier can be tested but not the map.

### SPECTRA (arXiv 2612.26043, Dec 2026) — new, worth knowing about
- **URL:** https://litis-spectra.univ-rouen.fr/ , toolkit https://github.com/jiheddachraoui/SPECTRA
- **Licence:** CC BY-NC-SA 4.0. **Camera:** stereo Prophesee EVK4 1280×720. **Platform:** car (low to high speed, stop-and-go).
- **Movers:** a **per-pixel "moving" layer** (LiDAR map points that disagree with the live sweep, vehicle/person classes). **GT:** dense depth to 50 m (16-bit PNG), plus 20 Hz pose from RTK GNSS/INS.
- **Size:** 367 GB / 26 sequences, about 14 GB per sequence on average. Format: DSEC-style HDF5.
- **Loader fit:** medium. **It is the closest real match to our loader's needs (events + depth + mover mask + pose) at speed, but it is a car.** If DSEC-MOS's missing poses bite, it can stand in for option 3.

### MVSEC — indoor_flying / outdoor_day
- **URL:** https://daniilidis-group.github.io/mvsec/ . **Licence:** CC BY-SA 4.0.
- **Camera:** stereo DAVIS 346B (346×260) + VI-Sensor, Velodyne VLP-16.
- **Platform/speed:** hexacopter indoor_flying1–4 (Vicon) are slow, gentle flights of roughly ≤1 m/s (not stated on the site; unverified). outdoor_day1/2 is a car at city speed.
- **Movers:** none labelled (outdoor_day has unlabelled traffic). **GT:** LiDAR depth + pose, flow GT.
- **Size:** indoor_flying data bags 0.4–1.8 GB + gt bags 0.7–3.5 GB; outdoor_day2 27 + 23 GB. HDF5 versions exist (sizes not listed).
- **Loader fit:** easy (HDF5 depth + pose). **It is not drone speed**, so it adds little over EVIMO2 except that it is real flight.

### EV-IMO (original, 2019)
- **URL:** https://better-flow.github.io/evimo/download_evimo.html . **Licence:** CC BY-SA 4.0.
- **Camera:** DAVIS 346C (346×260). **Platform:** handheld, about 30 min, up to 3 movers. The "fast" eval set (0.5 GB npz) has fast *objects*.
- **Labels:** per-pixel masks, depth (foreground only by default), Vicon poses.
- **Sizes (npz):** eval sets 0.1–0.9 GB each; train sets 1–5 GB.
- **Loader fit:** easy (same npz family as EVIMO2). **Not drone speed.**

### Event Camera Dataset (Mueggler et al., IJRR 2017)
- **URL:** https://rpg.ifi.uzh.ch/davis_data.html (timed out), arXiv 1610.08336.
- **Licence:** CC BY-NC-SA 3.0 (unverified).
- **Camera:** DAVIS240C 240×180. **Platform:** handheld and a slider; the fast "shapes/poster/boxes" sequences reach high *angular* rates but low translation speed.
- **Movers:** the `dynamic_*` sequences have a moving person, unlabelled. **GT:** mocap pose (200 Hz, unverified). Depth only for synthetic/simulated sequences.
- **Size:** about 0.1–2 GB per sequence (zip of txt, or bag).
- **Loader fit:** easy (txt). **Low value:** no movers labelled and low resolution.

### TUM-VIE
- **URL:** https://cvg.cit.tum.de/data/datasets/visual-inertial-event-dataset . **Licence:** CC BY 4.0.
- **Camera:** stereo Prophesee Gen4 HD 1280×720 + 1024² frames + IMU.
- **Platform:** handheld and head-mounted (running, skating, biking up to about 5 m/s).
- **GT:** mocap pose **only at the start and end** of the long sequences. **No depth, no movers.**
- **Sizes:** the smallest is mocap-6dof at 1.2 GB per camera + 0.19 GB; bike-hard is 16.6 GB per camera. HDF5 events with `ms_to_idx`.
- **Loader fit:** easy for events, but there is nothing to score against. **Skip.**

### EED — Extreme Event Dataset (Mitrokhin et al., IROS 2018)
- **URL:** arXiv 1803.04523; hosted with the UMD "better-flow" pages.
- **Camera:** DAVIS 240 (240×180). **Platform:** handheld/quadrotor-mounted, short sequences (fast drone, multiple objects, strobe, occlusion).
- **Labels:** **hand-labelled bounding boxes** (≈179 frames / 7.8 s in total according to later papers). No depth or pose GT.
- **Size:** tiny (≲1 GB). Format: ROS bag.
- **Loader fit:** easy for events; scoring has to use boxes, not masks. **Useful only as a qualitative sanity clip** (a fast drone as the mover is on-theme for CUAS).

### UZH-FPV Drone Racing (2019, GT renewed Feb 2022)
- **URL:** https://fpv.ifi.uzh.ch/ (timed out). **Licence:** CC BY-NC-SA 3.0.
- **Camera:** mDAVIS 346 (346×260) on the `*_davis` sequences, plus Snapdragon stereo.
- **Platform/speed:** FPV racing quad, **up to about 12.8 m/s indoor and 23 m/s outdoor**; indoor_forward_12 peaks at about 15 m/s.
- **GT:** Leica MS60 total-station position (+ VI-BA rotation since 2022). Some sequences keep GT private (the leaderboard ones). **No depth, no movers.**
- **Size:** about 0.5–1 GB per DAVIS bag (indoor_forward_12 ≈ 565 MB). Format: ROS bag (+ txt).
- **Loader fit:** medium (bag parsing via `rosbags`, no ROS install). The only use is a **no-mover false-positive test at extreme speed**. The map cannot be scored without depth.

### Event moving-object segmentation datasets, 2023–2026
| Dataset | URL | Licence | Camera | Platform/speed | Mover labels | Depth/pose | Size | Fit |
|---|---|---|---|---|---|---|---|---|
| **E-MOTION** (ECCV 2026) | https://heudiasyc.github.io/emotion/ , HF `ivangr3/e-motion`, utils `heudiasyc/emotion_utils` | ODbL 1.0 | stereo, "high-res" (unverified; likely EVK4) | indoor mocap. 12 DRONE sequences (`drone_slow/normal/fast_*`, `two_drones_*`, `looping_*`). **Drones appear to be the IMOs, not the camera carrier** (unverified) | **IMO masks + IMO poses, 200 Hz** | dense depth (cm), flow, scene flow, camera pose, 200 Hz | **2.1 TB total**; `drone_fast_1`: events.h5 6.0 GB, gt.h5 **96.8 GB** | medium (HDF5 + Blosc2/ZSTD). The best real *per-pixel* IMO GT besides EVIMO2, and on-theme (drones as movers). Camera speed is unknown, probably slow |
| **MTevent** (CVPRW 2025) | HF `anas-gouda/MTevent` | not stated | stereo DVXplorer 640×480 | hand-pushed tripod, ≤2 m/s | masks (meshes, SAM2 for human/forklift), 6D poses | Vicon poses; no released depth | 75 scenes × ~16 s | hard (ROS bags). Not drone speed |
| **DSEC-MOS** (2023) | github.com/ZZY-Zhou/DSEC-MOS | follows DSEC | Gen3.1 640×480 | car | pixel masks, 8 classes | disparity; no pose | 16 seqs | see DSEC |
| **SPECTRA** (Dec 2026) | see above | CC BY-NC-SA 4.0 | EVK4 1280×720 | car | per-pixel moving layer | dense depth + 20 Hz pose | 367 GB | see above |
| EV-LayerSegNet (2025) | arXiv 2506.06596 | – | simulated | – | flow-threshold GT only | – | – | weak GT, skip |

I found no 2023–2026 real dataset with a *camera on a fast drone* and mover labels.

---

## Simulators

| Tool | How events are made | Mover labels for free? | Depth/pose for free? | Notes |
|---|---|---|---|---|
| **ESIM** (rpg_esim, UZH) | Adaptive-rate rendering, exact log-intensity crossing interpolation | **Partly.** The OpenGL/planar renderers support dynamic objects with known trajectories and output depth + flow, but there is no instance-mask output I can confirm. The mask is derivable by rendering an object-ID pass or by comparing flow with ego-flow (unverified) | yes | The best event model; ROS1/catkin build, hard on Windows (WSL) |
| **v2e** on rendered video | SuperSloMo upsampling + DVS pixel model with realistic noise (shot, leak, threshold mismatch, 200 Hz lowpass) | **No.** It only labels signal vs shot-noise. Labels have to come from the renderer's instance pass, joined by (x, y, nearest frame t) | from the renderer | MIT. Feed it ≥1 kHz frames (or let SloMo interpolate, which smears thin fast movers). `pip install v2e` |
| **Isaac Sim + Replicator** (+ v2e or our own ESIM-style converter) | No native event sensor; render RGB at 1 kHz and convert | **Yes, effectively.** Replicator writes instance segmentation, depth and camera pose per frame. Per-event labels = mask lookup at the event's nearest frame (exact if rendered at ≥1 kHz) | yes | We already know Isaac Sim (PF400). Pegasus Simulator gives a PX4 quad. RTX render at 1 kHz is slow but offline is fine |
| **CARLA DVS** (`sensor.camera.dvs`) | Frame-difference between consecutive *sim* steps with timestamp interpolation; thresholds, sigma, refractory, log | **Yes via `sensor.camera.instance_segmentation`** (R = class, G/B = 16-bit instance id) synced on the same tick. The events themselves carry no id | depth camera + exact transforms | Run fixed_delta_seconds ≤ 1 ms. A "drone" camera is a sensor attached to a scripted transform, which can fly at any speed over traffic and pedestrians that move for free. Urban scenes only |
| **AirSim event sim** | Python/numba frame-difference on consecutive RGB frames, interpolated timestamps | via AirSim segmentation images (object-id colours) | yes | Microsoft archived AirSim (2022); Colosseum fork. The event model is crude (frame pairs at render rate). Last choice |

**Verdict on sims:** pick **CARLA** if you want movers to be free and plentiful (traffic, pedestrians) with the least work. Pick **Isaac Sim** if you want drone dynamics, a CUAS-style scene (drones as movers) and reuse of existing skills. Either way, generate RGB + instance + depth + pose at ≥1 kHz and convert to events offline with v2e (or a 30-line ESIM-style converter, which keeps exact per-event labels). Mover labels are free from the instance pass. Note that sim-to-real is a known gap for event noise, so sim is option 2, not option 1.

---

## Loader plan (if we take option 1)

A new `src/liquidmap/m3ed.py` mirroring `evimo.Sequence`:
- `events(t0, t1)`: slice the `/prophesee/left` x/y/t/p arrays using `ms_map_idx`.
- `depth_m(i)`: from `depth_gt.h5` (720×1280, metres, `inf`/0 = none). Use its own timestamps as frame times.
- `T_wc`: from `pose_gt.h5` (`Cn_T_C0` → invert as needed).
- `mask(i)`: semantics car+person reprojected to the event camera (semantics are on OVC images, so check which camera they are in), and/or a "moves relative to the static LiDAR map" mask.
- IMU: the `/ovc/imu` group.
- Downsample to 640×360 for parity with EVIMO2 runs.

## Sources
- M3ED: https://m3ed.io/ , https://m3ed.io/sequences/ , https://m3ed.io/download/ , https://github.com/daniilidis-group/m3ed , S3 `_stats.yaml` + HEAD sizes
- EVIMO2 / EV-IMO: https://better-flow.github.io/evimo/download_evimo_2.html , https://better-flow.github.io/evimo/download_evimo.html
- MVSEC: https://daniilidis-group.github.io/mvsec/ , /download/
- TUM-VIE: https://cvg.cit.tum.de/data/datasets/visual-inertial-event-dataset
- UZH-FPV: https://fpv.ifi.uzh.ch/ (search snippets; site timed out)
- DSEC-MOS: https://arxiv.org/abs/2305.00126
- SPECTRA: https://arxiv.org/html/2612.26043
- MTevent: https://arxiv.org/html/2505.11282v1
- E-MOTION: https://heudiasyc.github.io/emotion/ , https://huggingface.co/datasets/ivangr3/e-motion
- EED: https://arxiv.org/abs/1803.04523
- Mueggler: https://arxiv.org/abs/1610.08336
- FEDORA (synthetic flying, 2–5 m/s, depth/flow/pose, no movers): https://arxiv.org/html/2305.14392v3
- CARLA sensors: https://carla.readthedocs.io/en/latest/ref_sensors/
- AirSim event sim: https://microsoft.github.io/AirSim/event_sim/
- v2e: https://github.com/SensorsINI/v2e
