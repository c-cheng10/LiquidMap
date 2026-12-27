# Phase 1.0 novelty check

Date: 2026-12-27. Written by Claude (workstream A5) from web searches and arXiv abstract and HTML pages. Nothing here has been checked against a full PDF unless it says so. Numbers are as reported by each paper.

## The claim being checked

From the LiquidMap README: "a learned, event-timing-based split between the drone's own motion and independent movers, used to drive per-cell decay in a dynamic grid and to forecast movers with the same model (a CfC / liquid time-constant network)."

That sentence bundles four separate claims:

- **C1.** A learned classifier that splits ego-motion events from independently moving object (IMO) events.
- **C2.** That classifier is a CfC/LTC working on event timing (with IMU input and robustness to dropped events).
- **C3.** Its output drives per-cell decay in an event-driven dynamic occupancy grid.
- **C4.** The same model forecasts movers (README: 0.5 to 2 s, with uncertainty).

Short version: C1 is taken, many times over. The "same model segments and forecasts" part of C4 was taken in 2026 at a 100 ms horizon. C2 and C3 look open. No paper I found does C3 with events, and none applies CfC/LTC to event-camera data.

## 1. Event-based independent motion segmentation from a moving camera

### Non-learned (geometry and contrast maximization)

- **Event-based Moving Object Detection and Tracking.** Mitrokhin, Fermüller, Parameshwara, Aloimonos. IROS 2018. https://arxiv.org/abs/1803.04523. Fits a global ego-motion model to events, then treats events that don't fit as moving objects. Introduced the EED dataset. It scores 0.61 IoU on EVIMO2 in later tables ([JSTR Table I](https://arxiv.org/html/2403.07436v1)). This is the classic "ego vs mover" split, done without learning.
- **Event-Based Motion Segmentation by Motion Compensation (EMSMC).** Stoffregen, Gallego, Drummond, Kleeman, Scaramuzza. ICCV 2019. https://arxiv.org/abs/1904.01293. Per-event segmentation into motion clusters by jointly maximising contrast for each cluster. Bills itself as the first per-event IMO segmentation ([CVF page](https://openaccess.thecvf.com/content_ICCV_2019/html/Stoffregen_Event-Based_Motion_Segmentation_by_Motion_Compensation_ICCV_2019_paper.html)). On EVIMO2 it gets only **0.16 IoU** in Yamaki et al.'s table ([arXiv HTML](https://arxiv.org/html/2504.18447v1)). This is the "contrast maximization" baseline the README names. **Beating it on EVIMO2 is a trivial bar and should not be the Phase 1 gate.**
- **0-MMS: Zero-Shot Multi-Motion Segmentation with a Monocular Event Camera.** Parameshwara, Sanket, Singh, Fermüller, Aloimonos. arXiv 2020 (under review at ICRA 2021 at the time; final venue not verified). https://arxiv.org/abs/2006.06158. Combines bottom-up feature tracking with top-down motion compensation and split/merge. Detection rates: 81.06% on EV-IMO, 94.2% on EED, 82.35% on MOD. Introduced MOD++.
- **Dynamic obstacle avoidance for quadrotors with event cameras.** Falanga, Kleber, Scaramuzza. Science Robotics 2020. https://doi.org/10.1126/scirobotics.aaz9712. Separates static from dynamic events onboard a quadrotor with about 3.5 ms latency ([UZH news](https://www.news.uzh.ch/en/articles/2020/Moving_robot.html)). From memory, it compensates ego-rotation with IMU angular rates and thresholds a time image. **I could not open the full text to confirm the IMU detail** (the ZORA server timed out). This is the closest drone-onboard prior for the "ego vs mover from events + IMU" idea.
- **EMSGC: Event-based Motion Segmentation with Spatio-Temporal Graph Cuts.** Zhou, Gallego, Lu, Liu, Shen. IEEE TNNLS (venue from memory). https://arxiv.org/abs/2012.08730. Graph-cut multi-model fitting over events. EVIMO2 IoU 0.63 in [Yamaki Table 3](https://arxiv.org/html/2504.18447v1) (listed as "Zhou et al." in [JSTR](https://arxiv.org/html/2403.07436v1)). Reported as 64.38 mIoU in the [CVPR 2026 MBO summary](https://en.papernotes.org/CVPR2026/3d_vision/moving_border_ownership_for_event-based_motion_segmentation/).
- **Event-based Real-time Moving Object Detection Based on IMU Ego-motion Compensation.** Zhao, Li, Lyu. ICRA 2023, pp. 690-696. https://pure.nwpu.edu.cn/en/publications/event-based-real-time-moving-object-detection-based-on-imu-ego-mo/. Uses IMU rotation to compensate ego-motion, then thresholds and clusters. EVIMO2 IoU 0.62 ([JSTR Table I](https://arxiv.org/html/2403.07436v1)). Full text not read.
- **JSTR: Joint Spatio-Temporal Reasoning for Event-based Moving Object Detection.** Zhou, Shi, Dong, Peng, Chang, Yan. arXiv 2024 (an ICRA 2024 venue is claimed elsewhere; not verified). https://arxiv.org/abs/2403.07436. IMU compensation, a time image with an adaptive threshold, and RANSAC on the event point cloud. EVIMO2: **IoU 0.64, accuracy 78.57%**, beating Mitrokhin (0.61), EMSGC (0.63) and Zhao (0.62). The paper does not state which EVIMO2 sequences it used or how it defines IoU ([arXiv HTML](https://arxiv.org/html/2403.07436v1)).
- **Iterative Event-based Motion Segmentation by Variational Contrast Maximization (VCM).** Yamaki, Shiba, Gallego, Aoki. CVPR Workshops 2025. https://arxiv.org/abs/2504.18447. Iterative EM plus contrast maximization, with the background warp computed from **IMU + ground-truth depth**. EVIMO2: **IoU 0.84**, against 0.61 to 0.64 for the methods above ([arXiv HTML, Table 3](https://arxiv.org/html/2504.18447v1)). Note that this uses GT depth, so it is not a fair comparison for a method without depth.
- **Motion Segmentation and Egomotion Estimation from Event-Based Normal Flow.** Hua, Yuan, Fermüller. arXiv 2025. https://arxiv.org/abs/2507.14500. Optimization-based. Uses learned normal flow plus **IMU rotation**, fits a planar depth model, and needs no GT depth. EVIMO2v2 IoU: 82.15 (13-00), 76.24 (13-05), 79.58 (14-03), 73.36 (14-04), 75.67 (14-05). It reports no baselines ([arXiv HTML, Table 1](https://arxiv.org/html/2507.14500)).

### Learned

- **EV-IMO: Motion Segmentation Dataset and Learning Pipeline for Event Cameras.** Mitrokhin, Ye, Fermüller, Aloimonos, Delbruck. IROS 2019. https://arxiv.org/abs/1903.07520. A supervised CNN that predicts the pixel-wise IMO mask, depth, ego-motion and per-object velocity. Introduced EVIMO (EVIMO1). EVIMO1 pIoU: Boxes 70, Floor 59, Wall 78, Table 79, Fast 67 ([MAS Table II](https://arxiv.org/html/2602.23204v2)). **This is learned ego-vs-mover segmentation from events, so C1 is not new.**
- **EVDodgeNet: Deep Dynamic Obstacle Dodging with Event Cameras.** Sanket et al. ICRA 2020. https://arxiv.org/abs/1906.02919. Learned ego-motion deblurring, homography and IMO segmentation, run onboard a quadrotor that dodges thrown objects (70% success). EVIMO1 pIoU 67/61/72/70/60 ([MAS Table II](https://arxiv.org/html/2602.23204v2)). A learned ego-vs-mover split on a drone already exists.
- **SpikeMS: Deep Spiking Neural Network for Motion Segmentation.** Parameshwara et al. arXiv 2021 (venue not verified). https://arxiv.org/abs/2105.06562. Encoder-decoder SNN with incremental, low-latency predictions. Trained on MOD and EV-IMO. EVIMO1 pIoU 65/53/63/50/38 ([MAS Table II](https://arxiv.org/html/2602.23204v2)). **This is the closest "continuous-time-ish" network for IMO segmentation.** Spiking neurons have leaky membrane time constants, so a reviewer will ask how a CfC differs.
- **Un-EVIMO: Unsupervised Event-Based Independent Motion Segmentation.** Wang et al. arXiv 2023 (an ECCV 2024 venue appears in other papers' citations; not verified). https://arxiv.org/abs/2312.00114. Makes pseudo-labels by fitting camera motion with RANSAC over flow and depth, then trains a segmenter.
- **Out of the Room: Generalizing Event-Based Dynamic Motion Segmentation for Complex Scenes.** Georgoulis et al. 3DV 2024. https://arxiv.org/abs/2403.04562. Uses ego-motion-compensated events (from predicted depth and pose) plus a flow module and transformer temporal attention. Reports SOTA on EV-IMO and introduces DSEC-MOTS. The abstract gives only deltas.
- **Event-based Semantic-aided Motion Segmentation.** Jiang, Moreau, Davoine. VISAPP 2024. https://scitepress.org/PublishedPapers/2024/123081. EV-IMO pipeline plus a semantic head. 79.82 EVIMO2 mIoU as cited in the [MBO summary](https://en.papernotes.org/CVPR2026/3d_vision/moving_border_ownership_for_event-based_motion_segmentation/). That number was not checked against the paper.
- **Learning Domain-Invariant Representations for Event-Based Motion Segmentation (UDA).** https://pmc.ncbi.nlm.nih.gov/articles/PMC12653504/. Reports 83.1% accuracy on EVIMO2 (accuracy, not IoU; publication date not confirmed). Cited as 63.4 mIoU (RGB+event) in the MBO summary.
- **Motion-aware Event Suppression for Event Cameras (MAS).** Pellerito, Messikommer, Cioffi, Cannici, Scaramuzza (UZH RPG). arXiv Feb 2026. https://arxiv.org/abs/2602.23204. A conv-GRU encoder-decoder on 50 ms voxel grids. It **segments IMOs and forecasts their masks up to 100 ms ahead** using attention-based time conditioning on the target Δt, plus warping by predicted flow. Events only, no IMU. 5.76 ms per inference. EVIMO1 pIoU 72/86/80/80/67, and future mIoU at +100 ms of 68 to 85 per sequence. It does not report EVIMO2 ([arXiv HTML](https://arxiv.org/html/2602.23204v2)). **This is the single closest prior to C1 + C4.**
- **Moving Border Ownership for Event-based Motion Segmentation (MBO).** Hua, Fermüller, Aloimonos. CVPR 2026, pp. 37043-37052. https://cvpr.thecvf.com/virtual/2026/poster/38058. MobileNetV3 + ConvLSTM + U-Net, trained only on synthetic Blender events and transferred zero-shot. EVIMO2 mIoU **81.55 zero-shot and 85.12 after ConvLoRA fine-tuning**, against VCM 84 and EMSGC 64.38. EVIMO1 average 69.6. These numbers come from a [third-party summary](https://en.papernotes.org/CVPR2026/3d_vision/moving_border_ownership_for_event-based_motion_segmentation/); the CVF PDF returned 403 to me. **Current learned SOTA on EVIMO2 as far as I can tell.**
- **PRED: Proprioception-Aware Event-Stream Decomposition for IMO Segmentation and Forecasting on Humanoids.** Jing, Chen, Ge, Chen, Imani, Imani. arXiv 15 Dec 2026. https://arxiv.org/abs/2612.23708. Builds on the MAS backbone. Feeds **IMU gyro** rotation and kinematics as ego-motion flow and motion-compensated maps, plus FiLM conditioning on robot state. Segments background, body and IMOs, and forecasts masks to +100 ms using a GRU-predicted ego displacement plus a bounded learned residual. Gains over an events-only twin of +3.5 to +5.6 R@0.5. It trains with modality dropout and simulates 10 to 15% bus event drop. On EVIMO it reaches only 67.6/33.9 vs MAS 65.9/31.0 at +100 ms. Not a continuous-time model ([arXiv HTML](https://arxiv.org/html/2612.23708)). **This takes "learned ego-vs-mover with IMU input, plus forecasting from the same network" as of twelve days ago.** It was on a humanoid and used 50 ms frames.

## 2. Liquid / CfC / LTC and other continuous-time nets on event cameras

- **Closed-form Continuous-time Neural Networks.** Hasani, Lechner et al. Nature Machine Intelligence 2022. https://www.nature.com/articles/s42256-022-00556-7. Includes an "event-based sequential" benchmark. From memory, this is event-encoded MNIST (irregularly sampled pixels), **not event-camera data**. Worth confirming in the paper before saying "CfC has never seen event data".
- **Comparative Analysis of Liquid Neural Networks and LSTM for Sequential Pattern Recognition.** arXiv 2026. https://arxiv.org/abs/2605.27467. Runs liquid networks on N-MNIST (event-camera digits) binned into 10 frames behind a CNN. Classification only. **It is the only liquid-net + event-camera paper I found.** It is irrelevant to segmentation, but it means "first liquid network on event-camera data" is false.
- **INODE: Real-time Classification from Short Event-Camera Streams using Input-filtering Neural ODEs.** https://hypepaper.app/analyses/445d8a0e-43e1-4786-873d-52e350b65a72 (secondary source; I did not find the primary). A neural-ODE hidden state driven event by event. Classification only.
- **EventNet: Asynchronous Recursive Event Processing.** Sekikawa et al. CVPR 2019. https://arxiv.org/abs/1812.07045. Per-event recursive network for event-wise semantic segmentation and ego-motion. It is the classic prior for per-event recurrent processing.
- **Fully neuromorphic vision and control for autonomous drone flight.** Paredes-Vallés et al. Science Robotics 2024. https://arxiv.org/abs/2303.08778. An SNN on Loihi maps raw events to ego-motion onboard a drone. It shows that continuous-time-like (spiking) nets on drone events already exist for ego-motion, though not for IMO segmentation.
- **Drone-side liquid work that is not event-based:** CfC navigation policies ([Gaussian Splatting to flight transfer, 2024](https://arxiv.org/abs/2406.15149)), [LiquidMPPI (Nov 2026)](https://arxiv.org/abs/2611.40124) (CfC dynamics models inside MPPI) and [LNN-Fly (IROS 2026)](https://arxiv.org/abs/2606.28827) (LiDAR, a continuous-time policy with adaptive forgetting). None of them use events.

**Verdict for area 2:** I found no CfC, LTC or neural ODE applied to event-based motion segmentation, ego-motion or IMO forecasting. Searches for "liquid time-constant" with event, DVS or neuromorphic returned nothing relevant ([search results above](https://arxiv.org/abs/2605.27467)). Absence in web search is weak evidence. A Google Scholar or Semantic Scholar check by a human is still worth doing.

## 3. Dynamic occupancy grids with learned or adaptive decay

- **Independent Markov Chain Occupancy Grid Maps (iMac).** Saarinen, Andreasson, Lilienthal. IROS 2012 (venue from memory). https://www.researchgate.net/publication/261385496_Independent_Markov_Chain_Occupancy_Grid_Maps_for_Representation_of_Dynamic_Environments. Each cell is a two-state Markov chain whose transition rates are **learned online per cell**, with a forgetting factor. **This is the strongest prior for "per-cell learned decay".** It is not neural, not event-driven, and has no mover classifier.
- **Dynamic Occupancy Grid Mapping with Recurrent Neural Networks.** Schreiber, Glaeser, Dietmayer, Belagiannis. ICRA 2021. https://arxiv.org/abs/2011.08659. Conv+recurrent net on lidar grids that outputs per-cell occupancy and velocity, with ego-motion compensation of recurrent states. A learned dynamic grid, but driven by lidar frames.
- **Learning Spatiotemporal Occupancy Grid Maps for Lifelong Navigation in Dynamic Scenes (SOGM).** Thomas et al. ICRA 2022. https://arxiv.org/abs/2108.10585. Self-supervised lidar network that predicts future occupancy. Overlaps with C4 at the grid level.
- **Deep Tracking.** Ondruska and Posner. AAAI 2016 (already in the README). An RNN filters occupancy end to end.
- **Dynablox.** Schmid et al. RA-L 2023. https://arxiv.org/abs/2304.10049. A TSDF-based "ever-free" test that removes movers from the map. It uses hand-tuned parameters, and a 2026 study notes it struggles with occlusion ([arXiv 2603.15826](https://arxiv.org/abs/2603.15826)).
- **Continuous Occupancy Mapping in Dynamic Environments Using Particles (DSP map).** 2022. https://arxiv.org/abs/2202.06273. Particle-based 3D dynamic map flown on a 320 g quadrotor with a depth camera.
- **Dynamic obstacle tracking and mapping for UAVs with RGB-D.** 2022. https://arxiv.org/abs/2209.08258. Clears ghost voxels along movers' recent past positions in the static map. This is the hand-crafted version of what C3 wants to learn.
- **Time-aware occupancy grid mapping (patent US 12523498).** https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12523498. Per-cell timestamps with category-dependent decay weights (static vs movable). It is a decay rate set by class, which is close in spirit to "classifier-driven decay", so check it before claiming that idea in any commercial context.
- **Event-camera occupancy:** [EvSSC, event-aided semantic scene completion, 2025](https://arxiv.org/abs/2502.02334) predicts 3D occupancy from RGB+events, with no decay and no dynamic split. [EventWorld, Dec 2026](https://arxiv.org/abs/2612.03691) forecasts future geometry (depth) from events at a queried horizon. That is close to the "query any future t" selling point of CfC, but it does no ego-vs-mover split and no grid.

**Verdict for area 3:** I found nothing that sets per-cell decay in an occupancy grid from a learned per-event (or per-pixel) ego-vs-mover classifier, with event cameras or with any other sensor. Learned per-cell dynamics exist (iMac, Schreiber, SOGM), and category-dependent decay exists (the patent). The specific coupling looks open.

## 4. Event-camera mapping or SLAM on drones with dynamic objects

- Falanga 2020 and EVDodgeNet 2020 (above) detect movers on drones but build no map.
- [Monocular Event-Based Vision for Obstacle Avoidance with a Quadrotor (2024)](https://arxiv.org/abs/2411.03303) handles static obstacles only.
- MAS 2026 uses its IMO masks to improve event VO (RAMP-VO ATE improves by about 9 to 13%, with internal inconsistencies in the paper) ([arXiv HTML](https://arxiv.org/html/2602.23204v2)). That is "mover segmentation feeding mapping/odometry", but for VO, not an occupancy grid.
- E2-VINS appeared in searches as an "event-enhanced VI-SLAM for dynamic environments", but I could not find or verify its primary source or mechanism.
- **Verdict:** I found no event-camera drone system that both segments movers and maintains a dynamic occupancy map. Frame-based dynamic SLAM (DynaSLAM, https://arxiv.org/abs/1806.05620) is the standard comparison.

## 5. Short-horizon forecasting of movers from events

- **MAS (2026)** and **PRED (Dec 2026)**: forecast IMO masks at +50 and +100 ms from the same recurrent segmentation network (above). MAS conditions on an arbitrary target Δt with attention, which is functionally what the README sells as the CfC advantage ("query at any future t").
- **EventWorld (Dec 2026):** https://arxiv.org/abs/2612.03691. Geometry forecast at a queried horizon from events only.
- **Fast Trajectory End-Point Prediction with Event Cameras.** Monforte et al. CVPRW 2023. https://arxiv.org/abs/2302.13796. A stateful LSTM predicts where a thrown object's trajectory ends, from events.
- **Exploiting Event Cameras for Spatio-Temporal Prediction of Fast-Changing Trajectories.** Monforte et al. 2020. https://arxiv.org/abs/2001.01248.
- **Dense Continuous-Time Optical Flow from Event Cameras.** Gehrig et al. TPAMI 2024. https://arxiv.org/abs/2203.13674. Bézier per-pixel trajectories in continuous time. It estimates motion over the observed window rather than forecasting beyond it.
- **Verdict:** Forecasting from the segmentation network is taken at 100 ms. **Object-level forecasts at 0.5 to 2 s from events, with calibrated uncertainty, by a continuous-time model, look open.** But that is a long horizon for a 50 ms perception model, and constant-velocity will be hard to beat at 0.5 s on EVIMO2's household objects.

## Verdict

**Taken:**

- C1, a learned ego-vs-mover split from events: EV-IMO (2019), EVDodgeNet (2020, on a drone), SpikeMS (2021), Out of the Room (2024), MAS (2026), MBO (CVPR 2026).
- Using IMU to make that split: non-learned since at least Falanga 2020 (IMU detail unverified), Zhao ICRA 2023, JSTR 2024, VCM 2025 and Hua 2025. Learned with IMU/proprioception input: PRED (Dec 2026).
- "The same model segments and forecasts movers": MAS and PRED at 100 ms horizons.
- "Query the future at any horizon": MAS (time-conditioned attention) and EventWorld (queried horizon).

**Looks open (not found, which is not proof):**

- A CfC/LTC (or any continuous-time RNN or neural ODE) used for event-based IMO segmentation or forecasting.
- Per-event (not 50 ms voxel-frame) IMO classification by a continuous-time model with IMU input, evaluated for robustness to event and packet drop. PRED simulates bus drop but does not stress-test it.
- A learned mover classifier driving per-cell decay in an event-driven occupancy grid (C3). This is the most novel piece. It is also the one with no existing benchmark, so its evaluation (ghost-wall area vs fixed decay, static recall) has to be designed and defended.
- Object-level 0.5 to 2 s forecasts with calibrated uncertainty from events.

**How to reframe honestly.** Drop "learned event-timing-based ego/mover split" as the headline. That is the field's standard task. Defensible claims, from smallest to largest:

1. "A per-event CfC classifier for independent-motion segmentation on EVIMO2 with IMU input. Compared with a matched GRU and a MAS/PRED-style ConvGRU, and stress-tested under event and packet drop." This is a credible workshop-paper claim if it lands within reach of MBO/VCM numbers. "CfC holds up better under drop" is the actual contribution, consistent with the FRED Phase 3 result.
2. "Classifier-driven per-cell decay for event-based dynamic occupancy grids, reducing ghost occupancy vs fixed-decay and Dynablox-style clearing at equal static recall." This is novel as far as I can find. Cite iMac, Schreiber 2021, Dynablox and the time-aware-mapping patent as nearest priors.
3. "One continuous-time model for segmentation and forecasting." Only defensible as a comparison against MAS/PRED, which already do this with conv-GRUs at 100 ms. The claim has to be about longer horizons, calibration, or parameter efficiency (H4), not about doing both at all.

Avoid "first liquid network on event cameras" (an N-MNIST liquid-net paper exists) and "first learned ego/mover split" (false).

## Phase 1 baselines and protocols for EVIMO2

**Numbers to compare against (EVIMO2):**

| Method | Type | Extra inputs | EVIMO2 score | Source |
|---|---|---|---|---|
| EMSMC (Stoffregen 2019) | CMax, per-event | none | IoU 0.16 | [Yamaki T3](https://arxiv.org/html/2504.18447v1) |
| Mitrokhin 2018 | geometric | none | IoU 0.61, acc 75.0% | [JSTR T1](https://arxiv.org/html/2403.07436v1) |
| Zhao 2023 | geometric | IMU | IoU 0.62, acc 75.0% | [JSTR T1](https://arxiv.org/html/2403.07436v1) |
| EMSGC 2021 | graph cut | none | IoU 0.63 / mIoU 64.38 | [Yamaki T3](https://arxiv.org/html/2504.18447v1), [MBO](https://en.papernotes.org/CVPR2026/3d_vision/moving_border_ownership_for_event-based_motion_segmentation/) |
| JSTR 2024 | geometric | IMU | IoU 0.64, acc 78.57% | [JSTR T1](https://arxiv.org/html/2403.07436v1) |
| Hua 2025 (normal flow) | optimization | IMU, learned normal flow | IoU 73.4 to 82.2 per scene | [arXiv HTML](https://arxiv.org/html/2507.14500) |
| Semantic-aided 2024 | learned | semantics, depth | mIoU 79.82 (unverified) | [MBO summary](https://en.papernotes.org/CVPR2026/3d_vision/moving_border_ownership_for_event-based_motion_segmentation/) |
| VCM 2025 | CMax, iterative | IMU, GT depth | IoU 0.84 | [Yamaki T3](https://arxiv.org/html/2504.18447v1) |
| MBO 2026 zero-shot / fine-tuned | learned ConvLSTM | none | mIoU 81.55 / 85.12 | [MBO summary](https://en.papernotes.org/CVPR2026/3d_vision/moving_border_ownership_for_event-based_motion_segmentation/) |

Also cited there but not verified: "MSEE" at 77.4 mIoU. I could not identify the paper.

**Learned baselines that report EVIMO1 only** (pIoU on Boxes / Floor / Wall / Table / Fast, from [MAS Table II](https://arxiv.org/html/2602.23204v2)): EV-IMO 70/59/78/79/67, EVDodgeNet 67/61/72/70/60, SpikeMS 65/53/63/50/38, MAS 72/86/80/80/67. To compare against the learned literature we will likely need EVIMO1 numbers too, or we will have to re-run MAS (code status unknown) on EVIMO2.

**Protocols (they don't agree, which is itself a problem):**

- **VCM (Yamaki 2025):** sequences scene13_dyn_test_00, scene10_dyn_train_00 and scene15_dyn_test_02. Only time slices with exactly one IMO, 1.3M events over 0.76 s in total, 50 ms slices. IoU = |P∩G|/|P∪G|, averaged over scenes with movers. It doesn't say whether IoU is per event or per pixel ([arXiv HTML](https://arxiv.org/html/2504.18447v1)). It is a tiny evaluation set.
- **Hua 2025:** EVIMO2v2 scenes 13-00, 13-05, 14-03, 14-04 and 14-05. IoU over predicted vs GT events, only in frames containing movers ([arXiv HTML](https://arxiv.org/html/2507.14500)).
- **JSTR 2024:** IoU and "detection accuracy" on EVIMO2. Sequences and definitions are not stated ([arXiv HTML](https://arxiv.org/html/2403.07436v1)).
- **MBO 2026:** mIoU, zero-shot. Sequences not confirmed (full paper not accessible to me).
- **MAS / PRED (EVIMO1):** mIoU = mean of IoU over the background class and the IMO class (pixels), R@0.5 = Hungarian-matched instance recall at IoU > 0.5, pIoU = point (event) IoU. 50 ms input windows, forecasts scored against GT shifted +100 ms. PRED adds paired bootstrap CIs ([MAS](https://arxiv.org/html/2602.23204v2), [PRED](https://arxiv.org/html/2612.23708)).
- **EVIMO2 itself** provides masks at 60 Hz (regenerable up to 200 Hz) and two IMUs, but no official benchmark split or metric ([arXiv abs](https://arxiv.org/abs/2205.03467)).

**Recommendation for Phase 1 reporting:**

- Report per-event IoU on IMO events and two-class mIoU, in frames that contain movers, using 50 ms windows.
- Run the VCM three-sequence subset and the Hua five-scene subset separately, so the table lines up with both.
- Add R@0.5.
- Add EVIMO1 Boxes/Floor/Wall/Table/Fast pIoU if time allows.
- The README's AUC metric is not used by any of these papers. Keep AUC for the drop-rate curves, but headline IoU/mIoU.
- Replace the gate "beats contrast maximization" with "within X of VCM (0.84, with GT depth) and MBO (81.55 zero-shot), with no GT depth". Beating plain CMax (0.16) proves nothing.
- State clearly which inputs each method uses (IMU, GT depth, GT pose). VCM uses GT depth, and our early phases plan to use GT pose. Both are privileged inputs that reviewers will flag.

## Things I could not verify

- Falanga 2020's IMU usage (full text unreachable).
- MBO's numbers and protocol (CVF PDF returned 403; numbers come from a third-party summary).
- The "MSEE" and Semantic-aided EVIMO2 numbers.
- The venues of SpikeMS, Un-EVIMO and JSTR.
- Whether the CfC Nature paper's "event-based" benchmark is event-camera data (I believe it is not).
- E2-VINS.
- INODE's primary source.

Web search coverage of December 2026 arXiv is thin, and PRED and EventWorld both appeared this month. Re-run the search before submitting anything.
