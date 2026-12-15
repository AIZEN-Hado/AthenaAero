# DATA: MMAUD and AthenaAero streams

## 1. Source

**MMAUD: A Comprehensive Multi-Modal Anti-UAV Dataset for Modern Miniature Drone Threats.** Yuan et al., ICRA 2024, pp. 2745–2751, DOI 10.1109/ICRA57147.2024.10610957.

- Project: https://github.com/ntu-aris/MMAUD
- Hugging Face mirror (used here): https://huggingface.co/datasets/Yuan-Shenghai/MMAUD. The dataset card is also mirrored at https://huggingface.co/datasets/Virginia2/MMAUD.
- **Licence: CC BY-NC-SA 4.0** (non-commercial, attribution, share-alike). The GitHub sidebar shows MIT, but the project page states CC BY-NC-SA 4.0. Follow the stricter one. Never commit data or derived artefacts.

## 2. Known facts (from the project page and the HF card, checked 2026-12-13)

**Sensors:** two time-synchronised cameras, two 3D LiDARs (a Livox Avia and a Livox Mid-360, per the cost table), one mmWave radar (field of view about 120° × 40°), four audio array nodes, and Leica tracking for ground truth.

**Layout on HF:**

| Path | Contents |
|---|---|
| `V1/rosbag` | ROS1 bags: Avata, M300, Mavic2, Mavic3, Pham4 |
| `V1/ground_truth` | 5 GT bags |
| `V1/filesystem_format` | extracted images, LiDAR, radar and GT arrays (PNG + NPY) |
| `V1/source_scripts` | the extraction scripts |
| `V2_V3/rosbag` | m300s1, m300s2, m30s1, m30s2, m3e, p4s1, p4s2 |
| `V2_V3/ground_truth` | GT bags and `calibration.bag` |
| `V2_V3/audio` | 4 WAV files per sequence |
| `calibration` | camera YAMLs ("omni + radtan", 1280×960), reports, `initial_radar_to_left_camera.yaml` (derived from CAD), `fisheye_calibration.zip` (7.24 GB), `TRANSFORMS.md` (ROS TF and axis conventions) |

**V1 sequences** (from the project page): Mavic2 198 s, **Mavic3 321.1 s**, Phantom4 181.4 s, Avata 396.3 s, M300 428.7 s. V1 mostly flies below 30 m; V2/V3 reach up to 100 m. The extracted Mavic3 folder is about 13 GB.

**Time and frames:**
- The LiDAR, camera and Leica share a common time reference but have separate spatial frames.
- V1 needs a trajectory-based alignment to Leica. V2 includes an extra calibration recording.
- Filenames encode the sequence, the modality and the timestamp. The exact pattern isn't documented.

**Download** (inside Kaggle):

```python
import os
os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import snapshot_download
snapshot_download(repo_id="Yuan-Shenghai/MMAUD", repo_type="dataset",
                  allow_patterns=["V1/filesystem_format/Mavic3/*", "calibration/*.yaml", "calibration/TRANSFORMS.md"],
                  local_dir="/kaggle/tmp/MMAUD")
```

Exclude `fisheye_calibration.zip` (7.24 GB), which the MVP doesn't need.

## 3. Discovery questions

The M2 `extract` inventory answers Q1–Q4 and Q7. M6 answers Q5 through the radar offset experiment, and M7 answers Q6 when selecting camera training labels.

| ID | Question | How it's resolved |
|---|---|---|
| Q1 | Radar `.npy` fields: xyz only, or also Doppler and intensity? Units? | Print dtype, shape and value ranges for a sample. Compare with radar specs and with LiDAR at the same time |
| Q2 | Filename pattern and timestamp unit (ns, µs, s)? | Regex over all filenames; check the rate implied by consecutive differences (camera ~10–30 Hz, LiDAR ~10 Hz) |
| Q3 | GT array: format, frame and rate; does it include orientation? | Inspect the GT `.npy` |
| Q4 | Which LiDAR is in `filesystem_format`, and which frame are the points in? | Inventory, plus `TRANSFORMS.md` |
| Q5 | Does the radar share the common clock? | No. The calib-split radar fit puts it at −311 ms against Leica, while the LiDAR is at −52 ms (ADR-032). |
| Q6 | Can the official 2D detection labels be reached from Kaggle? | No. The pinned mirror (83,488 files) has no 2D labels. Auto-labels from calib-split Leica GT are used (ADR-030). |
| Q7 | Extrinsics `T_SB` for LiDAR and radar relative to the left camera | `TRANSFORMS.md` + `initial_radar_to_left_camera.yaml`; refined by a residual check |

Write every answer back into this file (§4) with its evidence: the file name and the printed values.

## 4. Resolved facts

The inventory read `Yuan-Shenghai/MMAUD` revision `ffa73496c533b5c4e37cac5df6c39e9b6747c53a`. The filesystem-format Mavic3 excerpt spans about 170 seconds. The 321.1 s duration in §2 describes the source sequence. [File inventory](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49122163542) · [Exporter evidence](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49122745961)

- **Q1:** `radar_enhance_pcl/1692846887.846020.npy` is `float64`, shape `(333, 3)`, with forward-axis values spanning 4.497–7.258 m. `V1/source_scripts/extract_radar.py` reads `/radar_enhanced_pcl` and saves only `[-y, -z, x]` in metres. Radar uses `pos3` measurements. [Exporter evidence](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49122745961)
- **Q2:** Basenames are seconds with six fractional digits, for example `1692846887.899958.npy`. The sensor exporters use `header.stamp.to_sec()` and the GT exporter uses the bag timestamp's `to_sec()`. Across sorted filenames the median periods are 99.96 ms for Mid360, 66.61 ms for radar, 32.12 ms for images and 200.34 ms for GT. [Exporter evidence](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49122745961)
- **Q3:** Each GT file is a `float64` vector of three positions from `/leica/point/relative` after the exporter subtracts its fixed origin `[1.135169, 8.351854, 0.555976]`. The Mavic3 Leica bag records that topic in `world`. Use the exported positions as `W` for V1 alignment. The sample `1692846887.830421.npy` has shape `(3,)`. [Exporter evidence](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49122745961) · [Leica frame evidence](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49124444995)
- **Q4:** `lidar_360` contains 1,622 Mid360 scans from `/livox_mid360/lidar`. `extract_lidar.py` preserves the sensor's XYZ in metres. `1692846887.899958.npy` is `float64` with shape `(19968, 3)`. The separate `livox_avia` export uses `[-y, -z, x]`. [Exporter evidence](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49122745961)
- **Q7:** The left camera YAML supplies omni+radtan intrinsics at 1280 × 960. `initial_radar_to_left_camera.yaml` labels its matrix as a V1 Mavic2 CAD starting point for raw radar coordinates. The Mavic3 sensor bag has no TF topic, and the Leica bag's TF records connect `world` only to `leica_abs` and `leica_rel`, with 904 records each. ADR-021 fits each sensor to Leica on the calib split (`[1692846887.830, 1692846938.787)` s), and ADR-024 tracks in `W`. The first fit (LiDAR: 186 of 509 frames, RMS 0.540 m) proved indistinguishable from a time-shifted GT null, because the background model leaked about 52 clusters per frame. With `detect.lidar.static_frac = 0.05` (ADR-026) and the TRD §7 offset search, a local run on the pinned revision fits LiDAR with 93 of 138 inlier frames, an RMS of 0.062 m, a median of 0.054 m and δ = −0.052 s. A bootstrap gives 95% bounds of 0.62° and 4.1 cm. Radar is fitted by a mount search plus a seeded robust Umeyama (ADR-032): δ = −311 ms, RMS 0.257 m. **Camera:** `image/*.png` is 2560 × 960, the two 1280 × 960 fisheyes side by side; the drone appears slightly further right in the left half, which is the disparity sign of left | right order, so the left camera is columns 0–1279. The fisheyes point at the sky. Its rotation is fitted on the calib split (ADR-029): clock offset −0.11 s, RMS bearing error 0.34°, median 2.7 px. Evidence: `runs/20261213T185454Z-extrinsic-diagnostics/`. The [Kaggle extract run](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49150205105) reproduced the same LiDAR fit exactly and passed `pytest -m data`. [Extract run](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49129822450) [Exporter evidence](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49122745961) · [Mavic3 bag evidence](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49124444995)

### Radar range in the Mavic3 calibration window

`runs/20261215T072754Z-radar-range-audit/audit.json` pairs raw `radar_enhance_pcl` scans with Leica positions using the existing radar extrinsic and clock offset. Interpolation uses only Leica samples in the first 30%. The expected range reached 18.03 m. The farthest spatial match within 1 m had an expected range of 4.65 m, in the raw returns, after background removal, and after clustering.

| Expected range | Radar scans | Raw return within 1 m in radial range | Raw return within 1 m in 3D | Cluster within 1 m in 3D |
|---|---:|---:|---:|---:|
| Below 7 m | 305 | 272 | 204 | 203 |
| 7 to below 10 m | 69 | 27 | 0 | 0 |
| 10 to below 14 m | 245 | 49 | 0 | 0 |
| 14 m and above | 144 | 0 | 0 | 0 |

The radial comparison uses the fitted radar origin and is independent of sensor orientation. Sweeping the full ±0.5 s clock-search interval in 10 ms steps left at least 138 scans at or beyond 14 m for every offset. Each offset yielded zero raw returns within 1 m of the expected range in those scans. This limits longer-range calibration from this excerpt (OQ-12).

## 5. AthenaAero stream format

TRD §6 defines it. In short:
- `data/streams/<seq>/{lidar,radar,camera}.npz`: CSR measurements `t, offsets, z, R, kind[, score]`
- `gt.npz`: `t, p` in the Leica frame
- `calib.json`: `T_SB` and the camera intrinsics, each with its provenance

`data/` is in `.gitignore`. Streams live in private Kaggle outputs. The extract workflow downloads them into its temporary workspace for validation, and authorized users can download them from Kaggle for local evaluation (ADR-012).

## M300 long-range radar evidence (OQ-12)

The Leica GT bags give drone range from the rig as a median with p90: Mavic3 14.1 / 21.2 m, Avata 12.7 / 18.7 m, M300 12.3 / 21.7 m, Mavic2 13.3 / 21.1 m, Pham4 11.6 / 19.0 m. With the Mavic3 radar extrinsic and −311 ms offset applied to 2,807 M300 radar frames (the download may be about 5% short), the share of frames with a point within 1 m of the projected drone was 237/357 at 0–7 m, 281/929 at 7–12 m, 1/511 at 12–18 m and 453/1010 at 18–27 m. A 23 s shifted-GT null gave 0, 0, 0 and 45/1013. The radar sees the larger M300 at long range, and the near-range hit rate indicates the Mavic3 calibration transfers to M300.

A radar refit on M300 (558/764 inlier frames, RMS 0.259 m, δ −162 ms) disagrees with the Mavic3 radar fit by 25.8° and 0.37 m. With the M300 geometry, Mavic3 eval LiDAR + radar improved only slightly (RMSE 0.648 against 0.656 m; NEES 9.0 against 12.8). A remount test with the full pinned-revision M300 download (1,971 LiDAR, 3,084 radar and 827 GT frames; `runs/20261215T153740Z-oq12-remount/`, script included) found the Leica frame and rig unchanged: the M300 calib-window LiDAR fit (72/100 frames, RMS 0.127 m) agrees with the Mavic3 LiDAR fit within 1.19° and 0.29 m. The radar fit is unstable within the single M300 flight. Seeded from that LiDAR fit, its rotation and clock offset vary by window: calib 30% 119/193 frames, δ −145 ms; first half 260/425, δ −79 ms; second half 358/433, δ −203 ms; full 573/788, δ −169 ms. The first and second halves differ by 15.4°, and the windows disagree with Mavic3 by 10.6–26.2°. The 25.8° gap is therefore within M300's own fit spread and does not show a remount. Neither radar geometry is verified to better than about 15°. Free LiDAR fits outside the calib window failed (0.52–0.62 m RMS, 154° off), because the background model covers only the calib frames.

## V1 M300 local extraction (M10)

`runs/20261215T175049Z-m300-extract/extract.py` ran the extract-job pipeline on the pinned revision `ffa73496…`. It used 1,971 LiDAR frames (10,505 detections), 3,084 radar frames (3,272 detections) and 827 Leica samples, about 205 s of ground truth. The calib split ends 61.7 s in. Fits: LiDAR δ −6.1 ms, 72 of 100 inlier frames, RMS 0.127 m. Radar δ −145 ms, 119 of 193, RMS 0.282 m. The camera uses the shared rig intrinsics with `T_SB = null`, because M300 has no detector run. Streams are in `data/streams/m300/` (private, not committed).

## V1 Phantom4 local extraction (M11)

`runs/20261215T181904Z-pham4-extract/extract.py` (the M300 script with the sequence renamed) ran on the pinned revision after the M11 configuration was frozen. It used 1,787 LiDAR frames (1,750 detections), 2,832 radar frames (1,306 detections) and 884 Leica samples. The first download silently missed 177 radar files; a second `snapshot_download` fetched them. Fits: LiDAR δ −29 ms, 136 of 168 inlier frames, RMS 0.155 m. Radar δ +277 ms, 133 of 210, RMS 0.278 m. Streams are in `data/streams/pham4/` (private, not committed).

## Radar export accumulates (M12)

`radar_enhance_pcl` republishes an accumulated cloud at 15 Hz. Mavic3 repeats 95% of the previous file's rows, and 80% even 10 files back. M300 repeats 99% (96%). In a 120-file sample, 36% (Mavic3), 8% (M300) and 62% (Phantom4) of files held any new row, and the median file held none. Exact row equality identifies the repeats. LiDAR (`lidar_360`) also repeats about 58% of each file's points; it is left unchanged. Fresh-only radar streams hold 1,253 (Mavic3), 1,537 (M300) and 846 (Phantom4) detections, against 1,632, 3,272 and 1,306 before (`runs/20261215T212550Z-radar-fresh/`).
