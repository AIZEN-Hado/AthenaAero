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
| Q5 | Does the radar share the common clock? | The NIS offset search (TRD §7) measures it |
| Q6 | Can the official 2D detection labels be reached from Kaggle? | Try them. Otherwise use auto-labels (TRD §10) |
| Q7 | Extrinsics `T_SB` for LiDAR and radar relative to the left camera | `TRANSFORMS.md` + `initial_radar_to_left_camera.yaml`; refined by a residual check |

Write every answer back into this file (§4) with its evidence: the file name and the printed values.

## 4. Resolved facts

*(Empty until M2. Append answers here as `Qn: answer, with evidence.`)*

## 5. AthenaAero stream format

TRD §6 defines it. In short:
- `data/streams/<seq>/{lidar,radar,camera}.npz`: CSR measurements `t, offsets, z, R, kind[, score]`
- `gt.npz`: `t, p` in the Leica frame
- `calib.json`: `T_SB` and the camera intrinsics, each with its provenance

`data/` is in `.gitignore`. Streams live in private Kaggle outputs. The extract workflow downloads them into its temporary workspace for validation, and authorized users can download them from Kaggle for local evaluation (ADR-012).
