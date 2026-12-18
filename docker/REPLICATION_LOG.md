---
venue: IROS
year: 2023
repo: BIT-TYJ__SSGM
url: https://github.com/BIT-TYJ/SSGM
commit: f5c4ff5
paper: "SSGM: Spatial Semantic Graph Matching for Loop Closure Detection in Indoor Environments"
languages: Python
ros: ROS 1 Noetic (rosbag / sensor_msgs Python only, no nodes)
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.sh, docker/fetch_data.sh, docker/eval_pr.py
base_image: ros:noetic-ros-base-focal
gpu_required: "no"
data: downloaded authors' SceneNet scene-209 bag (scenenet0_209.bag, 645 MB, public Google Drive via gdown)
demo: SSGM.py matches source frame 67 against all 300 frames of the bag, then analyze-scenenet-209.py computes the P-R curve area and eval_pr.py adds max-F1 and recall@100% precision
run_command: docker build --progress=plain -t osrr/bit-tyj__ssgm:demo . && docker run --rm --name osrr_ssgm -e ROS_DOMAIN_ID=255 -v <bagdir>:/data -v <outdir>:/out osrr/bit-tyj__ssgm:demo
result: success
result_detail: "SceneNet-209, 300 queries in 72 s on CPU (load ~14-17): P-R area 0.9863, identical to the 0.986 hard-coded in the authors' plot legend; max F1 0.977 (P=R=0.977), recall 0.953 at 100% precision"
fixes: hard-coded bag path substituted in a copy via sed; created output dir on_scenenet_209/ and renamed output to result.txt as the analysis expects; MPLBACKEND=Agg for headless plt.show()
image_size: 2.95 GB
build_minutes: 1.5
work_minutes: 20
date: "2026-12-06"
---

## Summary

SSGM is a two-file Python 3 research script (no build, no learning). In a ROS Noetic container it ran first time on the authors' SceneNet scene-209 bag. It took 72 s on CPU. The upstream analysis script gives a P-R curve area of **0.98633**. That is the same value as the `label='area:0.986'` hard-coded in the authors' plotting code. The paper PDF (IEEE Xplore) is paywalled and I did not read it. Web search showed no numeric SceneNet table, so the comparison is only with the value in the authors' own script.

## Repository

- `SSGM.py` (~870 lines): builds object-vertex graphs from semantic/instance point clouds (`/camera_point` PointCloud2 with x,y,z,R,G,B,instance). It computes P1 (common semantic ratio), P2 (second-order spatial consistency) and P3 (matching spherical coordinates in a local frame built from the best vertex pair). It writes per-query scores to `on_scenenet_209/<timestamp>ours.txt`. The bag path is hard-coded to the authors' disk.
- `analyze-scenenet-209.py`: reads `result.txt` and computes score = P1 + 5 P2 + 2 P3. Ground truth for 300 frames is hard-coded (loops with frame 67 at 0-74, 167-213, 293-299). It sweeps thresholds, prints the P-R area and shows the curve.
- README: only the dataset link. There are no requirements and no instructions.

## Steps

1. Read the code. It is Python 3 compatible (`py_compile` OK). It needs ROS 1 `rosbag`, `roslib`, `sensor_msgs.point_cloud2`, plus numpy, cv2, matplotlib and pandas. `from ros import rosbag` works in Noetic.
2. Downloaded the bag with gdown in a throwaway `python:3.11-slim` container: 645 MB, about 1 min, no login.
3. Dockerfile on `ros:noetic-ros-base-focal` with apt python3 packages plus gdown 5.2.0. Build took 1.4 min.
4. `docker/run_demo.sh` does the following:
   - copies `SSGM.py` with the bag path substituted by sed (upstream files are untouched)
   - creates `on_scenenet_209/` and runs the script
   - copies the output to `result.txt`
   - runs the upstream analysis headless (Agg)
   - runs `docker/eval_pr.py`, which uses the same parser and ground truth and adds max-F1 and recall@100%P
   - prints PASS if the area is > 0.5
5. First run succeeded. I fixed one formatting bug in my own eval_pr.py print order and re-ran only the eval.

## Result

```
[demo] running SSGM.py (src frame 67) on /data/scenenet0_209.bag
[demo] SSGM.py done in 72 s; 301 frame lines
[demo] queries written: 300
The area of the P-R curve is: 0.9863300394695744
[eval] frames scored: 300, positives in GT: 129
[eval] max F1 = 0.977 at threshold 0.25 (P=0.977, R=0.977)
[eval] recall at 100% precision = 0.953
[eval] P-R area (trapezoid over distinct thresholds) = 0.990
[demo] RESULT: PASS (P-R area 0.9863300394695744)
```

Host load average during the run was 14-17, from other replications running in parallel. CPU only, because the GPU is down and not needed. The code has no randomness, so the result is deterministic.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/BIT-TYJ__SSGM.git
cd BIT-TYJ__SSGM
docker build --progress=plain -t osrr/bit-tyj__ssgm:demo .
mkdir -p /tmp/ssgm_out && chmod 777 /tmp/ssgm_out
# with a pre-downloaded bag (otherwise omit the /data mount: run_demo.sh downloads it with gdown)
docker run --rm --name osrr_ssgm -e ROS_DOMAIN_ID=255 \
  -v /path/to/bagdir:/data:ro -v /tmp/ssgm_out:/out \
  osrr/bit-tyj__ssgm:demo
```

Outputs `result.txt`, `ssgm_stdout.txt`, `analyze.txt` and `eval.txt` are copied to `/out`.

## Limitations / notes

- **Paper comparison:** the IEEE paper is not open access and I did not read its tables. The 0.986 area matches the value the authors hard-coded in `analyze-scenenet-209.py` exactly (to three decimals).
- **Baselines:** the paper compares against semantic-graph-matching baselines (random-walk descriptor methods, per the abstract). No baseline code is in the repo, so baselines were not run.
- **Scope:** only scene 209 with source frame 67 is provided. Other datasets used in the paper are not released with the repo, and the ground truth for them is not in the code.
- **Input requirements:** the method needs ground-truth semantic/instance-labelled point clouds, which the bag provides. No segmentation network is involved.
