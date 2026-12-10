# SSGM (IROS 2023) - Spatial Semantic Graph Matching loop-closure demo, CPU only.
#
# Build:
#   docker build --progress=plain -t osrr/bit-tyj__ssgm:demo .
# Run (needs the authors' SceneNet scene-209 bag, 645 MB, public Google Drive
#   id 1TMKp0iFraOTDhiLa-xvTD_-svpn5nyM8; docker/fetch_data.sh downloads it with gdown):
#   docker run --rm --name osrr_ssgm -e ROS_DOMAIN_ID=255 \
#     -v /path/to/dir_with_bag:/data -v /path/to/out:/out osrr/bit-tyj__ssgm:demo
# The demo runs SSGM.py (source frame 67 vs. all 300 frames of /camera_point),
# then analyze-scenenet-209.py (P-R curve area) and docker/eval_pr.py
# (precision/recall table, max-F1, recall@100%P), and prints [demo] RESULT: PASS|FAIL.
FROM ros:noetic-ros-base-focal

ENV DEBIAN_FRONTEND=noninteractive MPLBACKEND=Agg
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-numpy python3-opencv python3-matplotlib python3-pandas \
        ros-noetic-rosbag ros-noetic-sensor-msgs python3-pip \
    && rm -rf /var/lib/apt/lists/* \
    && pip3 install --no-cache-dir gdown==5.2.0

WORKDIR /opt/ssgm
COPY SSGM.py analyze-scenenet-209.py README.md ./
COPY docker/ ./docker/
RUN chmod +x docker/*.sh

ENV SSGM_BAG=/data/scenenet0_209.bag
CMD ["/opt/ssgm/docker/run_demo.sh"]
