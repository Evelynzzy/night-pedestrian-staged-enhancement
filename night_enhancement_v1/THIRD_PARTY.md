# Zero-DCE++ attribution

Authors: Chongyi Li, Chunle Guo, Chen Change Loy.
Paper: Learning to Enhance Low-Light Image via Zero-Reference Deep Curve Estimation.
IEEE Transactions on Pattern Analysis and Machine Intelligence, 44(8), 4225–4238, 2022
(online publication 2021). DOI: 10.1109/TPAMI.2021.3063604.

Official repository: https://github.com/Li-Chongyi/Zero-DCE_extension
Pinned commit: 09f202b690f82da939b8e6ec8535960ae97ad8bd.
Project page: https://li-chongyi.github.io/Proj_Zero-DCE%2B%2B.html

The upstream README specifies Attribution-NonCommercial 4.0 International (CC BY-NC 4.0),
for academic research only. License: https://creativecommons.org/licenses/by-nc/4.0/
The original README is included as vendor/UPSTREAM_README.md.

Unmodified upstream files redistributed here:
- Zero-DCE++/model.py -> vendor/zero_dce_official.py
  SHA256: 508ad1b0eece0b2a99503ba8b4461a9695b79ecf1b30b046be16f7aaa99c20e3
- Zero-DCE++/snapshots_Zero_DCE++/Epoch99.pth -> weights/zero_dce_pp_Epoch99.pth
  SHA256: ca8855b90df9a80fa4195a831f33d3476b1964f787eb70602797c773067f3b84

Project adaptations are separately implemented in night_joint.py: retain all image pixels
using padding instead of the upstream demo's cropping; optional brightness gate;
downstream joint training, regularization and optimizer handling. The upstream model
and frozen weights are not claimed as this project's original contribution.

This is a controlled downstream application of the published enhancer to nighttime
pedestrian detection, not reproduction of the paper's image-enhancement benchmarks.
