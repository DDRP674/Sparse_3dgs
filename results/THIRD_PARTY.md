# Third-party source and model attribution

The source revisions are pinned in configs/repositories.json. The setup script obtains them in the ignored third_party directory.

| Component | Upstream source |
|---|---|
| 3DGS | https://github.com/graphdeco-inria/gaussian-splatting |
| i3dgs | https://github.com/graphdeco-inria/i3dgs |
| VGGT | https://github.com/facebookresearch/vggt |
| VGGT-Ω | https://github.com/facebookresearch/vggt-omega |
| GSFixer | https://github.com/GVCLab/GSFixer |
| HAD | https://github.com/xiliu8006/HAD |

The overrides directory contains source overlays from the experiment implementation, applied to each pinned checkout.

VGGT and VGGT-Ω overlays include frame-chunked dense heads and prediction/export interfaces. Their upstream license files are retained.

The i3dgs overlay contains the scene, feature extraction and pose handling used by this project. Its rasterizer overlay includes stable zero-gradient handling and a float64 backward covariance fallback for ill-conditioned matrices. Source attribution is retained. Its Inria license applies under the stated research/evaluation terms.

The gsfixer_demo.py script is the audited upstream GSFixer inference demo consumed by the runtime patcher. Its SHA256 is checked before patching. The patcher controls loading, captioning, timing and VAE decoding while preserving the recorded generation parameters. The demo retains its Apache-2.0 header, and that license is included in docs/licenses. Additional upstream licenses are obtained with the checkout.

Checkpoints have their providers' access and usage terms. VGGT-Ω requires provider access. HAD supplies its checkpoint through the release URL in configs/weight_catalog.json.

Project-generated comparisons and scalar results are included in docs. Dataset RGB and benchmark camera annotations remain external inputs.
