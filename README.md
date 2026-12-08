# Generative Sparse-View 3D Reconstruction

This repository covers COLMAP, VGGT and VGGT-Ω initialization followed by 3DGS in Part 1, full-view and sparse-view unposed i3dgs reconstruction in Part 2 Option A, and two-round GSFixer refinement with view planning in Part 3.

The main Part 3 comparison uses Original Linear, Distributed Local and Greedy on DL3DV-2, Re10k-1, Waymo-405841 and Mip-NeRF360 Bonsai. Beam, HAD-only and VLM reliability-only are included as ablations. Distributed Local uses geometric rejection and pixel masks. Greedy and Beam optimize weighted Gaussian coverage.

## Code organization

- scripts/prepare_data.py prepares fixed splits and image resolutions.
- scripts/run_part1.py runs initialization, 30k-step training, rendering and pose evaluation.
- scripts/run_part2.py runs full/sparse i3dgs and independent evaluation.
- scripts/part3/run_part3.py runs the configured methods and both rounds.
- scripts/part3/templates holds one shared core and one adaptive-density trainer.
- configs contains scene settings, exact splits, recorded training-only paths and weight locations.
- overrides contains source-only changes applied to pinned upstream repositories.
- docs contains the reported results CSV and three compact qualitative comparisons.

Models, RGB datasets, generated observations, environments and historical runs are obtained or created locally. Their directories are excluded by .gitignore.

## Installation

Use Linux, Python 3.11, an NVIDIA CUDA GPU, a matching CUDA toolkit with nvcc, Git and a C++ compiler. The recorded shared stack uses PyTorch 2.6.0 with CUDA 12.4. Large initialization and diffusion runs were executed on a 48 GiB GPU. Part 3 polls GPU memory, host memory and disk before admitting work.

Use separate environments for standard 3DGS and i3dgs because their extensions expose different APIs under the same Python package name. Run these commands from the repository root.

~~~bash
python3.11 -m venv .venv-gs
source .venv-gs/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-inference.txt
python scripts/setup_repositories.py --backend gs
~~~

Set up the reconstruction/refinement environment separately.

~~~bash
python3.11 -m venv .venv-i3dgs
source .venv-i3dgs/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-inference.txt
python scripts/setup_repositories.py --backend i3dgs
~~~

The setup script fetches the revisions in configs/repositories.json, applies the supplied overlays and builds the selected CUDA operators. It installs the pinned DA3 implementation, fused SSIM and viewer dependency used by i3dgs. The i3dgs rasterizer overlay retains the backward covariance precision fallback and zero-gradient guards. Upstream attribution and licenses are described in [third-party notes](docs/THIRD_PARTY.md).

## Weights

Download each group once. The downloader reads configs/weight_catalog.json, and GSFixer reads the five component paths in configs/weights.json.

~~~bash
python scripts/download_weights.py --group part1
python scripts/download_weights.py --group part2
python scripts/download_weights.py --group part3
~~~

VGGT-Ω requires provider access. Authenticate with Hugging Face before requesting that group. The selected checkpoint is vggt_omega_1b_416_reproduce.pt, with its SHA256 checked during initialization. GSFixer uses its released restoration transformer together with the CogVideoX text encoder, tokenizer, scheduler and VAE. Download patterns omit the original CogVideoX transformer.

i3dgs obtains XFeat and MegaLoc through upstream Torch Hub loaders on first use. LPIPS evaluation obtains VGG/LPIPS metric weights in the Torch cache.

The model providers describe released files and access terms. [VGGT](https://huggingface.co/facebook/VGGT-1B), [VGGT-Ω](https://huggingface.co/facebook/VGGT-Omega), [GSFixer](https://huggingface.co/flow666/GSFixer), [CogVideoX](https://huggingface.co/THUDM/CogVideoX-5b-I2V), [DA3](https://huggingface.co/ByteDance-Seed/DA3-BASE).

## Data

Edit raw_source and reference_cameras in configs/scenes. Paths are relative to this repository unless an absolute path is supplied. Mandatory data uses the course-provided normalized reference-camera JSON schema with image_name, cam_quat in XYZW camera-to-world convention, cam_trans, and normalized fx, fy, cx, cy. Reference poses are used in evaluation.

For Bonsai, provide the official images_4 directory and sparse/0 COLMAP model below raw_source. The preparer extracts reference annotations and reproduces resizing and the every-eighth-image test split.

~~~bash
python scripts/prepare_data.py --config configs/scenes/dl3dv2.json
python scripts/prepare_data.py --config configs/scenes/re10k1.json
python scripts/prepare_data.py --config configs/scenes/waymo405841.json
python scripts/prepare_data.py --config configs/scenes/bonsai.json
~~~

| Scene configuration | Training/test resolution | Full training images | Sparse input images | Test images |
|---|---|---:|---:|---:|
| dl3dv2 | 256×256 | 267 | 11 | 39 |
| re10k1 | 256×256 | 244 | 10 | 35 |
| waymo405841 | 960×640 | 174 | 20 | 25 |
| bonsai | 780×520 | 255 | 9 | 37 |

Mandatory sparse lists select every 30th or 10th frame from the ordered sequence, beginning at the first training frame. Exact filenames are supplied in configs/splits. Bonsai uses nine evenly distributed training images. Registered keyframe counts can be smaller than input counts. Initialization and reconstruction receive training RGB only.

## Part 1

Activate .venv-gs. Run three initializers with identical 30k-step 3DGS settings.

~~~bash
python scripts/run_part1.py --config configs/scenes/dl3dv2.json --initializer colmap
python scripts/run_part1.py --config configs/scenes/dl3dv2.json --initializer vggt
python scripts/run_part1.py --config configs/scenes/dl3dv2.json --initializer omega
~~~

Replace dl3dv2 with the other identifiers to repeat the comparison. COLMAP performs training-only feature extraction, sequential matching and mapping. Foundation-model branches export predicted cameras and geometry to COLMAP-compatible binary files. Held-out cameras are transformed using a similarity fitted to training cameras. Test RGB is excluded from initialization and optimization.

Results are under outputs/part1/<scene>/<initializer>. The training run records convergence curves and phase timings. The independent evaluation contains PSNR, SSIM, LPIPS and paired GT/render images. The poses directory contains ATE and pairwise pose evaluation.

## Part 2

Activate .venv-i3dgs. Use the same pipeline for full and sparse image sets.

~~~bash
python scripts/run_part2.py --config configs/scenes/dl3dv2.json --variant both
python scripts/run_part2.py --config configs/scenes/re10k1.json --variant both
python scripts/run_part2.py --config configs/scenes/waymo405841.json --variant both
python scripts/run_part2.py --config configs/scenes/bonsai.json --variant both
~~~

The trainer receives an image-only input directory. After training exits, the evaluator fits a training-camera similarity, freezes held-out cameras/exposure and evaluates every test image. Each scene produces outputs/part2/<scene>/{full,sparse}/{train,eval}. Part 3 inherits the sparse model and its fixed evaluation.

## Part 3

Continue in .venv-i3dgs.

~~~bash
python scripts/part3/run_part3.py --config configs/scenes/dl3dv2.json
python scripts/part3/run_part3.py --config configs/scenes/re10k1.json
python scripts/part3/run_part3.py --config configs/scenes/waymo405841.json
python scripts/part3/run_part3.py --config configs/scenes/bonsai.json
~~~

Each command completes Original Linear R1/R2, Distributed Local R1/R2, then Greedy R1/R2. Re-running it reuses validated inputs and completed rounds. Validated optimizer checkpoints support recovery from an interrupted training stage. Completed-round optimizer payloads are removed after final validation. Selected models, metrics and previews remain available.

Recorded paths contain training references and per-frame camera poses. They are aligned to the current R0 frame using training-camera correspondences. At least three corresponding registered cameras and all reference endpoints are required. If a new reconstruction registers a different camera set, update its path specification. Candidate counts per round are 329, 188, 752 and 329 for DL3DV-2, Re10k-1, Waymo and Bonsai.

Each clip has 49 frames. Endpoints are real references, and 47 interior frames provide pseudo supervision. Square scenes use a 480×480 valid image with white side padding to 720×480. Wide scenes use 720×480 directly. Pixel-center intrinsics are transformed with the images. Restored pixels are cropped and resized back to native training resolution.

Training uses 10,000 updates per round, equal real/pseudo class weighting, and adaptive Gaussian clone/split/prune. Selection uses the training objective after a Gaussian split. Held-out metrics are measured independently after the selected model is reloaded.

~~~bash
# Prepare inputs for inspection before diffusion.
python scripts/part3/run_part3.py --config configs/scenes/bonsai.json --prepare-only

# Beam uses the same candidates and a search width of five.
python scripts/part3/run_part3.py --config configs/scenes/dl3dv2.json --methods beam --out outputs/ablations/dl3dv2_beam
~~~

Outputs are grouped under outputs/part3/<scene>/<method>/round{1,2}. Controller run.json and status.json identify the current stage and log. Final summary.json and validation.json establish completion. The final/test directory contains paired images, and previews contains camera flythrough MP4/WebM videos.

### Reliability ablations

HAD uses the released hallucination scorer with threshold 0.9. VLM reliability uses Qwen3-VL-8B-Instruct to identify unreliable regions and construct complement masks. Use separate optional environments for the scorers.

~~~bash
python3.11 -m venv .venv-had
.venv-had/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
.venv-had/bin/pip install setuptools wheel ninja
.venv-had/bin/pip install --no-build-isolation -r requirements-had.txt
.venv-i3dgs/bin/python scripts/download_weights.py --group had

python3.11 -m venv .venv-vlm
.venv-vlm/bin/pip install -r requirements-vlm.txt
.venv-i3dgs/bin/python scripts/download_weights.py --group vlm

export PROJECT4_HAD_PYTHON="$PWD/.venv-had/bin/python"
export PROJECT4_VLM_PYTHON="$PWD/.venv-vlm/bin/python"

.venv-i3dgs/bin/python scripts/part3/run_part3.py --config configs/scenes/dl3dv2.json --methods had --out outputs/ablations/dl3dv2_had
.venv-i3dgs/bin/python scripts/part3/run_part3.py --config configs/scenes/dl3dv2.json --methods vlm --out outputs/ablations/dl3dv2_vlm
~~~

HAD/VLM change fusion masks and retained observations. These experiments measure the downstream reconstruction loop. The benchmark supplies no pixel-level hallucination ground truth.

## Results and visualization

Archived results are available for [Part 1](docs/part1_results.csv), [Part 2](docs/part2_results.csv), and [Part 3](docs/part3_results.csv). See [the results notes](docs/RESULTS.md) for column definitions and evaluation scope.

Both rounds completed on all four scenes. Below are R2 PSNR / SSIM / LPIPS over the fixed held-out sets. The full R1/R2 table is in [the results CSV](docs/part3_results.csv).

| Scene | Original Linear | Distributed Local | Greedy |
|---|---|---|---|
| DL3DV-2 | 20.16 / .603 / .213 | 20.32 / .607 / .205 | 20.39 / .610 / .209 |
| Re10k-1 | 14.53 / .467 / .233 | 14.31 / .465 / .249 | 14.54 / .470 / .237 |
| Waymo-405841 | 16.94 / .607 / .468 | 16.85 / .601 / .468 | 17.00 / .614 / .469 |
| Bonsai | 11.31 / .328 / .645 | 11.24 / .290 / .650 | 11.96 / .359 / .639 |

Part 1 compares initialization quality on matched cameras.

![Bonsai initialization comparison](docs/visuals/bonsai_initializers.jpg)

Part 2 compares full and sparse reconstruction.

![Bonsai full versus sparse](docs/visuals/bonsai_view_budget.jpg)

Part 3 compares the sparse start and refined models at matched cameras.

![DL3DV-2 refinement](docs/visuals/dl3dv_refinement.jpg)

~~~bash
python scripts/collect_results.py --output outputs/results.csv
python scripts/validate_submission.py
python -m unittest discover -s tests -v
~~~

Fresh GPU runs can vary with registration, numerical kernels and shared resource conditions. The scripts record seeds, source hashes, timings, selected steps and validation results.

The handbook requests a public GitHub repository for code submission. Publish this directory as its root and put the repository URL at the end of the report abstract. The report uses CVPR format with 6–8 body pages. For the optional video submission, package the generated MP4 files as videos.zip.

## Attribution

The project builds on COLMAP, 3DGS, VGGT, VGGT-Ω, i3dgs, GSFixer, HAD and Qwen3-VL. Exact source revisions, licenses and overlays are described in [third-party notes](docs/THIRD_PARTY.md). Model identifiers and weight revisions are recorded in configs/weight_catalog.json.
