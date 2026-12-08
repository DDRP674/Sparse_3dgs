# Archived experiment results

These CSV files contain the original, unrounded evaluation values used in the report:

| File | Coverage | Rows |
|---|---|---:|
| [part1_results.csv](part1_results.csv) | Four scenes × COLMAP, VGGT, VGGT-Omega; 30,000-step 3DGS | 12 |
| [part2_results.csv](part2_results.csv) | Four scenes × full and sparse i3dgs | 8 |
| [part3_results.csv](part3_results.csv) | Four scenes × Original Linear, Distributed Local, Greedy × R1/R2 | 24 |

`PSNR`, `SSIM`, and `LPIPS` are held-out image means. Higher PSNR/SSIM and lower LPIPS are better. Part 1 also reports initialization and optimizer time in seconds, training-camera registration counts, Sim(3)-aligned ATE RMSE, pose AUC@30 in percent, and mean rotation error in degrees. Initializer key `omega` denotes VGGT-Omega. Mandatory COLMAP rendering scores come from the final training evaluation; other Part 1 scores come from independent checkpoint reload evaluations.

Part 2 includes full and sparse input counts, registered keyframe counts and coverage, aligned pose errors, and both test and registered-training-keyframe image metrics. Training metrics cover registered keyframes, not every input image. Its sparse rows are the R0 maps used in Part 3. Keyframe coverage is not a localization success rate. Runtime is omitted because these archived evaluation summaries do not provide a consistently comparable runtime measurement.

ATE values use each scene's reference translation units, which are not verified meters and cannot be averaged across scenes. Timing reflects the archived shared-server conditions and pipeline-specific preprocessing; optimizer time excludes evaluation and checkpoint saves. Scores are single-run results without across-seed error bars.

Part 1 and Part 2 source columns identify the archived records used to export each row. Absolute paths document the original experiment server and are not runtime dependencies of the submission. The report's `build_evidence.py` regenerates these two CSV files from those archives. Part 3 retains the existing main-method CSV; exploratory DL3DV-2 HAD, VLM and Beam results are reported separately in report Table 6.
