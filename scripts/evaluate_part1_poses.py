"""Training-frame pose evaluation with explicit all-pairs policy and audit records."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import traceback

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation
from part1_evaluation import ROOT, Recorder, fit_sim3, save, sha, self_check


def angle_rot(a, b):
    relative = np.swapaxes(a, -1, -2) @ b
    return np.degrees(
        np.arccos(np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1) / 2, -1, 1))
    )


def pair_errors(centers, rotations, ref_centers, ref_rotations, epsilon):
    i, j = np.triu_indices(len(centers), 1)
    # Transform camera i into camera j: R_j.T R_i, R_j.T (C_i-C_j).
    rt = np.swapaxes(rotations[j], -1, -2)
    gt = np.swapaxes(ref_rotations[j], -1, -2)
    e_r = angle_rot(rt @ rotations[i], gt @ ref_rotations[i])
    t = np.einsum("nij,nj->ni", rt, centers[i] - centers[j])
    g = np.einsum("nij,nj->ni", gt, ref_centers[i] - ref_centers[j])
    tn, gn = np.linalg.norm(t, axis=1), np.linalg.norm(g, axis=1)
    valid = gn > epsilon
    zero = tn <= epsilon
    dot = np.einsum("ni,ni->n", t, g) / np.maximum(tn * gn, np.finfo(float).tiny)
    e_t = np.degrees(np.arccos(np.clip(dot, -1, 1)))
    e_t[zero] = 180.0
    return i, j, e_r, e_t, valid, zero


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    a = p.parse_args()
    cfg = json.loads(a.config.read_text())
    out = a.run_dir.resolve()
    rec = Recorder(a.config.resolve(), out, "pose_evaluation")
    shutil.copy2(__file__, out / "evaluate_part1_poses.py.snapshot")
    try:
        with rec.stage("input_validation"):
            splitpath, reference, component = [
                ROOT / cfg[k] for k in ["split", "reference_cameras", "component"]
            ]
            split = json.loads(splitpath.read_text())
            names = split["train_images"]
            refs = {r["image_name"]: r for r in json.loads(reference.read_text())}
            model = pycolmap.Reconstruction(str(component))
            estimate = {im.name: im for im in model.images.values()}
            assert set(estimate) <= set(names) and not set(estimate) & set(
                split["test_images"]
            )
            # This approved run is complete. Missing-camera scoring is recorded explicitly below.
            assert set(estimate) == set(
                names
            ), "This run requires complete input; do not silently score a subset"
            paths = [splitpath, reference, *sorted(component.glob("*.bin"))]
            save(out / "input_manifest.json", {str(x): sha(x) for x in paths})
            c = np.array([estimate[n].projection_center() for n in names])
            r = np.array(
                [estimate[n].cam_from_world().rotation.matrix().T for n in names]
            )
            cg = np.array([refs[n]["cam_trans"] for n in names])
            rg = Rotation.from_quat([refs[n]["cam_quat"] for n in names]).as_matrix()
        with rec.stage("geometry_self_checks"):
            checks = self_check()
            cr = np.random.default_rng(0).normal(size=(10, 3))
            rr = Rotation.from_rotvec(
                np.random.default_rng(1).normal(size=(10, 3))
            ).as_matrix()
            q = Rotation.from_rotvec([0.3, 0.2, -0.1]).as_matrix()
            ir, jr, er, et, valid, zero = pair_errors(
                2.3 * cr @ q.T + [2, 3, 4], q @ rr, cr, rr, 1e-9
            )
            assert (
                er.max() < 1e-5 and et.max() < 1e-5 and valid.all() and not zero.any()
            )
            # A reference zero baseline is excluded; an estimated zero baseline is penalized.
            _, _, _, et, valid, zero = pair_errors(
                np.zeros((2, 3)),
                np.repeat(np.eye(3)[None], 2, 0),
                np.array([[0, 0, 0], [1, 0, 0]]),
                np.repeat(np.eye(3)[None], 2, 0),
                1e-6,
            )
            assert valid[0] and zero[0] and et[0] == 180
            _, _, _, _, valid, _ = pair_errors(
                np.zeros((2, 3)),
                np.repeat(np.eye(3)[None], 2, 0),
                np.zeros((2, 3)),
                np.repeat(np.eye(3)[None], 2, 0),
                1e-6,
            )
            assert not valid[0]
            assert np.isclose(
                np.maximum(1 - np.array([0, 15, 30, 180]) / 30, 0).mean(), 0.375
            )
            checks.update(
                relative_pose_global_sim3_invariant=True,
                zero_baseline_policy=True,
                auc_known_values=True,
            )
        with rec.stage("sim3_alignment_and_absolute_errors"):
            s, q, t = fit_sim3(c, cg)
            ca = s * c @ q.T + t
            ra = q @ r
            pos = np.linalg.norm(ca - cg, axis=1)
            rot = angle_rot(ra, rg)
            scale = float(np.median(np.linalg.norm(cg - np.mean(cg, axis=0), axis=1)))
            assert scale > 0
            epsilon = cfg["relative_baseline_epsilon"] * scale
            alignment = dict(
                direction="reconstruction_to_reference",
                scale=s,
                rotation=q.tolist(),
                translation=t.tolist(),
                fit_images=names,
                test_used_for_fit=False,
            )
            save(out / "alignment.json", alignment)
            # Cross-check against the transform actually used to render test cameras.
            prior_matches = None
            if cfg.get("render_alignment"):
                prior = json.loads((ROOT / cfg["render_alignment"]).read_text())
                prior_matches = bool(
                    np.allclose(s, prior["scale"])
                    and np.allclose(q, prior["rotation"])
                    and np.allclose(t, prior["translation"])
                )
                assert prior_matches
        with rec.stage("all_pairs_relative_errors_and_auc"):
            i, j, er, et, valid, zero = pair_errors(ca, ra, cg, rg, epsilon)
            joint = np.maximum(er, et)
            evaluated = joint[valid]
            assert len(evaluated) > 0
            auc = float(np.maximum(1 - evaluated / 30, 0).mean())
            summary = dict(
                scene=cfg.get("scene", "DL3DV-2"),
                initializer=cfg.get("initializer", "COLMAP"),
                evaluated_frames="training only",
                reference_translation_units="unverified reference units, not labeled meters",
                input_cameras=len(names),
                registered_cameras=len(estimate),
                registration_rate=len(estimate) / len(names),
                ATE_RMSE=float(np.sqrt(np.mean(pos**2))),
                mean_rotation_error_degrees=float(rot.mean()),
                AUC_at_30=auc,
                AUC_at_30_percent=auc * 100,
                total_unordered_pairs=len(i),
                evaluated_pairs=int(valid.sum()),
                excluded_reference_near_zero_pairs=int((~valid).sum()),
                estimated_zero_baseline_pairs=int((valid & zero).sum()),
                reference_scene_scale=scale,
                baseline_threshold_reference_units=epsilon,
                AUC_definition="Exact normalized empirical CDF integral 0..30 = mean(max(1-max(R_error,t_direction_error)/30,0))",
                translation_angle="Directed angle 0..180 degrees; no absolute-dot/sign-flip minimization",
                missing_camera_policy="registration reported; script fails instead of silently evaluating a successful-only subset; complete training-frame registration required for this run",
                near_zero_policy="exclude reference baseline <= 1e-6 * median distance to reference centroid, report count; estimated baseline <= same threshold gets 180-degree direction error",
                alignment="One proper least-squares Sim3 from all training centers, no test fit or per-frame fitting",
            )
            save(out / "summary.json", summary)
        with rec.stage("numeric_export"):
            write_csv(
                out / "per_camera.csv",
                [
                    dict(
                        image_name=n,
                        position_error_reference_units=float(pos[k]),
                        rotation_error_degrees=float(rot[k]),
                        reference_x=float(cg[k, 0]),
                        reference_y=float(cg[k, 1]),
                        reference_z=float(cg[k, 2]),
                        aligned_x=float(ca[k, 0]),
                        aligned_y=float(ca[k, 1]),
                        aligned_z=float(ca[k, 2]),
                    )
                    for k, n in enumerate(names)
                ],
            )
            write_csv(
                out / "per_pair.csv",
                [
                    dict(
                        image_i=names[ii],
                        image_j=names[jj],
                        rotation_error_degrees=float(er[k]),
                        translation_direction_error_degrees=float(et[k]),
                        joint_error_degrees=float(joint[k]),
                        included=bool(valid[k]),
                    )
                    for k, (ii, jj) in enumerate(zip(i, j))
                ],
            )
            save(
                out / "validation.json",
                dict(
                    passed=True,
                    checks=checks,
                    render_alignment_matches=prior_matches,
                    all_cameras_registered=True,
                    no_test_images_or_test_poses_evaluated=True,
                    pair_count_matches=len(i) == len(names) * (len(names) - 1) // 2,
                ),
            )
        with rec.stage("plotting"):
            fig = plt.figure(figsize=(11, 5))
            ax = fig.add_subplot(121, projection="3d")
            ax.plot(*cg.T, label="Reference", color="#ef9240")
            ax.plot(
                *ca.T,
                label="Aligned " + cfg.get("initializer", "COLMAP"),
                color="#277abd",
            )
            span = np.ptp(np.vstack([cg, ca]), axis=0)
            ax.set_box_aspect(np.maximum(span, 0.01 * span.max()))
            ax.set(
                xlabel="X (reference units)",
                ylabel="Y",
                zlabel="Z",
                title="Training camera centers; Sim(3) aligned",
            )
            ax.legend()
            ax2 = fig.add_subplot(122)
            thresholds = np.linspace(0, 30, 301)
            ax2.plot(thresholds, [(evaluated <= v).mean() for v in thresholds])
            ax2.set(
                xlabel="Joint relative-pose error threshold (degrees)",
                ylabel="Fraction of valid camera pairs",
                ylim=(0, 1.01),
                title=f"AUC@30 = {auc*100:.2f}%",
            )
            ax2.grid(alpha=0.25)
            fig.tight_layout()
            fig.savefig(out / "trajectory_and_auc.png", dpi=160)
            plt.close(fig)
            fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
            axes[0].plot(pos)
            axes[0].set(
                ylabel="Center error (reference units)",
                title="Per-training-camera pose errors after global Sim(3)",
            )
            axes[1].plot(rot)
            axes[1].set(
                ylabel="Rotation error (degrees)", xlabel="Training frame index"
            )
            fig.tight_layout()
            fig.savefig(out / "per_camera_errors.png", dpi=160)
            plt.close(fig)
            (out / "README.md").write_text(
                f"# {cfg.get('scene','DL3DV-2')} / COLMAP 位姿评价\n\n训练相机 {len(names)}/{len(names)}，ATE RMSE {summary['ATE_RMSE']:.8f}（参考单位，未核验为米），平均旋转误差 {rot.mean():.6f}°，AUC@30 {auc*100:.4f}%。\n\n全部 {len(i)} 个无序训练相机对；排除参考近零平移 {int((~valid).sum())} 对。具体阈值、角度和积分定义见 summary.json / config.json。没有用参考测试相机冒充估计值。\n\n[轨迹与 AUC](trajectory_and_auc.png)、[逐相机误差](per_camera_errors.png)、[核查](validation.json)。原始逐相机/逐对数值在 per_camera.csv / per_pair.csv。位姿评价与画图耗时不计入初始化或训练时间。\n"
            )
        rec.finish("completed")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    except BaseException:
        rec.finish("failed_or_interrupted", traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
