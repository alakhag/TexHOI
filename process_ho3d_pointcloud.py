"""Build the initial object point cloud (``pts.cano``) for a HO3D sequence.

Run after ``process_ho3d_stage1.py`` and before stage-1 training, from the repo
root, in an environment with HLoc installed (HOLD's ``hloc`` environment):

    python process_ho3d_pointcloud.py {seq_name}

Following HOLD (Fan et al., CVPR 2024), the object is reconstructed with
structure-from-motion (HLoc: NetVLAD retrieval, SuperPoint + SuperGlue, COLMAP)
on frames in which everything except the object is painted white, the sparse
point cloud is trimmed, and it is normalised to a unit sphere (``norm_mat``).
``colmap_pose_est``, ``trim_point_cloud``, ``canonical_normalization`` and the
object-image masking are adapted from HOLD's ``generator/`` code (MIT license).

SfM recovers the object only up to a similarity transform. Because TexHOI uses
the HO3D object poses (metric, object -> camera) in ``data.npy``, the SfM
reconstruction is registered to the object frame by aligning SfM camera centres
with the camera centres implied by those poses (Umeyama similarity fit). The
result is written into ``data.npy`` as ``entities.object.pts.cano`` and
``entities.object.norm_mat``, so that

    camera_point = [R | t] @ inv(norm_mat) @ pts.cano

matches the HO3D object pose convention (``obj_scale`` stays 1).
"""
import argparse
import os
import os.path as op
import shutil
from glob import glob
from pathlib import Path

import cv2
import numpy as np

# Object label written by process_ho3d_stage1.py (HOLD convention: object=50, right hand=150)
OBJECT_LABEL = 50


def make_object_images(image_dir, mask_dir, out_dir):
    """RGB frames with non-object pixels set to white (as in HOLD's validate_masks.py)."""
    os.makedirs(out_dir, exist_ok=True)
    img_ps = sorted(glob(op.join(image_dir, "*.png")))
    mask_ps = sorted(glob(op.join(mask_dir, "*.png")))
    assert len(img_ps) == len(mask_ps) > 0, (len(img_ps), len(mask_ps))
    for img_p, mask_p in zip(img_ps, mask_ps):
        assert op.basename(img_p) == op.basename(mask_p), (img_p, mask_p)
        img = cv2.imread(img_p)
        mask = cv2.imread(mask_p, cv2.IMREAD_GRAYSCALE)
        assert img.shape[:2] == mask.shape[:2], (img_p, img.shape, mask.shape)
        img[mask != OBJECT_LABEL] = 255
        cv2.imwrite(op.join(out_dir, op.basename(img_p)), img)
    return len(img_ps)


def colmap_pose_est(images, outputs, num_pairs):
    """HLoc SfM with HOLD's settings (generator/src/colmap/colmap_utils.py)."""
    import pycolmap
    from hloc import extract_features, match_features, pairs_from_retrieval, reconstruction

    sfm_pairs = outputs / "pairs-netvlad.txt"
    sfm_dir = outputs / "sfm_superpoint+superglue"
    features = outputs / "features.h5"
    retrieval_conf = extract_features.confs["netvlad"]
    feature_conf = extract_features.confs["superpoint_aachen"]
    matcher_conf = match_features.confs["superglue"]
    references = [p.relative_to(images).as_posix() for p in sorted(images.iterdir())]

    retrieval_path = extract_features.main(
        retrieval_conf, images, image_list=references, feature_path=features
    )
    pairs_from_retrieval.main(retrieval_path, sfm_pairs, num_matched=num_pairs)
    feature_path = extract_features.main(feature_conf, images, outputs)
    match_path = match_features.main(matcher_conf, sfm_pairs, feature_conf["output"], outputs)
    reconstruction.main(
        sfm_dir,
        images,
        sfm_pairs,
        feature_path,
        match_path,
        camera_mode=pycolmap.CameraMode.PER_FOLDER,
    )
    return sfm_dir


def read_sfm(sfm_dir):
    """Camera centres (by image name) and 3D points of the COLMAP model."""
    from hloc.utils.read_write_model import read_images_binary, read_points3D_binary

    images = read_images_binary(str(sfm_dir / "images.bin"))
    points = read_points3D_binary(str(sfm_dir / "points3D.bin"))
    centres = {}
    for im in images.values():
        R = im.qvec2rotmat()  # world -> camera
        centres[im.name] = -R.T @ im.tvec
    pts = np.stack([p.xyz for p in points.values()], axis=0)
    return centres, pts


def trim_point_cloud(verts, percentile=80, scale_factor=1.5):
    """HOLD's trim: keep points within 1.5x the 80th-percentile distance to the median."""
    center = np.median(verts, axis=0)
    dist = np.linalg.norm(verts - center[None, :], axis=1)
    thres = scale_factor * np.percentile(dist, percentile)
    return verts[dist < thres]


def canonical_normalization(vertices):
    """HOLD's normalisation: centre at the bbox centre, scale to unit radius."""
    bbox_max = np.max(vertices, axis=0)
    bbox_min = np.min(vertices, axis=0)
    center = (bbox_max + bbox_min) * 0.5
    radius = np.linalg.norm(vertices - center, ord=2, axis=-1).max()
    denormalize_mat = np.diag([radius, radius, radius, 1.0]).astype(np.float32)
    denormalize_mat[:3, 3] = center
    normalize_mat = np.linalg.inv(denormalize_mat)
    pts_cano = np.ones((vertices.shape[0], 4))
    pts_cano[:, :3] = vertices
    pts_cano = (normalize_mat @ pts_cano.T).T
    pts_cano = pts_cano[:, :3] / pts_cano[:, 3:]
    return pts_cano, denormalize_mat, normalize_mat


def umeyama(src, dst):
    """Similarity (s, R, t) minimising ||dst - (s R src + t)||^2 (Umeyama, 1991)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / xs.var(0).sum()
    t = mu_d - s * R @ mu_s
    return s, R, t


def gt_camera_centres(object_poses):
    """Camera centre in the object frame for each frame: -R^T t (axis-angle + translation)."""
    centres = []
    for pose in object_poses:
        R, _ = cv2.Rodrigues(np.asarray(pose[:3], dtype=np.float64).reshape(3, 1))
        centres.append(-R.T @ np.asarray(pose[3:6], dtype=np.float64))
    return np.stack(centres, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("seq_name", help="HO3D sequence, e.g. ShSu10")
    parser.add_argument("--num_pairs", type=int, default=40,
                        help="retrieval pairs per image (HOLD uses 40)")
    parser.add_argument("--max_rel_error", type=float, default=0.05,
                        help="fail if camera-centre RMSE after registration exceeds this "
                             "fraction of the mean camera distance")
    args = parser.parse_args()

    build = op.join("TexHOI_stage-1", "code", "data", f"hold_{args.seq_name}_ho3d", "build")
    data_p = op.join(build, "data.npy")
    work = Path(build).parent / "processed"
    images = work / "images_object"
    outputs = work / "colmap"
    if outputs.exists():
        shutil.rmtree(outputs)
    outputs.mkdir(parents=True)

    num_images = make_object_images(op.join(build, "image"), op.join(build, "mask"), str(images))
    print(f"{num_images} object images written to {images}")

    sfm_dir = colmap_pose_est(images, outputs, min(args.num_pairs, num_images))
    sfm_centres, pts_sfm = read_sfm(sfm_dir)
    print(f"SfM registered {len(sfm_centres)}/{num_images} frames, {len(pts_sfm)} points")

    data = np.load(data_p, allow_pickle=True).item()
    obj = data["entities"]["object"]
    assert float(obj["obj_scale"]) == 1.0, "expects metric HO3D poses with obj_scale = 1"
    gt_centres = gt_camera_centres(obj["object_poses"])
    assert len(gt_centres) == num_images, (len(gt_centres), num_images)

    names = sorted(sfm_centres)
    idx = [int(op.splitext(n)[0]) for n in names]
    assert len(names) >= 3, "SfM registered fewer than 3 frames; cannot align to HO3D poses"
    src = np.stack([sfm_centres[n] for n in names])
    dst = gt_centres[idx]
    s, R, t = umeyama(src, dst)
    rmse = np.sqrt(((dst - (s * src @ R.T + t)) ** 2).sum(1).mean())
    rel = rmse / np.linalg.norm(dst, axis=1).mean()
    print(f"Registration to HO3D object frame: scale {s:.5f}, camera-centre RMSE "
          f"{rmse * 1000:.1f} mm ({rel:.1%} of mean camera distance)")
    assert rel <= args.max_rel_error, "SfM does not agree with HO3D poses; check masks/SfM"

    pts_trim = trim_point_cloud(pts_sfm)  # trimmed in the SfM frame, as in HOLD
    pts_obj = s * pts_trim @ R.T + t  # metres, HO3D object frame
    pts_cano, _, normalize_mat = canonical_normalization(pts_obj)
    print(f"pts.cano: {len(pts_obj)} points after trimming, radius "
          f"{1.0 / normalize_mat[0, 0] * 1000:.1f} mm")

    obj["pts.cano"] = pts_cano.astype(np.float32)
    obj["norm_mat"] = normalize_mat.astype(np.float32)
    np.save(data_p, data)
    print("Updated", data_p)


if __name__ == "__main__":
    main()
