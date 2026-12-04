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
reconstruction is registered to the object frame with those poses: frames whose
SfM rotation agrees with the HO3D rotation are found by consensus, scale and
translation come from an Umeyama similarity fit of their camera centres, and
only points seen mostly by agreeing frames are kept (SfM can reconstruct part
of a symmetric object from the wrong side). The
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
    """Per-image (rotation world->camera, camera centre), and 3D points with the images observing them."""
    from hloc.utils.read_write_model import read_images_binary, read_points3D_binary

    images = read_images_binary(str(sfm_dir / "images.bin"))
    points = read_points3D_binary(str(sfm_dir / "points3D.bin"))
    cams = {}
    for im in images.values():
        R = im.qvec2rotmat()  # world -> camera (OpenCV convention)
        cams[im.name] = (R, -R.T @ im.tvec)
    pts = np.stack([p.xyz for p in points.values()], axis=0)
    observers = [[images[i].name for i in p.image_ids] for p in points.values()]
    return cams, pts, observers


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


# HO3D poses use the OpenGL camera convention, COLMAP uses OpenCV: x_cv = GL2CV @ x_gl
GL2CV = np.diag([1.0, -1.0, -1.0])


def rotation_angle(R):
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def register_sfm_to_object(R_sfm, c_sfm, R_obj, c_obj, max_rot_deg, max_rel_error):
    """Similarity (s, R, t) taking SfM world coordinates to the HO3D object frame.

    Every registered frame predicts the SfM-world -> object rotation
    R_obj_i^T @ GL2CV^T @ R_sfm_i. Frames that SfM placed inconsistently (e.g. a
    symmetric object reconstructed from the wrong side) disagree with the
    majority, so the largest set of frames with consistent rotations is kept
    (consensus over single-frame hypotheses). Scale and translation then come
    from an Umeyama fit of the camera centres of those frames, and frames whose
    centres do not agree are dropped as well.
    """
    A = np.stack([Ro.T @ GL2CV.T @ Rs for Ro, Rs in zip(R_obj, R_sfm)])
    agree = np.array([[rotation_angle(Ai.T @ Aj) < max_rot_deg for Aj in A] for Ai in A])
    inl = agree[np.argmax(agree.sum(1))]
    s, R, t = umeyama(c_sfm[inl], c_obj[inl])
    err = np.linalg.norm(c_obj - (s * c_sfm @ R.T + t), axis=1)
    inl &= err < max_rel_error * np.linalg.norm(c_obj, axis=1).mean()
    s, R, t = umeyama(c_sfm[inl], c_obj[inl])
    return s, R, t, inl


def object_poses_to_cameras(object_poses):
    """Per frame: object->camera rotation and the camera centre in the object frame."""
    Rs, cs = [], []
    for pose in object_poses:
        R, _ = cv2.Rodrigues(np.asarray(pose[:3], dtype=np.float64).reshape(3, 1))
        Rs.append(R)
        cs.append(-R.T @ np.asarray(pose[3:6], dtype=np.float64))
    return np.stack(Rs), np.stack(cs)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("seq_name", help="HO3D sequence, e.g. ShSu10")
    parser.add_argument("--num_pairs", type=int, default=40,
                        help="retrieval pairs per image (HOLD uses 40)")
    parser.add_argument("--max_rot_deg", type=float, default=10.0,
                        help="a frame agrees with the HO3D poses if its SfM rotation is within this many "
                             "degrees of the consensus")
    parser.add_argument("--max_rel_error", type=float, default=0.05,
                        help="... and its SfM camera centre lands within this fraction of the mean "
                             "camera distance after registration")
    parser.add_argument("--min_frames", type=int, default=10,
                        help="minimum number of frames that must agree with the HO3D poses")
    parser.add_argument("--reuse_sfm", action="store_true",
                        help="reuse an existing SfM reconstruction (only redo the registration)")
    args = parser.parse_args()

    build = op.join("TexHOI_stage-1", "code", "data", f"hold_{args.seq_name}_ho3d", "build")
    data_p = op.join(build, "data.npy")
    work = Path(build).parent / "processed"
    images = work / "images_object"
    outputs = work / "colmap"
    sfm_dir = outputs / "sfm_superpoint+superglue"
    if args.reuse_sfm:
        num_images = len(list(images.glob("*.png")))
    else:
        if outputs.exists():
            shutil.rmtree(outputs)
        outputs.mkdir(parents=True)
        num_images = make_object_images(op.join(build, "image"), op.join(build, "mask"), str(images))
        print(f"{num_images} object images written to {images}")
        colmap_pose_est(images, outputs, min(args.num_pairs, num_images))
    cams, pts_sfm, observers = read_sfm(sfm_dir)
    print(f"SfM registered {len(cams)}/{num_images} frames, {len(pts_sfm)} points")

    data = np.load(data_p, allow_pickle=True).item()
    obj = data["entities"]["object"]
    assert float(obj["obj_scale"]) == 1.0, "expects metric HO3D poses with obj_scale = 1"
    R_obj, c_obj = object_poses_to_cameras(obj["object_poses"])
    assert len(c_obj) == num_images, (len(c_obj), num_images)

    names = sorted(cams)
    idx = [int(op.splitext(n)[0]) for n in names]
    s, R, t, inl = register_sfm_to_object(
        np.stack([cams[n][0] for n in names]), np.stack([cams[n][1] for n in names]),
        R_obj[idx], c_obj[idx], args.max_rot_deg, args.max_rel_error)
    src, dst = np.stack([cams[n][1] for n in names]), c_obj[idx]
    rmse = np.sqrt(((dst[inl] - (s * src[inl] @ R.T + t)) ** 2).sum(1).mean())
    mean_dist = np.linalg.norm(dst, axis=1).mean()
    print(f"Registration to HO3D object frame: scale {s:.5f}, {inl.sum()}/{len(inl)} frames agree, "
          f"camera-centre RMSE {rmse * 1000:.1f} mm ({rmse / mean_dist:.1%} of mean camera distance)")
    assert inl.sum() >= args.min_frames, (
        f"only {inl.sum()} frames agree with the HO3D poses (need {args.min_frames}); check masks/SfM")
    if inl.sum() < 0.5 * len(inl):
        print("WARNING: fewer than half of the SfM frames agree with the HO3D poses "
              "(e.g. a symmetric object reconstructed from the wrong side); "
              "only points seen mostly by agreeing frames are used.")

    # keep points observed mostly by frames that agree with the HO3D poses
    good = {n for n, ok in zip(names, inl) if ok}
    keep = np.array([np.mean([o in good for o in obs]) > 0.5 for obs in observers])
    pts_sfm = pts_sfm[keep]
    print(f"{keep.sum()}/{len(keep)} SfM points come from agreeing frames")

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
