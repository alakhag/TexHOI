"""Small rendering API for the stage-2 demo notebook (demo/TexHOI_demo.ipynb).

Run from TexHOI_stage-2/code:

    from demo import TexHOIDemo
    d = TexHOIDemo()                                  # pretrained ShSu10 example
    out = d.render(72)                                # under the light recovered from the video
    out = d.render(72, light="envmaps/sunset.npy")    # relit under another environment
    out = d.render(72, with_hand=True)                # with hand occlusion (needs MANO)

`render` returns float images (H, W, 3): "albedo" in [0, 1], and the shaded
"rgb", "diffuse" and "specular", which can exceed 1 (use `expose` to display
them); "specular_no_hand", the specular term before the hand's occlusion (so
specular_no_hand - specular is the light the hand blocks); and a boolean object
"mask".
"""
import os

import numpy as np
import torch
from pyhocon import ConfigFactory

import utils.general as utils

_HERE = os.path.dirname(os.path.abspath(__file__))
MANO_RIGHT = os.path.normpath(os.path.join(_HERE, "..", "..", "TexHOI_stage-1", "code", "body_models", "MANO_RIGHT.pkl"))


def rotate_light(lgt_sgs, yaw_deg):
    """Rotate spherical-Gaussian lights about the vertical (y) axis."""
    a = np.radians(yaw_deg)
    c, s = np.cos(a), np.sin(a)
    rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
    out = np.array(lgt_sgs, dtype=np.float32, copy=True)
    out[:, :3] = out[:, :3] @ rot.T
    return out


def expose(img, mask, target=0.5, background=(0.07, 0.12, 0.18)):
    """One exposure for display: scale so the median object pixel is `target`, clip,
    and paint the background a flat colour."""
    gain = target / max(float(np.median(img[mask].mean(-1))), 1e-6) if mask.any() else 1.0
    out = np.clip(img * gain, 0, 1)
    out[~mask] = background
    return out


def crop_to_object(mask, *images, pad=0.12):
    """Crop images (all at the mask's resolution) to the object plus a margin."""
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    m = int(pad * max(ys.max() - ys.min(), xs.max() - xs.min()))
    y0, y1 = max(ys.min() - m, 0), min(ys.max() + m + 1, h)
    x0, x1 = max(xs.min() - m, 0), min(xs.max() + m + 1, w)
    return [im[y0:y1, x0:x1] for im in images]


class TexHOIDemo:
    def __init__(self, data_dir="../../example_data/shsu10",
                 checkpoint="../exps/default-ShSu10/example/checkpoints/ModelParameters/latest.pth",
                 conf="confs_sg/default.conf"):
        if not torch.cuda.is_available():
            raise RuntimeError("TexHOI needs a CUDA GPU (in Colab: Runtime > Change runtime type > GPU).")
        torch.set_default_dtype(torch.float32)
        self.conf = ConfigFactory.parse_file(conf)
        self.dataset = utils.get_class(self.conf.get_string("train.dataset_class"))(1.0, data_dir, False)
        self.model = utils.get_class(self.conf.get_string("train.model_class"))(
            conf=self.conf.get_config("model"), DATA_LEN=len(self.dataset)).cuda()
        state = torch.load(checkpoint, map_location="cuda", weights_only=False)["model_state_dict"]
        self.model.load_state_dict(state, strict=False)
        self.model.eval()
        self._material = self.model.envmap_material_network
        self.learned_light = self._material.lgtSGs.data.detach().cpu().numpy().copy()
        self.img_res = self.dataset.img_res  # (H, W)

    def __len__(self):
        return len(self.dataset)

    def input_image(self, frame):
        """The input video frame as an (H, W, 3) float image."""
        h, w = self.img_res
        return self.dataset.rgb_images[frame].reshape(h, w, 3).numpy().clip(0, 1)

    def _set_light(self, light, yaw_deg):
        if light is None:
            sgs = self.learned_light
        elif isinstance(light, str):
            sgs = np.load(light)
        else:
            sgs = np.asarray(light)
        if yaw_deg:
            sgs = rotate_light(sgs, yaw_deg)
        sgs = torch.from_numpy(np.ascontiguousarray(sgs, dtype=np.float32)).cuda()
        self._material.lgtSGs = torch.nn.Parameter(sgs, requires_grad=False)
        self._material.numLgtSGs = sgs.shape[0]
        self._material.white_light = sgs.shape[1] == 5

    @torch.no_grad()
    def render(self, frame, light=None, yaw_deg=0.0, with_hand=False, step=2, chunk=10000):
        """Render the object as seen in input frame `frame`.

        light: None (the light recovered from the video), a path to a .npy of
               spherical Gaussians [M, 7], or such an array.
        yaw_deg: rotate that light about the vertical axis.
        with_hand: include the hand's occlusion and skin light (needs MANO_RIGHT.pkl).
        step: render every `step`-th pixel (2 = half resolution, much faster).
        """
        if with_hand and not os.path.exists(MANO_RIGHT):
            raise FileNotFoundError(f"with_hand=True needs the MANO hand model at {MANO_RIGHT}")
        self._set_light(light, yaw_deg)
        idx, sample, _ = self.dataset[frame]
        h, w = self.img_res
        ys, xs = np.mgrid[0:h:step, 0:w:step]
        uv = torch.from_numpy(np.stack([xs.ravel(), ys.ravel()], -1).astype(np.float32))
        n = uv.shape[0]
        hand = None
        if with_hand:
            hand = {k: v[None] for k, v in sample["hand_params"].items()}
        keys = {"rgb": "sg_rgb_values", "albedo": "sg_diffuse_albedo_values",
                "diffuse": "sg_diffuse_rgb_values", "specular": "sg_specular_rgb_values",
                "specular_no_hand": "sg_specular_original"}
        out = {k: torch.zeros(n, 3) for k in keys}
        mask = torch.zeros(n, dtype=torch.bool)
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            inp = {
                "uv": uv[None, s:e].cuda(),
                "intrinsics": sample["intrinsics"][None].cuda(),
                "pose": sample["pose"][None].cuda(),
                "pose_inv": sample["pose_inv"][None].cuda(),
                "object_mask": torch.ones(e - s, dtype=torch.bool).cuda(),
                "ho_mask": torch.ones(e - s, dtype=torch.bool).cuda(),
                "hand_params": hand,
                "idx": torch.tensor([idx]),
            }
            with torch.enable_grad():  # the ray tracer differentiates the SDF for normals
                res = self.model(inp)
            for k, key in keys.items():
                out[k][s:e] = res[key].detach().cpu()
            mask[s:e] = res["network_object_mask"].detach().cpu()
            del res
        torch.cuda.empty_cache()
        hh, ww = ys.shape
        result = {k: v.reshape(hh, ww, 3).numpy() for k, v in out.items()}  # linear, may exceed 1
        result["albedo"] = result["albedo"].clip(0, 1)
        result["mask"] = mask.reshape(hh, ww).numpy()
        return result
