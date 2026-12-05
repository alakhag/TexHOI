# TexHOI: Reconstructing Textures of 3D Unknown Objects in Monocular Hand-Object Interaction Scenes

**IEEE Transactions on Visualization and Computer Graphics (TVCG), 2025** · CVM 2025 Best Paper Award

Alakh Aggarwal, Ningna Wang, Xiaohu Guo (The University of Texas at Dallas)

[[Project Page]](https://alakhaggarwal.com/TexHOI-website/) [[Paper (IEEE)]](https://doi.org/10.1109/TVCG.2025.3567276) [[arXiv]](https://arxiv.org/abs/2501.03525)

<div style="text-align:center"><img src="overview.png" width="90%"></div>

TexHOI reconstructs the texture (albedo, roughness, specular) of an unknown object being handled by a hand in a monocular video. It has two stages:

- **Stage 1** (`TexHOI_stage-1/`) refines hand and object poses and recovers the object geometry with a compositional neural field of hand, object and background. This stage is built on the code of [HOLD](https://github.com/zc-alexfan/hold).
- **Stage 2** (`TexHOI_stage-2/`) does physics-based inverse rendering of the object with spherical-Gaussian lighting and materials. It accounts for the hand's occlusion of the environment light (using a sphere approximation of the hand) and for indirect light reflected from the hand. This stage is built on the code of [PhySG](https://github.com/Kai-46/PhySG), which in turn builds on [IDR](https://github.com/lioryariv/idr).

## Requirements

- Linux and an NVIDIA GPU. The paper's experiments used a 12 GB RTX 2080 Ti; each stage takes about 14 hours per sequence.
- [conda](https://github.com/conda-forge/miniforge)
- The MANO hand model (see below)

## Setup

### 1. MANO

Register at the [MANO website](https://mano.is.tue.mpg.de/), download **Models & Code**, and copy `MANO_LEFT.pkl` and `MANO_RIGHT.pkl` into `TexHOI_stage-1/code/body_models/` (details in [that folder's README](TexHOI_stage-1/code/body_models/README.md)). Both stages read MANO from there.

### 2. Environments

The two stages use separate environments.

```bash
# Stage 1 (needs a CUDA 11.1 toolkit to build pytorch3d and kaolin)
conda env create -f TexHOI_stage-1/environment1.yml
conda activate texhoi_stage1
bash TexHOI_stage-1/install.sh

# Stage 2
conda env create -f TexHOI_stage-2/environment2.yml
```

On recent GPUs (RTX 50xx / Blackwell and newer) the pinned PyTorch versions do not run correctly; use `TexHOI_stage-2/environment2_cu128.yml` (PyTorch 2.7, CUDA 12.8) for stage 2 instead.

Object point-cloud initialisation uses [HLoc](https://github.com/cvg/Hierarchical-Localization), with the same versions as HOLD:

```bash
conda create -n texhoi_hloc python=3.8 -y
conda activate texhoi_hloc
git clone --recursive --branch v1.4 https://github.com/cvg/Hierarchical-Localization.git
pip install -e Hierarchical-Localization
pip install pycolmap==0.4.0 opencv-python
```

Stage 1 can log to [Comet](https://www.comet.com/). Set `COMET_API_KEY` and `COMET_WORKSPACE` to enable logging; otherwise it runs without it.

## Quick run (pretrained example)

This renders the provided stage-2 result for HO3D sequence `ShSu10` (needs MANO and the stage-2 environment):

```bash
conda activate texhoi_stage2
cd TexHOI_stage-2/code
python training/exp_render.py --conf confs_sg/default.conf \
                              --data_split_dir ../../example_data/shsu10 \
                              --expname ShSu10 \
                              --gamma 1.0 \
                              --is_continue \
                              --timestamp example
```

Results are written to `TexHOI_stage-2/exps/default-ShSu10/<timestamp>/plots`.

## Try it in Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alakhag/TexHOI/blob/main/demo/TexHOI_demo.ipynb)

[`demo/TexHOI_demo.ipynb`](demo/TexHOI_demo.ipynb) runs the pretrained `ShSu10` example on a free Colab GPU: it renders the recovered 3D asset (true colour, hand removed) and relights it under new environments, with no setup. An optional last section renders the hand's shadow on the object, which needs `MANO_RIGHT.pkl` (see [MANO](#1-mano)). The notebook uses the small rendering API in [`TexHOI_stage-2/code/demo.py`](TexHOI_stage-2/code/demo.py).

## Data: HO3D v3

Download [HO3D v3](https://github.com/shreyashampali/ho3d) and place each training sequence under `ho3d/` at the repository root:

```
ho3d/{seq_name}/rgb/*.jpg            # from HO3D
ho3d/{seq_name}/meta/*.pkl           # from HO3D (hand/object poses, camera intrinsics)
ho3d/{seq_name}/sam/object/*.png     # SAM-Track object masks (see below)
ho3d/{seq_name}/sam/right/*.png      # SAM-Track hand masks (see below)
```

**Masks.** As in the paper, hand and object masks are obtained with [SAM-Track (Segment and Track Anything)](https://github.com/z-x-yang/Segment-and-Track-Anything). Run it on `ho3d/{seq_name}/rgb` twice, once tracking the object and once tracking the hand, and save the binary masks in `sam/object/` and `sam/right/`, named like the RGB frames (`0000.png`, ...) or one mask per frame in frame order. For HO3D you can instead use HO3D's own rendered segmentation masks: put them in `ho3d/{seq_name}/seg/` and add `--mask_source ho3d` in step 1 below.

## Running TexHOI on a sequence

All commands start from the repository root.

```bash
seq=ShSu10   # an HO3D training sequence

# 1. Prepare stage-1 data: every 10th frame, masks, HO3D hand/object poses
conda activate texhoi_stage1
python process_ho3d_stage1.py $seq

# 2. Initial object point cloud (SfM as in HOLD, registered to the HO3D object frame)
conda activate texhoi_hloc
python process_ho3d_pointcloud.py $seq

# 3. Stage 1: pose refinement and geometry
conda activate texhoi_stage1
cd TexHOI_stage-1/code
python train.py --case hold_${seq}_ho3d --exp_key $seq --num_epoch 200 --shape_init 5c09be8ac \
                --eval_every_epoch 1 --num_sample 64
python render.py --case hold_${seq}_ho3d --exp_key $seq --num_epoch 200 --shape_init 5c09be8ac \
                 --eval_every_epoch 1 --num_sample 64 --render_downsample 1 --agent_id -1 \
                 --load_ckpt logs/$seq/checkpoints/last.ckpt
cd ../..

# 4. Hand stage-1 results (object SDF, poses, masks) over to stage 2
python implicit_separate.py $seq
python process_ho3d_stage2.py $seq

# 5. Stage 2: physics-based inverse rendering
conda activate texhoi_stage2
cd TexHOI_stage-2/code
python training/exp_runner.py --conf confs_sg/default.conf --data_split_dir data/$seq --expname $seq \
                              --nepoch 2000 --max_niter 2000001 --gamma 1.0
```

Stage-2 outputs (checkpoints, plots, TensorBoard logs) go to `TexHOI_stage-2/exps/default-$seq/<timestamp>/`.

`--shape_init 5c09be8ac` initialises the object and hand shape networks from a pretrained HOLD checkpoint (`TexHOI_stage-1/code/saved_models/`).

## Citation

```bibtex
@article{aggarwal2025texhoi,
  title     = {{TexHOI}: Reconstructing Textures of {3D} Unknown Objects in Monocular Hand-Object Interaction Scenes},
  author    = {Aggarwal, Alakh and Wang, Ningna and Guo, Xiaohu},
  journal   = {IEEE Transactions on Visualization and Computer Graphics},
  year      = {2025},
  month     = may,
  number    = {01},
  pages     = {1--12},
  issn      = {1941-0506},
  doi       = {10.1109/TVCG.2025.3567276},
  publisher = {IEEE Computer Society}
}
```

## Acknowledgements

TexHOI builds directly on the code and ideas of other projects; please cite them too if you use this code:

- [HOLD](https://github.com/zc-alexfan/hold) (Fan et al., CVPR 2024). Stage 1 is based on HOLD's code. The object point-cloud initialisation follows HOLD's preprocessing, and the shape-initialisation checkpoints come from HOLD.
- [PhySG](https://github.com/Kai-46/PhySG) (Zhang et al., CVPR 2021) and [IDR](https://github.com/lioryariv/idr) (Yariv et al., NeurIPS 2020). Stage 2 is based on PhySG's code.
- The hand-occlusion computation follows Iwasaki et al., "Real-time Rendering of Dynamic Scenes under All-frequency Lighting using Integral Spherical Gaussian" (Computer Graphics Forum, 2012).
- [MANO](https://mano.is.tue.mpg.de/) hand model, [HO3D](https://github.com/shreyashampali/ho3d) dataset, [SAM-Track](https://github.com/z-x-yang/Segment-and-Track-Anything) for masks, [HLoc](https://github.com/cvg/Hierarchical-Localization) for structure-from-motion, and `libmise` from [Occupancy Networks](https://github.com/autonomousvision/occupancy_networks).

## License

TexHOI's code is released under the [MIT License](LICENSE). Code taken from HOLD, PhySG/IDR and Occupancy Networks keeps its original MIT notices, and the HO3D-derived example data stays under HO3D's terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
