# Third-party notices

TexHOI builds on code from the projects below. Each is distributed under the
MIT License; their copyright notices are reproduced here as the license requires.

| Project | Used in | Copyright |
|---|---|---|
| [HOLD](https://github.com/zc-alexfan/hold) | `TexHOI_stage-1/` (code base, shape-init checkpoints in `code/saved_models/`, `contact_zones.pkl`, `sealed_vertices_sem_idx.npy`); functions adapted in `process_ho3d_pointcloud.py` | Copyright (c) 2024 Zicong Fan, Maria Parelli, Maria Eleni Kadoglou, Muhammed Kocabas, Xu Chen, Michael J. Black, Otmar Hilliges |
| [PhySG](https://github.com/Kai-46/PhySG) / [IDR](https://github.com/lioryariv/idr) | `TexHOI_stage-2/` (code base) | Copyright (c) 2020 Lior Yariv |
| [Occupancy Networks](https://github.com/autonomousvision/occupancy_networks) | `TexHOI_stage-1/code/src/libmise/` | Copyright 2019 Lars Mescheder, Michael Oechsle, Michael Niemeyer, Andreas Geiger, Sebastian Nowozin |

Text of the MIT License (identical for all of the above, with the respective copyright line):

```
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Not covered by these licenses

- **MANO** is not included; it must be downloaded under its own license
  (https://mano.is.tue.mpg.de/).
- **HO3D** frames in `example_data/` and `TexHOI_stage-2/code/data/` are derived
  from the HO3D dataset (https://github.com/shreyashampali/ho3d) and remain
  subject to its terms.
- **Environment maps** in `TexHOI_stage-2/code/envmaps/` (`lounge`, `gallery`,
  `sunset`: panorama previews and their 100-lobe spherical-Gaussian fits, made
  with PhySG's envmap fitting script) are used only by the demo notebook for
  relighting. The panoramas are third-party HDR images and remain subject to
  their original licenses.
