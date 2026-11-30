# All-metalens miniature light-sheet microscopy for volumetric fluorescence imaging

This repository contains the Python code for the study
_All-metalens miniature light-sheet microscopy for volumetric fluorescence imaging_.

The code models spatially varying point spread functions (PSFs), simulates
image blur using ring convolution, and reconstructs fluorescence images
using ring deconvolution and conventional Richardson–Lucy deconvolution.

## Overview

The microscope uses metalenses in both the illumination and detection arms.
The simulation and reconstruction workflows model field-dependent aberrations
using Seidel coefficients.

- **PSF modeling:** Computes spatially varying PSFs for a rotationally
  symmetric imaging system. In the ring model, PSFs at the same field radius
  are related by rotation.
- **Forward simulation:** Simulates spatially varying blur using ring convolution.
- **Image reconstruction:** Compares ring deconvolution with conventional
  Richardson–Lucy deconvolution using a shift-invariant PSF.
- **Calibration:** Estimates Seidel coefficients from experimental calibration images.

## Installation

These instructions are for Ubuntu or Debian and use Python 3.12.6.

Clone the repository and enter its directory.

```bash
git clone https://github.com/NTU-OSL/meta_LSFM.git
cd meta_LSFM
```

Choose one of the following setup methods.

### Option A: Set up with pyenv

```bash
bash setup-pyenv.sh
```

### Option B: Set up manually with pip

With Python 3.12.6 available as `python3`, create a virtual environment
and install the dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The main dependencies include PyTorch, NumPy, SciPy, Matplotlib, Kornia,
scikit-image, and Pillow. See [requirements.txt](requirements.txt)
for the full list.

## Key Modules

| Module                                               | Functions and purpose                                                                                                                                                                                                  |
| ---------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`blur.py`](image_processing/blur.py)                | `ring_convolve` simulates spatially varying blur. `ring_convolve_full` is the direct reference implementation. `sheet_convolve` models light-sheet defocus, and `convolve` performs standard 2D FFT-based convolution. |
| [`deblur.py`](image_processing/deblur.py)            | `ring_deconvolve` performs spatially varying reconstruction. `deconvolve` performs conventional Richardson–Lucy reconstruction with a shift-invariant PSF.                                                             |
| [`calibrate.py`](image_processing/calibrate.py)      | `get_rdm_psfs` generates PSFs. `calibrate_rdm` estimates Seidel coefficients from a calibration image, and `calibrate_sdm` provides experimental shift-dependent calibration.                                          |
| [`psf_model.py`](image_processing/_src/psf_model.py) | Models PSFs and optical aberrations.                                                                                                                                                                                   |
| [`util.py`](image_processing/_src/util.py)           | Provides utilities for subpixel shifts, cropping, padding, normalization, and visualization.                                                                                                                           |

## Quick Start

### 1. Generate a Test PSF

Create synthetic PSF patterns for testing:

```bash
python generate_psf.py
```

This generates:

- `demo/gaussian_dots.png`: Test image with Gaussian point sources
- Input files for simulation

### 2. Run a Full Simulation and Reconstruction

```bash
python demo_simulation.py
```

This script demonstrates the complete workflow:

1. Generates PSFs from Seidel coefficients
2. Simulates ring convolution (blur) on test image, and add noise
3. Performs ring deconvolution (spatially-varying deblur)
4. Performs conventional Richardson-Lucy deconvolution
5. Saves output images

**Output files:**

- `demo/gaussian_dots_input.png`: Input test image
- `demo/gaussian_dots_conv.png`: Blurred image with noise
- `demo/gaussian_dots_ring_deconv.png`: Ring deconvolution result
- `demo/gaussian_dots_rl_deconv.png`: Richardson-Lucy result

## Advanced Configuration

### GPU Acceleration Checking

```bash
python cuda_gpu_check.py
```

## File Structure

```bash
  meta_LSFM/
  ├── README.md                          # This file
  ├── requirements.txt                   # Python dependencies
  ├── setup-pyenv.sh                     # Automated setup
  ├── Makefile                           # Git workflow
  ├── generate_psf.py                    # Generate test PSFs
  ├── demo_simulation.py                 # Full workflow
  ├── cuda_gpu_check.py                  # GPU diagnostics
  ├── image_processing/                  # Main package
  │   ├── __init__.py                   # Public API
  │   ├── blur.py                       # Forward models
  │   ├── deblur.py                     # Reconstruction
  │   ├── calibrate.py                  # Calibration & PSF
  │   ├── utils.py                      # Utility functions
  │   └── _src/                         # Internal
  │       ├── psf_model.py              # Physical PSF
  │       ├── polar_transform.py        # Rotational Fourier
  │       ├── util.py                   # Low-level utilities
  │       ├── gibson_lanni.py           # Fresnel diffraction
  │       ├── opt.py                    # Optimization
  │       └── __init__.py
  └── demo/                             # Example outputs
      └── (generated images go here)
```

## Key Results

**Figure 4: Comparison of conventional and ring deconvolution**

![Deconvolution Results](images/fig4_comparison.png)

_Corresponding to Fig. 4 in the main manuscript._

- **(a)** From left to right: the raw simulated image (Raw), the image reconstructed using conventional deconvolution (Conv. deconv), and the image reconstructed using ring deconvolution (Ring deconv).
- **(b)** Comparison of the line profiles across the region of interest.
- **(c)** Absolute error maps showing the difference between the noise-free ground truth and each respective reconstruction.

## License

The software is released under the MIT License. See [LICENSE](LICENSE)
for the full license text and copyright notices.

## Acknowledgments

Parts of the ring convolution and deconvolution code were adapted from
[RDMPy](https://github.com/apsk14/rdmpy) for the simulation and reconstruction
workflows used in this study.

RDMPy's polar transform and Gibson–Lanni implementations were adapted from
[polarTransform](https://github.com/addisonElliott/polarTransform) and
[MicroscPSF-Py](https://github.com/MicroscPSF/MicroscPSF-Py), respectively.

Original method: Kohli et al., _Nature Methods_ **22**, 1311–1320 (2025).
[DOI: 10.1038/s41592-025-02684-5](https://doi.org/10.1038/s41592-025-02684-5).
