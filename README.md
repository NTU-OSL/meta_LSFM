# All-metalens miniature light-sheet microscopy for volumetric fluorescence imaging

A Python library for simulating and reconstructing spatially-varying blur in light-sheet fluorescence meta-microscopy using rotationally-symmetric optical aberrations. This package provides tools for PSF modeling, image convolution with spatially-varying PSFs, and image deconvolution using ring-based and conventional algorithms. This work is primarily adapted from **“Ring deconvolution microscopy: exploiting symmetry for efficient spatially varying aberration correction”** by Dr. Amit Kohli et al. at UC Berkeley [1].

## Overview

Light-sheet fluorescence microscopy (LSFM) is a powerful imaging technique that uses a thin sheet of light to excite a sample. To achieve a more compact form factor and demonstrate imaging capabilities, this framework integrates meta-optical elements that are integrated into both the illumination and detection arms. However, such imaging systems inevitably exhibit spatially varying point spread functions (PSFs) due to complex optical aberrations.

This library models these aberrations using **Seidel coefficients** and provides a comprehensive computational pipeline to correct them. Key features include:

- **PSF Generation**: Compute rotationally-symmetric PSFs from optical aberration parameters.
- **Forward Model**: Simulate spatially-varying blur through efficient ring convolution.
- **Image Reconstruction**: Recover high-quality images using spatially-varying ring deconvolution (rd-recon) or conventional Richardson-Lucy deconvolution (rl-recon).
- **Calibration**: Extract precise Seidel coefficients from experimental calibration images.

## Installation

### The used setting

- Python 3.12.6
- Pyenv
- CUDA 12.x (optional, for GPU acceleration)

### Quick Setup (Ubuntu/Debian)

1. **Clone the repository**

   ```bash
   git clone meta_LSFM
   cd meta_LSFM
   ```

2. **Automatic setup with pyenv** (includes system dependencies), but you can also use **Conda** or other tools to construct your system

   ```bash
   ./setup-pyenv.sh
   ```

3. **Manual setup with pip**

   ```bash
   # Create virtual environment
   python3 -m venv .venv
   source .venv/bin/activate

   # Install dependencies
   pip install -r requirements.txt
   ```

### Dependencies

Key dependencies (see `requirements.txt` for full list):

- **torch** (with CUDA support): Core tensor operations and GPU acceleration
- **numpy**, **scipy**: Numerical computing
- **matplotlib**: Visualization
- **kornia**: Computer vision operations
- **scikit-image**: Image processing
- **Pillow**: Image I/O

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

## Key Modules

### `image_processing/blur.py`

Implements forward models for spatially-varying blur:

- `ring_convolve(obj, psf_data, patch_size=0, device)`: Ring convolution in Rotational Fourier Transform (RoFT) domain
  - Fast, memory-efficient convolution with rotationally-symmetric PSF stacks
  - Simulates blur at multiple radii simultaneously
  - Supports patched processing for large images

- `ring_convolve_full()`: Direct ring convolution (reference implementation)
- `sheet_convolve()`: 3D convolution for light-sheet defocus variations
- `convolve()`: Standard 2D FFT-based convolution

### `image_processing/deblur.py`

Image reconstruction algorithms:

- `ring_deconvolve(blurred, psf_data, iters, device)`: Spatially-varying deconvolution
  - Uses ring convolution in iterative algorithm
  - Preserves rotationally-symmetric structure
  - More accurate when PSF is rotationally symmetric

- `deconvolve(blurred, psf_data, iters, device)`: Richardson-Lucy algorithm
  - Standard iterative deconvolution for shift-invariant PSF
  - Works with any PSF, but assumes same blur everywhere

### `image_processing/calibrate.py`

Calibration and PSF generation:

- `get_rdm_psfs(seidel_coeffs, dim, model, device)`: Generate PSF stack
  - `model="lri"`: Rotationally-invariant (fast, for simulation)
  - `model="lsi"`: Shift-invariant (for standard deconvolution)
  - Returns PSFs in Rotational Fourier Transform domain for efficiency

- `calibrate_rdm(calibration_img, dim, device)`: Extract Seidel coefficients
  - Requires a measured calibration image with known point sources
  - Optimizes aberration parameters via gradient descent
  - Returns 6 Seidel coefficients

- `calibrate_sdm()`: Shift-dependent model calibration (experimental)

### `image_processing/_src/psf_model.py`

Physical PSF modeling using Seidel aberrations:

- Fresnel diffraction propagation (Gibson-Lanni model)
- Zernike polynomial aberration representation
- Efficient vectorized PSF computation
- Polar/Rotational Fourier Transform support

### `image_processing/_src/util.py`

Utility functions:

- `shift_torch()`: Sub-pixel image shift via grid sampling (differentiable)
- `crop_pad()`: Image cropping/padding
- `center_crop()`: Center-aligned crop
- `normalize()`: Min-max normalization
- Visualization and debugging utilities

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

![Deconvolution Results](images/fig3_comparison.png)

_Corresponding to Fig. 4 in the main manuscript._

- **(a)** From left to right: the raw simulated image (Raw), the image reconstructed using conventional deconvolution (Conv. deconv), and the image reconstructed using ring deconvolution (Ring deconv).
- **(b)** Comparison of the line profiles across the region of interest.
- **(c)** Absolute error maps showing the difference between the noise-free ground truth and each respective reconstruction.

## License

This project is licensed under the **MIT License**

**Third-Party Code:**
Portions of the codebase related to ring convolution and deconvolution are adapted from the `rdmpy` repository, which is also licensed under the MIT License (Copyright (c) 2022 Amit Kohli).

## Acknowledgments

This project builds upon excellent theoretical foundations and open-source implementations in the field of computational imaging. We would like to express our gratitude to the authors of Ring Deconvolution Microscopy for making their work publicly available:

**1. Journal Article**

- **Reference:** Amit Kohli, et al. (2025). "Ring deconvolution microscopy: exploiting symmetry for efficient spatially varying aberration correction". _Nature Methods_. [https://doi.org/10.1038/s41592-025-02684-5](https://doi.org/10.1038/s41592-025-02684-5)
- **License:** This article is licensed under a [Creative Commons Attribution 4.0 International License (CC BY 4.0)](http://creativecommons.org/licenses/by/4.0/).
- **Modifications:** The original mathematical frameworks were studied and specifically adapted to integrate with the metasurface phase profiles and spatially-varying aberration models used in our LSFM system.

**2. GitHub Repository**

- **Source:** The core logical implementation was inspired by and adapted from the official Python repository: [apsk14/rdmpy](https://github.com/apsk14/rdmpy) by [@apsk14](https://github.com/apsk14).
- **Modifications:** The original Python codebase was ported and modified to seamlessly integrate with our meta-optical forward models and data processing pipelines.
