# %% Load the required functions and GPU/CPU
import torch
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import image_processing


def save_image_with_colormap(data, filepath, cmap="hot"):
    """
    Save image using matplotlib colormap.
    
    Parameters
    ----------
    data : np.ndarray
        Image data (should be in range [0, 1])
    filepath : str
        Path to save the image
    cmap : str
        Colormap name (default: "hot")
    """
    # Ensure data is in [0, 1]
    data = np.clip(data, 0, 1)
    
    # Apply colormap
    colormap = plt.get_cmap(cmap)
    colored_data = colormap(data)
    
    # Convert to RGB (remove alpha channel if present)
    rgb_data = (colored_data[:, :, :3] * 255).astype(np.uint8)
    
    # Save using PIL
    Image.fromarray(rgb_data).save(filepath)


# Decide whether you want to use cuda or CPU
if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

# %% Parameters setting
DIM = 512  # dimension of input image and PSF
PSF_PATH = ""  # You can input the Seidel coefficients by left this empty, or input the path to your calibration image

if str(PSF_PATH).strip() == "":
    seidel_coeffs = torch.tensor(
        [[1.3332], [0.8416], [0.8249], [0.8340], [0.3000], [0.0000]]
    ).to(device)
else:
    calibration_img = image_processing.read_calibration_img(PSF_PATH)
    seidel_coeffs = image_processing.calibrate_rdm(
        calibration_img, dim=DIM, device=device, show_psfs=True, get_psfs=False
    )
    del calibration_img, PSF_PATH

# %% Obtain the PSF data
psf_data = image_processing.get_rdm_psfs(
    seidel_coeffs, dim=512, model="lri", device=device
)

# %% Here is a image that simulate Gaussian point (without any noise)
measurement = plt.imread("demo/gaussian_dots.png")
measurement = image_processing.center_crop(measurement, [DIM, DIM])
measurement_normalized = measurement / measurement.max()
save_image_with_colormap(measurement_normalized, "./demo/gaussian_dots_input.png")

# Now we blur it (and add some noise)
# You can also replace it with your own measured image.
blurred = image_processing.ring_convolve(measurement, psf_data, device=device).cpu()
blurred_noisy = blurred + np.random.normal(0, 1e-3, (DIM, DIM))
blurred_noisy = blurred_noisy / blurred_noisy.max()
saved_blurred_noise = blurred_noisy.detach().cpu().numpy()
saved_blurred_noise = np.clip(
    saved_blurred_noise, 0, 1.0
)  # The reason to add clip function is to avoid the negative value after adding noise.

save_image_with_colormap(saved_blurred_noise, "./demo/gaussian_dots_conv.png")
del measurement
# %% Run the ring deconvolution reconstruction (rd_recon)

rd_recon = image_processing.ring_deconvolve(
    blurred_noisy, psf_data, iters=150, device=device, process=False
)

rd_recon = rd_recon / rd_recon.max()
saved_rd_recon = rd_recon.detach().cpu().numpy()

save_image_with_colormap(saved_rd_recon, "./demo/gaussian_dots_ring_deconv.png")

# %% Run the conventional deconvolution (Richardson-Lucy) reconstruction (rl_recon)
# You can also replace the psf_data with the PSF image you measured.
psf_data = image_processing.get_rdm_psfs(
    seidel_coeffs, dim=512, model="lsi", device=device
)

rl_recon = image_processing.deconvolve(
    blurred_noisy, psf_data, iters=150, device=device, process=False
)

rl_recon = rl_recon / rl_recon.max()
saved_rl_recon = rl_recon.detach().cpu().numpy()

save_image_with_colormap(saved_rl_recon, "./demo/gaussian_dots_rl_deconv.png")
