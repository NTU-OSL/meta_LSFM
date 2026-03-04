"""Implementation of PSF calibration"""

import numpy as np
import torch
import torch.fft as fft
import matplotlib as mpl
from skimage.feature import corner_peaks
from skimage.morphology import erosion, disk
import torch.nn.functional as F
import gc
from ._src import opt, psf_model


mpl.rcParams["figure.dpi"] = 300


def calibrate_rdm(
    calib_img,
    dim,
    model="lri",
    sys_center=None,
    get_psfs=True,
    num_seidel=4,
    patch_size=0,
    higher_order=False,
    fit_params={},
    sys_params={},
    show_psfs=False,
    downsample=1,
    verbose=True,
    device=torch.device("cpu"),
):
    """Fit image of randomly scattered point sources to Seidel coefficients and return PSF data if specified.

    This function takes a calibration image of randomly scattered point sources and fits it to a Seidel aberration coefficients.
    It returns the Seidel coefficients and optionally the center PSF (if using the LSI or gaussian model) or PSF ROFTs (if using the LRI model).
    The PSF ROFTs can be plugged directly into ring deconvolution. If the coefficients are already known use `rdmpy.calibrate.get_rdm_psfs`
    to get the PSF data. If PSFs at every radius are already known, they can be converted to ROFTs using `rdmpy.calibrate.psf_to_ROFT`.

    Parameters
    ----------
    calib_img : np.ndarray
        Calibration image, ideally an image of sparse, randomly-placed point sources. Can be any size (M, N) but will be cropped
        to (dim, dim) and centered to the center of the image by default or sys_center if specified.

    dim : int
        Desired sidelength of each PSF image. Note that it enforces square images.

    model : str
        Either 'lsi', 'lri', or 'gaussian' for the type of PSF model to use. Using 'lsi' or 'gaussian'
        returns a single PSF at the center of the image, while 'lri' returns a stack PSF RoFTs.
        Use 'lri' with ring deconvolution, and 'lsi' or 'gaussian' with standard deconvolution.

    sys_center : tuple
        Center of the optical system. If not specified, the center of the calibration image will be used.

    get_psfs : bool
        Whether to return the PSFs or just the seidel coefficients. Should be False if PSFs are not needed in order
        to save time and memory.

    num_seidel : int
        Number of Seidel coefficients to fit. Default is 4 (excludes distortion and defocus by default as they are less common)

    patch_size : int
        Size of the isoplanatic annuli. If 0, no patching will be done. If > 0, the PSFs will be computed in patches.

    fit_params : dict
        Parameters for the seidel fitting procedure.

    sys_params : dict
        Parameters for the optical system.

    show_psfs : bool
        Whether to show the PSFs estimated by the Seidel fit.


    downsample : int
        Factor by which to downsample the PSFs after fitting. Useful for fitting to higher resolution PSFs but then using
        lower resolution PSFs for deconvolution.

    verbose : bool
        Whether to print out progress.

    device : torch.device
        Device to run the calibration on.

    Returns
    -------
    seidel_coeffs : torch.Tensor
        Seidel coefficients of the optical system. Will be (6,1).

    psf_data : torch.Tensor
        Only returns if `get_psfs` is True. PSFs of the optical system. If `model` is 'lsi',
        this is a single PSF (dim, dim). If `model` is 'lri', this is a stack of PSF RoFTs (dim, 4*dim, dim).

    Notes
    -----
    PSF generation using the LRI model can be slow. Use a GPU if possible, especially for larger images, i.e., greaer than (256,256).
    """

    # default parameters which describe the optical system.
    def_sys_params = {
        "samples": dim,
        "L": 0,
        "lamb": 0.605e-6,
        "NA": 0.5,
    }
    radius_over_z = np.tan(np.arcsin(def_sys_params["NA"]))
    def_sys_params["L"] = ((dim) * (def_sys_params["lamb"])) / (4 * (radius_over_z))

    def_sys_params.update(sys_params)

    if sys_center is not None:
        fit_params["sys_center"] = sys_center

    # parameters which are used for the seidel fitting procedure
    def_fit_params = {
        "sys_center": [
            calib_img.shape[0] // 2,
            calib_img.shape[1] // 2,
        ],  # center of the system
        "centered_psf": False,  # whether there is a PSF that is centered in the calibration image
        "min_distance": 30,  # minimum distance between fitted PSFs
        "threshold": 0.2,  # threshold for detecting PSFs
        "disk": 2,  # disk size for detecting PSFs (make smaller if PSFs are very small (only a few pixels))
        "num_seidel": num_seidel,  # number of seidel coefficients to fit, up to 6
        "init": "zeros",  # initialization scheme for the seidel coefficients
        "seidel_init": None,  # direct initialization for the seidel coefficients
        "iters": 200,  # number of iterations for the fitting procedure
        "lr": 1e-2,  # learning rate for the fitting procedure
        "reg": 0,  # regularization for the fitting procedure
        "plot_loss": False,  # whether to plot the loss during the fitting procedure
        "get_inter_seidels": False,  # whether to return intermediate seidel coefficients
    }

    def_fit_params.update(fit_params)

    # seperating out individual PSFs from the calibration image
    psf_locations, calib_img = get_calib_info(calib_img, dim, def_fit_params)

    if model == "gaussian":
        # get psf location closest to the center
        center = (dim // 2, dim // 2)
        center_psf = calib_img.copy()
        # set to zero everything outside a center crop of size buffer
        buffer = 10
        center_psf[0 : center[0] - buffer, :] = 0
        center_psf[center[0] + buffer :, :] = 0
        center_psf[:, 0 : center[1] - buffer] = 0
        center_psf[:, center[1] + buffer :] = 0
        center_psf = center_psf / np.sum(center_psf)
        # fit the gaussian PSF
        var, center_psf = opt.fit_gaussian(
            center_psf,
            def_sys_params,
            def_fit_params,
            show_psfs=True,
            verbose=True,
            device=device,
        )
        if downsample < 1:
            center_psf = psf_model.make_gaussian(
                [var, var], int(dim // downsample), def_sys_params["L"], device=device
            )

        return center_psf / center_psf.sum()

    # seidel fitting

    if verbose:
        print("fitting seidel coefficients...")
    coeffs = opt.estimate_coeffs(
        torch.tensor(calib_img, device=device),
        psf_list=psf_locations,
        sys_params=def_sys_params,
        fit_params=def_fit_params,
        higher_order=higher_order,
        show_psfs=show_psfs,
        device=device,
    )
    get_inter_seidels = def_fit_params["get_inter_seidels"]
    if get_inter_seidels:
        seidel_coeffs = coeffs[-1]
    else:
        seidel_coeffs = coeffs
    if verbose:
        print("Fitted seidel coefficients: " + str(seidel_coeffs.abs().detach().cpu()))

    if get_psfs:
        psf_data = get_rdm_psfs(
            seidel_coeffs,
            dim,
            model,
            patch_size=patch_size,
            sys_params=def_sys_params,
            downsample=downsample,
            verbose=verbose,
            device=device,
        )
        return seidel_coeffs.abs(), psf_data

    else:
        if get_inter_seidels:
            seidel_coeffs = coeffs

    return seidel_coeffs.abs()


def get_rdm_psfs(
    seidel_coeffs,
    dim,
    model,
    patch_size=0,
    sys_params={},
    downsample=1,
    higher_order=None,
    verbose=True,
    device=torch.device("cpu"),
):
    """Return PSF ROFTs for a given set of Seidel coefficients.

    This function takes a set of Seidel coefficients and returns the PSF ROFTs for the optical system. There is one
    PSF ROFT for each radius in the image. The PSF ROFTs can be used directly in ring deconvolution.

    Parameters
    ----------
    seidel_coeffs : torch.Tensor
        Seidel coefficients of the optical system. Should be (6,1) with coefficients: sphere, coma, astigmatism, field curvature, distortion, defocus.

    dim : int
        Desired sidelength of each PSF image. Note that it enforces square images.

    model : str
        Either 'lsi' or 'lri' for the type of PSF model to use. LSI model will return a single PSF at the center of the image,
        while LRI model will return a stack of PSF RoFTs.

    patch_size : int
        Size of the isoplanatic annuli. If 0, no patching will be done. If > 0, the PSFs will be computed in patches.

    sys_params : dict
        Parameters for the optical system.

    downsample : int
        Factor by which to downsample the PSFs after fitting. Useful for saving memory.

    higher_order : bool
        Whether to include higher order aberrations in the PSF computation. If True, will include an additional 8 coefficients.

    verbose : bool
        Whether to print out progress.

    device : torch.device

    Returns
    -------
    psf_data : torch.Tensor
        PSFs of the optical system. If `model` is 'lsi', this is a single PSF.
        If `model` is 'lri', this is a stack of PSF RoFTs.

    """

    # default parameters which describe the optical system.
    def_sys_params = {
        "samples": dim,
        "L": 0,
        "lamb": 0.605e-6,
        "NA": 0.5,
    }
    radius_over_z = np.tan(np.arcsin(def_sys_params["NA"]))
    def_sys_params["L"] = ((dim) * (def_sys_params["lamb"])) / (4 * (radius_over_z))
    def_sys_params.update(sys_params)

    patch_based = patch_size > 0 and patch_size <= dim // abs(downsample)

    if not torch.is_tensor(seidel_coeffs):
        seidel_coeffs = torch.tensor(seidel_coeffs).to(device)

    if model == "lsi":
        point_list = [(0, 0)]  # just the center PSF
    elif model == "lri":
        rs = np.linspace(
            0, (dim / 2), int(dim // abs(downsample)), endpoint=False, retstep=False
        )

        if patch_based:
            rs = rs[::patch_size]

        point_list = [(r, -r) for r in rs]  # radial line of PSFs
    else:
        raise (NotImplementedError)

    if verbose:
        print("rendering PSFs...")

    if model == "lri":
        buffer = 2
    else:
        buffer = 0

    psf_data = psf_model.compute_rdm_psfs(
        seidel_coeffs,
        point_list,
        sys_params=def_sys_params,
        polar=(model == "lri" and not patch_based),
        stack=True,
        buffer=buffer,
        shift=not patch_based,
        downsample=downsample,
        higher_order=higher_order,
        verbose=verbose,
        device=device,
    )

    # prep the PSFs for outputing to the user
    if model == "lsi":
        psf_data = psf_data[0].to(device)
    if model == "lri":
        # here compute the RoFT of each PSF in-place (torch.rfft is memory inefficient)

        if patch_based:
            pad = dim // 2
            psf_data = F.pad(psf_data, (0, pad, 0, pad))
            for i in range(psf_data.shape[0]):
                temp_rft = fft.rfft2(psf_data[i, :, 0:-buffer])
                psf_data[i, :, 0 : psf_data.shape[-1] // 2] = torch.real(temp_rft)
                psf_data[i, :, psf_data.shape[-1] // 2 :] = torch.imag(temp_rft)
        else:
            for i in range(psf_data.shape[0]):
                temp_rft = fft.rfft(psf_data[i, 0:-2, :], dim=0)
                psf_data[i, 0 : psf_data.shape[1] // 2, :] = torch.real(temp_rft)
                psf_data[i, psf_data.shape[1] // 2 :, :] = torch.imag(temp_rft)

            del temp_rft
        gc.collect()

    return psf_data


def get_calib_info(calib_image, dim, fit_params):
    """
    Localizes PSFs in calibration image.

    Parameters
    ----------
    calib_image : np.ndarray
        Calibration image.

    dim : tuple
        Dimension of desired PSFs. Should be square (N,N).

    fit_params : dict
        Dictionary of parameters for calibration.

    Returns
    -------
    coord_list : list
        List of coordinates of PSFs in calibration image (xy) format.

    calib_image : np.ndarray
        Cropped calibration image.

    """

    psf = calib_image.copy()
    psf[psf < 0] = 0
    psf[psf < np.quantile(psf, 0.9)] = 0
    if fit_params["disk"] <= 0:
        # Here is to find the local max -> the position of PSF (point)
        raw_coord = corner_peaks(
            psf,
            min_distance=fit_params["min_distance"],
            indices=True,
            threshold_rel=fit_params["threshold"],
        )
    else:
        raw_coord = corner_peaks(
            erosion(psf, disk(fit_params["disk"])),
            min_distance=fit_params["min_distance"],
            indices=True,
            threshold_rel=fit_params["threshold"],
        )
    distances = np.sqrt(np.sum(np.square(raw_coord - fit_params["sys_center"]), axis=1))
    if fit_params["centered_psf"]:
        center = raw_coord[np.argmin(distances), :]
        print(center)
    else:
        center = fit_params["sys_center"].copy()
    if dim // 2 > center[0]:
        PAD = dim // 2 - center[0]
        calib_image = np.pad(calib_image, ((PAD, 0), (0, 0)))
        center[0] += PAD
    if dim // 2 > center[1]:
        PAD = dim // 2 - center[1]
        calib_image = np.pad(calib_image, ((0, 0), (PAD, 0)))
        center[1] += PAD
    if dim // 2 + center[0] > calib_image.shape[0]:
        PAD = dim // 2 + center[0] - calib_image.shape[0]
        calib_image = np.pad(calib_image, ((0, PAD), (0, 0)))
        center[0] -= PAD
    if dim // 2 + center[1] > calib_image.shape[1]:
        PAD = dim // 2 + center[1] - calib_image.shape[1]
        calib_image = np.pad(calib_image, ((0, 0), (0, PAD)))
        center[1] -= PAD

    calib_image = calib_image[
        center[0] - dim // 2 : center[0] + dim // 2,
        center[1] - dim // 2 : center[1] + dim // 2,
    ]

    coord_list = []
    for i in range(raw_coord.shape[0]):
        if (
            np.abs(raw_coord[i, 1] - center[1]) < dim // 2
            and np.abs(center[0] - raw_coord[i, 0]) < dim // 2
        ):
            coord_list += [(raw_coord[i, 1] - center[1], center[0] - raw_coord[i, 0])]

    calib_image[calib_image < 0] = 0
    calib_image[calib_image < np.quantile(calib_image, 0.9)] = 0
    calib_image = (calib_image / calib_image.sum()) * len(coord_list)

    return coord_list, calib_image
