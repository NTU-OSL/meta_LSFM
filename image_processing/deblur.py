import pathlib
import torch
from ._src import opt, util

dirname = str(pathlib.Path(__file__).parent.absolute())


def ring_deconvolve(
    image,
    psf_roft,
    patch_size=0,
    iters=150,
    lr=5e-2,
    tv_reg=1e-10,
    l2_reg=1e-10,
    l1_reg=0,
    opt_params={},
    warm_start=None,
    process=True,
    hot_pixel=False,
    verbose=True,
    device=torch.device("cpu"),
):

    if len(psf_roft.shape) != 3:
        raise ValueError("Ring deconvolution needs a radial stack of PSF RoFTs")

    if patch_size < 0 or patch_size > image.shape[0]:
        raise AssertionError(
            f"Patch size {patch_size} must be between 0 and {image.shape[0]}"
        )

    # default optimization parameters
    def_opt_params = {
        "iters": iters,  # number of iterations to run the optimization
        "optimizer": "adam",  # which optimizer to use for the iterative optimization
        "lr": lr,  # learning rate of the optimizer
        "init": "measurement",  # initialization of the reconstruction before optimization
        "patch_size": patch_size,  # size of the patches to use for ring convolution
        "crop": 0,  # How much to crop out when considering the optimization loss
        "tv_reg": tv_reg,  # Total variation regularization parameter
        "l2_reg": l2_reg,  # L2 norm regularization parameter
        "l1_reg": l1_reg,  # L1 norm regularization parameter
        "plot_loss": False,  # Whether to plot the per-iteration loss during optimization
        "upper_projection": False,  # If true, projects the image to [0,1] to prevent hot pixels from lowering contrast
    }
    def_opt_params.update(opt_params)

    if process:
        image = util.process(image, dim=image.shape[-2:], hot_pix=hot_pixel) * 0.9

    if not torch.is_tensor(image):
        image = torch.tensor(image)
    if image.device is not device:
        image = image.to(device)

    if psf_roft.device is not device:
        psf_roft = psf_roft.to(device)

    if warm_start is not None:
        warm_start = torch.tensor(warm_start)
        if warm_start.device is not device:
            warm_start = warm_start.to(device)

    recon = opt.image_recon(
        image.float(),
        psf_roft,
        model="lri_patch" if patch_size > 0 else "lri",
        opt_params=def_opt_params,
        warm_start=warm_start,
        device=device,
        verbose=verbose,
    )

    return recon


def deconvolve(
    image,
    psf,
    method="iter",
    iters=150,
    lr=7.5e-2,
    tv_reg=1e-9,
    l2_reg=1e-9,
    l1_reg=1e-9,
    balance=3e-4,
    opt_params={},
    process=True,
    hot_pixel=False,
    verbose=True,
    device=torch.device("cpu"),
):
    if len(psf.shape) != 2:
        raise ValueError("Deconvolution needs a single PSF")

    # default optimization parameters
    def_opt_params = {
        "iters": iters,  # number of iterations to run the optimization
        "optimizer": "adam",  # which optimizer to use for the iterative optimization
        "lr": lr,  # learning rate of the optimizer
        "init": "measurement",  # initialization of the reconstruction before optimization
        "crop": 0,  # How much to crop out when considering the optimization loss
        "tv_reg": tv_reg,  # Total variation regularization parameter
        "l2_reg": l2_reg,  # L2 norm regularization parameter
        "l1_reg": l1_reg,  # L1 norm regularization parameter
        "plot_loss": False,  # Whether to plot the per-iteration loss during optimization
        "balance": balance,  # The balance parameter for the wiener filter
        "upper_projection": False,  # If true, projects the image to [0,1] to prevent hot pixels from lowering contrast
    }
    def_opt_params.update(opt_params)

    if process:
        image = util.process(image, dim=image.shape, hot_pix=hot_pixel) * 0.9

    if not torch.is_tensor(image):
        image = torch.tensor(image)
    if image.device is not device:
        image = image.to(device)

    if not torch.is_tensor(psf):
        psf = torch.tensor(psf)
    if psf.device is not device:
        psf = psf.to(device)

    if method == "wiener":
        recon = (
            (
                opt.wiener(
                    (image.float() - 0.5) * 2, psf, balance=def_opt_params["balance"]
                )
            )
            / 2
            + 0.5
        ).cpu()
    elif method == "iter":
        recon = opt.image_recon(
            image.float(),
            psf.float(),
            model="lsi",
            opt_params=def_opt_params,
            verbose=verbose,
            device=device,
        )

    else:
        raise ValueError("Invalid method")

    return recon
