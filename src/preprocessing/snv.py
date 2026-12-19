

import numpy as np

# SNV is applied independently to each pixel spectrum

def apply_snv(cube):
    """
    Apply Standard Normal Variate (SNV) to each individual spectrum.

    Parameters
    ----------
    spectra : np.ndarray
        Spectral data. The last dimension represents wavelength bands.

    Returns
    -------
    normalized_spectra : np.ndarray
        SNV-normalized spectra.
    """
    org_shape = cube.shape
    cube = cube.reshape(-1, org_shape[0])  # shape:  (16896, 204)
    mean = np.mean(cube, axis=1, keepdims=True)
    std = np.std(cube, axis=1, keepdims=True)

    # Avoid division by zero for constant spectra
    std = np.where(std == 0, 1, std)

    normalized_spectra = (cube - mean) / std

    return normalized_spectra