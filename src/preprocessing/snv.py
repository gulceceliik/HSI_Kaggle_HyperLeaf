

import numpy as np

# SNV is applied independently to each pixel spectrum

def apply_snv(cube):
    """
    Apply Standard Normal Variate (SNV) to each individual spectrum.

    Parameters
    ----------
    cube : np.ndarray
        Spectral data with wavelength bands in the first dimension.

    Returns
    -------
    normalized_spectra : np.ndarray
        SNV-normalized data with the same shape as the input cube.
    """
    spectra = np.moveaxis(cube, 0, -1).reshape(-1, cube.shape[0])
    mean = np.mean(spectra, axis=1, keepdims=True)
    std = np.std(spectra, axis=1, keepdims=True)

    # Avoid division by zero for constant spectra
    std = np.where(std == 0, 1, std)

    normalized_spectra = (spectra - mean) / std
    normalized_cube = normalized_spectra.reshape(cube.shape[1:] + (cube.shape[0],))

    return np.moveaxis(normalized_cube, -1, 0)