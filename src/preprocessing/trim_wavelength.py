import numpy as np
import scipy 

# cube.shape       # (204, 48, 352) 
# spectral information is in the first dimension (204 bands)
# mask.shape       # (204,)

def trim_wavelengths(cube, wavelengths, lower=640, upper=1050):
    """
    Keep only spectral bands within the specified wavelength range.

    Parameters
    ----------
    spectra : np.ndarray
        Spectral data. The first dimension represents wavelength bands.
    wavelengths : np.ndarray
        Wavelength values corresponding to the spectral bands.
    lower : float
        Lower wavelength boundary in nm.
    upper : float
        Upper wavelength boundary in nm.

    Returns
    -------
    trimmed_spectra : np.ndarray
        Spectral data containing only selected wavelengths.
    trimmed_wavelengths : np.ndarray
        Selected wavelength values.
    """

    mask = (wavelengths >= lower) & (wavelengths <= upper)

    trimmed_spectra = cube[mask, ...] # ... means presereve all other dims unchanged 
    # cube[mask, :, :] would also work, but ... is more general and works for any number of dimensions
    trimmed_wavelengths = wavelengths[mask]

    return trimmed_spectra, trimmed_wavelengths

