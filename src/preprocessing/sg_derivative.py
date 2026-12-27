import numpy as np
from scipy.signal import savgol_filter

# Savitzky–Golay already performs local polynomial fitting, 
# which smooths the signal while calculating its first derivative


def sg_derivative(cube, wavelengths, window_length=11, polyorder=2, deriv=1):
    """
    Apply Savitzky-Golay derivative filter to each individual spectrum.

    Parameters
    ----------
    cube : np.ndarray
        Spectral data with wavelength bands in the first dimension.
    wavelengths : np.ndarray
        Wavelength values.
    window_length : int
        Length of the filter window (i.e., the number of coefficients). Must be a positive odd integer.
    polyorder : int
        Order of the polynomial used to fit the samples. Must be less than `window_length`.
    deriv : int
        Order of the derivative to compute (0 means no derivative).

    Returns
    -------
    derivative_spectra : np.ndarray
        Spectra after applying the Savitzky-Golay derivative filter.
    """
    
    spacing = np.mean(np.diff(wavelengths))

    # org_shape = cube.shape
    # cube = cube.reshape(org_shape[0], -1)  # shape:  (204, 16896)
    
    # Wavelength bands are the first dimension of the cube.
    derivative_cube = savgol_filter(
        cube, 
        window_length=window_length, 
        polyorder=polyorder, 
        delta=spacing,
        deriv=deriv, 
        axis=0)

    # derivative_cube = derivative_cube.reshape(org_shape)

    return derivative_cube