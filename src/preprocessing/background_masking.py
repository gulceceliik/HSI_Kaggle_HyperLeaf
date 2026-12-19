import numpy as np

def background_masking(cube,  band_index, threshold=0.3):
    """
    Apply background masking to the spectral data.

    Parameters
    ----------
    cube : np.ndarray
        Spectral data. The last dimension represents wavelength bands.

    Returns
    -------
    masked_cube : np.ndarray
        Spectral data after applying background masking.
    """
    
    if not 0 <= band_index < cube.shape[0]:
        raise ValueError("Invalid band_index.")
    
    selected_band = cube[band_index, ...]   
    
    mask = selected_band > threshold

    # mask.shape == (48, 352)
    # masked_cube.shape == (204, number_of_foreground_pixels)
    
    # Extract spectra from all bands for fruit pixels
    masked_cube = cube.reshape(cube.shape[0], -1)[:, mask.ravel()] # same as .flattten() but it avoids a copy
    
    return mask, masked_cube