import numpy as np

def background_masking(cube, threshold=0.3, min_fraction=0.5):
    """
    Mask background pixels while preserving the cube's shape.

    Parameters
    ----------
    cube : np.ndarray
        Spectral data with shape (bands, height, width).
    threshold : float
        Pixels above this value are kept as foreground.
    min_fraction : float
        Minimum fraction of foreground pixels required.

    Returns
    -------
    mask : np.ndarray
        Boolean foreground mask with shape (height, width).
    masked_cube : np.ndarray
        Spectral data with background pixels set to zero, retaining the input shape.
    """
    
    # cube: (bands, height, width)
    band_votes = cube > threshold

    # mask has shape (height, width)
    mask = band_votes.mean(axis=0) >= min_fraction # averages across bands 
    # each pixel gets a fraction: how many bands voted foreground 

    # mask[None, ...] adds a leading size-1 axis, making it (1, H, W)
    masked_cube = np.where(mask[None, ...], cube, 0)
    # np.where(condition, value_if_true, value_if_false)

    return mask, masked_cube