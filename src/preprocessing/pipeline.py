from .trim_wavelength import trim_wavelengths
from .snv import apply_snv
from .sg_derivative import sg_derivative 
from .background_masking import background_masking

def pipeline_preprocess(cube, wavelengths, band_index, threshold):
    
    cube = background_masking(cube, band_index, threshold)
    
    cube, wavelengths = trim_wavelengths(cube, wavelengths)
    
    cube = apply_snv(cube)
    
    cube, wavelengths = sg_derivative(cube, wavelengths)
    
    return cube, wavelengths