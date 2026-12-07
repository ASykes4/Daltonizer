"""
Image Daltonization
Adam Sykes
September 22, 2026
Version 1.3
This program is designed to convert images into colourblind-friendly colours.
The original matrix transformations are based on: 
    https://mkweb.bcgsc.ca/colorblind/resources.mhtml 
    https://github.com/joergdietrich/daltonize 
    https://ixora.io/projects/colorblindness/color-blindness-simulation-research/

This program supports Protanopia, Deuteranopia, and Tritanopia.

To run this program, call 'gui.py' from the command line, or simply run the file. The program will prompt the user for the colour vision deficiency to correct
for, as well as the file path to the folder of images it needs to work on and the correction strength. 
"""
# from types import SimpleNamespace
# import threading
# import os
import numpy as np
import sys
from PIL import Image
from collections.abc import Callable
from scipy.signal import correlate2d


# RGB -> LMS transformation. 
LMS_TRANSFORM = np.array([[0.31399022, 0.15537241, 0.01775239],
                          [0.63951294, 0.75789446, 0.10944209],
                          [0.04649755, 0.08670142, 0.87256922]],
                           dtype=np.float32) 

# LMS -> RGB transformation. Precomputed inverse of above
RGB_TRANSFORM = np.array([[5.47221206, -1.1252419, 0.02980165],
                          [-4.6419601, 2.29317094, -0.19318073],
                          [0.16963708, -0.1678952, 1.16364789]],
                           dtype=np.float32)

FIXED_DICHROMAT_P = np.array([[0.1124, 0.1124, 0.0040],
                              [0.8876, 0.8876, -0.0040],
                              [0.0000, 0.0000, 1.0000]], 
                               dtype=np.float32)

FIXED_DICHROMAT_D = np.array([[0.2928, 0.2928, -0.0223],
                              [0.7072, 0.7072, 0.0223],
                              [0.0000, 0.0000, 1.0000]], 
                               dtype=np.float32)



# Create the CVD simulation, compensation, and colour space transformation matrices
# Input: cvd_type - String, first letter should match either p, d, or t
# Input: cvd_severity - int, % indicating how much cvd simulation to apply
# Input: corr_strength - int, % indicating how much colour correction to apply
# Output: tuple containing 2 numpy ndarrays, in the order of cvd simulation, compensator transform
def get_transformation_matrices(cvd_type, cvd_severity, corr_strength): 
    """ 
    Construct the CVD simulation and compensation matrices.  

    Args:
            cvd_type: String, first letter should match either p, d, or t
            cvd_severity: int, % indicating how much cvd simulation to apply
            corr_strength: int, % indicating how much colour correction to apply
    
        Returns:
            tuple containing 2 3x3 ndarrays in the order of cvd simulation, compensator transform
    """ 
    strength = float(corr_strength) 
    severity = float(cvd_severity)

    # Matrices for simulating the various colour vision deficiencies. 
    # These are applied in LMS colour space. 

    # Matrix used to redistribute the lost colour information. 
    cvd = cvd_type.strip().lower() 
    if cvd.startswith("p"): 
        simulation = np.array([[calc_correct(1.0, 100.0 - severity), 0.0, 0.0], 
                               [calc_correct(1.05118294, severity), 1.0, 0.0], 
                               [calc_correct(-0.05116099, severity), 0.0, 1.0]], 
                                dtype=np.float32)
        
        compensatorArray = np.array([[calc_correct(1.0, 100.0 - strength), 
                                      calc_correct(0.7, strength), 
                                      calc_correct(0.7, strength)],
                                     [0.0, 1.0, 0.0], 
                                     [0.0, 0.0, 1.0]], 
                                      dtype=np.float32)
    elif cvd.startswith("d"): 
        simulation = np.array([[1.0, calc_correct(0.9513092, severity), 0.0], 
                               [0.0, calc_correct(1.0, 100.0 - severity), 0.0], 
                               [0.0, calc_correct(0.04866992, severity), 1.0]], 
                                dtype=np.float32)
        
        compensatorArray = np.array([[1.0, 0.0, 0.0],
                                     [calc_correct(0.7, strength), 
                                      calc_correct(1.0, 100.0 - strength), 
                                      calc_correct(0.7, strength)], 
                                     [0.0, 0.0, 1.0]], 
                                      dtype=np.float32)
    elif cvd.startswith("t"): 
        simulation = np.array([[1.0, 0.0, calc_correct(-0.86744736, severity)], 
                               [0.0, 1.0, calc_correct(1.86727089, severity)], 
                               [0.0, 0.0, calc_correct(1.0, 100.0 - severity)]], 
                                dtype=np.float32)
        
        compensatorArray = np.array([[1.0, 0.0, 0.0],
                                     [0.0, 1.0, 0.0], 
                                     [calc_correct(0.7, strength), 
                                      calc_correct(0.7, strength), 
                                      calc_correct(1.0, 100.0 - strength)]], 
                                      dtype=np.float32)

    else: 
        raise ValueError("Colour vision deficiency must be one of Protanopia, Deuteranopia, or Tritanopia.") 

    return (simulation, compensatorArray)

# Apply the Error Diffusion algorithm
# Takes the difference between normal and simulated CVD, then "rotates" the difference
# Input: image - A PIL Image in RGB or RGBA format
# Input: cvd_type - String, with first letter matching one of p, d, or t
# Input: severity - int, simulation strength from 0 - 100
# Input: strength - int, correction strength from 0 - 100
# Output: PIL Image object
def error_diffusion(image: Image.Image, cvd_type: str, severity: int | float, strength: int | float): 
    """
    Correct an image for a specified colour-vision deficiency.

    Args:
        image: Source image to transform.
        cvd_type: Colour-vision deficiency to compensate for.
        strength: Correction strength from 0 to 100.

    Returns:
        The colour-corrected image.
    """ 
    if image.mode != "RGBA": 
        image = image.convert("RGBA") 

    # Convert PIL image to NumPy. 
    # 
    # Shape: 
    #   height x width x 4 
    # 
    # The first three channels are RGB and the fourth is alpha. 
    pixels = np.asarray(image) 
    rgb = pixels[:, :, :3] 
    alpha = pixels[:, :, 3] 

    (simulationTransform, compensatorArray) = get_transformation_matrices(cvd_type, severity, strength)

    linearRGB = linearize(rgb) 
    lms = linearRGB @ LMS_TRANSFORM
    simulatedLMS = lms @ simulationTransform 
    difference = lms - simulatedLMS
    compensation = difference @ compensatorArray
    compensation *= (strength/100.0)
    correctedLMS = lms + compensation
    correctedRGB = correctedLMS @ RGB_TRANSFORM
    correctedRGB = delinearize(correctedRGB)

    output = np.empty_like(pixels) 
    output[:, :, :3] = correctedRGB 
    output[:, :, 3] = alpha 

    return Image.fromarray(output, mode="RGBA")


# Apply the Naive Daltonizer algorithm
# Takes the difference between normal and simulated CVD, then adds the difference back
# Input: image - A PIL Image in RGB or RGBA format
# Input: cvd_type - String, with first letter matching one of p, d, or t
# Input: severity - int, simulation strength from 0 - 100
# Input: strength - int, correction strength from 0 - 100
# Output: PIL Image object
def naive_error_boost(image: Image.Image, cvd_type: str, severity: int | float, strength: int | float): 
    """
    Correct an image for a specified colour-vision deficiency.

    Args:
        image: Source image to transform.
        cvd_type: Colour-vision deficiency to compensate for.
        strength: Correction strength from 0 to 100.

    Returns:
        The colour-corrected image.
    """ 
    if image.mode != "RGBA": 
        image = image.convert("RGBA") 

    # Convert PIL image to NumPy. 
    # 
    # Shape: 
    #   height x width x 4 
    # 
    # The first three channels are RGB and the fourth is alpha. 
    pixels = np.asarray(image) 
    rgb = pixels[:, :, :3] 
    alpha = pixels[:, :, 3] 

    (simulationTransform, _) = get_transformation_matrices(cvd_type, severity, strength)

    linearRGB = linearize(rgb) 
    lms = linearRGB @ LMS_TRANSFORM
    simulatedLMS = lms @ simulationTransform 
    difference = lms - simulatedLMS
    # compensation = difference @ compensatorArray
    compensation = difference * (strength/100.0)
    correctedLMS = lms + compensation
    correctedRGB = correctedLMS @ RGB_TRANSFORM
    correctedRGB = delinearize(correctedRGB)

    output = np.empty_like(pixels) 
    output[:, :, :3] = correctedRGB 
    output[:, :, 3] = alpha 

    return Image.fromarray(output, mode="RGBA")

# Simulate the selected colour-vision deficiency
# Input: image - Image.Image, PIL image in RGB or RGBA format
# Input: cvd_type - str, colour-vision deficiency to simulate
# Input: severity - int | float, deficiency severity, from 0 - 100
# Output: Image.Image, simulated image in RGBA format
def simulate_cvd(image: Image.Image, cvd_type: str, severity: int | float) -> Image.Image:
    """
    Simulate a selected colour-vision deficiency.

    Args:
        image: PIL image to transform.
        cvd_type: Colour-vision deficiency to simulate.
        severity: Percentage of the deficiency to simulate.

    Returns:
        A new RGBA PIL image containing the simulated colours.
    """
    if image.mode != "RGBA":
        image = image.convert("RGBA")

    pixels = np.asarray(image)
    rgb = pixels[:, :, :3]
    alpha = pixels[:, :, 3]

    simulationTransform, _ = (get_transformation_matrices(cvd_type, severity, severity))

    linearRGB = linearize(rgb)
    lms = linearRGB @ LMS_TRANSFORM
    simulatedLMS = lms @ simulationTransform
    simulatedRGB = simulatedLMS @ RGB_TRANSFORM
    simulatedRGB = delinearize(simulatedRGB)

    output = np.empty_like(pixels)
    output[:, :, :3] = simulatedRGB
    output[:, :, 3] = alpha

    return Image.fromarray(output, mode="RGBA")


# Convert an sRGB image from uint8 [0, 255] to linear RGB [0, 1] with gamma correction
# Input: image - numpy array
# Output: numpy array of same shape as input, with values linearized between 0 - 1
def linearize(image): 
    """ 
    Convert an sRGB image from uint8 [0, 255] to linear RGB [0, 1], with gamma correction 

    Args:
        image: PIL image/numpy ndarray to transform.
    
    Returns:
        numpy array of same shape as input, with values linearized between 0 - 1
    """ 

    value = image.astype(np.float32) / 255.0 
    return np.where(value <= 0.04045, 
                    value / 12.92, 
                    ((value + 0.055) / 1.055) ** 2.4)

# Delinearize RGB values from 0-1 into 0-255, with gamma correction
# Input: image - numpy array 
# Output: numpy array of same shape as input, with values delinearized to between 0 - 255
def delinearize(image):
    """ 
    Convert linear RGB [0, 1] to sRGB uint8 [0, 255], with gamma correction
    Values outside the valid RGB range are clipped before and after conversion. 

    Args:
        image: numpy ndarray to transform.
    
    Returns:
        numpy array of same shape as input, with values delinearized between 0 - 255
    """ 

    value = np.clip(image, 0.0, 1.0) 
    #value = normalize_array(image)
    value = np.where(value <= 0.0031308, 
                     value * 12.92, 
                     1.055 * (value ** (1.0 / 2.4)) - 0.055)
    
    return np.clip(np.round(value * 255.0), 0, 255).astype(np.uint8)

# Wrapper for linear interpolation to change the processing strength based on user input value
# Input: number - an arbitrary number that can cast to float, acts as '100%'
# Input: strength - a percentage that can cast to float, acts as % of number
# Output: float that is strength% of number
def calc_correct(number, strength):
    """ 
    Interpolate a value from 0 at 0% strength to `number` at 100%. 
    Single number wrapper around numpy.interp()

    Args:
        number: an arbitrary number that can cast to float, acts as '100%'
        strength: a percentage that can cast to float, acts as % of number
    
    Returns:
        float that is strength% of number
    """
    return np.interp(strength, [0, 100], [0, number])


# Normalize array values to the range [0, 1].
# Input: array - np.ndarray, array of numeric values to normalize
# Output: np.ndarray, normalized array with values between 0 and 1
# def normalize_array(array: np.ndarray) -> np.ndarray:
#     """
#     Scale array values to the range [0, 1].

#     Args:
#         array: np.ndarray, array of numeric values to normalize
    
#     Returns:
#         np.ndarray, normalized array with values between 0 and 1
    
#     """
#     min_value = np.min(array)
#     max_value = np.max(array)

#     if max_value == min_value:
#         return np.zeros_like(array, dtype=np.float32)

#     return (array - min_value) / (max_value - min_value)



# Calculate weight differences for horizontal and vertical pixel pairs.
# Input: image - np.ndarray, linear RGB image data
# Input: simulation - np.ndarray, 3x3 CVD simulation matrix
# Input: average_weight - float, assumed mean neighboring-pixel weight
# Input: horizontal_guide - np.ndarray, horizontal root-selection guide
# Input: vertical_guide - np.ndarray, vertical root-selection guide
# Output: tuple[np.ndarray, np.ndarray], horizontal and vertical differences
def calculate_achromatic_differences(
    image: np.ndarray,
    simulation: np.ndarray,
    average_weight: float,
    horizontal_guide: np.ndarray,
    vertical_guide: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate desired weight differences in both image directions.

    Args:
        image: Linear RGB image data.
        simulation: CVD simulation matrix.
        average_weight: Assumed mean neighboring-pixel weight.
        horizontal_guide: Horizontal root-selection guide.
        vertical_guide: Vertical root-selection guide.

    Returns:
        Horizontal and vertical desired weight differences.
    """
    horizontal_difference = calculate_weight_differences(
        image,
        simulation,
        average_weight,
        horizontal_guide
    )

    vertical_difference = calculate_weight_differences(
        np.transpose(image, (1, 0, 2)),
        simulation,
        average_weight,
        vertical_guide.T
    ).T

    return horizontal_difference, vertical_difference


# Solve the quadratic weight-difference equation for neighboring pixels.
# Input: image - np.ndarray, linear RGB image data
# Input: simulation - np.ndarray, 3x3 CVD simulation matrix
# Input: average_weight - float, assumed mean weight between neighboring pixels
# Input: guide - np.ndarray, sign used to select between quadratic roots
# Output: np.ndarray, desired weight differences between neighboring pixels
def calculate_weight_differences(
    image: np.ndarray,
    simulation: np.ndarray,
    average_weight: float,
    guide: np.ndarray
) -> np.ndarray:
    """
    Calculate desired weight differences for neighboring pixels.

    Args:
        image: Linear RGB image data.
        simulation: CVD simulation matrix.
        average_weight: Assumed average weight between neighboring pixels.
        guide: Guiding differences used to select quadratic roots.

    Returns:
        Desired weight differences for each neighboring pixel pair.
    """

    deltas = image[:, 1:] - image[:, :-1]
    means = (image[:, 1:] + image[:, :-1]) * 0.5

    transformed_deltas = deltas @ simulation.T
    transformed_means = means @ simulation.T

    a = np.sum(transformed_means * transformed_means, axis=2)
    b = 2.0 * average_weight * np.sum(
        transformed_means * transformed_deltas,
        axis=2
    )
    c = (
        average_weight ** 2
        * np.sum(transformed_deltas * transformed_deltas, axis=2)
        - np.sum(deltas * deltas, axis=2)
    )

    discriminant = np.maximum(b * b - 4.0 * a * c, 0.0)
    square_root = np.sqrt(discriminant)
    denominator = np.maximum(2.0 * a, 1e-12)

    root_low = (-b - square_root) / denominator
    root_high = (-b + square_root) / denominator

    return np.where(guide >= 0.0, root_high, root_low)


# Calculate the integral-image sign guide used by the weight solver.
# Input: image - np.ndarray, linear RGB image data
# Output: tuple[np.ndarray, np.ndarray], horizontal and vertical guide differences
def calculate_guiding_differences(
    image: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate horizontal and vertical guiding differences.

    Args:
        image: Linear RGB image data.

    Returns:
        Horizontal and vertical sign guides for neighboring pixels.
    """
    luminance = np.sum(image, axis=2)
    integral = np.cumsum(np.cumsum(luminance, axis=0), axis=1)

    horizontal = integral[:, 1:] - integral[:, :-1]
    vertical = integral[1:, :] - integral[:-1, :]

    return horizontal, vertical


# Optimize the pixel weight map while reusing intermediate arrays.
# Input: horizontal_difference - np.ndarray, desired horizontal weight differences
# Input: vertical_difference - np.ndarray, desired vertical weight differences
# Input: iterations - int, number of Adam optimization iterations
# Input: learning_rate - float, Adam learning rate
# Input: epsilon - float, objective regularization value
# Output: np.ndarray, optimized pixel weight map
def optimize_weight_map(
    horizontal_difference: np.ndarray,
    vertical_difference: np.ndarray,
    iterations: int = 1000,
    learning_rate: float = 0.0001,
    epsilon: float = 0.015
) -> np.ndarray:
    """
    Optimize the pixel weight map using the Eq. 15 objective.

    Args:
        horizontal_difference: Desired horizontal weight differences.
        vertical_difference: Desired vertical weight differences.
        iterations: Number of Adam optimization iterations.
        learning_rate: Adam learning rate.
        epsilon: Regularization value from the published objective.

    Returns:
        Optimized pixel weight map.
    """
    horizontal_difference = np.asarray(horizontal_difference, dtype=np.float32)
    vertical_difference = np.asarray(vertical_difference, dtype=np.float32)

    height = horizontal_difference.shape[0]
    width = vertical_difference.shape[1]

    weights = np.ones((height, width), dtype=np.float32)
    first_moment = np.zeros_like(weights)
    second_moment = np.zeros_like(weights)

    # Precompute the objective's constant scaling factors.
    horizontal_scale = np.reciprocal(
        horizontal_difference * horizontal_difference + epsilon * epsilon
    )
    vertical_scale = np.reciprocal(
        vertical_difference * vertical_difference + epsilon * epsilon
    )

    # Allocate reusable buffers outside the optimization loop.
    horizontal_residual = np.empty_like(horizontal_difference)
    vertical_residual = np.empty_like(vertical_difference)
    gradient = np.empty_like(weights)
    scratch_1 = np.empty_like(weights)
    scratch_2 = np.empty_like(weights)

    beta_1 = 0.9
    beta_2 = 0.999
    adam_epsilon = 1e-8

    for iteration in range(1, iterations + 1):
        # Calculate residuals without allocating new arrays.
        np.subtract(weights[:, 1:], weights[:, :-1], out=horizontal_residual)
        horizontal_residual -= horizontal_difference

        np.subtract(weights[1:, :], weights[:-1, :], out=vertical_residual)
        vertical_residual -= vertical_difference

        # Apply the objective's constant scaling factors in place.
        horizontal_residual *= horizontal_scale
        horizontal_residual *= 2.0
        vertical_residual *= vertical_scale
        vertical_residual *= 2.0

        # Accumulate the gradient from horizontal and vertical pairs.
        gradient.fill(0.0)
        gradient[:, :-1] -= horizontal_residual
        gradient[:, 1:] += horizontal_residual
        gradient[:-1, :] -= vertical_residual
        gradient[1:, :] += vertical_residual

        # Update Adam's first moment.
        first_moment *= beta_1
        np.multiply(gradient, 1.0 - beta_1, out=scratch_1)
        first_moment += scratch_1

        # Update Adam's second moment.
        second_moment *= beta_2
        np.multiply(gradient, gradient, out=scratch_1)
        scratch_1 *= 1.0 - beta_2
        second_moment += scratch_1

        # Apply bias correction and update the weights.
        first_correction = 1.0 - beta_1 ** iteration
        second_correction = 1.0 - beta_2 ** iteration

        np.divide(first_moment, first_correction, out=scratch_2)
        np.divide(second_moment, second_correction, out=scratch_1)
        np.sqrt(scratch_1, out=scratch_1)
        scratch_1 += adam_epsilon

        np.divide(scratch_2, scratch_1, out=scratch_2)
        scratch_2 *= learning_rate
        weights -= scratch_2

    return weights


# Apply 98th-percentile tone mapping to an RGB image.
# Input: image - np.ndarray, linear RGB image data
# Output: np.ndarray, tone-mapped RGB image data
def achromatic_tone_map(image: np.ndarray) -> np.ndarray:
    """
    Tone-map the weighted image using its 98th percentile.

    Args:
        image: Linear RGB image data.

    Returns:
        Tone-mapped RGB image data in the range 0 to 1.
    """
    image = np.maximum(image, 0.0)

    upper = np.quantile(image, 0.98)

    if upper <= 1e-12:
        return np.zeros_like(image)

    return np.clip(image / upper, 0.0, 1.0)


# Apply NumPy-only achromatic contrast daltonization.
# Input: image - Image.Image, source image to correct
# Input: cvd_type - str, CVD type to correct
# Input: strength - int, correction strength from 0 to 100
# Input: iterations - int, number of Adam optimization iterations
# Output: Image.Image, corrected RGBA image
def achromatic_daltonize(
    image: Image.Image,
    cvd_type: str,
    strength: int = 100,
    iterations: int = 1000
) -> Image.Image:
    """
    Apply achromatic contrast-preserving daltonization.

    Args:
        image: Source image to correct.
        cvd_type: Colour-vision deficiency type.
        strength: Correction strength from 0 to 100.
        iterations: Number of Adam optimization iterations.

    Returns:
        Corrected RGBA image.

    Raises:
        ValueError: If the CVD type is unsupported by the method.
    """
    if cvd_type not in {"Protanopia", "Deuteranopia"}:
        raise ValueError(
            "Achromatic daltonization only supports Protanopia and Deuteranopia."
        )
    
    strength = max(0, min(100, int(strength)))

    image = image.convert("RGBA")
    rgba = np.asarray(image, dtype=np.uint8)
    rgb = rgba[:, :, :3]
    alpha = rgba[:, :, 3]

    if strength == 0:
        return image.copy()

    linear_rgb = linearize(rgb)
    if cvd_type.startswith("p"):
        simulation = FIXED_DICHROMAT_P
    else:
        simulation = FIXED_DICHROMAT_D

    horizontal_guide, vertical_guide = calculate_guiding_differences(
        linear_rgb
    )

    horizontal_difference, vertical_difference = (
        calculate_achromatic_differences(
            linear_rgb,
            simulation,
            0.8,
            horizontal_guide,
            vertical_guide
        )
    )

    weights = optimize_weight_map(
        horizontal_difference,
        vertical_difference,
        iterations
    )

    corrected_rgb = linear_rgb * weights[..., np.newaxis]
    corrected_rgb = achromatic_tone_map(corrected_rgb)
    corrected_rgb = delinearize(corrected_rgb)

    corrected_rgba = np.dstack((corrected_rgb, alpha))
    corrected = Image.fromarray(corrected_rgba, "RGBA")

    return Image.blend(image, corrected, strength / 100.0)


# Return an orthonormal basis for the lost colour information.
# Input: image - np.ndarray, original RGB image with values in [0, 1].
# Input: simulated - np.ndarray, simulated RGB image with values in [0, 1].
# Output: tuple[np.ndarray, np.ndarray, np.ndarray], lightness, difference, and chroma directions.
def calculate_anisotropic_directions(
    image: np.ndarray,
    simulated: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate the colour directions used for anisotropic daltonization."""
    lightness = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    lightness /= np.linalg.norm(lightness)

    differences = (image - simulated).reshape(-1, 3)
    covariance = differences.T @ differences
    _, eigenvectors = np.linalg.eigh(covariance)

    difference = eigenvectors[:, -1]
    difference -= np.dot(difference, lightness) * lightness
    difference_norm = np.linalg.norm(difference)

    if difference_norm < 1e-8:
        difference = np.cross(lightness, [1.0, 0.0, 0.0])
        difference_norm = np.linalg.norm(difference)

        if difference_norm < 1e-8:
            difference = np.cross(lightness, [0.0, 1.0, 0.0])
            difference_norm = np.linalg.norm(difference)

    difference /= difference_norm

    chroma = np.cross(difference, lightness)
    chroma /= np.linalg.norm(chroma)

    return lightness, difference, chroma


# Return finite-difference filters for calculating spatial gradients.
# Input: None.
# Output: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], forward and backward x/y filters.
def get_anisotropic_difference_filters() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create forward and backward finite-difference filters."""
    forward_x = np.array([
        [0, 0, 0],
        [0, -1, 1],
        [0, 0, 0]
    ], dtype=np.float32)

    forward_y = np.array([
        [0, 1, 0],
        [0, -1, 0],
        [0, 0, 0]
    ], dtype=np.float32)

    backward_x = np.array([
        [0, 0, 0],
        [-1, 1, 0],
        [0, 0, 0]
    ], dtype=np.float32)

    backward_y = np.array([
        [0, 0, 0],
        [0, 1, 0],
        [0, -1, 0]
    ], dtype=np.float32)

    return forward_x, forward_y, backward_x, backward_y


# Calculate the anisotropic diffusion tensor from image structure.
# Input: image - np.ndarray, RGB image with values in [0, 1].
# Input: filter_x - np.ndarray, horizontal gradient filter.
# Input: filter_y - np.ndarray, vertical gradient filter.
# Input: kappa - float, parameter controlling diffusion across image gradients.
# Output: tuple[np.ndarray, np.ndarray, np.ndarray], horizontal, vertical, and cross diffusion components.
def calculate_anisotropic_diffusion_tensor(
    image: np.ndarray,
    filter_x: np.ndarray,
    filter_y: np.ndarray,
    kappa: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate a spatially varying anisotropic diffusion tensor."""
    gradient_x = np.stack([
        correlate2d(image[..., channel], filter_x, mode="same", boundary="symm")
        for channel in range(3)
    ], axis=-1)

    gradient_y = np.stack([
        correlate2d(image[..., channel], filter_y, mode="same", boundary="symm")
        for channel in range(3)
    ], axis=-1)

    structure_11 = np.sum(gradient_x**2, axis=-1)
    structure_12 = np.sum(gradient_x * gradient_y, axis=-1)
    structure_22 = np.sum(gradient_y**2, axis=-1)

    discriminant = np.sqrt(
        (structure_11 - structure_22)**2 + 4 * structure_12**2
    )

    eigenvalue_1 = 0.5 * (structure_11 + structure_22 + discriminant)
    eigenvalue_2 = 0.5 * (structure_11 + structure_22 - discriminant)

    angle = 0.5 * np.arctan2(
        2 * structure_12,
        structure_11 - structure_22
    )

    vector_1_x = np.cos(angle)
    vector_1_y = np.sin(angle)
    vector_2_x = -vector_1_y
    vector_2_y = vector_1_x

    diffusion_1 = 1 / (1 + kappa * eigenvalue_1**2)
    diffusion_2 = 1 / (1 + kappa * eigenvalue_2**2)

    diffusion_11 = (
        diffusion_1 * vector_1_x**2
        + diffusion_2 * vector_2_x**2
    )

    diffusion_22 = (
        diffusion_1 * vector_1_y**2
        + diffusion_2 * vector_2_y**2
    )

    diffusion_12 = (
        diffusion_1 * vector_1_x * vector_1_y
        + diffusion_2 * vector_2_x * vector_2_y
    )

    return diffusion_11, diffusion_22, diffusion_12


# Calculate the gradient field for the corrected image.
# Input: image - np.ndarray, original RGB image with values in [0, 1].
# Input: difference - np.ndarray, direction of lost colour information.
# Input: chroma - np.ndarray, direction of increased chromatic visibility.
# Input: filter_x - np.ndarray, horizontal gradient filter.
# Input: filter_y - np.ndarray, vertical gradient filter.
# Output: tuple[np.ndarray, np.ndarray], modified horizontal and vertical gradients.
def calculate_anisotropic_gradient(
    image: np.ndarray,
    difference: np.ndarray,
    chroma: np.ndarray,
    filter_x: np.ndarray,
    filter_y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Modify image gradients to emphasize lost colour information."""
    gradient_x = np.stack([
        correlate2d(image[..., channel], filter_x, mode="same", boundary="symm")
        for channel in range(3)
    ], axis=-1)

    gradient_y = np.stack([
        correlate2d(image[..., channel], filter_y, mode="same", boundary="symm")
        for channel in range(3)
    ], axis=-1)

    projection_x = np.sum(gradient_x * difference, axis=-1, keepdims=True)
    projection_y = np.sum(gradient_y * difference, axis=-1, keepdims=True)

    modified_x = gradient_x + projection_x * chroma
    modified_y = gradient_y + projection_y * chroma

    return modified_x, modified_y

# Adapt the existing simulator to the NumPy callback interface.
# Input: rgb_array - np.ndarray, RGB image with values in [0, 1].
# Input: cvd_type - str, selected colour-vision deficiency.
# Input: severity - int, simulation severity from 0 to 100.
# Output: np.ndarray, simulated RGB image with values in [0, 1].
def simulate_cvd_array(
    rgb_array: np.ndarray,
    cvd_type: str,
    severity: int
) -> np.ndarray:
    """Convert an RGB array for use with the existing CVD simulator."""
    pil_image = Image.fromarray(
        np.round(np.clip(rgb_array, 0.0, 1.0) * 255).astype(np.uint8),
        mode="RGB"
    )

    simulated_image = simulate_cvd(pil_image, cvd_type, severity)

    return np.asarray(simulated_image.convert("RGB"), dtype=np.float32) / 255.0


# Apply anisotropic daltonization to an image.
# Input: image - Image.Image, source image to correct.
# Input: simulation_function - Callable[[np.ndarray], np.ndarray], CVD simulator operating on RGB arrays in [0, 1].
# Input: correction_strength - float, correction strength from 0 to 100.
# Input: iterations - int, number of diffusion iterations.
# Input: kappa - float, anisotropic diffusion parameter.
# Input: progress_callback - Callable[[float], None] | None, optional progress reporter.
# Output: Image.Image, corrected image with the original alpha channel preserved.
def anisotropic_daltonize(
    image: Image.Image,
    simulation_function: Callable[[np.ndarray], np.ndarray],
    correction_strength: float = 100.0,
    iterations: int = 501,
    kappa: float = 1e4,
    progress_callback: Callable[[float], None] | None = None
) -> Image.Image:
    """Correct colour-vision deficiencies using anisotropic gradient diffusion."""
    if not 0 <= correction_strength <= 100:
        raise ValueError("Correction strength must be between 0 and 100.")

    if iterations < 1:
        raise ValueError("Iterations must be at least 1.")

    if kappa < 0:
        raise ValueError("Kappa must be non-negative.")

    original_mode = image.mode
    rgba_image = image.convert("RGBA")
    image_array = np.asarray(rgba_image, dtype=np.float32) / 255.0
    original_rgb = image_array[..., :3]
    alpha = image_array[..., 3]

    if correction_strength == 0:
        if progress_callback is not None:
            progress_callback(1.0)
        return rgba_image if original_mode == "RGBA" else rgba_image.convert(original_mode)

    simulated_rgb = np.asarray(
        simulation_function(original_rgb.copy()),
        dtype=np.float32
    )

    if simulated_rgb.shape != original_rgb.shape:
        raise ValueError("The simulation function must return an RGB array of the same shape.")

    simulated_rgb = np.clip(simulated_rgb, 0.0, 1.0)

    _, difference, chroma = calculate_anisotropic_directions(
        original_rgb,
        simulated_rgb
    )

    # Build the initial estimate using the paper's colour-space projection.
    projection = np.sum(original_rgb * difference, axis=-1, keepdims=True)
    initial_estimate = np.clip(original_rgb + projection * chroma, 0.0, 1.0)

    filter_x, filter_y, backward_x, backward_y = (
        get_anisotropic_difference_filters()
    )

    diffusion_11, diffusion_22, diffusion_12 = (
        calculate_anisotropic_diffusion_tensor(
            original_rgb,
            filter_x,
            filter_y,
            kappa
        )
    )

    modified_x, modified_y = calculate_anisotropic_gradient(
        original_rgb,
        difference,
        chroma,
        filter_x,
        filter_y
    )

    corrected = initial_estimate.copy()
    progress_interval = max(1, iterations // 100)
    time_step = 0.24

    for iteration in range(iterations):
        gradient_x = np.stack([
            correlate2d(corrected[..., channel], filter_x, mode="same", boundary="symm")
            for channel in range(3)
        ], axis=-1)

        gradient_y = np.stack([
            correlate2d(corrected[..., channel], filter_y, mode="same", boundary="symm")
            for channel in range(3)
        ], axis=-1)

        residual_x = gradient_x - modified_x
        residual_y = gradient_y - modified_y

        flux_x = (
            diffusion_11[..., None] * residual_x
            + diffusion_12[..., None] * residual_y
        )

        flux_y = (
            diffusion_12[..., None] * residual_x
            + diffusion_22[..., None] * residual_y
        )

        divergence = np.stack([
            correlate2d(flux_x[..., channel], backward_x, mode="same", boundary="symm")
            + correlate2d(flux_y[..., channel], backward_y, mode="same", boundary="symm")
            for channel in range(3)
        ], axis=-1)

        corrected = np.clip(corrected + time_step * divergence, 0.0, 1.0)

        if progress_callback is not None and (
            (iteration + 1) % progress_interval == 0
            or iteration == iterations - 1
        ):
            progress_callback((iteration + 1) / iterations)

    strength = correction_strength / 100.0
    output_rgb = np.clip(
        original_rgb * (1.0 - strength) + corrected * strength,
        0.0,
        1.0
    )

    output_rgba = np.dstack((output_rgb, alpha))
    output_image = Image.fromarray(
        np.round(output_rgba * 255).astype(np.uint8),
        mode="RGBA"
    )

    if original_mode == "RGBA":
        return output_image

    if original_mode == "RGB":
        return output_image.convert("RGB")

    return output_image

# Wrapper function for the thread to handle the progress bar
# Input: counter - SimpleNamespace, counting how many units of work done as n
# Input length - integer, the total amount of work to be done
# Output: None
# def progress(counter, length): 
#     """ 
#     Wrapper for the progress display thread. 
#     """ 

#     while counter.n < length: 
#         prog_bar(counter.n, length) 

#     prog_bar(length, length) 
#     print()

# Display a progress bar on the command line composed of # and spaces
# Input: current_val - integer, amount of work done
# Input: end_val - integer, total amount of work to do
# Input; bar_length - integer, how long the progress bar should be, in characters
# Output: None
# def prog_bar(current_val, end_val, bar_length=20): 
#     """ 
#     Display a progress bar on the command line. 
#     """ 
#     if end_val == 0: 
#         percent = 1.0 
#     else: 
#         percent = float(current_val) / end_val 

#     hashes = "#" * int(round(percent * bar_length)) 
#     spaces = " " * (bar_length - len(hashes)) 

#     sys.stdout.write("\rPercent: [{0}] {1}% | {2}/{3} |".format( hashes + spaces, int(round(percent * 100)), current_val, end_val)) 
#     sys.stdout.flush()


# def main(): 
#     """ 
#     Main command-line entry point. 
#     """ 
#     cvdType = input("Protanopia, Deuteranopia, or Tritanopia? ") 
#     picPath = input("Path to pictures: ") 
#     strength = input("Strength of colour compensation (0-100, 100 = Full Strength): ")

#     try: 
#         strength = float(strength) 
#     except ValueError: 
#         print("Strength must be a number from 0 to 100.") 
#         return 
    
#     strength = max(0.0, min(100.0, strength)) 

#     pictureList = get_pictures(picPath) 
#     if not pictureList: 
#         print("No PNG files were found.") 
#         return 
    
#     picCounter = SimpleNamespace() 
#     picCounter.n = 0 

#     # Distribute image files across several worker threads. 
#     threadCount = max(1, (len(pictureList) + 19) // 20) 
#     threadCount = min(threadCount, len(pictureList)) 
#     dividedList = np.array_split( pictureList, threadCount)

#     threads = [] 
#     for fileList in dividedList: 
#         thread = threading.Thread(target=imageProcess, args=(cvdType, fileList.tolist(), picCounter, strength)) 
#         threads.append(thread) 
#         thread.start() 

#     prog = threading.Thread(target=progress, args=(picCounter, len(pictureList)), daemon=True) 
#     prog.start() 

#     for thread in threads: 
#         thread.join() 
#         prog.join()

# Process the images given by picList according to the colourblindness given by blindType
# Input: blindType - String, first letter matching one of p, d, or t
# Input: picList - list of Strings, where the strings are directory paths to a png image
# Input: picCounter - SimpleNamespace, to keep track of overall progress
# Input: sigStrength - int, the % of correction to apply
# Output: None, images are edited in-place
# def imageProcess(blindType, picList, picCounter, sigStrength): 
#     """ 
#     Process a list of PNG images. 
#     Each image is processed as a complete NumPy array. 
#     """ 

#     for imagePath in picList: 
#         try: 
#             with Image.open(imagePath) as source: 
#                 im = source.convert("RGBA") 
#                 corrected = daltonize_image(im, blindType, sigStrength) 

#                 corrected.save(imagePath) 

#         except Exception as exc: 
#             print( f"\nError processing '{imagePath}': {exc}", file=sys.stderr) 

#         finally: picCounter.n += 1

# Recursively search a given directory for PNG files
# Input: dirname - String representation of the folder path that contains the files
# Output: list of Strings, each one a full directory path to a PNG image
# def get_pictures(dirName): 
#     """ 
#     Recursively find PNG files in dirName. 
#     """ 

#     allFiles = [] 
#     for root, _, files in os.walk(dirName): 
#         for filename in files: 
#             if filename.lower().endswith(".png"): 
#                 allFiles.append(os.path.join(root, filename))

#     return allFiles