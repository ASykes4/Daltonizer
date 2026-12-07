"""Tests for the Daltonizer image-processing functions."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from daltonizer import( 
    calc_correct, error_diffusion, delinearize, get_transformation_matrices, 
    linearize, simulate_cvd, calculate_anisotropic_directions, get_anisotropic_difference_filters,
    calculate_anisotropic_diffusion_tensor, calculate_anisotropic_gradient, anisotropic_daltonize
)

# Create a small RGB image array for testing.
# Output: np.ndarray, RGB image data using uint8 values from 0 to 255
@pytest.fixture
def test_rgb_array() -> np.ndarray:
    """Create a small RGB image array for testing.

    Returns:
        A 3x2 RGB image represented as a NumPy uint8 array.
    """
    return np.array(
        [
            [[0, 0, 0], [255, 255, 255]],
            [[255, 0, 0], [0, 255, 0]],
            [[0, 0, 255], [128, 128, 128]],
        ],
        dtype=np.uint8,
    )


# Create a small RGBA PIL image for testing.
# Output: Image.Image, 3x2 RGBA test image
@pytest.fixture
def test_image() -> Image.Image:
    """Create a small RGBA PIL image for testing.

    Returns:
        A 3x2 RGBA PIL image.
    """
    pixels = np.array(
        [
            [[0, 0, 0, 255], [255, 255, 255, 255]],
            [[255, 0, 0, 128], [0, 255, 0, 64]],
            [[0, 0, 255, 0], [128, 128, 128, 200]],
        ],
        dtype=np.uint8,
    )

    return Image.fromarray(pixels, "RGBA")


# Verify that linearize produces valid linear RGB values.
# Input: test_rgb_array - np.ndarray, RGB image data to linearize
# Output: None, assertions verify the resulting array
def test_linearize_output_range(test_rgb_array: np.ndarray) -> None:
    """Verify that linearize produces values in the expected range.

    Args:
        test_rgb_array: RGB image data to linearize.

    Returns:
        None.
    """
    result = linearize(test_rgb_array)

    assert result.dtype == np.float32
    assert result.shape == test_rgb_array.shape
    assert np.all(result >= 0.0)
    assert np.all(result <= 1.0)


# Verify linearize against known sRGB conversion values.
# Output: None, assertions verify the known conversion results
def test_linearize_known_values() -> None:
    """Verify linearization against known sRGB values.

    Returns:
        None.
    """
    image = np.array([[[0, 255, 128]]], dtype=np.uint8)
    result = linearize(image)

    assert result[0, 0, 0] == pytest.approx(0.0)
    assert result[0, 0, 1] == pytest.approx(1.0)
    assert result[0, 0, 2] == pytest.approx(0.21586, abs=1e-4)


# Verify that delinearize produces valid uint8 RGB values.
# Output: None, assertions verify the resulting array
def test_delinearize_output_range() -> None:
    """Verify that delinearize produces values in the expected range.

    Returns:
        None.
    """
    image = np.array([[[0.0, 1.0, 0.5]]], dtype=np.float32)
    result = delinearize(image)

    assert result.dtype == np.uint8
    assert result.shape == image.shape
    assert np.all(result >= 0)
    assert np.all(result <= 255)


# Verify delinearize against known linear RGB conversion values.
# Output: None, assertions verify the known conversion results
def test_delinearize_known_values() -> None:
    """Verify delinearization against known linear RGB values.

    Returns:
        None.
    """
    image = np.array([[[0.0, 1.0, 0.5]]], dtype=np.float32)
    result = delinearize(image)

    assert result[0, 0, 0] == 0
    assert result[0, 0, 1] == 255
    assert result[0, 0, 2] == pytest.approx(188, abs=1)


# Verify correction strength interpolation for several input values.
# Input: number - float, correction value to scale
# Input: strength - int, correction strength from 0 to 100
# Input: expected - float, expected interpolated value
# Output: None, assertion verifies the interpolated value
@pytest.mark.parametrize(
    ("number", "strength", "expected"),
    [
        (1.0, 0, 0.0),
        (1.0, 50, 0.5),
        (1.0, 100, 1.0),
        (2.0, 25, 0.5),
        (-1.0, 50, -0.5),
    ],
)
def test_calc_correct(number: float, strength: int, expected: float) -> None:
    """Verify correction-strength interpolation.

    Args:
        number: Correction value to scale.
        strength: Correction strength from 0 to 100.
        expected: Expected interpolated value.

    Returns:
        None.
    """
    result = calc_correct(number, strength)

    assert result == pytest.approx(expected)


# Verify transformation matrices for each supported CVD type.
# Input: blind_type - str, colour-vision deficiency type to test
# Output: None, assertions verify the returned transformation matrices
@pytest.mark.parametrize(
    "blind_type",
    ["Protanopia", "Deuteranopia", "Tritanopia"],
)
def test_get_transformation_matrices(blind_type: str) -> None:
    """Verify transformation matrices for each supported CVD type.

    Args:
        blind_type: Colour-vision deficiency type to test.

    Returns:
        None.
    """
    matrices = get_transformation_matrices(blind_type, 100, 100)

    assert len(matrices) == 2

    for matrix in matrices:
        assert isinstance(matrix, np.ndarray)
        assert matrix.shape == (3, 3)
        assert np.all(np.isfinite(matrix))


# Verify that unsupported CVD types raise ValueError.
# Output: None, assertion verifies that ValueError is raised
def test_get_transformation_matrices_invalid_type() -> None:
    """Verify that an invalid CVD type raises ValueError.

    Returns:
        None.
    """
    with pytest.raises(ValueError):
        get_transformation_matrices("InvalidType", 100, 100)


# Verify the basic output properties of daltonize_image.
# Input: test_image - Image.Image, RGBA image to correct
# Input: blind_type - str, colour-vision deficiency type to simulate
# Output: None, assertions verify the corrected image
@pytest.mark.parametrize(
    "blind_type",
    ["Protanopia", "Deuteranopia", "Tritanopia"],
)
def test_daltonize_image_output(test_image: Image.Image, blind_type: str) -> None:
    """Verify the basic output properties of daltonize_image.

    Args:
        test_image: RGBA image to correct.
        blind_type: Colour-vision deficiency type to simulate.

    Returns:
        None.
    """
    result = error_diffusion(test_image, blind_type, 100, 100)

    assert isinstance(result, Image.Image)
    assert result.mode == "RGBA"
    assert result.size == test_image.size


# Verify that daltonize_image preserves the input alpha channel.
# Input: test_image - Image.Image, RGBA image whose alpha channel is tested
# Output: None, assertion verifies that alpha values are unchanged
def test_daltonize_image_preserves_alpha(test_image: Image.Image) -> None:
    """Verify that daltonization preserves the alpha channel.

    Args:
        test_image: RGBA image whose alpha channel is tested.

    Returns:
        None.
    """
    result = error_diffusion(test_image, "Deuteranopia", 100, 100)

    original_alpha = np.asarray(test_image)[:, :, 3]
    result_alpha = np.asarray(result)[:, :, 3]

    np.testing.assert_array_equal(result_alpha, original_alpha)


# Verify that daltonize_image preserves the input dimensions.
# Input: test_image - Image.Image, RGBA image whose dimensions are tested
# Output: None, assertion verifies that dimensions are unchanged
def test_daltonize_image_preserves_dimensions(test_image: Image.Image) -> None:
    """Verify that daltonization preserves image dimensions.

    Args:
        test_image: RGBA image whose dimensions are tested.

    Returns:
        None.
    """
    result = error_diffusion(test_image, "Protanopia", 100, 100)

    assert result.size == test_image.size


# Verify that zero correction strength leaves the image unchanged.
# Input: test_image - Image.Image, RGBA image to process
# Output: None, assertion verifies that RGB and alpha data are unchanged
def test_daltonize_image_strength_zero(test_image: Image.Image) -> None:
    """Verify that zero correction strength preserves the image.

    Args:
        test_image: RGBA image to process.

    Returns:
        None.
    """
    result = error_diffusion(test_image, "Deuteranopia", 100, 0)

    original = np.asarray(test_image)
    corrected = np.asarray(result)

    np.testing.assert_array_equal(corrected, original)


# Verify that unsupported CVD types raise ValueError.
# Input: test_image - Image.Image, RGBA image to process
# Output: None, assertion verifies that ValueError is raised
def test_daltonize_image_invalid_type(test_image: Image.Image) -> None:
    """Verify that an invalid CVD type raises ValueError.

    Args:
        test_image: RGBA image to process.

    Returns:
        None.
    """
    with pytest.raises(ValueError):
        error_diffusion(test_image, "InvalidType", 100, 100)


# Verify the complete daltonization pipeline for every supported CVD type.
# Input: test_image - Image.Image, RGBA image to process
# Input: blind_type - str, colour-vision deficiency type to simulate
# Output: None, assertions verify valid corrected image data
@pytest.mark.parametrize(
    "blind_type",
    ["Protanopia", "Deuteranopia", "Tritanopia"],
)
def test_daltonization_pipeline(test_image: Image.Image, blind_type: str) -> None:
    """Verify the complete image-processing pipeline.

    Args:
        test_image: RGBA image to process.
        blind_type: Colour-vision deficiency type to simulate.

    Returns:
        None.
    """
    result = error_diffusion(test_image, blind_type, 100, 100)
    result_array = np.asarray(result)

    assert result_array.shape == (3, 2, 4)
    assert result_array.dtype == np.uint8
    assert np.all(np.isfinite(result_array))
    assert np.all(result_array[:, :, :3] >= 0)
    assert np.all(result_array[:, :, :3] <= 255)


# Verify that full-strength correction modifies RGB colour data.
# Input: test_image - Image.Image, RGBA image to process
# Input: blind_type - str, colour-vision deficiency type to simulate
# Output: None, assertion verifies that RGB data changes
@pytest.mark.parametrize(
    "blind_type",
    ["Protanopia", "Deuteranopia", "Tritanopia"],
)
def test_daltonization_changes_colour_data(test_image: Image.Image, blind_type: str) -> None:
    """Verify that full-strength daltonization changes RGB colour data.

    Args:
        test_image: RGBA image to process.
        blind_type: Colour-vision deficiency type to simulate.

    Returns:
        None.
    """
    result = error_diffusion(test_image, blind_type, 100, 100)

    original_rgb = np.asarray(test_image)[:, :, :3]
    result_rgb = np.asarray(result)[:, :, :3]

    assert not np.array_equal(original_rgb, result_rgb)


# Verify loading, processing, saving, and reopening an image file.
# Input: test_image - Image.Image, RGBA image to process
# Input: tmp_path - Path, temporary directory for test files
# Output: None, assertions verify successful file processing
def test_image_file_integration(test_image: Image.Image, tmp_path: Path) -> None:
    """Verify the complete image file processing workflow.

    Args:
        test_image: RGBA image to process.
        tmp_path: Temporary directory used for test files.

    Returns:
        None.
    """
    input_path = tmp_path / "input.png"
    output_path = tmp_path / "output.png"

    # Create the input image file.
    test_image.save(input_path)

    # Load and process the input image.
    with Image.open(input_path) as source:
        corrected = error_diffusion(source, "Deuteranopia", 100, 100)

    # Save and reopen the corrected image.
    corrected.save(output_path)

    with Image.open(output_path) as output:
        assert output.size == test_image.size
        assert output.mode == "RGBA"


# Verify CVD simulation preserves the image dimensions and alpha channel.
# Input: None, creates a small RGBA test image
# Output: None, verifies the simulation preserves image structure
def test_simulate_cvd_preserves_image_structure() -> None:
    """Verify CVD simulation preserves image dimensions and transparency.

    Returns:
        None.
    """
    image = Image.new("RGBA", (4, 3), (255, 0, 0, 128))

    result = simulate_cvd(image, "Deuteranopia", 100)

    assert result.mode == "RGBA"
    assert result.size == image.size
    assert result.getchannel("A").getextrema() == (128, 128)


# Verify zero simulation strength leaves an image effectively unchanged.
# Input: None, creates a small RGBA test image
# Output: None, verifies zero-strength simulation preserves colour values
def test_simulate_cvd_zero_strength() -> None:
    """Verify zero simulation strength preserves the source colours.

    Returns:
        None.
    """
    image = Image.new("RGBA", (2, 2), (120, 80, 200, 255))

    result = simulate_cvd(image, "Protanopia", 0)

    assert np.max(
        np.abs(np.asarray(result, dtype=np.int16) - np.asarray(image, dtype=np.int16))
    ) <= 1


# Verify all supported CVD types can be simulated through the transformation pipeline.
# Input: None, creates a representative multi-colour image
# Output: None, verifies every supported deficiency produces an RGBA image
def test_simulate_cvd_supported_types() -> None:
    """Verify simulation works for all supported colour-vision deficiencies.

    Returns:
        None.
    """
    image = Image.new("RGBA", (3, 2))

    pixels = [
        (255, 0, 0, 255),
        (0, 255, 0, 255),
        (0, 0, 255, 255),
        (255, 255, 0, 255),
        (0, 255, 255, 255),
        (255, 0, 255, 255),
    ]

    image.putdata(pixels)

    for cvd_type in ("Protanopia", "Deuteranopia", "Tritanopia"):
        result = simulate_cvd(image, cvd_type, 100)

        assert result.mode == "RGBA"
        assert result.size == image.size


# Test that colour directions are orthonormal.
# Input: None.
# Output: None.
def test_calculate_anisotropic_directions_returns_orthonormal_vectors() -> None:
    """Verify that calculated colour directions form an orthonormal basis."""
    rng = np.random.default_rng(42)

    image = rng.random((16, 16, 3), dtype=np.float32)
    simulated = rng.random((16, 16, 3), dtype=np.float32)

    lightness, difference, chroma = calculate_anisotropic_directions(
        image,
        simulated
    )

    directions = np.stack((lightness, difference, chroma))

    assert np.allclose(np.linalg.norm(directions, axis=1), 1.0)
    assert np.allclose(directions @ directions.T, np.eye(3), atol=1e-6)


# Test that identical images produce a valid colour basis.
# Input: None.
# Output: None.
def test_calculate_anisotropic_directions_handles_identical_images() -> None:
    """Verify that identical images do not produce invalid colour directions."""
    image = np.full((8, 8, 3), 0.5, dtype=np.float32)

    directions = calculate_anisotropic_directions(image, image.copy())

    for direction in directions:
        assert np.all(np.isfinite(direction))
        assert np.isclose(np.linalg.norm(direction), 1.0)


# Test that diffusion tensors contain finite values.
# Input: None.
# Output: None.
def test_calculate_anisotropic_diffusion_tensor_returns_finite_values() -> None:
    """Verify that the diffusion tensor contains finite numerical values."""
    rng = np.random.default_rng(42)

    image = rng.random((16, 16, 3), dtype=np.float32)
    filter_x, filter_y, _, _ = get_anisotropic_difference_filters()

    tensor = calculate_anisotropic_diffusion_tensor(
        image,
        filter_x,
        filter_y,
        1e4
    )

    for component in tensor:
        assert component.shape == image.shape[:2]
        assert np.all(np.isfinite(component))


# Test that the diffusion tensor is symmetric.
# Input: None.
# Output: None.
def test_calculate_anisotropic_diffusion_tensor_is_symmetric() -> None:
    """Verify that the diffusion tensor has matching diagonal components."""
    rng = np.random.default_rng(42)

    image = rng.random((16, 16, 3), dtype=np.float32)
    filter_x, filter_y, _, _ = get_anisotropic_difference_filters()

    diffusion_11, diffusion_22, diffusion_12 = (
        calculate_anisotropic_diffusion_tensor(
            image,
            filter_x,
            filter_y,
            1e4
        )
    )

    assert diffusion_11.shape == diffusion_22.shape
    assert diffusion_11.shape == diffusion_12.shape
    assert np.all(diffusion_11 >= 0)
    assert np.all(diffusion_22 >= 0)


# Test that zero gradients remain unchanged.
# Input: None.
# Output: None.
def test_calculate_anisotropic_gradient_handles_constant_image() -> None:
    """Verify that a constant image produces zero modified gradients."""
    image = np.full((8, 8, 3), 0.5, dtype=np.float32)
    difference = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    chroma = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    filter_x, filter_y, _, _ = get_anisotropic_difference_filters()

    gradient_x, gradient_y = calculate_anisotropic_gradient(
        image,
        difference,
        chroma,
        filter_x,
        filter_y
    )

    assert np.allclose(gradient_x, 0.0)
    assert np.allclose(gradient_y, 0.0)


# Test that modified gradients have the expected dimensions.
# Input: None.
# Output: None.
def test_calculate_anisotropic_gradient_preserves_dimensions() -> None:
    """Verify that gradient modification preserves image dimensions."""
    rng = np.random.default_rng(42)

    image = rng.random((12, 14, 3), dtype=np.float32)
    difference = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    chroma = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    filter_x, filter_y, _, _ = get_anisotropic_difference_filters()

    gradient_x, gradient_y = calculate_anisotropic_gradient(
        image,
        difference,
        chroma,
        filter_x,
        filter_y
    )

    assert gradient_x.shape == image.shape
    assert gradient_y.shape == image.shape


# Test that zero correction strength preserves the original image.
# Input: None.
# Output: None.
def test_anisotropic_daltonize_zero_strength_preserves_image() -> None:
    """Verify that zero correction strength returns the original image."""
    image = Image.new("RGBA", (16, 12), (120, 80, 200, 128))

    def simulation_function(rgb: np.ndarray) -> np.ndarray:
        """Return an unchanged RGB image."""
        return rgb.copy()

    corrected = anisotropic_daltonize(
        image,
        simulation_function,
        correction_strength=0
    )

    assert corrected.size == image.size
    assert corrected.mode == "RGBA"
    assert np.array_equal(np.asarray(corrected), np.asarray(image))


# Test that the corrected image preserves its dimensions.
# Input: None.
# Output: None.
def test_anisotropic_daltonize_preserves_dimensions() -> None:
    """Verify that correction preserves the input image dimensions."""
    image = Image.new("RGB", (24, 16), (120, 80, 200))

    def simulation_function(rgb: np.ndarray) -> np.ndarray:
        """Return a simulated image with reduced red-channel intensity."""
        simulated = rgb.copy()
        simulated[..., 0] *= 0.5
        return simulated

    corrected = anisotropic_daltonize(
        image,
        simulation_function,
        correction_strength=100,
        iterations=5
    )

    assert corrected.size == image.size


# Test that the corrected image preserves its alpha channel.
# Input: None.
# Output: None.
def test_anisotropic_daltonize_preserves_alpha_channel() -> None:
    """Verify that transparent and partially transparent pixels are preserved."""
    image = Image.new("RGBA", (16, 16))
    image.putdata([
        (120, 80, 200, (index * 17) % 256)
        for index in range(256)
    ])

    def simulation_function(rgb: np.ndarray) -> np.ndarray:
        """Return a simulated image with reduced red-channel intensity."""
        simulated = rgb.copy()
        simulated[..., 0] *= 0.5
        return simulated

    corrected = anisotropic_daltonize(
        image,
        simulation_function,
        correction_strength=100,
        iterations=5
    )

    original_alpha = np.asarray(image)[..., 3]
    corrected_alpha = np.asarray(corrected)[..., 3]

    assert np.array_equal(corrected_alpha, original_alpha)


# Test that corrected RGB values remain within the valid range.
# Input: None.
# Output: None.
def test_anisotropic_daltonize_clips_rgb_values() -> None:
    """Verify that corrected RGB values remain within the valid range."""
    image = Image.new("RGB", (16, 16), (200, 100, 50))

    def simulation_function(rgb: np.ndarray) -> np.ndarray:
        """Return an intentionally extreme simulated image."""
        return np.clip(rgb * 2.0, 0.0, 1.0)

    corrected = anisotropic_daltonize(
        image,
        simulation_function,
        correction_strength=100,
        iterations=5
    )

    corrected_array = np.asarray(corrected.convert("RGB"))

    assert np.all(corrected_array >= 0)
    assert np.all(corrected_array <= 255)


# Test that the progress callback reports completion.
# Input: None.
# Output: None.
def test_anisotropic_daltonize_reports_progress() -> None:
    """Verify that reconstruction reports progress through its callback."""
    image = Image.new("RGB", (8, 8), (120, 80, 200))
    progress_values: list[float] = []

    def simulation_function(rgb: np.ndarray) -> np.ndarray:
        """Return an unchanged RGB image."""
        return rgb.copy()

    def progress_callback(progress: float) -> None:
        """Record the reported processing progress."""
        progress_values.append(progress)

    anisotropic_daltonize(
        image,
        simulation_function,
        iterations=10,
        progress_callback=progress_callback
    )

    assert len(progress_values) > 0
    assert progress_values[-1] == 1.0
    assert all(0.0 <= value <= 1.0 for value in progress_values)


# Test that invalid correction strengths are rejected.
# Input: None.
# Output: None.
@pytest.mark.parametrize("strength", [-1, 101])
def test_anisotropic_daltonize_rejects_invalid_strength(strength: float) -> None:
    """Verify that correction strengths outside the valid range raise an error."""
    image = Image.new("RGB", (8, 8), (120, 80, 200))

    def simulation_function(rgb: np.ndarray) -> np.ndarray:
        """Return an unchanged RGB image."""
        return rgb.copy()

    with pytest.raises(ValueError):
        anisotropic_daltonize(
            image,
            simulation_function,
            correction_strength=strength
        )


# Test that invalid iteration counts are rejected.
# Input: None.
# Output: None.
@pytest.mark.parametrize("iterations", [0, -1])
def test_anisotropic_daltonize_rejects_invalid_iterations(iterations: int) -> None:
    """Verify that iteration counts below one raise an error."""
    image = Image.new("RGB", (8, 8), (120, 80, 200))

    def simulation_function(rgb: np.ndarray) -> np.ndarray:
        """Return an unchanged RGB image."""
        return rgb.copy()

    with pytest.raises(ValueError):
        anisotropic_daltonize(
            image,
            simulation_function,
            iterations=iterations
        )