"""Unit and integration tests for the Daltonizer Tkinter GUI backend."""

from pathlib import Path
from unittest.mock import Mock, MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from gui import DaltonizerGUI, create_window, PreviewUpdate


# Create a Tkinter root window for GUI unit tests.
# Output: tk.Tk, hidden root window used by GUI tests
@pytest.fixture
def root():
    """Create a Tkinter root window for GUI testing.

    Yields:
        A Tkinter root window.

    Raises:
        pytest.skip: If Tkinter cannot create a graphical root window.
    """
    try:
        window = create_window(test_mode=True)
    except Exception as error:
        pytest.skip(f"Tkinter GUI unavailable: {error}")

    yield window
    window.destroy()


# Create a GUI instance for unit tests.
# Input: root - tk.Tk, Tkinter root window used by the GUI
# Output: DaltonizerGUI, initialized application instance
@pytest.fixture
def app(root) -> DaltonizerGUI:
    """Create an initialized Daltonizer GUI.

    Args:
        root: Tkinter root window used by the GUI.

    Returns:
        An initialized DaltonizerGUI instance.
    """
    return DaltonizerGUI(root)


# Create a small RGBA test image.
# Input: path - Path, destination path for the test image
# Output: None, creates a small RGBA PNG image
def create_test_image(path: Path | str) -> None:
    """Create a small RGBA PNG image for integration testing.

    Args:
        path: Destination path for the test image.

    Returns:
        None.
    """
    if Path(path).suffix == ".png":
        pixels = np.array(
            [
                [[255, 0, 0, 255], [255, 255, 0, 255], [0, 255, 0, 255]],
                [[255, 0, 255, 255], [0, 255, 255, 255], [0, 128, 0, 255]],
                [[0, 0, 255, 255], [0, 0, 128, 255], [128, 0, 0, 255]],
            ],
            dtype=np.uint8,
        )
    else:
        pixels = np.array(
            [
                [[255, 0, 0], [255, 255, 0], [0, 255, 0]],
                [[255, 0, 255], [0, 255, 255], [0, 128, 0]],
                [[0, 0, 255], [0, 0, 128], [0, 0, 0]],
            ],
            dtype=np.uint8,
        )
    Image.fromarray(pixels).save(path)


# Create a GUI object without constructing a real Tkinter window.
# Input: None - no parameters
# Output: Mock - mock GUI object with required preview attributes
@pytest.fixture
def preview_gui() -> Mock:
    """Create a mocked GUI object for preview unit tests.

    Returns:
        A mock GUI object containing the attributes required by preview methods.
    """
    gui = Mock(spec=DaltonizerGUI)
    gui.preview_source = None
    gui.preview_simulated = None
    gui.preview_corrected = None
    gui.preview_photo_original = None
    gui.preview_photo_simulated = None
    gui.preview_photo_corrected = None
    gui.preview_resize_job = None
    gui.cvd_type = Mock()
    gui.cvd_type.get.return_value = "Deuteranopia"
    gui.cvd_severity = Mock()
    gui.cvd_severity.get.return_value = 100
    gui.severity_label = Mock()
    gui.correction_strength = Mock()
    gui.correction_strength.get.return_value = 100
    gui.strength_label = Mock()
    gui.root = Mock()
    gui.preview_frame = Mock()
    gui.preview_frame.winfo_width.return_value = 300
    gui.preview_frame.winfo_height.return_value = 200
    gui.preview_original_label = Mock()
    gui.preview_simulated_label = Mock()
    gui.preview_corrected_label = Mock()
    return gui


# Create a temporary image file for preview loading tests.
# Input: None
# Output: Path, path to the saved test image
@pytest.fixture
def preview_image_path() -> Path:
    """Create a temporary image file for preview loading tests.

    Args:
        None

    Returns:
        Path to the saved test image.
    """
    image_path = Path(__file__).parent / "input.png"
    if not Path(image_path).exists():
        create_test_image(image_path)
    return image_path


# Create a temporary image file for preview loading tests.
# Input: None
# Output: Path, path to the saved test image
@pytest.fixture
def preview_image() -> Image.Image:
    """Create or find a temporary image file for preview loading tests.

    Args:
        None

    Returns:
        The saved test image.
    """
    image_path = Path(__file__).parent / "input.png"
    if not Path(image_path).exists():
        create_test_image(image_path)
    return Image.open(image_path)


# Verify that create_window creates the expected application window.
# Output: None, assertions verify the configured Tkinter root
def test_create_window() -> None:
    """Verify that create_window creates a configured Tkinter window.

    Returns:
        None.
    """
    try:
        root = create_window()
    except Exception as error:
        pytest.skip(f"Tkinter GUI unavailable: {error}")

    try:
        assert root.title() == "Daltonizer"
        assert root.winfo_screenheight() > 100
        assert root.winfo_screenwidth() > 100
    finally:
        root.destroy()


# Verify that test mode uses deterministic window geometry.
# Output: None, assertions verify the test-mode window position
def test_create_window_test_mode() -> None:
    """Verify that test mode configures deterministic window geometry.

    Returns:
        None.
    """
    try:
        root = create_window(test_mode=True)
    except Exception as error:
        pytest.skip(f"Tkinter GUI unavailable: {error}")

    try:
        geometry = root.geometry()

        assert geometry.startswith("800x900")
        assert "+10+10" in geometry
    finally:
        root.destroy()


# Verify that DaltonizerGUI initializes its widgets and state.
# Input: app - DaltonizerGUI, initialized GUI instance
# Output: None, assertions verify initial application state
def test_gui_initialization(app: DaltonizerGUI) -> None:
    """Verify that the GUI initializes its application state.

    Args:
        app: Initialized GUI instance.

    Returns:
        None.
    """
    assert app.input_path.get() == ""
    assert app.output_path.get() == ""
    assert app.running is False


# Verify that correction strength updates the stored value.
# Input: app - DaltonizerGUI, initialized GUI instance
# Output: None, assertions verify the updated correction strength
def test_update_strength(app: DaltonizerGUI) -> None:
    """Verify that correction strength updates correctly.

    Args:
        app: Initialized GUI instance.

    Returns:
        None.
    """
    app.correction_strength.set(75)
    assert app.correction_strength.get() == 75

    app.update_strength(50)
    assert app.strength_label.cget("text") == "50%"


# Verify that correction strength updates the stored value.
# Input: app - DaltonizerGUI, initialized GUI instance
# Output: None, assertions verify the updated correction strength
def test_update_severity(app: DaltonizerGUI) -> None:
    """Verify that correction strength updates correctly.

    Args:
        app: Initialized GUI instance.

    Returns:
        None.
    """
    app.cvd_severity.set(75)
    assert app.cvd_severity.get() == 75

    app.update_severity(50)
    assert app.severity_label.cget("text") == "50%"


# Verify that selecting a file stores the selected input path.
# Input: app - DaltonizerGUI, initialized GUI instance
# Output: None, assertions verify the selected file path
@patch("gui.filedialog.askopenfilename")
def test_select_file(mock_dialog: MagicMock, app: DaltonizerGUI, preview_image_path: str | Path) -> None:
    """Verify that file selection stores the selected path.

    Args:
        mock_dialog: Mocked file-selection dialog.
        app: Initialized GUI instance.

    Returns:
        None.
    """
    mock_dialog.return_value = preview_image_path

    app.select_file()

    assert app.input_path.get() == str(preview_image_path)
    mock_dialog.assert_called_once()


# Verify that cancelling file selection leaves the input unchanged.
# Input: app - DaltonizerGUI, initialized GUI instance
# Output: None, assertions verify that no path was selected
@patch("gui.filedialog.askopenfilename")
def test_select_file_cancel(mock_dialog: MagicMock, app: DaltonizerGUI) -> None:
    """Verify that cancelling file selection changes nothing.

    Args:
        mock_dialog: Mocked file-selection dialog.
        app: Initialized GUI instance.

    Returns:
        None.
    """
    app.input_path.set("tests/input.png")
    mock_dialog.return_value = ""

    app.select_file()

    assert app.input_path.get() == "tests/input.png"


# Verify that selecting a folder stores the selected input path.
# Input: app - DaltonizerGUI, initialized GUI instance
# Output: None, assertions verify the selected folder path
@patch("gui.filedialog.askdirectory")
def test_select_folder(mock_dialog: MagicMock, app: DaltonizerGUI) -> None:
    """Verify that folder selection stores the selected path.

    Args:
        mock_dialog: Mocked folder-selection dialog.
        app: Initialized GUI instance.

    Returns:
        None.
    """
    mock_dialog.return_value = "/tests"

    app.select_folder()

    assert app.input_path.get() == "/tests"
    mock_dialog.assert_called_once()


# Verify that selecting an output folder stores its path.
# Input: app - DaltonizerGUI, initialized GUI instance
# Output: None, assertions verify the selected output folder
@patch("gui.filedialog.askdirectory")
def test_select_output_folder(mock_dialog: MagicMock, app: DaltonizerGUI) -> None:
    """Verify that output folder selection stores the selected path.

    Args:
        mock_dialog: Mocked folder-selection dialog.
        app: Initialized GUI instance.

    Returns:
        None.
    """
    mock_dialog.return_value = "/test/output"

    app.select_output_folder()

    assert app.output_path.get() == "/test/output"
    mock_dialog.assert_called_once()


# Verify that get_images returns image files from a single file.
# Input: app - DaltonizerGUI, initialized GUI instance
# Output: list[Path], discovered image paths
def test_get_images_file(app: DaltonizerGUI, preview_image_path: str | Path) -> None:
    """Verify image discovery when the input is a single file.

    Args:
        app: Initialized GUI instance.

    Returns:
        A list containing the selected image path.
    """
    app.input_path.set(preview_image_path)

    result = app.get_images(preview_image_path)

    assert result == [preview_image_path]


# Verify that get_images recursively finds supported image files.
# Input: app - DaltonizerGUI, initialized GUI instance
# Input: tmp_path - Path, temporary directory used for test files
# Output: list[Path], recursively discovered image paths
def test_get_images_folder(app: DaltonizerGUI, tmp_path: Path) -> None:
    """Verify recursive image discovery from an input folder.

    Args:
        app: Initialized GUI instance.
        tmp_path: Temporary directory used for test files.

    Returns:
        A list containing all discovered image paths.
    """
    nested_folder = tmp_path / "Animals" / "Dogs"
    nested_folder.mkdir(parents=True)

    first_image = tmp_path / "first.png"
    second_image = nested_folder / "second.jpg"
    create_test_image(first_image)
    create_test_image(second_image)

    (tmp_path / "document.txt").write_text("not an image")
    app.input_path.set(tmp_path)

    result = app.get_images(tmp_path)

    assert {Path(path) for path in result} == {first_image, second_image}


# Verify that process_images creates corrected output files.
# Input: app - DaltonizerGUI, initialized GUI instance
# Input: tmp_path - Path, temporary directory used for test files
# Output: None, assertions verify processed image output
def test_process_images_file_integration(app: DaltonizerGUI, tmp_path: Path, preview_image_path: str | Path) -> None:
    """Verify processing and saving a single image file.

    Args:
        app: Initialized GUI instance.
        tmp_path: Temporary directory used for test files.

    Returns:
        None.
    """
    input_path = preview_image_path
    output_folder = tmp_path / "output"

    app.process_images([input_path], str(input_path), str(output_folder))

    output_path = output_folder / "input.png"

    assert output_path.exists()

    with Image.open(output_path) as output:
        assert output.size == (3, 3)
        assert output.mode == "RGBA"


# Verify that process_images preserves nested folder structure.
# Input: app - DaltonizerGUI, initialized GUI instance
# Input: tmp_path - Path, temporary directory used for test files
# Output: None, assertions verify the preserved directory structure
def test_process_images_folder_integration(app: DaltonizerGUI, tmp_path: Path) -> None:
    """Verify recursive processing preserves the folder structure.

    Args:
        app: Initialized GUI instance.
        tmp_path: Temporary directory used for test files.

    Returns:
        None.
    """
    input_folder = tmp_path / "Images"
    nested_folder = input_folder / "Animals" / "Dogs"
    nested_folder.mkdir(parents=True)

    first_image = input_folder / "landscape.png"
    second_image = nested_folder / "dog.png"
    create_test_image(first_image)
    create_test_image(second_image)

    output_folder = input_folder / "Daltonized"
    images = [first_image, second_image]

    app.process_images(images, str(input_folder), str(output_folder))

    first_output = output_folder / "landscape.png"
    second_output = output_folder / "Animals" / "Dogs" / "dog.png"

    assert first_output.exists()
    assert second_output.exists()

    with Image.open(first_output) as output:
        assert output.size == (3, 3)

    with Image.open(second_output) as output:
        assert output.size == (3, 3)


# Verify that start_processing refuses to run without an input path.
# Input: app - DaltonizerGUI, initialized GUI instance
# Output: None, assertions verify that processing does not start
@patch("gui.messagebox.showerror")
def test_start_processing_without_input(mock_error: MagicMock, app: DaltonizerGUI) -> None:
    """Verify processing requires an input path.

    Args:
        mock_warning: Mocked warning message box.
        app: Initialized GUI instance.

    Returns:
        None.
    """
    app.input_path.set("")
    app.output_path.set("/test/output")

    app.start_processing()

    mock_error.assert_called_once()
    assert app.running is False


# Verify that start_processing refuses to run without an output folder.
# Input: app - DaltonizerGUI, initialized GUI instance
# Output: None, assertions verify that processing does not start
@patch("gui.messagebox.showerror")
def test_start_processing_without_output(mock_error: MagicMock, app: DaltonizerGUI) -> None:
    """Verify processing requires an output folder.

    Args:
        mock_warning: Mocked warning message box.
        app: Initialized GUI instance.

    Returns:
        None.
    """
    app.input_path.set("/test/input.png")
    app.output_path.set("")

    app.start_processing()

    mock_error.assert_called_once()
    assert app.running is False


# Verify that update_progress updates the progress bar value.
# Input: app - DaltonizerGUI, initialized GUI instance
# Output: None, updates the progress bar
def test_update_progress(app: DaltonizerGUI) -> None:
    """Verify that progress updates are reflected in the progress bar.

    Args:
        app: Initialized GUI instance.

    Returns:
        None.
    """
    app.update_progress(50, 100)

    assert app.progress["value"] == 50


# Verify that processing_finished resets the processing state.
# Input: app - DaltonizerGUI, initialized GUI instance
# Output: None, assertions verify completed processing state
@patch("gui.messagebox.showinfo")
def test_processing_finished(mock_info: MagicMock, app: DaltonizerGUI) -> None:
    """Verify that successful processing resets the GUI state.

    Args:
        mock_info: Mocked information message box.
        app: Initialized GUI instance.

    Returns:
        None.
    """
    app.running = True

    app.processing_finished(42)

    assert app.running is False
    mock_info.assert_called_once()


# Verify that processing_failed resets the processing state.
# Input: app - DaltonizerGUI, initialized GUI instance
# Input: error - Exception, processing error to report
# Output: None, assertions verify failed processing state
@patch("gui.messagebox.showerror")
def test_processing_failed(mock_error: MagicMock, app: DaltonizerGUI) -> None:
    """Verify that failed processing resets the GUI state.

    Args:
        app: Initialized GUI instance.
        error: Processing error to report.

    Returns:
        None.
    """
    error = RuntimeError("Test processing error")
    app.running = True

    app.processing_failed(error)

    assert app.running is False
    mock_error.assert_called_once()


# Verify preview preparation preserves the aspect ratio and maximum dimensions.
# Input: app - DaltonizerGUI, initialized GUI instance
# Output: None, verifies preview dimensions are constrained correctly
def test_prepare_preview_image(app: DaltonizerGUI) -> None:
    """Verify preview images are resized without exceeding their bounds.

    Args:
        app: Initialized GUI instance.

    Returns:
        None.
    """
    image = Image.new("RGBA", (1600, 800))

    result = app.prepare_preview_image(image, (300, 200))

    assert result.size == (300, 150)


# Verify updating an empty preview does not attempt image processing.
# Input: app - DaltonizerGUI, initialized GUI instance
# Output: None, verifies empty preview updates are safely ignored
def test_update_preview_without_image(app: DaltonizerGUI) -> None:
    """Verify an empty preview update is safely ignored.

    Args:
        app: Initialized GUI instance.

    Returns:
        None.
    """
    app.update_preview()

    assert app.preview_source is None


# Verify loading an image stores the source image and generates previews.
# Input: app - DaltonizerGUI, initialized GUI instance
# Output: None, verifies the preview pipeline produces three images
def test_load_preview(app: DaltonizerGUI, preview_image_path: str | Path) -> None:
    """Verify loading an image creates all three preview representations.

    Args:
        app: Initialized GUI instance.

    Returns:
        None.
    """
    image_path = preview_image_path

    app.load_preview(str(image_path))
    app.root.update_idletasks()

    assert app.preview_source is not None
    assert app.preview_photo_original is not None
    assert app.preview_photo_simulated is not None
    assert app.preview_photo_corrected is not None


# Verify changing correction strength regenerates the preview images.
# Input: app - DaltonizerGUI, initialized GUI instance
# Output: None, verifies the preview changes when strength changes
def test_strength_updates_preview(app: DaltonizerGUI, preview_image_path: str | Path) -> None:
    """Verify correction strength changes regenerate the preview.

    Args:
        app: Initialized GUI instance.

    Returns:
        None.
    """
    image_path = preview_image_path

    app.load_preview(str(image_path))
    original_photo = app.preview_photo_corrected

    app.update_strength("50")
    app.root.update_idletasks()

    assert app.correction_strength.get() == 50
    assert app.preview_photo_corrected is not original_photo


# Verify changing cvd severity regenerates the preview images.
# Input: app - DaltonizerGUI, initialized GUI instance
# Output: None, verifies the preview changes when strength changes
def test_severity_updates_preview(app: DaltonizerGUI, preview_image_path: str | Path) -> None:
    """Verify cvd severity changes regenerate the preview.

    Args:
        app: Initialized GUI instance.

    Returns:
        None.
    """
    image_path = preview_image_path

    app.load_preview(str(image_path))
    original_photo = app.preview_photo_simulated

    app.update_severity("50")
    app.root.update_idletasks()

    assert app.cvd_severity.get() == 50
    assert app.preview_photo_simulated is not original_photo


# Verify small images are enlarged with nearest-neighbour scaling.
# Input: app - DaltonizerGUI, initialized GUI instance
# Output: None, verifies low-resolution previews remain pixel-sharp
def test_prepare_preview_image_enlarges_small_images(app: DaltonizerGUI) -> None:
    """Verify small preview images are enlarged without interpolation.

    Args:
        app: Initialized GUI instance.

    Returns:
        None.
    """
    image = Image.new("RGBA", (2, 2))
    image.putpixel((0, 0), (255, 0, 0, 255))
    image.putpixel((1, 0), (0, 255, 0, 255))
    image.putpixel((0, 1), (0, 0, 255, 255))
    image.putpixel((1, 1), (255, 255, 0, 255))

    result = app.prepare_preview_image(image, (200, 200))

    assert result.size == (200, 200)
    assert result.getpixel((50, 50)) == (255, 0, 0, 255)
    assert result.getpixel((150, 50)) == (0, 255, 0, 255)
    assert result.getpixel((50, 150)) == (0, 0, 255, 255)
    assert result.getpixel((150, 150)) == (255, 255, 0, 255)


# Verify the GUI can resize below its default dimensions.
# Input: app - DaltonizerGUI, initialized GUI instance
# Output: None, verifies all primary widgets remain available
def test_gui_can_resize_to_minimum(app: DaltonizerGUI) -> None:
    """Verify the GUI remains usable at its minimum window size.

    Args:
        app: Initialized DaltonizerGUI instance.

    Returns:
        None.
    """
    app.root.geometry("480x650")
    app.root.update_idletasks()

    assert app.root.winfo_width() == 480
    assert app.root.winfo_height() == 650
    assert app.process_button.winfo_ismapped()

    app.root.geometry("450x600")
    app.root.update_idletasks()

    assert app.root.winfo_width() == 480
    assert app.root.winfo_height() == 650
    assert app.process_button.winfo_ismapped()


# Verify the preview responds when the application window changes size.
# Input: app - DaltonizerGUI, initialized GUI instance
# Output: None, verifies preview dimensions change with the window
def test_preview_resizes_with_window(app: DaltonizerGUI, preview_image_path: str | Path) -> None:
    """Verify preview dimensions respond to window resizing.

    Args:
        app: Initialized GUI instance.

    Returns:
        None.
    """
    image_path = preview_image_path

    app.load_preview(str(image_path))

    app.root.geometry("900x1200")
    app.root.update()

    large_width = app.preview_frame.winfo_width()
    large_height = app.preview_frame.winfo_height()

    app.root.geometry("500x650")
    app.root.update()

    small_width = app.preview_frame.winfo_width()
    small_height = app.preview_frame.winfo_height()
    
    assert small_width < large_width
    assert small_height < large_height


# Verify preview resizing preserves the source aspect ratio.
# Input: preview_image - Image.Image, source image for resizing
# Input: preview_gui - Mock, mocked GUI object
# Output: None, assertion verifies resized dimensions
def test_prepare_preview_image_preserves_aspect_ratio(preview_image: Image.Image, preview_gui: Mock) -> None:
    """Test that preview resizing preserves the source aspect ratio.

    Args:
        preview_image: Source image for resizing.
        preview_gui: Mocked GUI object.

    Returns:
        None.
    """
    result = DaltonizerGUI.prepare_preview_image(preview_gui, preview_image, (100, 100))

    assert result.size == (100, 100)


# Verify small images are enlarged using nearest-neighbour scaling.
# Input: preview_image - Image.Image, source image for resizing
# Input: preview_gui - Mock, mocked GUI object
# Output: None, assertion verifies enlarged pixels remain sharp
def test_prepare_preview_image_enlarges_small_images_without_blurring(
    preview_image: Image.Image,
    preview_gui: Mock
) -> None:
    """Test that small preview images use nearest-neighbour scaling.

    Args:
        preview_image: Source image for resizing.
        preview_gui: Mocked GUI object.

    Returns:
        None.
    """
    result = DaltonizerGUI.prepare_preview_image(preview_gui, preview_image, (200, 200))

    assert result.size == (200, 200)
    assert result.getpixel((0, 0)) == preview_image.getpixel((0, 0))


# Verify large images are reduced to fit the available preview area.
# Input: preview_image - Image.Image, source image for resizing
# Input: preview_gui - Mock, mocked GUI object
# Output: None, assertion verifies the image fits its bounds
def test_prepare_preview_image_downscales_large_images(
    preview_image: Image.Image,
    preview_gui: Mock
) -> None:
    """Test that large preview images are reduced to the requested bounds.

    Args:
        preview_image: Source image for resizing.
        preview_gui: Mocked GUI object.

    Returns:
        None.
    """
    large_image = preview_image.resize((1000, 500))
    result = DaltonizerGUI.prepare_preview_image(preview_gui, large_image, (300, 300))

    assert result.size == (300, 150)


# Verify invalid preview dimensions return a copy of the source image.
# Input: preview_image - Image.Image, source image for resizing
# Input: preview_gui - Mock, mocked GUI object
# Output: None, assertion verifies safe handling of invalid dimensions
@pytest.mark.parametrize("dimensions", [(0, 100), (100, 0), (1, 1), (-10, 100)])
def test_prepare_preview_image_handles_invalid_dimensions(
    preview_image: Image.Image,
    preview_gui: Mock,
    dimensions: tuple[int, int]
) -> None:
    """Test that invalid preview dimensions are handled safely.

    Args:
        preview_image: Source image for resizing.
        preview_gui: Mocked GUI object.
        dimensions: Maximum preview dimensions.

    Returns:
        None.
    """
    result = DaltonizerGUI.prepare_preview_image(preview_gui, preview_image, dimensions)

    assert result.size == preview_image.size
    assert result is not preview_image


# Verify loading an image creates all three cached preview images.
# Input: preview_image_path - Path, path to the test image
# Input: preview_gui - Mock, mocked GUI object
# Output: None, assertions verify all preview images are generated
@patch("gui.daltonize_image")
@patch("gui.simulate_cvd")
def test_load_preview_caches_all_images(
    mock_simulate: Mock,
    mock_daltonize: Mock,
    preview_image_path: Path,
    preview_gui: Mock
) -> None:
    """Test that loading an image generates all three cached preview images.

    Args:
        mock_simulate: Mocked CVD simulation function.
        mock_daltonize: Mocked daltonization function.
        preview_image_path: Path to the test image.
        preview_gui: Mocked GUI object.

    Returns:
        None.
    """
    simulated = Image.new("RGBA", (10, 10))
    corrected = Image.new("RGBA", (10, 10))
    mock_simulate.return_value = simulated
    mock_daltonize.return_value = corrected

    DaltonizerGUI.load_preview(preview_gui, str(preview_image_path))

    assert isinstance(preview_gui.preview_source, Image.Image)
    assert preview_gui.preview_source.mode == "RGBA"
    assert preview_gui.preview_simulated is simulated
    assert preview_gui.preview_corrected is corrected

    mock_simulate.assert_called_once_with(
        preview_gui.preview_source,
        "Deuteranopia",
        100
    )
    mock_daltonize.assert_called_once_with(
        preview_gui.preview_source,
        "Deuteranopia",
        100
    )
    preview_gui.update_preview.assert_called_once_with(PreviewUpdate.ALL)


# Verify loading an image preserves its dimensions.
# Input: preview_image_path - Path, path to the test image
# Input: preview_gui - Mock, mocked GUI object
# Output: None, assertion verifies source dimensions
def test_load_preview_preserves_source_dimensions(
    preview_image_path: Path,
    preview_gui: Mock
) -> None:
    """Test that loading an image preserves its source dimensions.

    Args:
        preview_image_path: Path to the test image.
        preview_gui: Mocked GUI object.

    Returns:
        None.
    """
    DaltonizerGUI.load_preview(preview_gui, str(preview_image_path))

    assert preview_gui.preview_source.size == (3, 3)


# Verify loading no path does not change the preview.
# Input: preview_gui - Mock, mocked GUI object
# Output: None, assertions verify no preview work occurs
@patch("gui.daltonize_image")
@patch("gui.simulate_cvd")
def test_load_preview_without_path_does_nothing(
    mock_simulate: Mock,
    mock_daltonize: Mock,
    preview_gui: Mock
) -> None:
    """Test that loading a missing path does nothing.

    Args:
        mock_simulate: Mocked CVD simulation function.
        mock_daltonize: Mocked daltonization function.
        preview_gui: Mocked GUI object.

    Returns:
        None.
    """
    preview_gui.preview_source = None

    DaltonizerGUI.load_preview(preview_gui, None)

    assert preview_gui.preview_source is None
    mock_simulate.assert_not_called()
    mock_daltonize.assert_not_called()
    preview_gui.update_preview.assert_not_called()


# Verify only the requested preview is regenerated.
# Input: preview_image - Image.Image, source image for preview generation
# Input: preview_gui - Mock, mocked GUI object
# Output: None, assertions verify only simulation is regenerated
@patch("gui.daltonize_image")
@patch("gui.simulate_cvd")
def test_cvd_severity_updates_only_simulation(
    mock_simulate: Mock,
    mock_daltonize: Mock,
    preview_image: Image.Image,
    preview_gui: Mock
) -> None:
    """Test that changing CVD severity only regenerates simulation.

    Args:
        mock_simulate: Mocked CVD simulation function.
        mock_daltonize: Mocked daltonization function.
        preview_image: Source image for preview generation.
        preview_gui: Mocked GUI object.

    Returns:
        None.
    """
    preview_gui.preview_source = preview_image
    preview_gui.cvd_severity.get.return_value = 50

    DaltonizerGUI.update_severity(preview_gui, "50")

    mock_simulate.assert_called_once_with(preview_image, "Deuteranopia", 50)
    mock_daltonize.assert_not_called()


# Verify only the requested correction is regenerated.
# Input: preview_image - Image.Image, source image for preview generation
# Input: preview_gui - Mock, mocked GUI object
# Output: None, assertions verify only correction is regenerated
@patch("gui.daltonize_image")
@patch("gui.simulate_cvd")
def test_correction_strength_updates_only_correction(
    mock_simulate: Mock,
    mock_daltonize: Mock,
    preview_image: Image.Image,
    preview_gui: Mock
) -> None:
    """Test that changing correction strength only regenerates correction.

    Args:
        mock_simulate: Mocked CVD simulation function.
        mock_daltonize: Mocked daltonization function.
        preview_image: Source image for preview generation.
        preview_gui: Mocked GUI object.

    Returns:
        None.
    """
    preview_gui.preview_source = preview_image
    preview_gui.correction_strength.get.return_value = 50

    DaltonizerGUI.update_strength(preview_gui, "50")

    mock_simulate.assert_not_called()
    mock_daltonize.assert_called_once_with(preview_image, "Deuteranopia", 50)


# Verify update_preview uses cached images rather than recalculating them.
# Input: preview_image - Image.Image, source image for preview display
# Input: preview_gui - Mock, mocked GUI object
# Output: None, assertions verify cached images are used
@patch("gui.ImageTk.PhotoImage")
def test_update_preview_uses_cached_images(
    mock_photo_image: Mock,
    preview_image: Image.Image,
    preview_gui: Mock
) -> None:
    """Test that displaying previews uses cached transformed images.

    Args:
        mock_photo_image: Mocked PhotoImage constructor.
        preview_image: Source image for preview display.
        preview_gui: Mocked GUI object.

    Returns:
        None.
    """
    preview_gui.preview_source = preview_image
    preview_gui.preview_simulated = preview_image.copy()
    preview_gui.preview_corrected = preview_image.copy()
    mock_photo_image.side_effect = [ "simulated", "corrected", "original"]

    DaltonizerGUI.update_preview(preview_gui, PreviewUpdate.ALL)

    assert preview_gui.preview_photo_original == "original"
    assert preview_gui.preview_photo_simulated == "simulated"
    assert preview_gui.preview_photo_corrected == "corrected"
    assert preview_gui.preview_original_label.config.called
    assert preview_gui.preview_simulated_label.config.called
    assert preview_gui.preview_corrected_label.config.called


# Verify a simulation-only update does not replace other PhotoImage objects.
# Input: preview_image - Image.Image, source image for preview display
# Input: preview_gui - Mock, mocked GUI object
# Output: None, assertions verify selective preview updating
@patch("gui.ImageTk.PhotoImage")
def test_update_preview_simulation_only_updates_simulation(
    mock_photo_image: Mock,
    preview_image: Image.Image,
    preview_gui: Mock
) -> None:
    """Test that simulation-only updates leave other previews unchanged.

    Args:
        mock_photo_image: Mocked PhotoImage constructor.
        preview_image: Source image for preview display.
        preview_gui: Mocked GUI object.

    Returns:
        None.
    """
    preview_gui.preview_source = preview_image
    preview_gui.preview_simulated = preview_image.copy()
    preview_gui.preview_corrected = preview_image.copy()
    preview_gui.preview_photo_original = "old original"
    preview_gui.preview_photo_corrected = "old corrected"
    mock_photo_image.return_value = "new simulated"

    DaltonizerGUI.update_preview(preview_gui, PreviewUpdate.SIMULATION)

    assert preview_gui.preview_photo_original == "old original"
    assert preview_gui.preview_photo_simulated == "new simulated"
    assert preview_gui.preview_photo_corrected == "old corrected"
    preview_gui.preview_simulated_label.config.assert_called_once()


# Verify a correction-only update does not replace other PhotoImage objects.
# Input: preview_image - Image.Image, source image for preview display
# Input: preview_gui - Mock, mocked GUI object
# Output: None, assertions verify selective preview updating
@patch("gui.ImageTk.PhotoImage")
def test_update_preview_correction_only_updates_correction(
    mock_photo_image: Mock,
    preview_image: Image.Image,
    preview_gui: Mock
) -> None:
    """Test that correction-only updates leave other previews unchanged.

    Args:
        mock_photo_image: Mocked PhotoImage constructor.
        preview_image: Source image for preview display.
        preview_gui: Mocked GUI object.

    Returns:
        None.
    """
    preview_gui.preview_source = preview_image
    preview_gui.preview_simulated = preview_image.copy()
    preview_gui.preview_corrected = preview_image.copy()
    preview_gui.preview_photo_original = "old original"
    preview_gui.preview_photo_simulated = "old simulated"
    mock_photo_image.return_value = "new corrected"

    DaltonizerGUI.update_preview(preview_gui, PreviewUpdate.CORRECTION)

    assert preview_gui.preview_photo_original == "old original"
    assert preview_gui.preview_photo_simulated == "old simulated"
    assert preview_gui.preview_photo_corrected == "new corrected"
    preview_gui.preview_corrected_label.config.assert_called_once()


# Verify resize events schedule one deferred preview update.
# Input: preview_gui - Mock, mocked GUI object
# Input: event - Mock, Tkinter Configure event
# Output: None, assertion verifies deferred update scheduling
def test_on_preview_resize_schedules_update(preview_gui: Mock) -> None:
    """Test that preview resizing schedules a deferred update.

    Args:
        preview_gui: Mocked GUI object.
        event: Mocked Tkinter Configure event.

    Returns:
        None.
    """
    event = Mock()
    preview_gui.preview_source = Image.new("RGB", (10, 10))
    preview_gui.root.after_idle.return_value = "job-1"

    DaltonizerGUI.on_preview_resize(preview_gui, event)

    preview_gui.root.after_idle.assert_called_once_with(
        preview_gui.update_preview,
        PreviewUpdate.ALL
    )
    assert preview_gui.preview_resize_job == "job-1"


# Verify an existing resize callback is cancelled before a new one is scheduled.
# Input: preview_gui - Mock, GUI object with a pending resize callback
# Output: None, assertion verifies cancellation and replacement
def test_on_preview_resize_cancels_existing_update(preview_gui: Mock) -> None:
    """Test that an existing resize callback is cancelled before replacement.

    Args:
        preview_gui: Mocked GUI object.

    Returns:
        None.
    """
    event = Mock()
    preview_gui.preview_source = Image.new("RGB", (10, 10))
    preview_gui.preview_resize_job = "old-job"
    preview_gui.root.after_idle.return_value = "new-job"

    DaltonizerGUI.on_preview_resize(preview_gui, event)

    preview_gui.root.after_cancel.assert_called_once_with("old-job")
    assert preview_gui.preview_resize_job == "new-job"


# Verify preview generation produces valid PIL images through the real pipeline.
# Input: preview_image_path - str, source image path for preview generation
# Input: preview_gui - Mock, mocked GUI object
# Output: None, assertions verify generated image properties
def test_generate_preview_images_integration(
    preview_image: Image.Image,
    preview_image_path: Path,
    preview_gui: Mock
) -> None:
    """Test preview generation using the real image-processing pipeline.

    Args:
        preview_image_path: Source image path for preview generation.
        preview_gui: Mocked GUI object.

    Returns:
        None.
    """
    DaltonizerGUI.load_preview(preview_gui, str(preview_image_path))

    assert isinstance(preview_gui.preview_simulated, Image.Image)
    assert isinstance(preview_gui.preview_corrected, Image.Image)
    assert preview_gui.preview_simulated.size == preview_image.size
    assert preview_gui.preview_corrected.size == preview_image.size
    assert preview_gui.preview_simulated.mode == "RGBA"
    assert preview_gui.preview_corrected.mode == "RGBA"


# Verify every supported CVD type can generate both preview transformations.
# Input: preview_image - Image.Image, source image for preview generation
# Input: preview_gui - Mock, mocked GUI object
# Input: cvd_type - str, supported colour-vision deficiency type
# Output: None, assertions verify successful processing
@pytest.mark.parametrize("cvd_type", ["Protanopia", "Deuteranopia", "Tritanopia"])
def test_generate_preview_images_all_cvd_types(
    preview_image: Image.Image,
    preview_image_path: str,
    preview_gui: Mock,
    cvd_type: str
) -> None:
    """Test preview generation for every supported CVD type.

    Args:
        preview_image: Source image for preview generation.
        preview_image_path: Path to preview_image
        preview_gui: Mocked GUI object.
        cvd_type: Supported colour-vision deficiency type.

    Returns:
        None.
    """
    preview_gui.cvd_type.get.return_value = cvd_type
    DaltonizerGUI.load_preview(preview_gui, preview_image_path)

    assert isinstance(preview_gui.preview_simulated, Image.Image)
    assert isinstance(preview_gui.preview_corrected, Image.Image)
    assert preview_gui.preview_simulated.size == preview_image.size
    assert preview_gui.preview_corrected.size == preview_image.size