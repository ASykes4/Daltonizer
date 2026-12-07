import os
import sys
import threading
import tkinter as tk
import numpy as np
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageOps, ImageTk
from pathlib import Path
from concurrent.futures import Future, ThreadPoolExecutor
from queue import Empty, Queue
from daltonizer import error_diffusion, simulate_cvd, achromatic_daltonize, naive_error_boost, anisotropic_daltonize, simulate_cvd_array

class DaltonizerGUI:

    def __init__(self, root: tk.Tk):

        self.root = root
        self.root.title("Daltonizer")
        self.root.resizable(True, True)

        # Variables
        self.running = False
        self.input_path = tk.StringVar()
        self.output_path = tk.StringVar()
        self.cvd_type = tk.StringVar(value="Protanopia")
        self.cvd_severity = tk.IntVar(value=100)
        self.correction_strength = tk.IntVar(value=100)
        self.status = tk.StringVar(value="Ready")
        self.progress_value = tk.DoubleVar(value=0)
        self.description = None
        self.daltonization_method = tk.StringVar(value="Error Diffusion")

        # Image display
        self.preview_source: Image.Image | None = None

        self.preview_original: Image.Image | None = None
        self.preview_simulated: Image.Image | None = None
        self.preview_corrected: Image.Image | None = None
        self.preview_correct_sim: Image.Image | None = None

        self.preview_photo_original: ImageTk.PhotoImage | None = None
        self.preview_photo_simulated: ImageTk.PhotoImage | None = None
        self.preview_photo_corrected: ImageTk.PhotoImage | None = None
        self.preview_photo_correct_sim: ImageTk.PhotoImage | None = None

        self.preview_resize_job = None
        self.preview_frame = None

        self.preview_executor = ThreadPoolExecutor(max_workers=1)
        self.preview_future: Future | None = None
        self.preview_generation = 0

        self.processing_executor = ThreadPoolExecutor(max_workers=1)
        self.processing_queue: Queue[tuple[str, int, str]] = Queue()
        self.processing_future: Future | None = None
        self.processing_cancel = threading.Event()
        self.closing = False

        # Build interface
        self.create_widgets()

        # Configure the window close callback.
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    # Interface construction
    def create_widgets(self):

        # Main Frame
        main = ttk.Frame(self.root, padding=20)
        main.pack(fill="both", expand=True)

        # Title and Description
        # title = ttk.Label(main, text="Daltonizer", anchor="center", justify="center", font=("TkDefaultFont", 18, "bold"))
        # title.grid(row=0, column=0, pady=5)

        self.description = ttk.Label(main,
            text=(
                "Convert images to make colours easier to "
                "distinguish for people with colour-vision deficiency."
            ),
            wraplength=480, justify="center", anchor="center", font=("TkDefaultFont", 10, "bold")
        )
        self.description.grid(row=1, column=0, pady=5)

        # Input File
        input_frame = ttk.LabelFrame(main, text="Input Image(s)", padding=10)
        input_frame.grid(row=2, column=0, sticky="ew", pady=5)
        input_entry = ttk.Entry(input_frame, textvariable=self.input_path)
        input_entry.grid(row=0, column=0, sticky="ew")

        ttk.Button(input_frame, text="Select File", command=self.select_file
                   ).grid(row=0, column=1, padx=5)
        ttk.Button(input_frame, text="Select Folder", command=self.select_folder
                   ).grid(row=0, column=2, padx=5)

        input_frame.columnconfigure(0, weight=2)

        # Output File
        output_frame = ttk.LabelFrame(main, text="Output Folder", padding=10)
        output_frame.grid(row=3, column=0, sticky="ew", pady=5)
        output_entry = ttk.Entry(output_frame, textvariable=self.output_path)
        output_entry.grid(row=0, column=0, sticky="ew")

        ttk.Button(output_frame, text="Browse", command=self.select_output_folder
                   ).grid(row=0, column=1, padx=(5, 0))

        output_frame.columnconfigure(0, weight=2)

        # Correction Settings
        settings_frame = ttk.LabelFrame(main, text="Simulation and Correction", padding=10)
        settings_frame.grid(row=4, column=0, sticky="ew", pady=10)

        ttk.Label(settings_frame, text="Colour-Vision Deficiency:"
                  ).grid(row=0, column=0, sticky="ew", padx=5, pady=5)

        self.cvd_menu = ttk.Combobox(settings_frame, textvariable=self.cvd_type,
            values=["Protanopia", "Deuteranopia", "Tritanopia"],  width=18,
            state="readonly"
        )
        self.cvd_menu.grid(row=0, column=1, sticky="ew", padx=5, pady=5)
        self.cvd_menu.bind("<<ComboboxSelected>>", self.on_daltonization_method_changed)

        # Correction Method
        ttk.Label(settings_frame, text="Daltonization Method:"
                  ).grid(row=1, column=0, sticky="ew", padx=5, pady=5)

        # dalton_frame = ttk.Frame(settings_frame)
        # dalton_frame.grid(row=1, column=1, sticky="ew", padx=5, pady=5)

        self.dalton_method_menu = ttk.Combobox(settings_frame, 
            textvariable=self.daltonization_method, state="readonly",
            values=("Error Diffusion", "Naive Error Boost", "Achromatic Contrast", "Anisotropic Contrast"), 
            width=18
        )
        self.dalton_method_menu.grid(row=1, column=1, sticky="ew", padx=5, pady=5)
        self.dalton_method_menu.bind("<<ComboboxSelected>>",
            self.on_daltonization_method_changed
        )
        self.cvd_warning = ttk.Label(settings_frame, text="", foreground="orange")
        self.cvd_warning.grid(row=1, column=2, sticky="ew", padx=5, pady=5)

        # CVD Severity
        ttk.Label(settings_frame, text="Deficiency Severity:"
                    ).grid(row=2, column=0, sticky="ew", padx=5, pady=5)

        severity_frame = ttk.Frame(settings_frame)
        severity_frame.grid(row=2, column=1, sticky="ew", padx=5, pady=5)

        self.severity_scale = ttk.Scale(severity_frame, from_=0, to=200,
            orient="horizontal", command=self.update_severity)
        self.severity_scale.grid(row=0, column=0)

        self.severity_label = ttk.Label(severity_frame, text="100%")
        self.severity_label.grid(row=0, column=1, padx=(10, 0))
        self.severity_scale.set(self.cvd_severity.get())

        # Correction Strength
        self.correction_label = ttk.Label(settings_frame, text="Correction Strength:")
        self.correction_label.grid(row=3, column=0, sticky="w", padx=5, pady=5)

        strength_frame = ttk.Frame(settings_frame)
        strength_frame.grid(row=3, column=1, sticky="ew", padx=5, pady=5)

        self.strength_scale = ttk.Scale(strength_frame, from_=0, to=200,
            orient="horizontal", command=self.update_strength)
        self.strength_scale.grid(row=0, column=0)

        self.strength_label = ttk.Label(strength_frame, text="100%")
        self.strength_label.grid(row=0, column=1, padx=(10, 0))
        self.strength_scale.set(self.correction_strength.get())

        # Process button
        status_label = ttk.Label(main, textvariable=self.status)
        status_label.grid(row=5, column=0, sticky="ew", pady=(0, 10))

        self.process_button = ttk.Button(main, text="Process", command=self.start_processing)
        self.process_button.grid(row=6, column=0, sticky="ew", ipadx=30, ipady=5)

        # Progress Bar
        self.progress = ttk.Progressbar(main, variable=self.progress_value, maximum=100)
        self.progress.grid(row=7, column=0, sticky="ew", pady=(15, 5))

        # Preview Images
        self.create_preview_widgets(main)

        main.rowconfigure(1, weight=1)
        main.rowconfigure(8, weight=1)
        main.columnconfigure(0, weight=1)


    # Create the three-image preview area.
    # Input: main - ttk.Frame, parent frame for the preview
    # Output: None, creates the original, simulated, and corrected preview widgets
    def create_preview_widgets(self, main: ttk.Frame) -> None:
        """
        Create the three-image preview area.

        Args:
            main: Parent frame containing the preview.

        Returns:
            None.
        """
        preview_frame = ttk.LabelFrame(main, text="Preview")
        preview_frame.grid(row=8, column=0, sticky="nsew", ipadx=2, ipady=5)

        preview_columns = (
            ("Original", "preview_original_label"),
            ("Colour-Blind Simulation", "preview_simulated_label"),
            ("Colour Corrected", "preview_corrected_label"),
            ("Corrected Simulation", "preview_correct_sim_label"),
        )

        for column, (title, attribute) in enumerate(preview_columns):
            title_label = ttk.Label(preview_frame, text=title, anchor="center")
            title_label.grid(row=0, column=column, sticky="nsew")

            label = ttk.Label(preview_frame, text="No image selected", anchor="center")
            label.grid(row=1, column=column, sticky="nsew")

            setattr(self, attribute, label)

            preview_frame.columnconfigure(column, weight=1)

        preview_frame.rowconfigure(0, weight=1)

        self.preview_resize_job = None
        self.preview_frame = preview_frame
        preview_frame.bind("<Configure>", self.on_preview_resize)


    # Schedule a preview refresh after the preview area changes size.
    # Input: event - tk.Event, Tkinter configure event
    # Output: None, schedules the preview to resize
    def on_preview_resize(self, event: tk.Event) -> None:
        """
        Schedule a preview refresh after the preview area changes size.

        Args:
            event: Tkinter configure event containing the new frame dimensions.

        Returns:
            None.
        """
        if self.preview_source is None:
            return

        if self.preview_resize_job is not None:
            self.root.after_cancel(self.preview_resize_job)

        self.preview_resize_job = self.root.after_idle(self.update_preview)


    # Resize an image to fit within the specified dimensions without distortion.
    # Input: image - Image.Image, PIL image to resize
    # Input: maximum_size - tuple[int, int], maximum preview width and height
    # Input: prevent_enlargement - bool, whether to avoid enlarging small images
    # Output: Image.Image, resized copy that fits within maximum_size
    def prepare_preview_image(self, image: Image.Image, 
        maximum_size: tuple[int, int] = (350, 260),prevent_enlargement: bool = False
    ) -> Image.Image:
        """
        Prepare an image for display or reduced-resolution processing.

        Args:
            image: PIL image to resize.
            maximum_size: Maximum permitted width and height.
            prevent_enlargement: Whether to avoid enlarging small images.

        Returns:
            A resized copy preserving the image's aspect ratio.
        """
        preview = image.copy()
        width, height = preview.size
        maximum_width, maximum_height = maximum_size

        if width <= 0 or height <= 0:
            return preview

        if maximum_width <= 1 or maximum_height <= 1:
            return preview

        scale = min(maximum_width / width, maximum_height / height)

        if prevent_enlargement:
            scale = min(scale, 1.0)

        new_size = (
            max(1, round(width * scale)),
            max(1, round(height * scale))
        )

        resampling = Image.Resampling.LANCZOS if scale < 1 else Image.Resampling.NEAREST
        return ImageOps.contain(preview, new_size, resampling)


    # Load an image into the preview and generate its initial transformations.
    # Input: image_path - str, path to the image to preview
    # Output: None, loads the source image and updates all three previews
    def load_preview(self, image_path: str) -> None:
        """
        Load an image and display its three preview versions.

        Args:
            image_path: Path to the image that should be previewed.

        Returns:
            None.
        """
        if image_path is None:
            return
        
        with Image.open(image_path) as source:
            self.preview_source = source.convert("RGBA")

        # self.preview_simulated = simulate_cvd(
        #     self.preview_source,
        #     self.cvd_type.get(),
        #     self.cvd_severity.get()
        # )

        # self.preview_corrected = self.correct_image(self.preview_source)

        # self.preview_correct_sim = simulate_cvd(
        #     self.preview_corrected,
        #     self.cvd_type.get(),
        #     self.cvd_severity.get()
        # )

        self.description.grid_remove()
        self.start_preview_calculation()


    # Update the preview images affected by a settings change.
    # Output: None, updates the requested preview image
    def update_preview(self) -> None:
        """
        Update the preview images affected by a settings change.

        Returns:
            None.
        """
        if self.preview_source is None:
            return

        self.root.update_idletasks()

        new_dimensions = ((self.preview_frame.winfo_width()//4)-4, self.preview_frame.winfo_height()-60)

        # Re-simulated Corrected Image
        correct_sim_preview = self.prepare_preview_image(self.preview_correct_sim, new_dimensions)
        self.preview_photo_correct_sim = ImageTk.PhotoImage(correct_sim_preview)
        self.preview_correct_sim_label.config(image=self.preview_photo_correct_sim, text="")

        # CVD Simulated Image
        simulated_preview = self.prepare_preview_image(self.preview_simulated, new_dimensions)
        self.preview_photo_simulated = ImageTk.PhotoImage(simulated_preview)
        self.preview_simulated_label.config(image=self.preview_photo_simulated, text="")

        # Colour Corrected Image
        corrected_preview = self.prepare_preview_image(self.preview_corrected, new_dimensions)
        self.preview_photo_corrected = ImageTk.PhotoImage(corrected_preview)
        self.preview_corrected_label.config(image=self.preview_photo_corrected, text="")

        # Original Image
        original_preview = self.prepare_preview_image(self.preview_source, new_dimensions)
        self.preview_photo_original = ImageTk.PhotoImage(original_preview)
        self.preview_original_label.config(image=self.preview_photo_original, text="")

        # print("Original")
        # print(np.asarray(self.preview_source))
        # print("Sim")
        # print(np.asarray(self.preview_simulated))
        # print("Fix")
        # print(np.asarray(self.preview_corrected))
        # print("Fix Sim")
        # print(np.asarray(self.preview_correct_sim))
        
        self.preview_resize_job = None


    # Clear all preview images and restore their placeholder text.
    # Input: None, uses the four preview labels
    # Output: None, removes the currently displayed preview images
    def clear_preview(self) -> None:
        """
        Clear all preview images.

        Returns:
            None.
        """
        self.preview_source = None
        self.preview_photo_original = None
        self.preview_photo_simulated = None
        self.preview_photo_corrected = None
        self.preview_correct_sim = None

        self.preview_original_label.config(image="", text="No image selected")
        self.preview_simulated_label.config(image="", text="No image selected")
        self.preview_corrected_label.config(image="", text="No image selected")
        self.preview_correct_sim_label.config(image="", text="No image selected")

        self.description.grid()
            

    # File selection
    # Input: None, obtains the file through the Tkinter directory dialog
    # Output: None, updates the input/output paths and preview
    def select_file(self):
        """
        Opens file dialogue and handles file selection

        Returns:
            None
        """
        path = filedialog.askopenfilename(
            title="Select image",
            filetypes=[
                (
                    "Image files",
                    "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff"
                ),
                (
                    "PNG files",
                    "*.png"
                ),
                (
                    "JPEG files",
                    "*.jpg *.jpeg"
                ),
                (
                    "All files",
                    "*.*"
                )
            ]
        )

        if path:
            path = os.path.normpath(path)
            self.input_path.set(path)
            directory = os.path.dirname(path)
            self.output_path.set(str(Path(directory, "Daltonized")))
            self.load_preview(path)


    # Select an input folder and load its first image into the preview.
    # Input: None, obtains the folder through the Tkinter directory dialog
    # Output: None, updates the input/output paths and preview
    def select_folder(self) -> None:
        """
        Select an input folder and preview its first supported image.

        Returns:
            None.
        """
        path = filedialog.askdirectory(title="Select image folder")

        if not path:
            return

        path = os.path.normpath(path)
        self.input_path.set(path)
        self.output_path.set(str(Path(path, "Daltonized")))

        images = self.get_images(path)

        if images:
            self.load_preview(images[0])
        else:
            self.clear_preview()


    # Select an output folder.
    # Input: None, obtains the folder through the Tkinter directory dialog
    # Output: None, updates the output path
    def select_output_folder(self):
        """
        Select an output folder

        Returns:
            None.
        """
        path = filedialog.askdirectory(title="Select output folder")

        if path:
            self.output_path.set(path)


    # Update the correction strength and refresh the preview.
    # Input: value - str | float, slider value supplied by Tkinter
    # Output: None, updates the strength setting and preview
    def update_strength(self, value: str | float) -> None:
        """Update the correction strength and refresh the preview.

        Args:
            value: Current value supplied by the strength slider.

        Returns:
            None.
        """
        value = int(float(value))
        self.correction_strength.set(value)
        if(self.daltonization_method.get() == "Achromatic Contrast"):
            self.strength_label.config(text=f"{value * 15}")
        else:
            self.strength_label.config(text=f"{value}%")

        if self.preview_source is None:
            return

        # self.preview_corrected = self.correct_image(self.preview_source)

        # self.preview_correct_sim = simulate_cvd(
        #     self.preview_corrected,
        #     self.cvd_type.get(),
        #     self.cvd_severity.get()
        # )
        self.start_preview_calculation()


    # Update the cvd severity and refresh the preview.
    # Input: value - str | float, slider value supplied by Tkinter
    # Output: None, updates the severity setting and preview
    def update_severity(self, value: str | float) -> None:
        """Update the cvd severity and refresh the preview.

        Args:
            value: Current value supplied by the strength slider.

        Returns:
            None.
        """
        value = int(float(value))
        self.cvd_severity.set(value)
        self.severity_label.config(text=f"{value}%")

        if self.preview_source is None:
            return

        # self.preview_simulated = simulate_cvd(
        #     self.preview_source,
        #     self.cvd_type.get(),
        #     self.cvd_severity.get()
        # )
        # self.preview_corrected = self.correct_image(self.preview_source)
        # self.preview_correct_sim = simulate_cvd(
        #     self.preview_corrected,
        #     self.cvd_type.get(),
        #     self.cvd_severity.get()
        # )
        self.start_preview_calculation()


    # Refresh the preview after the colour-vision deficiency changes.
    # Input: name - str, Tkinter variable name
    # Input: index - str, Tkinter trace index
    # Input: mode - str, Tkinter trace operation
    # Output: None, regenerates the simulated and corrected previews
    # def update_cvd_preview(self, name: str, index: str, mode: str) -> None:
    #     """Refresh the preview when the selected deficiency changes.

    #     Args:
    #         name: Tkinter variable name supplied by the trace callback.
    #         index: Tkinter trace index supplied by the trace callback.
    #         mode: Tkinter trace operation supplied by the trace callback.

    #     Returns:
    #         None.
    #     """
    #     if self.preview_source is None:
    #         return

    #     self.preview_simulated = simulate_cvd(
    #         self.preview_source,
    #         self.cvd_type.get(),
    #         self.cvd_severity.get()
    #     )
    #     self.preview_corrected = self.correct_image(self.preview_source)
    #     self.preview_correct_sim = simulate_cvd(
    #         self.preview_corrected,
    #         self.cvd_type.get(),
    #         self.cvd_severity.get()
    #     )
    #     self.update_preview()


    # Find images from a given file path
    # Input: path - path to file or folder of images
    # Output: list of strings; each index is a single file path
    def get_images(self, path: str | None = None) -> list[str]:
        """
        Find image paths from a given file path.
        
        Args:
            path: Path to file or folder of images

        Returns:
            list of strings; each index is a single file path
        """

        extensions = {
            ".png",
            ".jpg",
            ".jpeg",
            ".webp",
            ".bmp",
            ".tif",
            ".tiff"
        }

        images = []

        if path is None:
            path = self.input_path.get()

        if os.path.isfile(path):
            if os.path.splitext(path)[1].lower() in extensions:
                images.append(path)

        elif os.path.isdir(path):
            for root, _, files in os.walk(path):
                for filename in files:
                    extension = os.path.splitext(filename)[1].lower()

                    if extension in extensions:
                        images.append(os.path.join(root, filename))

        return images

    # Apply the currently selected daltonization algorithm.
    # Input: image - Image.Image, source image to correct
    # Output: Image.Image, corrected image
    def correct_image(self, image: Image.Image) -> Image.Image:
        """
        Apply the selected daltonization algorithm from daltonization_method.

        Args:
            image: Source image to correct.

        Returns:
            Corrected image.
        """
        if self.daltonization_method.get() == "Achromatic Contrast":
            return achromatic_daltonize(image, self.cvd_type.get(),
                self.cvd_severity.get(), self.correction_strength.get() * 15)
        elif self.daltonization_method.get() == "Anisotropic Contrast":
            return anisotropic_daltonize(image, lambda rgb: simulate_cvd_array(
                    rgb,
                    self.cvd_type.get(),
                    self.cvd_severity.get()
                ),
                self.correction_strength.get())
        elif self.daltonization_method.get() == "Naive Error Boost":
            return naive_error_boost(image, self.cvd_type.get(), 
                self.cvd_severity.get(), self.correction_strength.get())
        else:
            return error_diffusion(image, self.cvd_type.get(), 
                self.cvd_severity.get(), self.correction_strength.get())


    # Regenerate the corrected previews after changing the algorithm.
    # Input: Tkinter combobox selection event
    # Output: None, updates the corrected preview images
    def on_daltonization_method_changed(self, event: object = None) -> None:
        """
        Regenerate corrected previews after changing algorithms.

        Args:
            event: Tkinter combobox selection event.

        Returns:
            None.
        """
        if self.daltonization_method.get() == "Achromatic Contrast": 
            available_types = ("Protanopia", "Deuteranopia") 
            label = "Iterations:"
            count = f"{int(float(self.strength_scale.get() * 15))}"
        else: 
            available_types = ("Protanopia", "Deuteranopia", "Tritanopia")
            label = "Correction Strength:"
            count = f"{int(float(self.strength_scale.get()))}%"
            

        self.cvd_menu.configure(values=available_types)
        self.correction_label.configure(text=label)
        self.strength_label.config(text=count)
        
        if self.cvd_type.get() not in available_types: 
            self.cvd_type.set("Protanopia")
            self.cvd_warning.configure(
                text="Tritanopia isn't supported by Achromatic Contrast; " \
                "switched to Protanopia."
            )
        else:
            self.cvd_warning.configure(text="")

        if self.preview_source is None:
            return
        
        # self.preview_simulated = simulate_cvd(
        #     self.preview_source,
        #     self.cvd_type.get(),
        #     self.cvd_severity.get()
        # )
        # self.preview_corrected = self.correct_image(self.preview_source)
        # self.preview_correct_sim = simulate_cvd(
        #     self.preview_corrected,
        #     self.cvd_type.get(),
        #     self.cvd_severity.get()
        # )
        self.start_preview_calculation()


    # Start processing all of the file paths with the selected CVD simulation strength,
    # correction strength, and algorithm through a Threadpool to prevent UI blocking
    # Input: None, obtains all variables internally
    # Output: None, sets up the worker thread, then polls the results
    def start_processing(self):
        """
        Start processing all of the file paths with the selected CVD simulation strength,
        correction strength, and algorithm through a Threadpool to prevent UI blocking.

        Returns:
            None
        """

        input_path = self.input_path.get().strip()
        output_path = self.output_path.get().strip()
        self.running = True

        if not input_path:

            messagebox.showerror("No input selected", "Please select an image or folder.")
            self.running = False
            return

        if not os.path.exists(input_path):

            messagebox.showerror("Invalid input", "The selected file or folder does not exist.")
            self.running = False
            return

        if not output_path:

            messagebox.showerror("No output folder", "Please select an output folder.")
            self.running = False
            return

        images = self.get_images(input_path)

        if not images:

            messagebox.showerror("No images", "No supported image files were found.")
            self.running = False
            return

        os.makedirs(output_path, exist_ok=True)

        if self.closing or self.processing_future is not None:
            return

        self.process_button.config(state="disabled")
        self.progress_value.set(0)
        self.status.set(f"Processing 0 / {len(images)}...")
        jobs = [(image_path, input_path, output_path) for image_path in images]

        if not jobs:
            self.status.set("No images to process.")
            return

        self.processing_cancel.clear()
        self.processing_had_errors = False
        self.processing_queue = Queue()

        self.processing_future = self.processing_executor.submit(
            self.process_images_worker, jobs, self.processing_queue,
            self.processing_cancel
        )

        self.root.after(50, self.poll_processing_progress)


    # Process images and update progress.
    # Input: images - list[str], image file paths to process.
    # Input: input_path - str, selected input file or folder path.
    # Input: output_folder - str, destination directory for corrected images.
    # Output: None - saves corrected images and schedules GUI progress updates.
    def process_images(self, images, input_path, output_folder):
        """
        Process images, preserve folder structure, and report progress.
        Schedules progress updates on the Tkinter main
        thread and reports any processing errors through the GUI.

        Args:
            images: Paths of the image files to process.
            input_path: Path to the selected input file or folder.
            output_folder: Directory where corrected images will be saved.

        Returns:
            None.
        """
        total = len(images)
        input_is_folder = os.path.isdir(input_path)

        try:

            for index, image_path in enumerate(images):

                with Image.open(image_path) as source:
                    image = source.convert("RGBA")

                corrected = self.correct_image(image)

                if input_is_folder:

                    # Get the image's path relative to the selected input folder.
                    relative_path = os.path.relpath(image_path, input_path)
                    output_path = os.path.join(output_folder, relative_path)

                else:

                    # Single files simply go directly into the output directory.
                    output_path = os.path.join(output_folder, os.path.basename(image_path))

                output_directory = os.path.dirname(output_path)
                os.makedirs(output_directory, exist_ok=True)

                corrected.save(output_path)

                completed = index + 1
                self.root.after(0, self.update_progress, completed, total)

        except Exception as exc:

            self.root.after(0, self.processing_failed, str(exc))


    # Process images in the background and report progress.
    # Input: jobs - list[tuple[Path, Path]], input and output paths
    # Input: progress_queue - Queue[tuple[str, int, str]], progress message destination
    # Input: cancel_event - Event, signals that processing should stop
    # Output: int, number of successfully processed images
    def process_images_worker(self, jobs: list[tuple[Image.Image, Path, Path]],
        progress_queue: Queue[tuple[str, int, str]], cancel_event: threading.Event
    ) -> int:
        """
        Process image files without accessing Tkinter widgets.

        Args:
            jobs: list[tuple[Path, Path]], input and output paths
            progress_queue: Queue[tuple[str, int, str]], progress message destination
            cancel_event: Thread event, signals that processing should stop
        
        Returns:
            Integer, representing number of successfully processed images
        """
        total = len(jobs)
        completed = 0

        for index, (image, input_path, output_path) in enumerate(jobs):
            if cancel_event.is_set():
                break

            try:
                self.process_images(image, input_path, output_path)

            except Exception as error:
                progress_queue.put((
                    "error",
                    int(index / total * 100),
                    f"Failed: {input_path.name}: {error}"
                ))
                continue

            completed += 1
            progress = int((index + 1) / total * 100)
            progress_queue.put((
                "progress",
                progress,
                f"Processed {index + 1} of {total}: {input_path.name}"
            ))

        return completed


    # Apply queued progress updates and detect worker completion.
    # Input: None
    # Output: None, updates UI and schedules polling if needed
    def poll_processing_progress(self) -> None:
        """
        Update processing status without blocking Tkinter.

        Returns:
            None, updates UI and schedules polling if needed
        """
        while True:
            try:
                message_type, _, _ = self.processing_queue.get_nowait()
            except Empty:
                break

            if message_type == "error":
                self.processing_had_errors = True

        future = self.processing_future
        if future is None:
            return

        if not future.done():
            if not self.closing:
                self.root.after(50, self.poll_processing_progress)
            return

        try:
            completed = future.result()
            if self.processing_cancel.is_set():
                self.status.set(f"Cancelled after processing {completed} images.")
            elif self.processing_had_errors:
                self.processing_finished(completed)
            else:
                self.processing_finished(completed)
        except Exception as error:
            self.processing_failed(str(error))
        finally:
            self.processing_future = None


    # Calculate all derived preview images without accessing Tkinter widgets.
    # Input: source - Image.Image, original image to process
    # Input: cvd_type - str, selected CVD type
    # Input: severity - float, simulation severity percentage
    # Input: strength - float, correction strength percentage
    # Input: method - str, selected daltonization method
    # Output: tuple[Image.Image, Image.Image, Image.Image], derived preview images
    def calculate_preview_images(*args) -> tuple[Image.Image, Image.Image, Image.Image]:
        """
        Calculate the simulated, corrected, and corrected-simulated images.

        Args:
            source: Image.Image, original image to process
            cvd_type: str, selected CVD type
            severity: float, simulation severity percentage
            strength: float, correction strength percentage
            method: str, selected daltonization method

        Returns:
            tuple[Image.Image, Image.Image, Image.Image], derived preview images
        """
        source = args[1]
        cvd_type = args[2]
        severity = args[3]
        strength = args[4]
        method = args[5]
        simulated = simulate_cvd(source, cvd_type, severity)

        if method == "Achromatic Contrast":
            corrected = achromatic_daltonize(source, cvd_type, strength)
        elif method == "Naive Error Boost":
            corrected = naive_error_boost(source, cvd_type, severity, strength)
        else:
            corrected = error_diffusion(source, cvd_type, severity, strength)

        corrected_simulated = simulate_cvd(corrected, cvd_type, severity)

        return simulated, corrected, corrected_simulated


    # Start an asynchronous preview calculation.
    # Input: None
    # Output: None, submits work and schedules result polling
    def start_preview_calculation(self) -> None:
        """
        Calculate previews in the background while keeping Tkinter responsive.

        Returns:
            None, submits work and schedules result polling
        """
        if self.preview_source is None:
            return

        self.preview_generation += 1
        generation = self.preview_generation

        if self.preview_future is not None:
            self.preview_future.cancel()

        source = self.prepare_preview_image(self.preview_source.copy(),
            (400, 400), prevent_enlargement=True
        )
        cvd_type = self.cvd_type.get()
        severity = float(self.cvd_severity.get())
        strength = float(self.correction_strength.get())
        method = self.daltonization_method.get()

        self.preview_future = self.preview_executor.submit(
            self.calculate_preview_images,
            source, cvd_type, severity, strength, method)

        self.status.set("Updating preview...")
        self.check_preview_calculation(generation, self.preview_future)


    # Apply a completed preview calculation on the Tkinter main thread.
    # Input: generation - int, identifier of this preview request
    # Input: future - Future, background calculation being monitored
    # Output: None, updates cached images or schedules another check
    def check_preview_calculation(self, generation: int, future: Future) -> None:
        """
        Check for completion without blocking the Tkinter event loop.

        Args:
            generation: int, identifier of this preview request
            future: Future, background calculation being monitored

        Returns:
            None, updates cached images or schedules another check
        """
        if generation != self.preview_generation:
            return

        if not future.done():
            self.root.after(50, self.check_preview_calculation, generation, future)
            return

        try:
            self.preview_simulated = future.result()[0]
            self.preview_corrected = future.result()[1]
            self.preview_correct_sim = future.result()[2]
        except Exception as error:
            self.status.set(f"Preview calculation failed: {error}")
            print({error})
            return

        self.status.set("Ready")
        self.update_preview()
    

    # Update progress bar
    # Input: completed - int, number of completed tasks
    # Input: total - int, total tasks to be done
    # Output: None, updates UI
    def update_progress(self, completed, total):
        """
        Update progress bar

        Args:
            completed: int, number of completed tasks
            total: int, total tasks to be done

        Returns:
            None, updates UI
        """

        percentage = (completed / total) * 100
        self.progress_value.set(percentage)
        self.progress.update_idletasks()
        self.status.set(f"Processing {completed} / {total}...")


    # Finish processing messages
    # Input: total - int, total tasks to be done
    # Output: None, updates UI
    def processing_finished(self, total):
        """
        Finish processing messages

        Args:
            total: int, total tasks to be done

        Returns:
            None, updates UI
        """
        self.progress_value.set(100)
        self.status.set(f"Finished — {total} image(s) processed.")
        self.process_button.config(state="normal")
        self.progress.update_idletasks()
        self.running = False
        messagebox.showinfo("Complete", f"{total} image(s) were successfully processed.")


    # Failed processing messages
    # Input: error - str, error message
    # Output: None, updates UI
    def processing_failed(self, error):
        """
        Failed processing messages

        Args:
            error: str, error message

        Returns:
            None, updates UI
        """

        self.process_button.config(state="normal")
        self.status.set("Processing failed.")
        self.progress.update_idletasks()
        self.running = False
        messagebox.showerror("Processing error", error)

    # Wait for processing to finish and cleanup threads before closing
    # Input: None
    # Output: None
    def on_close(self):
        """
        Wait for processing to finish and cleanup threads before closing

        Returns:
            None
        """
        self.running = False
        self.preview_executor.shutdown(wait=False, cancel_futures=True)

        if self.closing:
            return

        self.closing = True
        self.processing_cancel.set()

        if self.processing_future is not None:
            self.processing_future.cancel()
            self.root.after(50, self.wait_for_processing_close)
            return

        self.finish_close()

    # Wait for the active worker to finish before destroying the window.
    # Input: None
    # Output: None, reschedules itself until the worker finishes
    def wait_for_processing_close(self) -> None:
        """
        Wait for the active worker to finish before destroying the window.

        Returns:
            None, reschedules itself until the worker finishes
        """
        if self.processing_future is not None and not self.processing_future.done():
            self.root.after(50, self.wait_for_processing_close)
            return

        self.finish_close()

    
    # Shut down executors and destroy the application window.
    # Input: None
    # Output: None, releases executor resources and closes the window
    def finish_close(self) -> None:
        """
        Shut down background executors and close Tkinter.

        Returns:
            None, releases executor resources and closes the window
        """
        self.processing_executor.shutdown(wait=False, cancel_futures=True)

        if hasattr(self, "preview_executor"):
            self.preview_executor.shutdown(wait=False, cancel_futures=True)

        self.root.destroy()


# Create the application's main Tkinter window. 
# Input: test_mode - bool, whether deterministic test geometry should be used 
# Output: tk.Tk, configured main application window 
def create_window(test_mode: bool = False) -> tk.Tk: 
    """Create and configure the main application window. 

    Args: 
        test_mode: Whether to use deterministic geometry for GUI testing. 
        
    Returns: 
        The configured Tkinter root window. 
    """ 
    
    root = tk.Tk() 
    root.title("Daltonizer") 
    root.geometry("600x650") 
    root.minsize(600,650)
    if test_mode: 
        root.geometry("800x900+10+10")

    root.update_idletasks() 
    return root 
    
    
# Launch the Daltonizer application. 
# Input: test_mode - bool, whether deterministic test geometry should be used 
# Output: None, runs the Tkinter application until the window closes 
def main(test_mode: bool = False) -> None: 
    """
    Launch the Daltonizer application. 

    Args:
        test_mode: bool, whether deterministic test geometry should be used
    
    Returns: 
        None. 
    """ 
    root = create_window() 
    app = DaltonizerGUI(root) 
    root.mainloop() 
        
if __name__ == "__main__": 
    main("--test" in sys.argv)