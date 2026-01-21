import time
import importlib.util
from rich.live import Live
from rich.table import Table
from rich.progress import Progress, BarColumn, TextColumn, TimeElapsedColumn

packages = [
    "pyttsx3", "nvidia-cusparselt-cu12", "mpmath", "face-recognition-models",
    "dlib", "urllib3", "typing-extensions", "triton", "tqdm", "sympy",
    "sniffio", "six", "pyyaml", "pyparsing", "psutil", "polars-runtime-32",
    "pillow", "packaging", "nvidia-nvtx-cu12", "nvidia-nvshmem-cu12",
    "nvidia-nvjitlink-cu12", "nvidia-nccl-cu12", "nvidia-curand-cu12",
    "nvidia-cufile-cu12", "nvidia-cuda-runtime-cu12",
    "nvidia-cuda-nvrtc-cu12", "nvidia-cuda-cupti-cu12",
    "nvidia-cublas-cu12", "numpy", "networkx", "MarkupSafe", "kiwisolver",
    "jiter", "idna", "h11", "fsspec", "fonttools", "filelock", "distro",
    "cycler", "Click", "charset_normalizer", "certifi", "annotated-types",
    "typing-inspection", "scipy", "requests", "python-dateutil",
    "pytesseract", "pydantic-core", "polars", "opencv-python",
    "nvidia-cusparse-cu12", "nvidia-cufft-cu12", "nvidia-cudnn-cu12",
    "jinja2", "httpcore", "face_recognition", "contourpy", "anyio",
    "pydantic", "nvidia-cusolver-cu12", "matplotlib", "httpx", "torch",
    "openai", "ultralytics-thop", "torchvision", "ultralytics"
]

def is_installed(pkg):
    """Return True if importable, False otherwise."""
    return importlib.util.find_spec(pkg.replace("-", "_")) is not None

def build_table(status_dict):
    table = Table(title="Python Package Installation Status", expand=True)
    table.add_column("Package", justify="left")
    table.add_column("Status", justify="center")
    table.add_column("Progress", justify="center")

    for pkg, state in status_dict.items():
        status = "Installed" if state["installed"] else "Missing"
        progress = f"{state['progress']}%"
        table.add_row(pkg, status, progress)

    return table

def main():
    status = {pkg: {"installed": False, "progress": 0} for pkg in packages}

    with Live(refresh_per_second=10) as live:
        for pkg in packages:
            # Simulate progress animation
            for p in range(0, 101, 20):
                status[pkg]["progress"] = p
                live.update(build_table(status))
                time.sleep(0.05)

            # Actual check
            status[pkg]["installed"] = is_installed(pkg)
            status[pkg]["progress"] = 100
            live.update(build_table(status))
            time.sleep(0.1)

        # Final stable table
        live.update(build_table(status))

if __name__ == "__main__":
    main()
