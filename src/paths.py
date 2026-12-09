"""Local, Google Colab, and Drive path helpers."""

from __future__ import annotations

from pathlib import Path


def detect_runtime() -> str:
    """Return 'colab' if running on Google Colab. Otherwise, return 'local'."""
    try:
        import google.colab
        return "colab"
    except ImportError:
        return "local"


def project_root() -> Path:
    """Root repo is parent of folder src/."""
    return Path(__file__).resolve().parent.parent


def default_config_path() -> Path:
    return project_root() / "configs" / "baseline.yaml"


def default_splits_dir() -> Path:
    path = project_root() / "data" / "splits"
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_data_root(override: str | Path | None = None) -> Path:
    """
    A folder containing class subfolders (bacterial_leaf_blight, ..., tungro).

    Priority:
    1. Override from notebook (DATA_ROOT)
    2. Colab Drive (if available)
    3. Local: <repo>/data/raw/rice_leaf_diseases
    """
    if override is not None and str(override).strip():
        return Path(override).expanduser().resolve()

    if detect_runtime() == "colab":
        drive_candidates = [
            Path("/content/drive/MyDrive/Projects/rice-leaf-disease/data/raw/rice_leaf_diseases"),
            Path("/content/rice-leaf-disease/data/raw/rice_leaf_diseases"),
            Path("/content/Projects/rice-leaf-disease/data/raw/rice_leaf_diseases"),
        ]
        for candidate in drive_candidates:
            if candidate.exists():
                return candidate.resolve()

    return (project_root() / "data" / "raw" / "rice_leaf_diseases").resolve()


def resolve_experiments_dir(override: str | Path | None = None) -> Path:
    """ Artifact run storage folder. 

    Priority: 
    1. Override of notebook (EXPERIMENTS_DIR) 
    2. Colab Drive .../MyDrive/Projects/rice-leaf-disease/experiments 
    3. Local: <repo>/experiments 
    """
    if override is not None and str(override).strip():
        path = Path(override).expanduser().resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path

    if detect_runtime() == "colab" and Path("/content/drive/MyDrive").exists():
        path = Path("/content/drive/MyDrive/Projects/rice-leaf-disease/experiments")
        path.mkdir(parents=True, exist_ok=True)
        return path

    path = (project_root() / "experiments").resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def make_run_dir(run_name: str, experiments_dir: str | Path | None = None) -> Path:
    """Create experiments/<run_name>/ for one training run."""
    base = resolve_experiments_dir(experiments_dir)
    run_dir = base / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir