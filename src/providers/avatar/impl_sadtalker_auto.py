from __future__ import annotations

import shutil
import sys
from pathlib import Path
from subprocess import run as subprocess_run

from src.providers.avatar.base import AvatarClient

_BASE_DIR = Path.home() / ".local" / "share" / "sadtalker"
_GITHUB_REPO = "https://github.com/OpenTalker/SadTalker.git"
_HF_WEIGHTS_REPO = "vinthony/SadTalker"

# Lite-mode weights: ~400 MB total, skips the 2 GB facevid2vid model.
# This produces good results for portrait-to-talking-head animation.
_LITE_WEIGHTS = [
    "epoch_20.pth",
    "auido2exp_00300-model.pth",
    "auido2pose_00140-model.pth",
    "mapping_00109-model.pth.tar",
    "mapping_00229-model.pth.tar",
    "facevid2vid_00189-model.pth.tar",   # 2 GB — core face rendering model
    "BFM_Fitting/01_MorphableModel.mat",
    "BFM_Fitting/BFM09_model_info.mat",
    "BFM_Fitting/BFM_exp_idx.mat",
    "BFM_Fitting/BFM_front_idx.mat",
    "BFM_Fitting/Exp_Pca.bin",
    "BFM_Fitting/facemodel_info.mat",
    "BFM_Fitting/select_vertex_id.mat",
    "BFM_Fitting/similarity_Lm3D_all.mat",
    "BFM_Fitting/std_exp.txt",
    "hub/checkpoints/2DFAN4-cd938726ad.zip",
    "hub/checkpoints/s3fd-619a316812.pth",
    "shape_predictor_68_face_landmarks.dat",
]

_DEPS = [
    "opencv-python",
    "face_alignment",
    "facexlib",
    "imageio",
    "imageio-ffmpeg",
    "librosa",
    "scipy",
    "scikit-image",
    "kornia",
    "pydub",
    "yacs",
    "tqdm",
    # Note: basicsr / gfpgan fail on Python 3.14 — skip face enhancement
]


class SadTalkerAutoClient(AvatarClient):
    """Fully local SadTalker lip-sync with automated first-time setup.

    On first use:
      1. Clones OpenTalker/SadTalker to ~/.local/share/sadtalker/repo
      2. Downloads ~2.7 GB of model weights from vinthony/SadTalker on HuggingFace
      3. Installs SadTalker Python dependencies into the current venv

    All subsequent uses start instantly from the local cache.
    No API key required. Runs on Apple Silicon MPS.

    Usage:
        client = SadTalkerAutoClient()
        clip = client.generate_talking_head(
            face_image_path=Path("presenter.jpg"),
            audio_wav_path=Path("narration.wav"),
            output_path=Path("output/avatar_0000.mp4"),
        )
    """

    def __init__(
        self,
        device: str = "mps",            # "mps" (Apple Silicon), "cuda", "cpu"
        preprocess: str = "crop",        # "crop" fills the frame with the face — lip-sync is clearly visible
        still_mode: bool = False,        # True = reduce head motion
        size: int = 256,                 # 256 or 512 (512 = higher quality, slower)
        enhancer: str | None = None,     # None (basicsr/gfpgan not compatible with Python 3.14)
        base_dir: Path = _BASE_DIR,
    ):
        self.device = device
        self.preprocess = preprocess
        self.still_mode = still_mode
        self.size = size
        self.enhancer = enhancer
        self.base_dir = base_dir

    # ------------------------------------------------------------------ #
    # Public interface                                                     #
    # ------------------------------------------------------------------ #

    def generate_talking_head(
        self,
        *,
        face_image_path: Path,
        audio_wav_path: Path,
        output_path: Path,
    ) -> Path:
        repo_dir, ckpt_dir = self._ensure_setup()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = output_path.parent / f"_st_{output_path.stem}"
        tmp_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable,
            str(repo_dir / "inference.py"),
            "--source_image", str(face_image_path.absolute()),
            "--driven_audio", str(audio_wav_path.absolute()),
            "--result_dir", str(tmp_dir.absolute()),
            "--checkpoint_dir", str(ckpt_dir.absolute()),
            "--preprocess", self.preprocess,
            "--size", str(self.size),
        ]
        # SadTalker auto-detects CUDA/MPS; only flag when forcing CPU.
        if self.device == "cpu":
            cmd.append("--cpu")
        if self.still_mode:
            cmd.append("--still")
        if self.enhancer:
            cmd += ["--enhancer", self.enhancer]

        print(f"  SadTalker: animating {face_image_path.name} with {audio_wav_path.name}...")
        result = subprocess_run(cmd, check=False, cwd=str(repo_dir))
        if result.returncode != 0:
            raise RuntimeError(
                f"SadTalker inference failed (exit {result.returncode}). "
                f"Check output above for details.\n"
                f"Tip: try --avatar-backend static to bypass SadTalker."
            )

        videos = sorted(tmp_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not videos:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise RuntimeError("SadTalker produced no .mp4 output in result_dir")

        videos[0].rename(output_path)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return output_path

    # ------------------------------------------------------------------ #
    # Setup helpers                                                        #
    # ------------------------------------------------------------------ #

    def _ensure_setup(self) -> tuple[Path, Path]:
        """Clone repo, download weights, install deps. Idempotent."""
        repo_dir = self.base_dir / "repo"
        ckpt_dir = self.base_dir / "checkpoints"

        if not (repo_dir / "inference.py").exists():
            print("SadTalker: cloning repo (one-time)...")
            self.base_dir.mkdir(parents=True, exist_ok=True)
            result = subprocess_run(
                ["git", "clone", "--depth=1", _GITHUB_REPO, str(repo_dir)],
                check=False,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    "Failed to clone SadTalker. Check your internet connection.\n"
                    f"  git clone {_GITHUB_REPO}"
                )
            self._patch_numpy2(repo_dir)

        if not (ckpt_dir / "epoch_20.pth").exists():
            print("SadTalker: downloading weights (~400 MB, one-time)...")
            self._download_weights(ckpt_dir)

        self._install_deps()
        return repo_dir, ckpt_dir

    def _download_weights(self, ckpt_dir: Path) -> None:
        try:
            from huggingface_hub import hf_hub_download  # type: ignore
        except ImportError as exc:
            raise RuntimeError("huggingface_hub not installed. Run: pip install '.[image]'") from exc

        for filename in _LITE_WEIGHTS:
            dest = ckpt_dir / filename
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            print(f"  downloading {filename}...")
            hf_hub_download(
                repo_id=_HF_WEIGHTS_REPO,
                filename=filename,
                local_dir=str(ckpt_dir),
                local_dir_use_symlinks=False,
            )

    @staticmethod
    def _patch_numpy2(repo_dir: Path) -> None:
        """Patch SadTalker source for NumPy 2.x and optional-dep compatibility."""
        replacements = [
            # NumPy 2.x: removed deprecated scalar type aliases
            # Handle both .astype(np.float) and .astype(np.float, copy=False) forms
            ("np.VisibleDeprecationWarning", "DeprecationWarning"),
            ("np.bool,", "bool,"),
            ("np.bool)", "bool)"),
            ("np.int,", "int,"),
            ("np.int)", "int)"),
            ("np.float,", "float,"),
            ("np.float)", "float)"),
            ("np.complex,", "complex,"),
            ("np.complex)", "complex)"),
            ("np.object,", "object,"),
            ("np.object)", "object)"),
            ("np.str,", "str,"),
            ("np.str)", "str)"),
            # gfpgan: make top-level import optional (guard against double-patch)
            (
                "\nfrom gfpgan import GFPGANer\n",
                "\ntry:\n    from gfpgan import GFPGANer\nexcept ImportError:\n    GFPGANer = None\n",
            ),
            # preprocess.py: t[0]/t[1] may be multi-dim in NumPy 2.x — use .flat[]
            (
                "left = (w/2 - target_size/2 + float((t[0] - w0/2)*s)).astype(np.int32)",
                "left = int(w/2 - target_size/2 + (float(np.asarray(t).flat[0]) - w0/2)*s)",
            ),
            (
                "up = (h/2 - target_size/2 + float((h0/2 - t[1])*s)).astype(np.int32)",
                "up = int(h/2 - target_size/2 + (h0/2 - float(np.asarray(t).flat[1]))*s)",
            ),
            # Intermediate patches from the manual fix sequence
            (
                "left = int(w/2 - target_size/2 + float(float(t[0]) - w0/2)*s)",
                "left = int(w/2 - target_size/2 + (float(np.asarray(t).flat[0]) - w0/2)*s)",
            ),
            (
                "up = int(h/2 - target_size/2 + float(h0/2 - float(t[1]))*s)",
                "up = int(h/2 - target_size/2 + (h0/2 - float(np.asarray(t).flat[1]))*s)",
            ),
            ("w = (w0*s).astype(np.int32)", "w = int(w0*s)"),
            ("h = (h0*s).astype(np.int32)", "h = int(h0*s)"),
            # trans_params: t[0]/t[1] are arrays in NumPy 2.x
            (
                "trans_params = np.array([w0, h0, s, t[0], t[1]])",
                "trans_params = np.array([w0, h0, s, float(np.asarray(t).flat[0]), float(np.asarray(t).flat[1])])",
            ),
            # preprocess.py hsplit float extraction
            (
                "trans_params = np.array([float(item) for item in np.hsplit(trans_params, 5)]).astype(np.float32)",
                "trans_params = np.array([float(np.asarray(item).flat[0]) for item in np.hsplit(trans_params, 5)]).astype(np.float32)",
            ),
            # make_coordinate_grid: pass tensor instead of type string for MPS compat
            (
                "grid = make_coordinate_grid(shape[2:], heatmap.type()).unsqueeze_(0).unsqueeze_(0)",
                "grid = make_coordinate_grid(shape[2:], heatmap).unsqueeze_(0).unsqueeze_(0)",
            ),
            (
                "coordinate_grid = make_coordinate_grid(spatial_size, mean.type())",
                "coordinate_grid = make_coordinate_grid(spatial_size, mean)",
            ),
            (
                "identity_grid = make_coordinate_grid((d, h, w), type=kp_source['value'].type())",
                "identity_grid = make_coordinate_grid((d, h, w), type=kp_source['value'])",
            ),
            # make_coordinate_grid function body: support tensor arg (not just type string)
            (
                "def make_coordinate_grid(spatial_size, type):\n    d, h, w = spatial_size\n    x = torch.arange(w).type(type)\n    y = torch.arange(h).type(type)\n    z = torch.arange(d).type(type)",
                "def make_coordinate_grid(spatial_size, type):\n    if hasattr(type, 'device'):\n        _dev, _dt = type.device, type.dtype\n        def _cast(t): return t.to(device=_dev, dtype=_dt)\n    else:\n        def _cast(t): return t.type(type) if not str(type).startswith('torch.mps') else t.float()\n    d, h, w = spatial_size\n    x = _cast(torch.arange(w))\n    y = _cast(torch.arange(h))\n    z = _cast(torch.arange(d))",
            ),
            # MPS device detection in inference.py
            (
                "    if torch.cuda.is_available() and not args.cpu:\n        args.device = \"cuda\"\n    else:\n        args.device = \"cpu\"",
                "    if torch.cuda.is_available() and not args.cpu:\n        args.device = \"cuda\"\n    elif hasattr(torch.backends, \"mps\") and torch.backends.mps.is_available() and not args.cpu:\n        args.device = \"mps\"\n    else:\n        args.device = \"cpu\"",
            ),
        ]
        import re as _re
        for py_file in repo_dir.rglob("*.py"):
            try:
                text = py_file.read_text(encoding="utf-8", errors="ignore")
                patched = text
                for old, new in replacements:
                    patched = patched.replace(old, new)
                # Broad MPS fix: tensor.type(other.type()) → tensor.to(other)
                patched = _re.sub(
                    r'\.type\((\w+(?:\[.+?\])?(?:\.\w+)*?)\.type\(\)\)',
                    r'.to(\1)', patched
                )
                patched = _re.sub(
                    r'\)\.type\(([^)]+)\.type\(\)\)',
                    r').to(\1)', patched
                )
                if patched != text:
                    py_file.write_text(patched, encoding="utf-8")
            except OSError:
                pass
        # Clear pycache so patches take effect immediately
        import shutil as _shutil
        for d in repo_dir.rglob("__pycache__"):
            _shutil.rmtree(d, ignore_errors=True)

    def _install_deps(self) -> None:
        """Install SadTalker Python dependencies into the current venv (idempotent)."""
        # Install each dep individually so one failure doesn't block the rest.
        for dep in _DEPS:
            subprocess_run(
                [sys.executable, "-m", "pip", "install", "-q",
                 "--exists-action", "i", dep],
                check=False,
            )
