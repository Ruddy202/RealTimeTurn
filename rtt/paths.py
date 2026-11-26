import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _location(flag, env, default):
    argv = sys.argv
    for i, arg in enumerate(argv):
        if arg == flag and i + 1 < len(argv):
            value = argv[i + 1]
            del argv[i : i + 2]
            return Path(value).expanduser()
        if arg.startswith(flag + "="):
            value = arg.split("=", 1)[1]
            del argv[i]
            return Path(value).expanduser()
    return Path(os.environ[env]).expanduser() if env in os.environ else default


AMI_ROOT = _location("--ami-root", "RTT_AMI_ROOT", ROOT / "corpora/AMI")
ALIMEETING_ROOT = _location("--alimeeting-root", "RTT_ALIMEETING_ROOT", ROOT / "corpora/AliMeeting")
DATA_DIR = _location("--data-dir", "RTT_DATA_DIR", ROOT / "data")
MODELS = _location("--models-dir", "RTT_MODELS_DIR", DATA_DIR / "models")
RESULTS = _location("--results-dir", "RTT_RESULTS_DIR", ROOT / "results")
WEIGHTS = _location("--weights-dir", "RTT_WEIGHTS_DIR", ROOT / "weights")
DEMO_CLIPS = ROOT / "data/demo_clips"
CONFIGS = ROOT / "configs"
PROC = DATA_DIR / "processed"


def audio_path(relative):
    relative = str(relative)
    for prefix, base in (("AMI_Dataset/", AMI_ROOT), ("AliMeeting_Dataset/", ALIMEETING_ROOT)):
        if relative.startswith(prefix):
            return base / relative[len(prefix) :]
    path = Path(relative)
    return path if path.is_absolute() else ROOT / path


def data_path(relative):
    relative = str(relative)
    prefix = "data/processed/"
    if relative.startswith(prefix):
        return PROC / relative[len(prefix) :]
    path = Path(relative)
    return path if path.is_absolute() else ROOT / path


XLSR_MODEL = os.environ.get("RTT_XLSR_MODEL", "facebook/wav2vec2-xls-r-300m")
QWEN_MODEL = os.environ.get("RTT_QWEN_MODEL", "Qwen/Qwen2.5-0.5B")
NEMOTRON_MODEL = os.environ.get("RTT_NEMOTRON_MODEL", "nvidia/nemotron-3.5-asr-streaming-0.6b")


def model_file(model, name):
    if Path(model).is_dir():
        return Path(model) / name
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(model, name))
