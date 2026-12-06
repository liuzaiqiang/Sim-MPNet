"""统一公共资产路径：与指定 EMCAD 分支一致，以项目根目录为起点向上四级，而非调用终端的 cwd。"""
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SHARED_ROOT = PROJECT_ROOT.joinpath("..", "..", "..", "..").resolve()
DEFAULT_DATA_DIR = SHARED_ROOT / "data"
DEFAULT_PRETRAINED_DIR = SHARED_ROOT / "pretrained_pth" / "maxvit"
