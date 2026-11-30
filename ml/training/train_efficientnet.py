import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))
from train import main
sys.argv[1:1] = ["--arch", "efficientnet_b0"]
main()

