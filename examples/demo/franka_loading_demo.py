"""Independent Genesis loading cell; see franka_loading/README.md."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
# Default presentation path imports only the standard-library replay server.
import argparse
selector = argparse.ArgumentParser(add_help=False)
selector.add_argument('--mode', default='replay', choices=['replay','idle','load'])
selected, _ = selector.parse_known_args()
if selected.mode == 'replay':
    from examples.demo.franka_loading.replay import main
else:
    from examples.demo.franka_loading.run import main
if __name__ == '__main__':
    main()
