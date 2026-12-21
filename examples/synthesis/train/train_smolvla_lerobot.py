#!/usr/bin/env python
"""Run the official LeRobot trainer using its native CLI options.

See examples/advanced.md for the SmolVLA preset and migration from the former
Unisis-specific arguments. Dataset loading, processors, optimization, checkpoint
saving and resume are owned by LeRobot, not reimplemented here.
"""


def main():
    from lerobot.scripts.lerobot_train import main as lerobot_main

    return lerobot_main()


if __name__ == "__main__":
    main()
