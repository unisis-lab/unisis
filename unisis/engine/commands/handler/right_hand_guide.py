"""
Right Hand Guide Target Command Handler

接收 Unity 发来的单个世界坐标，作为右手末端 IK 的引导目标。
仅负责存储坐标，不在此处做 IK；主循环用 guide_state['right'] 做右手 IK、左手保持当前腕部。
"""

from typing import Any, Dict

import numpy as np

from unisis.engine.commands.handler.handler import Handler


class RightHandGuideTargetHandler(Handler):
    """
    右手引导目标：当收到 right_hand_guide_target 时，将 position 写入 guide_state['right']。
    主循环用该坐标做右手 IK，左手目标=当前腕部（保持不动）。
    """

    def __init__(self, guide_state: dict):
        """
        guide_state: 可变 dict，键 'right' 存右手目标 [x,y,z]，主循环读取。
        """
        self.guide_state = guide_state

    def can_handle(self, cmd: dict) -> bool:
        return cmd.get("command_type") == "right_hand_guide_target"

    def handle(self, cmd: dict, context: Dict[str, Any]) -> bool:
        pos = cmd.get("position")
        if pos is not None:
            arr = np.array(pos, dtype=np.float64).flatten()
            if arr.size >= 3:
                self.guide_state["right"] = arr[:3].copy()
        return True

    @property
    def priority(self) -> int:
        return 4

    @property
    def command_type(self) -> str:
        return "right_hand_guide_target"
