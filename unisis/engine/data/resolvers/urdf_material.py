"""
URDF 材质解析器

负责从 URDF 文件中解析材质颜色信息。
"""

import os
import xml.etree.ElementTree as ET
from typing import Optional

import numpy as np

from unisis.engine.exceptions import URDFParseError


class URDFMaterialResolver:
    """
    URDF 材质解析器

    从 URDF 文件中解析材质颜色（RGBA）。
    """

    def __init__(self, project_root: Optional[str] = None):
        """
        初始化 URDF 材质解析器

        Args:
            project_root: 项目根目录（可选，如果不提供则自动检测）
        """
        if project_root is None:
            plugin_dir = os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            )
            project_root = os.path.dirname(plugin_dir)
        self.project_root = project_root

    def get_material_color(self, morph, link, vis_geom) -> Optional[np.ndarray]:
        """
        从 URDF 文件中获取材质颜色

        Args:
            morph: URDF morph 对象
            link: Link 对象
            vis_geom: VisualGeom 对象

        Returns:
            numpy array (RGBA) 或 None
        """
        try:
            # Get URDF file path
            if not hasattr(morph, "file") or morph.file is None:
                return None

            urdf_file = morph.file
            if not isinstance(urdf_file, str):
                return None

            urdf_path = urdf_file

            # If path is relative, try to resolve
            if not os.path.isabs(urdf_path):
                possible_paths = [
                    os.path.join(
                        self.project_root, "genesis", "assets", "urdf", urdf_path
                    ),
                    os.path.join(self.project_root, urdf_path),
                    urdf_path,
                ]
                for path in possible_paths:
                    if os.path.exists(path):
                        urdf_path = path
                        break
                else:
                    return None

            if not os.path.exists(urdf_path):
                return None

            # Parse URDF XML
            tree = ET.parse(urdf_path)
            root = tree.getroot()

            # 查找对应的 link
            link_name = link.name if hasattr(link, "name") else None
            if link_name is None:
                return None

            # 在 URDF 中查找 link（使用通配符处理命名空间）
            link_elem = None
            for link_elem_candidate in root.findall(".//{*}link"):
                if link_elem_candidate.get("name") == link_name:
                    link_elem = link_elem_candidate
                    break

            if link_elem is None:
                return None

            # 查找 visual 元素（可能有多个，尝试匹配）
            visuals = link_elem.findall("{*}visual")
            if len(visuals) == 0:
                return None

            # 使用第一个 visual
            visual_elem = visuals[0] if len(visuals) > 0 else None

            # 查找 material 元素
            if visual_elem is not None:
                material_elem = visual_elem.find("{*}material")
                if material_elem is not None:
                    # 查找 color 元素
                    color_elem = material_elem.find("{*}color")
                    if color_elem is not None:
                        if "rgba" in color_elem.attrib:
                            # 解析 RGBA 颜色字符串（格式： "r g b a"）
                            rgba_str = color_elem.attrib["rgba"]
                            rgba_values = [float(x) for x in rgba_str.split()]
                            if len(rgba_values) >= 3:
                                # 确保是4个值（RGBA）
                                if len(rgba_values) < 4:
                                    rgba_values.append(1.0)
                                return np.array(rgba_values[:4], dtype=np.float32)

            # 如果当前 visual 没有 material，尝试查找全局 material
            material_name = None
            if visual_elem is not None:
                material_elem = visual_elem.find("{*}material")
                if material_elem is not None and "name" in material_elem.attrib:
                    material_name = material_elem.attrib["name"]

            if material_name:
                # 在 robot 级别查找 material（使用通配符处理命名空间）
                for material in root.findall(".//{*}material"):
                    if material.get("name") == material_name:
                        color_elem = material.find("{*}color")
                        if color_elem is not None and "rgba" in color_elem.attrib:
                            rgba_str = color_elem.attrib["rgba"]
                            rgba_values = [float(x) for x in rgba_str.split()]
                            if len(rgba_values) >= 3:
                                if len(rgba_values) < 4:
                                    rgba_values.append(1.0)
                                return np.array(rgba_values[:4], dtype=np.float32)

            return None

        except Exception as e:
            print(f"[URDFMaterialResolver] 从URDF获取材质颜色失败: {e}")
            return None
