"""
纹理路径解析器

负责从各种来源（trimesh、MTL文件、URDF文件）解析纹理路径。
"""

import hashlib
import os
import xml.etree.ElementTree as ET
from typing import Optional

from unisis.engine.data.resolvers.mjcf_texture import lookup_mjcf_geom_texture
from unisis.engine.exceptions import TextureResolveError


class TextureResolver:
    """
    纹理路径解析器

    从多种来源解析纹理路径：
    1. trimesh visual material
    2. MTL 文件
    3. URDF 文件
    """

    def __init__(self, project_root: Optional[str] = None):
        """
        初始化纹理解析器

        Args:
            project_root: 项目根目录（可选，如果不提供则自动检测）
        """
        if project_root is None:
            plugin_dir = os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            )
            project_root = os.path.dirname(plugin_dir)
        self.project_root = project_root

    def get_texture_path(self, vis_geom, entity, link) -> Optional[str]:
        """
        获取纹理图片路径

        Args:
            vis_geom: VisualGeom 对象
            entity: Entity 对象
            link: Link 对象

        Returns:
            str: 纹理路径（相对路径）或 None
        """
        try:
            # Method 1: Get texture path from trimesh visual material
            if hasattr(vis_geom, "vmesh") and hasattr(vis_geom.vmesh, "trimesh"):
                trimesh = vis_geom.vmesh.trimesh
                if hasattr(trimesh, "visual") and trimesh.visual.defined:
                    visual = trimesh.visual
                    if hasattr(visual, "material") and visual.material is not None:
                        material = visual.material
                        # Check if there is texture image
                        if hasattr(material, "image") and material.image is not None:
                            # Try to get path from image object
                            if hasattr(material.image, "filename"):
                                image_path = material.image.filename
                                if image_path:
                                    return self._normalize_path(image_path)
                            # Embedded image (common for GLB): export to a local png for Unity.
                            embedded_path = self._export_embedded_image(material.image)
                            if embedded_path:
                                return embedded_path

                            # 如果没有filename，尝试从metadata获取mesh_path，然后查找MTL文件
                            if (
                                hasattr(vis_geom.vmesh, "metadata")
                                and vis_geom.vmesh.metadata
                            ):
                                mesh_path = vis_geom.vmesh.metadata.get("mesh_path")
                                if mesh_path:
                                    return self._get_texture_path_from_mtl(mesh_path)

            # Method 2: MJCF material -> texture file (LIBERO assets, etc.)
            if hasattr(entity, "_morph"):
                morph = entity._morph
                if type(morph).__name__ == "MJCF":
                    mjcf_tex = lookup_mjcf_geom_texture(
                        morph, vis_geom, link, self.project_root
                    )
                    if mjcf_tex:
                        return self._normalize_path(mjcf_tex)

            # Method 3: Get texture path from URDF file
            if hasattr(entity, "_morph"):
                morph = entity._morph
                morph_type_name = type(morph).__name__
                if morph_type_name == "URDF":
                    return self._get_texture_path_from_urdf(morph, link, vis_geom)

            return None

        except Exception as e:
            print(f"[TextureResolver] 获取纹理路径失败: {e}")
            return None

    def _export_embedded_image(self, image_obj) -> Optional[str]:
        """
        Export embedded image payload (e.g. GLB material image without filename) so Unity can load it.
        Returns project-root-relative path on success.
        """
        try:
            if image_obj is None:
                return None
            if not hasattr(image_obj, "save"):
                return None

            # Build a deterministic-ish name from image bytes/size to maximize cache reuse.
            digest_src = None
            if hasattr(image_obj, "tobytes"):
                try:
                    digest_src = image_obj.tobytes()
                except Exception:
                    digest_src = None
            if digest_src is None:
                digest_src = str(getattr(image_obj, "size", "")) + str(
                    getattr(image_obj, "mode", "")
                )
                digest_src = digest_src.encode("utf-8")
            digest = hashlib.sha1(digest_src).hexdigest()[:16]

            out_dir = os.path.join(self.project_root, "unity_mesh_data", "textures")
            os.makedirs(out_dir, exist_ok=True)
            out_abs = os.path.join(out_dir, f"embedded_{digest}.png")
            if not os.path.exists(out_abs):
                image_obj.save(out_abs, format="PNG")

            rel = os.path.relpath(out_abs, self.project_root).replace("\\", "/")
            return rel
        except Exception as e:
            print(f"[TextureResolver] 导出内嵌纹理失败: {e}")
            return None

    def _normalize_path(self, texture_path: str) -> Optional[str]:
        """
        规范化纹理路径为相对路径（相对于项目根目录）

        Args:
            texture_path: 纹理文件的绝对路径或相对路径

        Returns:
            str: 相对路径（相对于项目根目录）
        """
        try:
            if not texture_path:
                return None

            # 如果是绝对路径，转换为相对路径
            if os.path.isabs(texture_path):
                try:
                    rel_path = os.path.relpath(texture_path, self.project_root)
                    return rel_path.replace("\\", "/")
                except ValueError:
                    # 如果无法转换为相对路径，返回绝对路径
                    return texture_path.replace("\\", "/")
            else:
                # 已经是相对路径，直接返回
                return texture_path.replace("\\", "/")

        except Exception as e:
            print(f"[TextureResolver] 规范化纹理路径失败: {e}")
            return texture_path.replace("\\", "/") if texture_path else None

    def _get_texture_path_from_mtl(self, mesh_path: str) -> Optional[str]:
        """
        从MTL文件获取纹理路径

        Args:
            mesh_path: OBJ文件的路径

        Returns:
            str: 纹理路径（相对路径）或 None
        """
        try:
            if not mesh_path or not os.path.exists(mesh_path):
                return None

            mesh_dir = os.path.dirname(mesh_path)
            mesh_name = os.path.basename(mesh_path)

            # 查找对应的MTL文件（通常与OBJ文件同名）
            mtl_name = os.path.splitext(mesh_name)[0] + ".mtl"
            mtl_path = os.path.join(mesh_dir, mtl_name)

            if not os.path.exists(mtl_path):
                return None

            # 解析MTL文件，查找map_Kd（漫反射纹理）
            with open(mtl_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("map_Kd"):
                        # 提取纹理路径
                        texture_name = line.split(" ", 1)[1] if " " in line else None
                        if texture_name:
                            # 构建完整路径
                            texture_path = os.path.join(mesh_dir, texture_name)
                            if os.path.exists(texture_path):
                                # 转换为相对路径
                                rel_path = os.path.relpath(
                                    texture_path, self.project_root
                                )
                                return rel_path.replace("\\", "/")

            return None

        except Exception as e:
            print(f"[TextureResolver] 从MTL文件获取纹理路径失败: {e}")
            return None

    def _get_texture_path_from_urdf(self, morph, link, vis_geom) -> Optional[str]:
        """
        从URDF文件获取纹理路径

        Args:
            morph: URDF morph 对象
            link: Link 对象
            vis_geom: VisualGeom 对象

        Returns:
            str: 纹理路径（相对路径）或 None
        """
        try:
            # 获取 URDF 文件路径
            if not hasattr(morph, "file") or morph.file is None:
                return None

            urdf_file = morph.file
            if not isinstance(urdf_file, str):
                return None

            urdf_path = urdf_file

            # 如果路径是相对路径，尝试解析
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

            # 解析 URDF XML，查找纹理
            tree = ET.parse(urdf_path)
            root = tree.getroot()

            # 查找对应的 link
            link_name = link.name if hasattr(link, "name") else None
            if link_name is None:
                return None

            # 在 URDF 中查找 link
            link_elem = None
            for link_candidate in root.findall(".//{*}link"):
                if link_candidate.get("name") == link_name:
                    link_elem = link_candidate
                    break

            if link_elem is None:
                return None

            # 查找 visual 元素中的 texture
            visuals = link_elem.findall("{*}visual")
            for visual_elem in visuals:
                material_elem = visual_elem.find("{*}material")
                if material_elem is not None:
                    texture_elem = material_elem.find("{*}texture")
                    if texture_elem is not None and "filename" in texture_elem.attrib:
                        texture_filename = texture_elem.attrib["filename"]
                        # 构建完整路径
                        urdf_dir = os.path.dirname(urdf_path)
                        texture_path = os.path.join(urdf_dir, texture_filename)
                        if os.path.exists(texture_path):
                            # 转换为相对路径
                            rel_path = os.path.relpath(texture_path, self.project_root)
                            return rel_path.replace("\\", "/")

            return None

        except Exception as e:
            print(f"[TextureResolver] 从URDF获取纹理路径失败: {e}")
            return None
