"""
Mesh chunking tool: Automatically splits oversized meshes into multiple smaller meshes
Used to avoid Unity 16-bit index limitations, even with UInt32 enabled there may be other limitations
"""
import numpy as np
from typing import Dict, List, Tuple, Any


class MeshChunker:
    """Chunks large meshes by vertex count"""
    
    def __init__(self, max_vertices_per_chunk: int = 60000):
        """
        Args:
            max_vertices_per_chunk: Maximum vertices per chunk (default 60000, leaving safety margin)
        """
        self.max_vertices = max_vertices_per_chunk
    
    def should_chunk(self, vertex_count: int) -> bool:
        """Determine if chunking is needed"""
        return vertex_count > self.max_vertices
    
    def chunk_mesh(
        self,
        vertices: np.ndarray,  # shape (n, 3)
        faces: np.ndarray,     # shape (m, 3), 0-based indices
        normals: np.ndarray = None,  # shape (n, 3) or None
        uvs: np.ndarray = None,      # shape (n, 2) or None
    ) -> List[Dict[str, Any]]:
        """
        Chunk large mesh

        Returns:
            List of chunk dicts, each containing:
            - vertices: np.ndarray
            - faces: np.ndarray
            - normals: np.ndarray or None
            - uvs: np.ndarray or None
        """
        n_verts = len(vertices)
        
        if not self.should_chunk(n_verts):
            # No chunking needed, return original data
            return [{
                "vertices": vertices,
                "faces": faces,
                "normals": normals,
                "uvs": uvs,
            }]
        
        # Strategy: Group by faces to ensure each chunk's vertex count doesn't exceed max_vertices
        # 1. Traverse all faces, assign chunk_id to each face
        # 2. Greedy strategy: try to fill current chunk as much as possible
        
        face_to_chunk = {}  # face_idx -> chunk_id
        chunk_verts = {}    # chunk_id -> set of vertex indices
        current_chunk = 0
        chunk_verts[current_chunk] = set()
        
        for face_idx, face in enumerate(faces):
            # Vertices referenced by this face
            face_vert_set = set(face)
            
            # If adding to current chunk would exceed limit, start new chunk
            new_verts = face_vert_set - chunk_verts[current_chunk]
            if len(chunk_verts[current_chunk]) + len(new_verts) > self.max_vertices:
                current_chunk += 1
                chunk_verts[current_chunk] = set()

            # Assign face to current chunk
            face_to_chunk[face_idx] = current_chunk
            chunk_verts[current_chunk].update(face_vert_set)
        
        # 2. Build independent vertices/faces/normals/uvs for each chunk
        n_chunks = current_chunk + 1
        chunks = []

        for chunk_id in range(n_chunks):
            # Get all vertex indices for this chunk (global)
            vert_indices = sorted(chunk_verts[chunk_id])
            old_to_new = {old_idx: new_idx for new_idx, old_idx in enumerate(vert_indices)}

            # Extract vertex data
            chunk_vertices = vertices[vert_indices]
            chunk_normals = normals[vert_indices] if normals is not None else None
            chunk_uvs = uvs[vert_indices] if uvs is not None else None
            
            # Extract and remap face indices
            chunk_face_indices = [
                face_idx for face_idx, cid in face_to_chunk.items() if cid == chunk_id
            ]
            chunk_faces = []
            for face_idx in chunk_face_indices:
                old_face = faces[face_idx]
                new_face = [old_to_new[v] for v in old_face]
                chunk_faces.append(new_face)
            chunk_faces = np.array(chunk_faces, dtype=faces.dtype)
            
            chunks.append({
                "vertices": chunk_vertices,
                "faces": chunk_faces,
                "normals": chunk_normals,
                "uvs": chunk_uvs,
            })
        
        return chunks


def chunk_geom_data(
    geom_data: Dict[str, Any],
    chunker: MeshChunker = None
) -> List[Dict[str, Any]]:
    """
    Chunk a single geom_data

    Args:
        geom_data: Single geom dict (containing vertices, faces, normals, uvs, etc.)
        chunker: MeshChunker instance (optional)

    Returns:
        List of geom_data dicts (if no chunking needed, returns list of length 1)
    """
    if chunker is None:
        chunker = MeshChunker()

    # Extract and reshape data
    vertices_flat = np.array(geom_data["vertices"], dtype=np.float32)
    faces_flat = np.array(geom_data["faces"], dtype=np.int32)
    vertices = vertices_flat.reshape(-1, 3)
    faces = faces_flat.reshape(-1, 3)
    
    normals = None
    if "normals" in geom_data and geom_data["normals"]:
        normals_flat = np.array(geom_data["normals"], dtype=np.float32)
        normals = normals_flat.reshape(-1, 3)
    
    uvs = None
    if "uvs" in geom_data and geom_data["uvs"]:
        uvs_flat = np.array(geom_data["uvs"], dtype=np.float32)
        uvs = uvs_flat.reshape(-1, 2)
    
    # Chunking
    chunks = chunker.chunk_mesh(vertices, faces, normals, uvs)

    # Build new geom_data list
    result = []
    for i, chunk in enumerate(chunks):
        new_geom = geom_data.copy()
        new_geom["vertices"] = chunk["vertices"].flatten().tolist()
        new_geom["faces"] = chunk["faces"].flatten().tolist()
        if chunk["normals"] is not None:
            new_geom["normals"] = chunk["normals"].flatten().tolist()
        else:
            new_geom.pop("normals", None)
        if chunk["uvs"] is not None:
            new_geom["uvs"] = chunk["uvs"].flatten().tolist()
        else:
            new_geom.pop("uvs", None)
        
        # If chunking result, modify geom_idx to distinguish (add suffix)
        if len(chunks) > 1:
            original_idx = geom_data["geom_idx"]
            new_geom["geom_idx"] = f"{original_idx}_chunk{i}"
        
        result.append(new_geom)
    
    return result
