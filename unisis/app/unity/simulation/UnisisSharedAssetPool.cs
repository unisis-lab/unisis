using System;
using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Cross-<see cref="Sync"/> in-memory reuse for parsed mesh JSON, Unity <see cref="Mesh"/>, and <see cref="Texture2D"/>.
/// Disk cache still backs cold loads; this avoids re-read / re-parse / duplicate GPU mesh memory per scene.
/// </summary>
public static class UnisisSharedAssetPool
{
    sealed class MeshDataEntry
    {
        public string ContentHash;
        public Sync.MeshDataMessage Data;
    }

    static readonly object s_lock = new object();
    static readonly Dictionary<string, MeshDataEntry> s_meshDataByCacheKey =
        new Dictionary<string, MeshDataEntry>(StringComparer.Ordinal);
    static readonly Dictionary<string, Mesh> s_geomMeshesByKey =
        new Dictionary<string, Mesh>(StringComparer.Ordinal);
    static readonly Dictionary<string, Texture2D> s_texturesByCacheKey =
        new Dictionary<string, Texture2D>(StringComparer.Ordinal);

    public static string BuildGeomKey(string meshCacheKey, string contentHash, int linkIdxLocal, int geomIdx)
    {
        if (string.IsNullOrEmpty(meshCacheKey))
            return null;
        return meshCacheKey + "|" + (contentHash ?? string.Empty) + "|L" + linkIdxLocal + "|G" + geomIdx;
    }

    public static bool TryAcquireMeshData(string cacheKey, string contentHash, out Sync.MeshDataMessage meshData)
    {
        meshData = null;
        if (string.IsNullOrEmpty(cacheKey))
            return false;

        lock (s_lock)
        {
            if (!s_meshDataByCacheKey.TryGetValue(cacheKey, out MeshDataEntry entry) || entry?.Data == null)
                return false;
            if (!string.IsNullOrEmpty(contentHash) &&
                !string.IsNullOrEmpty(entry.ContentHash) &&
                !string.Equals(entry.ContentHash, contentHash, StringComparison.Ordinal))
            {
                // Same cache key, wire content_hash drift — geometry already parsed in memory.
                entry.ContentHash = contentHash;
            }

            meshData = ShallowCloneMeshData(entry.Data);
            return true;
        }
    }

    public static void StoreMeshData(string cacheKey, string contentHash, Sync.MeshDataMessage meshData)
    {
        if (string.IsNullOrEmpty(cacheKey) || meshData == null || meshData.links == null)
            return;

        lock (s_lock)
        {
            s_meshDataByCacheKey[cacheKey] = new MeshDataEntry
            {
                ContentHash = contentHash ?? string.Empty,
                Data = ShallowCloneMeshData(meshData),
            };
        }
    }

    static Sync.MeshDataMessage ShallowCloneMeshData(Sync.MeshDataMessage src)
    {
        if (src == null)
            return null;
        return new Sync.MeshDataMessage
        {
            type = src.type,
            entity_idx = src.entity_idx,
            entity_uid = src.entity_uid,
            entity_name = src.entity_name,
            links = src.links,
        };
    }

    public static Mesh GetOrCreateGeomMesh(string geomKey, Func<Mesh> factory)
    {
        if (factory == null)
            return null;
        if (string.IsNullOrEmpty(geomKey))
            return factory();

        lock (s_lock)
        {
            if (s_geomMeshesByKey.TryGetValue(geomKey, out Mesh existing) && existing != null)
                return existing;

            Mesh created = factory();
            if (created != null)
                s_geomMeshesByKey[geomKey] = created;
            return created;
        }
    }

    public static bool TryGetTexture(string cacheKey, out Texture2D texture)
    {
        texture = null;
        if (string.IsNullOrEmpty(cacheKey))
            return false;
        lock (s_lock)
        {
            if (!s_texturesByCacheKey.TryGetValue(cacheKey, out texture) || texture == null)
                return false;
            return true;
        }
    }

    public static void StoreTexture(string cacheKey, Texture2D texture)
    {
        if (string.IsNullOrEmpty(cacheKey) || texture == null)
            return;
        lock (s_lock)
        {
            if (s_texturesByCacheKey.TryGetValue(cacheKey, out Texture2D existing) && existing != null && existing != texture)
                return;
            s_texturesByCacheKey[cacheKey] = texture;
        }
    }
}
