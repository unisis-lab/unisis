using System;
using System.IO;
using System.Text;
using UnityEngine;

/// <summary>
/// On-disk cache for mesh JSON and textures keyed by backend relative paths (e.g. unity_mesh_data/mesh_*.json).
/// </summary>
public static class UnisisAssetDiskCache
{
    const string CacheFolderName = "unity_mesh_cache";
    const string MeshesFolder = "meshes";
    const string TexturesFolder = "textures";
    const string ScenesFolder = "scenes";

    static string _cacheRoot;
    static bool _initialized;

    public static string CacheRoot
    {
        get
        {
            EnsureInitialized();
            return _cacheRoot;
        }
    }

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void AutoInit()
    {
        EnsureInitialized();
    }

    static void EnsureInitialized()
    {
        if (_initialized)
            return;
        _cacheRoot = ResolveCacheRoot();
        Directory.CreateDirectory(Path.Combine(_cacheRoot, MeshesFolder));
        Directory.CreateDirectory(Path.Combine(_cacheRoot, TexturesFolder));
        Directory.CreateDirectory(Path.Combine(_cacheRoot, ScenesFolder));
        _initialized = true;
    }

    static string ResolveCacheRoot()
    {
        if (!Application.isEditor)
            return Path.Combine(Application.persistentDataPath, CacheFolderName);

        if (!string.IsNullOrEmpty(Application.dataPath))
        {
            string parent = Path.GetDirectoryName(Application.dataPath);
            if (!string.IsNullOrEmpty(parent))
                return Path.Combine(parent, CacheFolderName);
        }

        return Path.Combine(Directory.GetCurrentDirectory(), CacheFolderName);
    }

    /// <summary>Stable mesh key from Python file_path_relative (preferred).</summary>
    public static string NormalizeMeshCacheKey(string filePathRelative, string meshUrlFallback)
    {
        string key = SanitizeRelativeKey(filePathRelative);
        if (!string.IsNullOrEmpty(key))
            return key;

        if (string.IsNullOrWhiteSpace(meshUrlFallback))
            return null;

        if (!Uri.TryCreate(meshUrlFallback, UriKind.Absolute, out Uri uri))
            return null;

        string name = Path.GetFileName(uri.LocalPath);
        if (string.IsNullOrEmpty(name))
            return null;

        return $"_url/{name}";
    }

    /// <summary>Stable texture key from backend texture_path.</summary>
    public static string NormalizeTextureCacheKey(string texturePath)
    {
        if (string.IsNullOrWhiteSpace(texturePath))
            return null;

        string normalized = texturePath.Replace('\\', '/').Trim();
        int marker = normalized.IndexOf("unity_mesh_data/textures/", StringComparison.Ordinal);
        if (marker >= 0)
            return SanitizeRelativeKey(normalized.Substring(marker));

        if (Path.IsPathRooted(texturePath))
            return SanitizeRelativeKey($"unity_mesh_data/textures/{Path.GetFileName(texturePath)}");

        return SanitizeRelativeKey($"unity_mesh_data/textures/{Path.GetFileName(normalized)}");
    }

    public static bool TryReadMeshJson(string cacheKey, out string json)
    {
        EnsureInitialized();
        json = null;
        string path = GetMeshDiskPath(cacheKey);
        if (string.IsNullOrEmpty(path) || !File.Exists(path))
            return false;

        try
        {
            json = File.ReadAllText(path, Encoding.UTF8);
            if (!string.IsNullOrEmpty(json) && json[0] == '\uFEFF')
                json = json.Substring(1);
            return !string.IsNullOrEmpty(json);
        }
        catch (Exception ex)
        {
            Debug.LogWarning($"[UnisisAssetDiskCache] Mesh read failed ({path}): {ex.Message}");
            return false;
        }
    }

    public static bool TryWriteMeshJson(string cacheKey, string json)
    {
        EnsureInitialized();
        if (string.IsNullOrEmpty(cacheKey) || string.IsNullOrEmpty(json))
            return false;

        string path = GetMeshDiskPath(cacheKey);
        if (string.IsNullOrEmpty(path))
            return false;

        try
        {
            string dir = Path.GetDirectoryName(path);
            if (!string.IsNullOrEmpty(dir))
                Directory.CreateDirectory(dir);
            File.WriteAllText(path, json, Encoding.UTF8);
            return true;
        }
        catch (Exception ex)
        {
            Debug.LogWarning($"[UnisisAssetDiskCache] Mesh write failed ({path}): {ex.Message}");
            return false;
        }
    }

    public static bool TryDeleteMeshJson(string cacheKey)
    {
        EnsureInitialized();
        string path = GetMeshDiskPath(cacheKey);
        if (string.IsNullOrEmpty(path) || !File.Exists(path))
            return false;

        try
        {
            File.Delete(path);
            return true;
        }
        catch (Exception ex)
        {
            Debug.LogWarning($"[UnisisAssetDiskCache] Mesh delete failed ({path}): {ex.Message}");
            return false;
        }
    }

    public static bool TryReadTextureBytes(string cacheKey, out byte[] bytes)
    {
        EnsureInitialized();
        bytes = null;
        string path = GetTextureDiskPath(cacheKey);
        if (string.IsNullOrEmpty(path) || !File.Exists(path))
            return false;

        try
        {
            bytes = File.ReadAllBytes(path);
            return bytes != null && bytes.Length > 0;
        }
        catch (Exception ex)
        {
            Debug.LogWarning($"[UnisisAssetDiskCache] Texture read failed ({path}): {ex.Message}");
            return false;
        }
    }

    public static bool TryWriteTextureBytes(string cacheKey, byte[] bytes)
    {
        EnsureInitialized();
        if (string.IsNullOrEmpty(cacheKey) || bytes == null || bytes.Length == 0)
            return false;

        string path = GetTextureDiskPath(cacheKey);
        if (string.IsNullOrEmpty(path))
            return false;

        try
        {
            string dir = Path.GetDirectoryName(path);
            if (!string.IsNullOrEmpty(dir))
                Directory.CreateDirectory(dir);
            File.WriteAllBytes(path, bytes);
            return true;
        }
        catch (Exception ex)
        {
            Debug.LogWarning($"[UnisisAssetDiskCache] Texture write failed ({path}): {ex.Message}");
            return false;
        }
    }

    public static string GetMeshDiskPath(string cacheKey)
    {
        if (string.IsNullOrEmpty(cacheKey))
            return null;
        return Path.Combine(_cacheRoot ?? ResolveCacheRoot(), MeshesFolder,
            cacheKey.Replace('/', Path.DirectorySeparatorChar));
    }

    public static string GetTextureDiskPath(string cacheKey)
    {
        if (string.IsNullOrEmpty(cacheKey))
            return null;
        return Path.Combine(_cacheRoot ?? ResolveCacheRoot(), TexturesFolder,
            cacheKey.Replace('/', Path.DirectorySeparatorChar));
    }

    static string SanitizeRelativeKey(string raw)
    {
        if (string.IsNullOrWhiteSpace(raw))
            return null;

        string key = raw.Replace('\\', '/').Trim().TrimStart('/');
        if (key.Contains(".."))
            return null;

        return key;
    }
}
