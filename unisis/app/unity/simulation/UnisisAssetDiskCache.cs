using System;
using System.Collections.Generic;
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
    static readonly UTF8Encoding Utf8NoBom = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false);
    static readonly List<string> _meshReadRoots = new List<string>();
    static readonly List<string> _textureReadRoots = new List<string>();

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
        RebuildReadRoots();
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

    static void RebuildReadRoots()
    {
        _meshReadRoots.Clear();
        _textureReadRoots.Clear();
        if (string.IsNullOrEmpty(_cacheRoot))
            return;

        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        void AddRoot(string root)
        {
            if (string.IsNullOrEmpty(root))
                return;
            string normalized = Path.GetFullPath(root).Replace('\\', '/');
            if (!seen.Add(normalized))
                return;
            _meshReadRoots.Add(normalized);
            _textureReadRoots.Add(normalized);
        }

        AddRoot(_cacheRoot);
        if (Application.isEditor)
            return;

        string cwd = Directory.GetCurrentDirectory();
        if (!string.IsNullOrEmpty(cwd))
            AddRoot(Path.Combine(cwd, CacheFolderName));

        if (!string.IsNullOrEmpty(Application.dataPath))
        {
            string parent = Path.GetDirectoryName(Application.dataPath);
            if (!string.IsNullOrEmpty(parent))
            {
                AddRoot(Path.Combine(parent, CacheFolderName));
                if (Application.platform == RuntimePlatform.OSXPlayer)
                {
                    string grandParent = Path.GetDirectoryName(parent);
                    if (!string.IsNullOrEmpty(grandParent))
                    {
                        AddRoot(Path.Combine(grandParent, CacheFolderName));
                        string greatGrand = Path.GetDirectoryName(grandParent);
                        if (!string.IsNullOrEmpty(greatGrand))
                            AddRoot(Path.Combine(greatGrand, CacheFolderName));
                    }
                }
            }
        }
    }

    static string ResolveMeshJsonPath(string cacheRoot, string cacheKey)
    {
        if (string.IsNullOrEmpty(cacheRoot) || string.IsNullOrEmpty(cacheKey))
            return null;
        return Path.Combine(cacheRoot, MeshesFolder, cacheKey.Replace('/', Path.DirectorySeparatorChar));
    }

    static string ResolveTextureBytesPath(string cacheRoot, string cacheKey)
    {
        if (string.IsNullOrEmpty(cacheRoot) || string.IsNullOrEmpty(cacheKey))
            return null;
        return Path.Combine(cacheRoot, TexturesFolder, cacheKey.Replace('/', Path.DirectorySeparatorChar));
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

    public static bool TryResolveMeshJsonFilePath(string cacheKey, out string path)
    {
        EnsureInitialized();
        path = null;
        for (int i = 0; i < _meshReadRoots.Count; i++)
        {
            string candidate = ResolveMeshJsonPath(_meshReadRoots[i], cacheKey);
            if (string.IsNullOrEmpty(candidate) || !File.Exists(candidate))
                continue;
            path = candidate;
            return true;
        }
        return false;
    }

    public static bool TryReadMeshJson(string cacheKey, out string json)
    {
        EnsureInitialized();
        json = null;
        for (int i = 0; i < _meshReadRoots.Count; i++)
        {
            string path = ResolveMeshJsonPath(_meshReadRoots[i], cacheKey);
            if (string.IsNullOrEmpty(path) || !File.Exists(path))
                continue;

            try
            {
                string text = File.ReadAllText(path, Encoding.UTF8);
                if (!string.IsNullOrEmpty(text) && text[0] == '\uFEFF')
                    text = text.Substring(1);
                if (string.IsNullOrEmpty(text))
                    continue;
                json = text;
                return true;
            }
            catch (Exception ex)
            {
                Debug.LogWarning($"[UnisisAssetDiskCache] Mesh read failed ({path}): {ex.Message}");
            }
        }
        return false;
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
            File.WriteAllText(path, json, Utf8NoBom);
            return true;
        }
        catch (Exception ex)
        {
            Debug.LogWarning($"[UnisisAssetDiskCache] Mesh write failed ({path}): {ex.Message}");
            return false;
        }
    }

    public static bool TryWriteMeshJson(string cacheKey, string json, string contentHash)
    {
        if (!TryWriteMeshJson(cacheKey, json))
            return false;
        if (!string.IsNullOrEmpty(contentHash))
            TryWriteMeshHashMeta(cacheKey, contentHash);
        return true;
    }

    public static bool TryDeleteMeshJson(string cacheKey)
    {
        EnsureInitialized();
        TryDeleteMeshHashMeta(cacheKey);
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

    public static bool TryReadMeshHashMeta(string cacheKey, out string contentHash)
    {
        EnsureInitialized();
        contentHash = null;
        string path = GetMeshHashMetaPath(cacheKey);
        if (string.IsNullOrEmpty(path) || !File.Exists(path))
            return false;
        try
        {
            contentHash = File.ReadAllText(path, Encoding.UTF8).Trim();
            if (!string.IsNullOrEmpty(contentHash) && contentHash[0] == '\uFEFF')
                contentHash = contentHash.Substring(1);
            return !string.IsNullOrEmpty(contentHash);
        }
        catch
        {
            return false;
        }
    }

    public static bool TryWriteMeshHashMeta(string cacheKey, string contentHash)
    {
        EnsureInitialized();
        if (string.IsNullOrEmpty(cacheKey) || string.IsNullOrEmpty(contentHash))
            return false;
        string path = GetMeshHashMetaPath(cacheKey);
        if (string.IsNullOrEmpty(path))
            return false;
        try
        {
            string dir = Path.GetDirectoryName(path);
            if (!string.IsNullOrEmpty(dir))
                Directory.CreateDirectory(dir);
            File.WriteAllText(path, contentHash, Utf8NoBom);
            return true;
        }
        catch (Exception ex)
        {
            Debug.LogWarning($"[UnisisAssetDiskCache] Mesh hash meta write failed ({path}): {ex.Message}");
            return false;
        }
    }

    public static bool TryDeleteMeshHashMeta(string cacheKey)
    {
        EnsureInitialized();
        string path = GetMeshHashMetaPath(cacheKey);
        if (string.IsNullOrEmpty(path) || !File.Exists(path))
            return false;
        try
        {
            File.Delete(path);
            return true;
        }
        catch
        {
            return false;
        }
    }

    static string GetMeshHashMetaPath(string cacheKey)
    {
        string meshPath = GetMeshDiskPath(cacheKey);
        if (string.IsNullOrEmpty(meshPath))
            return null;
        return meshPath + ".hash";
    }

    public static bool TryReadTextureBytes(string cacheKey, out byte[] bytes)
    {
        EnsureInitialized();
        bytes = null;
        for (int i = 0; i < _textureReadRoots.Count; i++)
        {
            string path = ResolveTextureBytesPath(_textureReadRoots[i], cacheKey);
            if (string.IsNullOrEmpty(path) || !File.Exists(path))
                continue;

            try
            {
                byte[] data = File.ReadAllBytes(path);
                if (data != null && data.Length > 0)
                {
                    bytes = data;
                    return true;
                }
            }
            catch (Exception ex)
            {
                Debug.LogWarning($"[UnisisAssetDiskCache] Texture read failed ({path}): {ex.Message}");
            }
        }
        return false;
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
