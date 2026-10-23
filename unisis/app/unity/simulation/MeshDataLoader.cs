using System;
using System.Collections;
using System.Collections.Generic;
using System.Text.RegularExpressions;
using UnityEngine;
using UnityEngine.Networking;

/// <summary>
/// Loads mesh data from local path or URL. Used internally by Sync; no need to attach to a GameObject.
/// Disk cache is keyed by mesh cache key with a sidecar .hash file (server content_hash).
/// </summary>
public static class MeshDataLoader
{
    static readonly HashSet<string> s_loggedHashMismatchKeys = new HashSet<string>(StringComparer.Ordinal);

    /// <summary>
    /// Unity JsonUtility cannot parse NaN/Infinity. Replace them with 0.0 before parsing.
    /// </summary>
    private static string SanitizeJsonForUnity(string json)
    {
        if (string.IsNullOrEmpty(json)) return json;
        string s = json;
        s = Regex.Replace(s, @"\bNaN\b", "0.0");
        s = Regex.Replace(s, @"\b-Infinity\b", "0.0");
        s = Regex.Replace(s, @"\bInfinity\b", "0.0");
        return s;
    }

    public static bool LoadFromPath(string path, out Sync.MeshDataMessage meshData)
    {
        meshData = null;
        if (string.IsNullOrEmpty(path))
        {
            Debug.LogError("[MeshDataLoader] LoadFromPath: path is null or empty.");
            return false;
        }

        try
        {
            string jsonContent = System.IO.File.ReadAllText(path);
            jsonContent = SanitizeJsonForUnity(jsonContent);
            meshData = JsonUtility.FromJson<Sync.MeshDataMessage>(jsonContent);
            if (meshData == null)
            {
                Debug.LogError("[MeshDataLoader] LoadFromPath: JSON deserialization returned null.");
                return false;
            }
            Debug.Log($"[MeshDataLoader] Loading from path complete: entity_idx={meshData.entity_idx}, links={meshData.links?.Length ?? 0}");
            return true;
        }
        catch (Exception ex)
        {
            Debug.LogError($"[MeshDataLoader] LoadFromPath failed: {ex.Message}");
            return false;
        }
    }

    public static void LoadFromUrl(MonoBehaviour runner, string url,
        Action<Sync.MeshDataMessage> onDone, Action<string> onError,
        string fallbackHost = null, string meshCacheKey = null, string expectedContentHash = null)
    {
        if (runner == null)
        {
            onError?.Invoke("Runner is null.");
            return;
        }
        if (string.IsNullOrEmpty(url))
        {
            onError?.Invoke("URL is null or empty.");
            return;
        }

        string cacheKey = meshCacheKey;
        if (string.IsNullOrEmpty(cacheKey))
            cacheKey = UnisisAssetDiskCache.NormalizeMeshCacheKey(null, url);

        if (TryLoadFromDiskCache(cacheKey, out Sync.MeshDataMessage cachedMesh, expectedContentHash))
        {
            Debug.Log($"[MeshDataLoader] Loading from disk cache: {cacheKey}");
            string syncName = runner != null ? runner.name : "-";
            UnisisLoadQueueLog.Mesh(syncName, $"disk cache HIT key={cacheKey}");
            onDone?.Invoke(cachedMesh);
            return;
        }

        if (runner is Sync syncRunner && !UnisisConnectionLoadGate.MayRunHeavyAssetWork(syncRunner))
        {
            onError?.Invoke("blocked by connection load gate");
            return;
        }

        string downloadUrl = ResolveMeshDownloadUrl(url, fallbackHost);
        if (!string.Equals(downloadUrl, url, StringComparison.OrdinalIgnoreCase))
            Debug.Log($"[MeshDataLoader] Mesh URL host replaced with Sync peer: {downloadUrl}");

        runner.StartCoroutine(LoadFromUrlCoroutine(url, downloadUrl, fallbackHost, cacheKey, expectedContentHash, onDone, onError, runner.name));
    }

    public static string ResolveMeshDownloadUrl(string url, string fallbackHost)
    {
        if (string.IsNullOrWhiteSpace(url) || string.IsNullOrWhiteSpace(fallbackHost))
            return url;
        if (!Uri.TryCreate(url, UriKind.Absolute, out Uri uri))
            return url;
        if (!IsPlaceholderMeshHost(uri.Host))
            return url;

        string host = fallbackHost.Trim();
        if (IsPlaceholderMeshHost(host))
            return url;

        var builder = new UriBuilder(uri) { Host = host };
        return builder.Uri.AbsoluteUri;
    }

    public static bool TryLoadFromDiskCache(string cacheKey, out Sync.MeshDataMessage meshData, string expectedContentHash = null)
    {
        meshData = null;
        if (string.IsNullOrEmpty(cacheKey))
            return false;

        if (UnisisSharedAssetPool.TryAcquireMeshData(cacheKey, expectedContentHash, out meshData))
            return true;

        if (!UnisisAssetDiskCache.TryReadMeshJson(cacheKey, out string json))
            return false;

        if (!TryParseMeshJson(json, out meshData))
            return false;

        // Prefer embedded JSON content_hash (authored with the geometry). If the wire hash
        // disagrees, this key was reused for different geometry (e.g. entity_5 prop → Franka) —
        // drop the stale cache so the caller reloads from the server path/URL.
        string localHash = null;
        if (TryExtractEmbeddedContentHash(json, out string embedded))
            localHash = embedded;
        else if (UnisisAssetDiskCache.TryReadMeshHashMeta(cacheKey, out string metaHash))
            localHash = metaHash;

        if (!string.IsNullOrEmpty(expectedContentHash) &&
            !string.IsNullOrEmpty(localHash) &&
            !string.Equals(localHash, expectedContentHash, StringComparison.Ordinal))
        {
            LogHashMismatchOnce(cacheKey, localHash, expectedContentHash);
            UnisisAssetDiskCache.TryDeleteMeshJson(cacheKey);
            UnisisSharedAssetPool.InvalidateMeshData(cacheKey);
            meshData = null;
            return false;
        }

        if (!string.IsNullOrEmpty(expectedContentHash))
            UnisisAssetDiskCache.TryWriteMeshHashMeta(cacheKey, expectedContentHash);

        UnisisSharedAssetPool.StoreMeshData(cacheKey, expectedContentHash, meshData);
        return UnisisSharedAssetPool.TryAcquireMeshData(cacheKey, expectedContentHash, out meshData);
    }

    static void LogHashMismatchOnce(string cacheKey, string localHash, string expected)
    {
        if (!s_loggedHashMismatchKeys.Add(cacheKey ?? localHash ?? expected))
            return;
        Debug.LogWarning(
            $"[MeshDataLoader] Wire content_hash differs from disk cache for {cacheKey}; invalidating stale JSON (local={localHash}, wire={expected}).");
    }

    public static bool TryParseMeshJson(string jsonContent, out Sync.MeshDataMessage meshData)
    {
        meshData = null;
        if (string.IsNullOrEmpty(jsonContent))
            return false;
        try
        {
            jsonContent = SanitizeJsonForUnity(jsonContent);
            meshData = JsonUtility.FromJson<Sync.MeshDataMessage>(jsonContent);
            return meshData != null;
        }
        catch
        {
            return false;
        }
    }

    static bool TryExtractEmbeddedContentHash(string json, out string hash)
    {
        hash = null;
        if (string.IsNullOrEmpty(json))
            return false;

        int cacheMarker = json.IndexOf("\"_unity_mesh_cache\"", StringComparison.Ordinal);
        if (cacheMarker >= 0 && TryExtractJsonStringField(json, cacheMarker, "content_hash", out hash))
            return true;

        return TryExtractJsonStringField(json, 0, "content_hash", out hash);
    }

    static bool TryExtractJsonStringField(string json, int searchFrom, string fieldName, out string value)
    {
        value = null;
        if (string.IsNullOrEmpty(json) || string.IsNullOrEmpty(fieldName) || searchFrom < 0)
            return false;

        string needle = "\"" + fieldName + "\":";
        int i = json.IndexOf(needle, searchFrom, StringComparison.Ordinal);
        if (i < 0)
        {
            needle = "\"" + fieldName + "\": ";
            i = json.IndexOf(needle, searchFrom, StringComparison.Ordinal);
        }
        if (i < 0)
            return false;

        i += needle.Length;
        while (i < json.Length && char.IsWhiteSpace(json[i]))
            i++;
        if (i >= json.Length || json[i] != '"')
            return false;
        i++;
        int start = i;
        while (i < json.Length && json[i] != '"')
            i++;
        if (i <= start)
            return false;
        value = json.Substring(start, i - start);
        return !string.IsNullOrEmpty(value);
    }

    private sealed class DownloadOutcome
    {
        public bool Success;
        public string Error;
    }

    private static IEnumerator LoadFromUrlCoroutine(string originalUrl, string downloadUrl, string fallbackHost,
        string meshCacheKey, string expectedContentHash, Action<Sync.MeshDataMessage> onDone, Action<string> onError,
        string syncName)
    {
        Debug.Log($"[MeshDataLoader] Download start (HTTP): {downloadUrl}");
        UnisisLoadQueueLog.Download(syncName, downloadUrl, 0f, "start");
        var firstAttempt = new DownloadOutcome();
        yield return DownloadAndParseCoroutine(downloadUrl, meshCacheKey, expectedContentHash, onDone, onError, firstAttempt, syncName);

        if (firstAttempt.Success)
            yield break;

        if (!string.Equals(downloadUrl, originalUrl, StringComparison.OrdinalIgnoreCase) &&
            TryBuildFallbackMeshUrl(originalUrl, fallbackHost, out string retryUrl) &&
            !string.Equals(retryUrl, downloadUrl, StringComparison.OrdinalIgnoreCase))
        {
            Debug.LogWarning($"[MeshDataLoader] Retrying mesh download via Sync peer host: {retryUrl}");
            var retryAttempt = new DownloadOutcome();
            yield return DownloadAndParseCoroutine(retryUrl, meshCacheKey, expectedContentHash, onDone, onError, retryAttempt, syncName);

            if (retryAttempt.Success)
                yield break;

            if (!string.IsNullOrEmpty(retryAttempt.Error))
                Debug.LogError($"[MeshDataLoader] Download failed after fallback retry: {retryAttempt.Error}");
            onError?.Invoke(retryAttempt.Error ?? firstAttempt.Error);
            yield break;
        }

        if (!string.IsNullOrEmpty(firstAttempt.Error))
        {
            string hint = IsPlaceholderMeshHostInUrl(originalUrl)
                ? " (mesh URL still uses a placeholder host — check Sync connection host)"
                : string.Empty;
            Debug.LogError($"[MeshDataLoader] Download failed: {firstAttempt.Error}{hint}");
        }
        onError?.Invoke(firstAttempt.Error ?? "Mesh download failed.");
    }

    static bool IsPlaceholderMeshHostInUrl(string url)
    {
        return Uri.TryCreate(url, UriKind.Absolute, out Uri uri) && IsPlaceholderMeshHost(uri.Host);
    }

    private static IEnumerator DownloadAndParseCoroutine(
        string url,
        string meshCacheKey,
        string expectedContentHash,
        Action<Sync.MeshDataMessage> onDone,
        Action<string> onError,
        DownloadOutcome outcome,
        string syncName)
    {
        outcome.Success = false;
        outcome.Error = null;

        using (UnityWebRequest request = UnityWebRequest.Get(url))
        {
            request.SendWebRequest();
            int lastLoggedPct = -1;
            while (!request.isDone)
            {
                float progress = request.downloadProgress;
                int pct = progress > 0f ? Mathf.Clamp(Mathf.RoundToInt(progress * 100f), 0, 99) : 0;
                if (pct >= lastLoggedPct + 10 || (pct == 0 && lastLoggedPct < 0))
                {
                    lastLoggedPct = pct;
                    UnisisLoadQueueLog.Download(syncName, url, progress,
                        $"downloaded={request.downloadedBytes} bytes");
                }
                yield return null;
            }

            if (request.result != UnityWebRequest.Result.Success)
            {
                outcome.Error = request.error ?? request.result.ToString();
                UnisisLoadQueueLog.Download(syncName, url, -1f, $"FAILED {outcome.Error}");
                yield break;
            }

            UnisisLoadQueueLog.Download(syncName, url, 1f, "download complete, parsing JSON");

            string jsonContent = request.downloadHandler?.text;
            if (string.IsNullOrEmpty(jsonContent))
            {
                outcome.Error = "Empty response.";
                yield break;
            }

            if (!TryParseMeshJson(jsonContent, out Sync.MeshDataMessage meshData))
            {
                outcome.Error = "Deserialization failed.";
                yield break;
            }

            if (!string.IsNullOrEmpty(expectedContentHash) &&
                TryExtractEmbeddedContentHash(jsonContent, out string embedded) &&
                !string.Equals(embedded, expectedContentHash, StringComparison.Ordinal))
            {
                LogHashMismatchOnce(meshCacheKey ?? url, embedded, expectedContentHash);
            }

            if (!string.IsNullOrEmpty(meshCacheKey))
                UnisisAssetDiskCache.TryWriteMeshJson(meshCacheKey, jsonContent, expectedContentHash);

            UnisisSharedAssetPool.StoreMeshData(meshCacheKey, expectedContentHash, meshData);
            if (UnisisSharedAssetPool.TryAcquireMeshData(meshCacheKey, expectedContentHash, out Sync.MeshDataMessage pooled))
                meshData = pooled;

            Debug.Log($"[MeshDataLoader] Download complete (HTTP): entity_idx={meshData.entity_idx}, links={meshData.links?.Length ?? 0}, cache={meshCacheKey}");
            UnisisLoadQueueLog.Mesh(syncName,
                $"HTTP download parsed entity={meshData.entity_idx} links={meshData.links?.Length ?? 0} key={meshCacheKey}");
            onDone?.Invoke(meshData);
            outcome.Success = true;
        }
    }

    private static bool TryBuildFallbackMeshUrl(string url, string fallbackHost, out string retryUrl)
    {
        retryUrl = ResolveMeshDownloadUrl(url, fallbackHost);
        return !string.IsNullOrEmpty(retryUrl) &&
               !string.Equals(retryUrl, url, StringComparison.OrdinalIgnoreCase);
    }

    private static bool IsPlaceholderMeshHost(string host)
    {
        if (string.IsNullOrWhiteSpace(host))
            return true;
        host = host.Trim().ToLowerInvariant();
        return host == "0.0.0.0" || host == "::" || host == "[::]";
    }

    /// <summary>Origin for mesh/texture HTTP assets, e.g. http://127.0.0.1:8080.</summary>
    public static string ResolveHttpOrigin(string resourceUrl, string fallbackHost)
    {
        if (string.IsNullOrWhiteSpace(resourceUrl))
            return null;
        if (!Uri.TryCreate(resourceUrl, UriKind.Absolute, out Uri uri))
            return null;

        string host = uri.Host;
        if (IsPlaceholderMeshHost(host) && !string.IsNullOrWhiteSpace(fallbackHost))
            host = fallbackHost.Trim();

        if (IsPlaceholderMeshHost(host))
            return null;

        int port = uri.Port;
        if (port <= 0)
            port = uri.Scheme == "https" ? 443 : 80;

        return $"{uri.Scheme}://{host}:{port}";
    }

    public static bool TryDownloadTextureBytes(string url, out byte[] bytes)
    {
        bytes = null;
        if (string.IsNullOrWhiteSpace(url))
            return false;

        using (UnityWebRequest request = UnityWebRequest.Get(url))
        {
            request.SendWebRequest();
            while (!request.isDone)
            {
            }

            if (request.result != UnityWebRequest.Result.Success)
            {
                Debug.LogWarning($"[Sync] Texture HTTP load failed: {url} ({request.error})");
                return false;
            }

            bytes = request.downloadHandler?.data;
            return bytes != null && bytes.Length > 0;
        }
    }

    public static bool TryDownloadTextureSync(string url, out Texture2D texture)
    {
        texture = null;
        if (!TryDownloadTextureBytes(url, out byte[] bytes))
            return false;

        texture = new Texture2D(2, 2);
        if (!texture.LoadImage(bytes))
        {
            UnityEngine.Object.Destroy(texture);
            texture = null;
            return false;
        }

        texture.wrapMode = TextureWrapMode.Repeat;
        texture.filterMode = FilterMode.Bilinear;
        return true;
    }
}
