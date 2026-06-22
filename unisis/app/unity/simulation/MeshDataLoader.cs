using System;
using System.Collections;
using System.Text.RegularExpressions;
using UnityEngine;
using UnityEngine.Networking;

/// <summary>
/// Loads mesh data from local path or URL. Used internally by Sync; no need to attach to a GameObject.
/// Supports progress logging for download and load phases.
/// </summary>
public static class MeshDataLoader
{
    /// <summary>
    /// Unity JsonUtility cannot parse NaN/Infinity. Replace them with 0.0 before parsing.
    /// </summary>
    private static string SanitizeJsonForUnity(string json)
    {
        if (string.IsNullOrEmpty(json)) return json;
        string s = json;
        // Match numbers that are exactly NaN, Infinity, -Infinity (not part of a longer token)
        s = Regex.Replace(s, @"\bNaN\b", "0.0");
        s = Regex.Replace(s, @"\b-Infinity\b", "0.0");
        s = Regex.Replace(s, @"\bInfinity\b", "0.0");
        return s;
    }
    /// <summary>
    /// Load mesh data from a local file path. Logs load progress (0%, 100%).
    /// </summary>
    /// <param name="path">Absolute or relative path to the mesh JSON file.</param>
    /// <param name="meshData">Output mesh data; null on failure.</param>
    /// <returns>True if load succeeded, false otherwise.</returns>
    public static bool LoadFromPath(string path, out Sync.MeshDataMessage meshData)
    {
        meshData = null;
        if (string.IsNullOrEmpty(path))
        {
            Debug.LogError("[MeshDataLoader] LoadFromPath: path is null or empty.");
            return false;
        }

        LogLoadProgress(0f);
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
            LogLoadProgress(100f);
            Debug.Log($"[MeshDataLoader] Load from path complete: entity_idx={meshData.entity_idx}, links={meshData.links?.Length ?? 0}");
            return true;
        }
        catch (Exception ex)
        {
            Debug.LogError($"[MeshDataLoader] LoadFromPath failed: {ex.Message}");
            return false;
        }
    }

    /// <summary>
    /// Load mesh data from URL via coroutine. Reports download progress and load progress with percentage logs.
    /// Runner must be a MonoBehaviour (e.g. Sync); no extra component needs to be attached by the user.
    /// </summary>
    /// <param name="runner">MonoBehaviour to run the coroutine (e.g. Sync).</param>
    /// <param name="url">Full URL to the mesh JSON file.</param>
    /// <param name="onDone">Called on success with the parsed mesh data.</param>
    /// <param name="onError">Called on failure with error message.</param>
    /// <param name="fallbackHost">
    /// When the URL host is 0.0.0.0 and the first download fails, retry once using this host
    /// (typically the Sync TCP peer) while keeping the mesh HTTP port from the URL.
    /// </param>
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
            Debug.Log($"[MeshDataLoader] Mesh disk cache hit: {cacheKey}");
            onDone?.Invoke(cachedMesh);
            return;
        }

        runner.StartCoroutine(LoadFromUrlCoroutine(url, fallbackHost, cacheKey, expectedContentHash, onDone, onError));
    }

    public static bool TryLoadFromDiskCache(string cacheKey, out Sync.MeshDataMessage meshData, string expectedContentHash = null)
    {
        meshData = null;
        if (string.IsNullOrEmpty(cacheKey))
            return false;
        if (!UnisisAssetDiskCache.TryReadMeshJson(cacheKey, out string json))
            return false;
        if (!MeshDiskCacheMatches(json, expectedContentHash))
        {
            Debug.Log($"[MeshDataLoader] Mesh disk cache stale, will refresh: {cacheKey}");
            UnisisAssetDiskCache.TryDeleteMeshJson(cacheKey);
            return false;
        }
        return TryParseMeshJson(json, out meshData);
    }

    static bool MeshDiskCacheMatches(string json, string expectedContentHash)
    {
        if (string.IsNullOrEmpty(expectedContentHash))
            return true;
        if (!TryExtractEmbeddedContentHash(json, out string cachedHash))
            return false;
        return string.Equals(cachedHash, expectedContentHash, StringComparison.Ordinal);
    }

    static bool TryExtractEmbeddedContentHash(string json, out string hash)
    {
        hash = null;
        if (string.IsNullOrEmpty(json))
            return false;

        string needle = "\"content_hash\":";
        int i = json.IndexOf(needle, StringComparison.Ordinal);
        if (i < 0)
        {
            needle = "\"content_hash\": ";
            i = json.IndexOf(needle, StringComparison.Ordinal);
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
        hash = json.Substring(start, i - start);
        return !string.IsNullOrEmpty(hash);
    }

    static bool TryParseMeshJson(string jsonContent, out Sync.MeshDataMessage meshData)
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

    private sealed class DownloadOutcome
    {
        public bool Success;
        public string Error;
    }

    private static IEnumerator LoadFromUrlCoroutine(string url, string fallbackHost, string meshCacheKey,
        string expectedContentHash, Action<Sync.MeshDataMessage> onDone, Action<string> onError)
    {
        Debug.Log($"[MeshDataLoader] Download start: {url}");
        var firstAttempt = new DownloadOutcome();
        yield return DownloadAndParseCoroutine(url, meshCacheKey, expectedContentHash, onDone, onError, firstAttempt);

        if (firstAttempt.Success)
            yield break;

        if (!TryBuildFallbackMeshUrl(url, fallbackHost, out string retryUrl))
        {
            if (!string.IsNullOrEmpty(firstAttempt.Error))
                Debug.LogError(
                    $"[MeshDataLoader] Download failed: {firstAttempt.Error} " +
                    "(mesh URL used 0.0.0.0 — set service.mesh_url_host on the Python server or use Remote host in Sync)");
            yield break;
        }

        Debug.LogWarning(
            $"[MeshDataLoader] Retrying mesh download via Sync peer host: {retryUrl}");
        var retryAttempt = new DownloadOutcome();
        yield return DownloadAndParseCoroutine(retryUrl, meshCacheKey, expectedContentHash, onDone, onError, retryAttempt);

        if (!retryAttempt.Success && !string.IsNullOrEmpty(retryAttempt.Error))
            Debug.LogError($"[MeshDataLoader] Download failed after fallback retry: {retryAttempt.Error}");
    }

    private static IEnumerator DownloadAndParseCoroutine(
        string url,
        string meshCacheKey,
        string expectedContentHash,
        Action<Sync.MeshDataMessage> onDone,
        Action<string> onError,
        DownloadOutcome outcome)
    {
        outcome.Success = false;
        outcome.Error = null;

        using (UnityWebRequest request = UnityWebRequest.Get(url))
        {
            request.SendWebRequest();
            float lastReported = -1f;
            while (!request.isDone)
            {
                float pct = request.downloadProgress * 100f;
                if (pct - lastReported >= 1f || lastReported < 0f)
                {
                    lastReported = pct;
                    LogDownloadProgress(pct);
                }
                yield return null;
            }
            LogDownloadProgress(100f);

            if (request.result != UnityWebRequest.Result.Success)
            {
                outcome.Error = request.error ?? request.result.ToString();
                yield break;
            }

            string jsonContent = request.downloadHandler?.text;
            if (string.IsNullOrEmpty(jsonContent))
            {
                outcome.Error = "Empty response.";
                yield break;
            }

            if (!MeshDiskCacheMatches(jsonContent, expectedContentHash))
            {
                outcome.Error = "Downloaded mesh content_hash mismatch.";
                yield break;
            }

            if (!string.IsNullOrEmpty(meshCacheKey))
                UnisisAssetDiskCache.TryWriteMeshJson(meshCacheKey, jsonContent);

            Debug.Log("[MeshDataLoader] Parse start.");
            LogLoadProgress(0f);
            if (!TryParseMeshJson(jsonContent, out Sync.MeshDataMessage meshData))
            {
                outcome.Error = "Deserialization failed.";
                yield break;
            }
            LogLoadProgress(100f);

            Debug.Log($"[MeshDataLoader] Load from URL complete: entity_idx={meshData.entity_idx}, links={meshData.links?.Length ?? 0}");
            onDone?.Invoke(meshData);
            outcome.Success = true;
        }
    }

    private static bool TryBuildFallbackMeshUrl(string url, string fallbackHost, out string retryUrl)
    {
        retryUrl = null;
        if (string.IsNullOrWhiteSpace(fallbackHost))
            return false;
        if (!Uri.TryCreate(url, UriKind.Absolute, out Uri uri))
            return false;
        if (!IsPlaceholderMeshHost(uri.Host))
            return false;

        string host = fallbackHost.Trim();
        if (IsPlaceholderMeshHost(host))
            return false;

        var builder = new UriBuilder(uri)
        {
            Host = host,
        };
        retryUrl = builder.Uri.AbsoluteUri;
        return !string.Equals(retryUrl, url, StringComparison.OrdinalIgnoreCase);
    }

    private static bool IsPlaceholderMeshHost(string host)
    {
        if (string.IsNullOrWhiteSpace(host))
            return true;
        host = host.Trim().ToLowerInvariant();
        return host == "0.0.0.0" || host == "::" || host == "[::]";
    }

    private static void LogDownloadProgress(float percent)
    {
        Debug.Log($"[MeshDataLoader] Download progress: {percent:F1}%");
    }

    private static void LogLoadProgress(float percent)
    {
        Debug.Log($"[MeshDataLoader] Load progress: {percent:F1}%");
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

    /// <summary>Blocking download for texture bytes when disk/local path is unavailable.</summary>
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

    /// <summary>Blocking download for small texture images when local path is unavailable (remote Unity).</summary>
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
