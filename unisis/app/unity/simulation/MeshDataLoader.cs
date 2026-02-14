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
    public static void LoadFromUrl(MonoBehaviour runner, string url,
        Action<Sync.MeshDataMessage> onDone, Action<string> onError)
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
        runner.StartCoroutine(LoadFromUrlCoroutine(url, onDone, onError));
    }

    private static IEnumerator LoadFromUrlCoroutine(string url,
        Action<Sync.MeshDataMessage> onDone, Action<string> onError)
    {
        Debug.Log($"[MeshDataLoader] Download start: {url}");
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
                string err = request.error ?? request.result.ToString();
                Debug.LogError($"[MeshDataLoader] Download failed: {err}");
                onError?.Invoke(err);
                yield break;
            }

            string jsonContent = request.downloadHandler?.text;
            if (string.IsNullOrEmpty(jsonContent))
            {
                Debug.LogError("[MeshDataLoader] Download returned empty body.");
                onError?.Invoke("Empty response.");
                yield break;
            }

            Debug.Log("[MeshDataLoader] Parse start.");
            LogLoadProgress(0f);
            jsonContent = SanitizeJsonForUnity(jsonContent);
            Sync.MeshDataMessage meshData = null;
            try
            {
                meshData = JsonUtility.FromJson<Sync.MeshDataMessage>(jsonContent);
            }
            catch (Exception ex)
            {
                Debug.LogError($"[MeshDataLoader] Parse failed: {ex.Message}");
                onError?.Invoke(ex.Message);
                yield break;
            }
            LogLoadProgress(100f);

            if (meshData == null)
            {
                Debug.LogError("[MeshDataLoader] JSON deserialization returned null.");
                onError?.Invoke("Deserialization returned null.");
                yield break;
            }

            Debug.Log($"[MeshDataLoader] Load from URL complete: entity_idx={meshData.entity_idx}, links={meshData.links?.Length ?? 0}");
            onDone?.Invoke(meshData);
        }
    }

    private static void LogDownloadProgress(float percent)
    {
        Debug.Log($"[MeshDataLoader] Download progress: {percent:F1}%");
    }

    private static void LogLoadProgress(float percent)
    {
        Debug.Log($"[MeshDataLoader] Load progress: {percent:F1}%");
    }
}
