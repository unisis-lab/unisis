using System;
using System.IO;
using System.Text;
using UnityEngine;

/// <summary>
/// Verbose load-queue tracing (Console + unity_mesh_cache/logs/load_queue_*.log).
/// Always on during <see cref="UnisisConnectionLoadGate"/> initial queue and manager wake.
/// </summary>
public static class UnisisLoadQueueLog
{
    const string EditorLogSubDir = "logs";
    const string LogFilePrefix = "load_queue_";

    static readonly object s_lock = new object();
    static string s_logPath;
    static bool s_headerWritten;
    static bool s_wakePhase;
    static string s_lastHeartbeatKey = "";

    public static string LogPath
    {
        get
        {
            EnsureInitialized();
            return s_logPath;
        }
    }

    public static void BeginWakePhase()
    {
        s_wakePhase = true;
        Phase("Wake", "begin");
    }

    public static void EndWakePhase()
    {
        Phase("Wake", "complete");
        s_wakePhase = false;
    }

    public static bool IsActive =>
        s_wakePhase || UnisisConnectionLoadGate.IsInitialQueueActive;

    public static void Phase(string syncOrTag, string message)
    {
        if (!IsActive)
            return;
        Write("PHASE", syncOrTag, message);
    }

    public static void Connect(string syncName, string message)
    {
        if (!IsActive)
            return;
        Write("TCP", syncName, message);
    }

    public static void Mesh(string syncName, string message)
    {
        if (!IsActive)
            return;
        Write("MESH", syncName, message);
    }

    static long s_lastSceneLogMs = -10000;
    static long s_lastHeartbeatMs = -10000;
    static int s_unityMainThreadId;

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.BeforeSceneLoad)]
    static void CaptureUnityMainThread()
    {
        s_unityMainThreadId = System.Threading.Thread.CurrentThread.ManagedThreadId;
    }

    static bool IsUnityMainThread =>
        System.Threading.Thread.CurrentThread.ManagedThreadId == s_unityMainThreadId;

    static long UtcNowMs() => DateTime.UtcNow.Ticks / TimeSpan.TicksPerMillisecond;

    public static void Scene(string syncName, string message)
    {
        if (!IsActive)
            return;
        // SceneState arrives on the TCP receive thread — never touch UnityEngine.Time here.
        long now = UtcNowMs();
        if (now - s_lastSceneLogMs < 1000)
            return;
        s_lastSceneLogMs = now;
        Write("SCENE", syncName, message);
    }

    public static void Download(string syncName, string url, float progress01, string detail)
    {
        if (!IsActive)
            return;
        int pct = progress01 >= 0f ? Mathf.Clamp(Mathf.RoundToInt(progress01 * 100f), 0, 100) : -1;
        string prog = pct >= 0 ? $"{pct}%" : "?";
        Write("HTTP", syncName, $"progress={prog} {detail} url={ShortUrl(url)}");
    }

    /// <summary>At most once per second per sync key unless force.</summary>
    public static void Heartbeat(string syncName, string stats, bool force = false)
    {
        if (!IsActive)
            return;
        long now = UtcNowMs();
        string key = syncName ?? "";
        if (!force && key == s_lastHeartbeatKey && now - s_lastHeartbeatMs < 1000)
            return;
        s_lastHeartbeatKey = key;
        s_lastHeartbeatMs = now;
        Write("BEAT", syncName, stats);
    }

    static void Write(string category, string syncName, string message)
    {
        string line =
            $"[{category}] {(string.IsNullOrEmpty(syncName) ? "-" : syncName)} | {message ?? ""}";
        // Receive thread / ThreadPool must not call Debug.Log — it marshals to main thread and
        // during load can stall the editor when SceneState streams at ~5 Hz.
        if (IsUnityMainThread)
            Debug.Log($"[LoadQueue] {line}");
        EnsureInitialized();
        lock (s_lock)
        {
            try
            {
                File.AppendAllText(s_logPath, DateTime.Now.ToString("HH:mm:ss.fff") + " " + line + "\n", Encoding.UTF8);
            }
            catch
            {
                // non-fatal
            }
        }
    }

    static string ShortUrl(string url)
    {
        if (string.IsNullOrEmpty(url))
            return "";
        if (url.Length <= 120)
            return url;
        return url.Substring(0, 117) + "...";
    }

    static void EnsureInitialized()
    {
        if (!string.IsNullOrEmpty(s_logPath))
            return;

        string dir;
        try
        {
            string cacheRoot = UnisisAssetDiskCache.CacheRoot.Replace('\\', '/');
            dir = Path.Combine(cacheRoot, EditorLogSubDir);
        }
        catch
        {
            dir = Path.Combine(Application.dataPath, "..", "unity_mesh_cache", EditorLogSubDir);
        }

        Directory.CreateDirectory(dir);
        s_logPath = Path.Combine(dir, LogFilePrefix + DateTime.Now.ToString("yyyyMMdd") + ".log");

        lock (s_lock)
        {
            if (s_headerWritten)
                return;
            s_headerWritten = true;
            try
            {
                File.AppendAllText(
                    s_logPath,
                    $"=== LoadQueue log start {DateTime.Now:O} path={s_logPath.Replace('\\', '/')} ===\n",
                    Encoding.UTF8);
                Debug.Log($"[LoadQueue] File log: {s_logPath.Replace('\\', '/')}");
            }
            catch
            {
                // non-fatal
            }
        }
    }
}
