using System;
using System.IO;
using System.Text;
using UnityEngine;

/// <summary>
/// Scene-cache file log only (offline manifest read / cache write). No Unity console mirroring.
/// Build: persistentDataPath/UnisisLogs/scene_cache_yyyyMMdd.log
/// Editor: unity_mesh_cache/logs/scene_cache_yyyyMMdd.log
/// </summary>
public static class UnisisClientFileLog
{
    const string LogFolderName = "UnisisLogs";
    const string EditorLogSubDir = "logs";
    const string LogFilePrefix = "scene_cache_";

    static readonly object s_lock = new object();
    static string s_logDirectory;
    static string s_logPath;
    static bool s_headerWritten;

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void Bootstrap() => EnsureInitialized();

    public static string LogPath
    {
        get
        {
            EnsureInitialized();
            return s_logPath;
        }
    }

    /// <summary>One line: action | details (paths, counts, port, profile).</summary>
    public static void Cache(string action, string details)
    {
        if (string.IsNullOrEmpty(action))
            return;
        EnsureInitialized();
        string line = $"{DateTime.Now:yyyy-MM-dd HH:mm:ss.fff} | {action} | {details ?? ""}";
        WriteRaw(line);
    }

    static void EnsureInitialized()
    {
        if (!string.IsNullOrEmpty(s_logPath))
            return;

        s_logDirectory = ResolveLogDirectory();
        Directory.CreateDirectory(s_logDirectory);

        string date = DateTime.Now.ToString("yyyyMMdd");
        s_logPath = Path.Combine(s_logDirectory, LogFilePrefix + date + ".log");

        try
        {
            File.WriteAllText(
                Path.Combine(s_logDirectory, "log_path.txt"),
                s_logPath.Replace('\\', '/') + "\n",
                Encoding.UTF8);
        }
        catch
        {
            // non-fatal
        }

        WriteHeaderOnce();
    }

    static void WriteHeaderOnce()
    {
        if (s_headerWritten)
            return;
        s_headerWritten = true;

        string cacheRoot = "";
        try
        {
            cacheRoot = UnisisAssetDiskCache.CacheRoot.Replace('\\', '/');
        }
        catch
        {
            // cache may not be ready yet
        }

        WriteRaw($"=== scene cache log {DateTime.Now:O} editor={Application.isEditor} ===");
        WriteRaw($"log_path={s_logPath.Replace('\\', '/')}");
        WriteRaw($"cacheRoot={cacheRoot}");
        WriteRaw($"persistentDataPath={Application.persistentDataPath.Replace('\\', '/')}");
    }

    static string ResolveLogDirectory()
    {
        if (!Application.isEditor)
            return Path.Combine(Application.persistentDataPath, LogFolderName);

        if (!string.IsNullOrEmpty(Application.dataPath))
        {
            string parent = Path.GetDirectoryName(Application.dataPath);
            if (!string.IsNullOrEmpty(parent))
                return Path.Combine(parent, "unity_mesh_cache", EditorLogSubDir);
        }

        return Path.Combine(Application.persistentDataPath, LogFolderName);
    }

    static void WriteRaw(string line)
    {
        if (string.IsNullOrEmpty(line))
            return;
        EnsureInitialized();

        lock (s_lock)
        {
            try
            {
                File.AppendAllText(s_logPath, line + Environment.NewLine, Encoding.UTF8);
            }
            catch (Exception ex)
            {
                Debug.LogWarning($"[UnisisClientFileLog] Write failed: {ex.Message}");
            }
        }
    }
}
