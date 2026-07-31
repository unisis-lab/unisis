using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Threading;
using UnityEngine;

/// <summary>
/// Mirrors Unity console to a rolling on-disk log (last N lines only).
/// Editor: &lt;project&gt;/unity_mesh_cache/logs/unity_runtime_tail.log
/// Player: persistentDataPath/UnisisLogs/unity_runtime_tail.log
/// Pointer: same folder / runtime_log_path.txt
/// </summary>
public static class UnisisRollingFileLog
{
    const string LogFolderName = "UnisisLogs";
    const string EditorLogSubDir = "logs";
    const string LogFileName = "unity_runtime_tail.log";
    const string PointerFileName = "runtime_log_path.txt";
    public const int MaxLines = 4000;
    const float FlushIntervalSeconds = 0.25f;

    static readonly object s_lock = new object();
    static readonly Queue<string> s_lines = new Queue<string>(MaxLines + 8);
    static string s_logDirectory;
    static string s_logPath;
    static bool s_dirty;
    static volatile bool s_flushThreadRunning;
    static Thread s_flushThread;
    static bool s_bootstrapped;

    public static string LogPath
    {
        get
        {
            EnsureInitialized();
            return s_logPath;
        }
    }

    public static int LineCount
    {
        get
        {
            lock (s_lock)
                return s_lines.Count;
        }
    }

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
    static void ResetOnDomainReload()
    {
        Application.logMessageReceived -= OnLogMainThread;
        StopFlushThread();
        lock (s_lock)
        {
            s_lines.Clear();
            s_dirty = false;
            s_logDirectory = null;
            s_logPath = null;
            s_bootstrapped = false;
        }
    }

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.BeforeSceneLoad)]
    static void Bootstrap()
    {
        if (s_bootstrapped)
            return;
        s_bootstrapped = true;

        EnsureInitialized();
        Application.logMessageReceived += OnLogMainThread;
        AppendLine(
            $"=== UnisisRollingFileLog start {DateTime.Now:O} editor={Application.isEditor} " +
            $"unity={Application.unityVersion} maxLines={MaxLines} ===");
        AppendLine($"log_path={s_logPath.Replace('\\', '/')}");
        AppendLine($"persistentDataPath={Application.persistentDataPath.Replace('\\', '/')}");
        StartFlushThread();
    }

    static void OnLogMainThread(string condition, string stackTrace, LogType type)
    {
        AppendFormatted(type, condition, stackTrace);
    }

    static void AppendFormatted(LogType type, string condition, string stackTrace)
    {
        string level = TypeToLevel(type);
        string line = $"{DateTime.Now:HH:mm:ss.fff} [{level}] {condition}";
        AppendLine(line);
        if ((type == LogType.Error || type == LogType.Exception || type == LogType.Assert) &&
            !string.IsNullOrEmpty(stackTrace))
        {
            AppendLine(stackTrace);
        }

        if (type == LogType.Error || type == LogType.Exception || type == LogType.Assert)
            FlushToDisk();
    }

    static string TypeToLevel(LogType type)
    {
        switch (type)
        {
            case LogType.Error: return "ERROR";
            case LogType.Exception: return "EXC";
            case LogType.Assert: return "ASSERT";
            case LogType.Warning: return "WARN";
            default: return "INFO";
        }
    }

    public static void AppendLine(string line)
    {
        if (string.IsNullOrEmpty(line))
            return;

        lock (s_lock)
        {
            while (s_lines.Count >= MaxLines)
                s_lines.Dequeue();
            s_lines.Enqueue(line);
            s_dirty = true;
        }
    }

    static void EnsureInitialized()
    {
        if (!string.IsNullOrEmpty(s_logPath))
            return;

        s_logDirectory = ResolveLogDirectory();
        Directory.CreateDirectory(s_logDirectory);
        s_logPath = Path.Combine(s_logDirectory, LogFileName);

        try
        {
            File.WriteAllText(
                Path.Combine(s_logDirectory, PointerFileName),
                s_logPath.Replace('\\', '/') + "\n",
                Encoding.UTF8);
        }
        catch
        {
            // non-fatal
        }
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

    static void StartFlushThread()
    {
        if (s_flushThreadRunning)
            return;
        s_flushThreadRunning = true;
        s_flushThread = new Thread(FlushLoop)
        {
            IsBackground = true,
            Name = "UnisisRollingFileLog",
        };
        s_flushThread.Start();
    }

    static void StopFlushThread()
    {
        s_flushThreadRunning = false;
        try
        {
            if (s_flushThread != null && s_flushThread.IsAlive)
                s_flushThread.Join(300);
        }
        catch
        {
            // ignored
        }
        s_flushThread = null;
    }

    static void FlushLoop()
    {
        while (s_flushThreadRunning)
        {
            try
            {
                Thread.Sleep((int)(FlushIntervalSeconds * 1000f));
            }
            catch
            {
                // ignored
            }
            FlushToDisk();
        }
    }

    static void FlushToDisk()
    {
        string[] snapshot;
        string path;
        lock (s_lock)
        {
            if (!s_dirty || string.IsNullOrEmpty(s_logPath))
                return;
            snapshot = s_lines.ToArray();
            s_dirty = false;
            path = s_logPath;
        }

        try
        {
            var sb = new StringBuilder(snapshot.Length * 96);
            for (int i = 0; i < snapshot.Length; i++)
            {
                sb.Append(snapshot[i]);
                sb.Append(Environment.NewLine);
            }
            File.WriteAllText(path, sb.ToString(), Encoding.UTF8);
        }
        catch (Exception ex)
        {
            lock (s_lock)
                s_dirty = true;
            try
            {
                Debug.LogWarning($"[UnisisRollingFileLog] Flush failed: {ex.Message}");
            }
            catch
            {
                // ignored
            }
        }
    }
}
