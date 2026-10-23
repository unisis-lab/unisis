using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;

/// <summary>
/// Loads optional <c>config.yaml</c> beside the player (or under .app/Contents on macOS)
/// and applies values to <see cref="Sync"/> Inspector defaults at startup.
/// Supports global defaults plus per-Sync profiles under <c>syncs:</c>.
/// </summary>
public static class SyncRuntimeConfig
{
    const string ConfigFileName = "config.yaml";

    sealed class ProfileValues
    {
        public readonly Dictionary<string, string> Values = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
    }

    sealed class ConfigData
    {
        public bool Loaded;
        public string Path;
        public readonly ProfileValues Global = new ProfileValues();
        public readonly Dictionary<string, ProfileValues> SyncProfiles =
            new Dictionary<string, ProfileValues>(StringComparer.OrdinalIgnoreCase);
    }

    static ConfigData s_data;

    public static bool TryApplyTo(Sync sync)
    {
        if (sync == null)
            return false;

        ConfigData data = LoadOnce();
        if (!data.Loaded)
            return false;

        ProfileValues profile = ResolveProfile(data, sync);
        if (profile == null)
            return false;

        bool changed = ApplyProfile(profile, sync);
        if (changed && sync.showDebugLog)
        {
            string host = sync.connectionMode == ConnectionMode.Local ? sync.localHost : sync.remoteHost;
            int port = sync.connectionMode == ConnectionMode.Local ? sync.localPort : sync.remotePort;
            Debug.Log(
                $"[Sync] Applied runtime config from {data.Path} " +
                $"(profile={DescribeProfileKey(sync)}, mode={sync.connectionMode}, host={host}, port={port})");
        }

        return changed;
    }

    static string DescribeProfileKey(Sync sync)
    {
        if (!string.IsNullOrWhiteSpace(sync.runtimeConfigKey))
            return sync.runtimeConfigKey.Trim();
        return sync.gameObject.name;
    }

    static ProfileValues ResolveProfile(ConfigData data, Sync sync)
    {
        var merged = new ProfileValues();
        MergeInto(merged, data.Global);

        string[] keys =
        {
            sync.runtimeConfigKey,
            sync.gameObject.name,
            sync.localPort.ToString(),
            sync.remotePort.ToString(),
        };

        for (int i = 0; i < keys.Length; i++)
        {
            string key = keys[i];
            if (string.IsNullOrWhiteSpace(key))
                continue;
            if (data.SyncProfiles.TryGetValue(key.Trim(), out ProfileValues profile))
            {
                MergeInto(merged, profile);
                return merged;
            }
        }

        return merged.Values.Count > 0 ? merged : null;
    }

    static void MergeInto(ProfileValues target, ProfileValues source)
    {
        if (source == null)
            return;
        foreach (KeyValuePair<string, string> entry in source.Values)
            target.Values[entry.Key] = entry.Value;
    }

    static bool ApplyProfile(ProfileValues profile, Sync sync)
    {
        bool changed = false;

        if (TryGetEnum(profile, "connection_mode", out ConnectionMode mode))
        {
            sync.connectionMode = mode;
            changed = true;
        }

        if (TryGetString(profile, "local_host", out string localHost))
        {
            sync.localHost = localHost;
            changed = true;
        }

        if (TryGetInt(profile, "local_port", out int localPort))
        {
            sync.localPort = localPort;
            changed = true;
        }

        if (TryGetString(profile, "remote_host", out string remoteHost))
        {
            sync.remoteHost = remoteHost;
            changed = true;
        }

        if (TryGetInt(profile, "remote_port", out int remotePort))
        {
            sync.remotePort = remotePort;
            changed = true;
        }

        if (TryGetBool(profile, "show_fps", out bool showFps))
        {
            sync.showFPS = showFps;
            changed = true;
        }

        if (TryGetBool(profile, "show_debug_log", out bool showDebug))
        {
            sync.showDebugLog = showDebug;
            changed = true;
        }

        if (TryGetEnum(profile, "interaction_control_mode", out InteractionControlMode interactionMode))
        {
            sync.interactionControlMode = interactionMode;
            changed = true;
        }

        if (TryGetBool(profile, "auto_reconnect", out bool autoReconnect))
        {
            sync.autoReconnect = autoReconnect;
            changed = true;
        }

        if (TryGetBool(profile, "keep_scene_on_disconnect", out bool keepScene))
        {
            sync.keepSceneOnDisconnect = keepScene;
            changed = true;
        }

        return changed;
    }

    static ConfigData LoadOnce()
    {
        if (s_data != null)
            return s_data;

        s_data = new ConfigData();
        foreach (string candidate in ConfigSearchPaths())
        {
            if (!File.Exists(candidate))
                continue;

            try
            {
                ParseYaml(File.ReadAllText(candidate), s_data);
                s_data.Loaded = s_data.Global.Values.Count > 0 || s_data.SyncProfiles.Count > 0;
                s_data.Path = candidate.Replace('\\', '/');
                if (s_data.Loaded)
                {
                    Debug.Log(
                        $"[Sync] Loaded runtime config: {s_data.Path} " +
                        $"(global={s_data.Global.Values.Count}, sync_profiles={s_data.SyncProfiles.Count})");
                }
                return s_data;
            }
            catch (Exception ex)
            {
                Debug.LogWarning($"[Sync] Failed to parse {candidate}: {ex.Message}");
            }
        }

        return s_data;
    }

    /// <summary>Search paths for a config file beside the player (Editor / macOS .app / Windows exe).</summary>
    public static IEnumerable<string> SearchPathsFor(string fileName)
    {
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (string path in CollectCandidates(fileName))
        {
            if (string.IsNullOrEmpty(path))
                continue;
            string normalized = Path.GetFullPath(path).Replace('\\', '/');
            if (seen.Add(normalized))
                yield return normalized;
        }
    }

    static IEnumerable<string> ConfigSearchPaths() => SearchPathsFor(ConfigFileName);

    static IEnumerable<string> CollectCandidates(string fileName)
    {
        // User-editable config belongs OUTSIDE the .app / next to the exe — never require
        // editing files inside the bundle. Prefer beside-app / cwd first.
        if (Application.platform == RuntimePlatform.OSXPlayer
            && !string.IsNullOrEmpty(Application.dataPath))
        {
            string data = Application.dataPath.Replace('\\', '/');
            int appIdx = data.IndexOf(".app/", StringComparison.OrdinalIgnoreCase);
            if (appIdx > 0)
            {
                string appBundle = data.Substring(0, appIdx + 4);
                string besideApp = Path.GetDirectoryName(appBundle);
                if (!string.IsNullOrEmpty(besideApp))
                    yield return Path.Combine(besideApp, fileName);
            }
        }

        string cwd = Directory.GetCurrentDirectory();
        if (!string.IsNullOrEmpty(cwd))
            yield return Path.Combine(cwd, fileName);

        if (string.IsNullOrEmpty(Application.dataPath))
            yield break;

        // Fallbacks inside/near the player (dev / legacy). Still after beside-app.
        string dir = Application.dataPath;
        for (int i = 0; i < 6 && !string.IsNullOrEmpty(dir); i++)
        {
            yield return Path.Combine(dir, fileName);
            string parent = Path.GetDirectoryName(dir);
            if (string.IsNullOrEmpty(parent) || string.Equals(parent, dir, StringComparison.Ordinal))
                break;
            dir = parent;
        }
    }

    static void ParseYaml(string text, ConfigData data)
    {
        if (string.IsNullOrEmpty(text))
            return;

        string section = null;
        string currentSyncName = null;

        string[] lines = text.Split(new[] { '\r', '\n' }, StringSplitOptions.None);
        for (int i = 0; i < lines.Length; i++)
        {
            string raw = lines[i];
            if (string.IsNullOrWhiteSpace(raw))
                continue;

            string trimmed = raw.Trim();
            if (trimmed.StartsWith("#", StringComparison.Ordinal))
                continue;

            int indent = CountIndent(raw);
            if (indent == 0 && trimmed.EndsWith(":", StringComparison.Ordinal) && trimmed.IndexOf(':') == trimmed.Length - 1)
            {
                section = trimmed.Substring(0, trimmed.Length - 1).Trim().ToLowerInvariant();
                currentSyncName = null;
                continue;
            }

            int colon = trimmed.IndexOf(':');
            if (colon <= 0)
                continue;

            string key = trimmed.Substring(0, colon).Trim();
            string value = trimmed.Substring(colon + 1).Trim();
            value = StripInlineComment(value);
            value = Unquote(value);

            if (section == "syncs")
            {
                if (indent <= 2 && string.IsNullOrEmpty(value))
                {
                    currentSyncName = key;
                    if (!data.SyncProfiles.ContainsKey(currentSyncName))
                        data.SyncProfiles[currentSyncName] = new ProfileValues();
                    continue;
                }

                if (!string.IsNullOrEmpty(currentSyncName) && indent >= 2)
                {
                    data.SyncProfiles[currentSyncName].Values[key] = value;
                    continue;
                }
            }

            if (section == "defaults" && indent >= 2)
            {
                data.Global.Values[key] = value;
                continue;
            }

            if (indent == 0)
            {
                section = null;
                currentSyncName = null;

                if (TryParseDottedSyncKey(key, value, data))
                    continue;

                if (string.IsNullOrEmpty(value))
                    continue;

                data.Global.Values[key] = value;
            }
        }
    }

    static bool TryParseDottedSyncKey(string key, string value, ConfigData data)
    {
        if (!key.StartsWith("syncs.", StringComparison.OrdinalIgnoreCase))
            return false;

        string[] parts = key.Split('.');
        if (parts.Length < 3)
            return false;

        string syncName = parts[1];
        string field = parts[2];
        if (!data.SyncProfiles.TryGetValue(syncName, out ProfileValues profile))
        {
            profile = new ProfileValues();
            data.SyncProfiles[syncName] = profile;
        }
        profile.Values[field] = value;
        return true;
    }

    static int CountIndent(string line)
    {
        int count = 0;
        while (count < line.Length && line[count] == ' ')
            count++;
        return count;
    }

    static string StripInlineComment(string value)
    {
        if (value.StartsWith("#", StringComparison.Ordinal))
            return string.Empty;

        int hash = value.IndexOf(" #", StringComparison.Ordinal);
        if (hash >= 0)
            value = value.Substring(0, hash).Trim();
        return value;
    }

    static string Unquote(string value)
    {
        if (value.Length >= 2)
        {
            if ((value[0] == '"' && value[value.Length - 1] == '"') ||
                (value[0] == '\'' && value[value.Length - 1] == '\''))
            {
                return value.Substring(1, value.Length - 2);
            }
        }
        return value;
    }

    static bool TryGetString(ProfileValues profile, string key, out string value)
    {
        value = null;
        if (!profile.Values.TryGetValue(key, out string raw) || string.IsNullOrWhiteSpace(raw))
            return false;
        value = raw.Trim();
        return true;
    }

    static bool TryGetInt(ProfileValues profile, string key, out int value)
    {
        value = 0;
        if (!TryGetString(profile, key, out string raw))
            return false;
        return int.TryParse(raw, out value);
    }

    static bool TryGetBool(ProfileValues profile, string key, out bool value)
    {
        value = false;
        if (!TryGetString(profile, key, out string raw))
            return false;

        raw = raw.Trim().ToLowerInvariant();
        if (raw == "1" || raw == "true" || raw == "yes" || raw == "on")
        {
            value = true;
            return true;
        }
        if (raw == "0" || raw == "false" || raw == "no" || raw == "off")
        {
            value = false;
            return true;
        }
        return bool.TryParse(raw, out value);
    }

    static bool TryGetEnum<TEnum>(ProfileValues profile, string key, out TEnum value) where TEnum : struct
    {
        value = default;
        if (!TryGetString(profile, key, out string raw))
            return false;

        raw = raw.Trim().ToLowerInvariant().Replace('-', '_').Replace(' ', '_');
        if (typeof(TEnum) == typeof(ConnectionMode))
        {
            if (raw == "local" || raw == "localhost")
            {
                value = (TEnum)(object)ConnectionMode.Local;
                return true;
            }
            if (raw == "remote")
            {
                value = (TEnum)(object)ConnectionMode.Remote;
                return true;
            }
        }
        else if (typeof(TEnum) == typeof(InteractionControlMode))
        {
            if (raw == "interaction" || raw == "interact" || raw == "ui")
            {
                value = (TEnum)(object)InteractionControlMode.Interaction;
                return true;
            }
            if (raw == "joint" || raw == "joints")
            {
                value = (TEnum)(object)InteractionControlMode.Joint;
                return true;
            }
            // Legacy primary "force" → Interaction (apply-force is secondary ApplyForce).
            if (raw == "force")
            {
                value = (TEnum)(object)InteractionControlMode.Interaction;
                return true;
            }
        }

        foreach (TEnum candidate in Enum.GetValues(typeof(TEnum)))
        {
            if (string.Equals(candidate.ToString(), raw, StringComparison.OrdinalIgnoreCase))
            {
                value = candidate;
                return true;
            }
        }

        return false;
    }
}
