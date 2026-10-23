using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using UnityEngine;

/// <summary>
/// Loads <c>connections.yaml</c> beside the Unity player (same search paths as <see cref="SyncRuntimeConfig"/>)
/// and fills <see cref="UnisisConnectionManager.connections"/> at startup.
/// </summary>
public static class UnisisConnectionConfig
{
    public const string DefaultFileName = "connections.yaml";

    public sealed class LayoutSettings
    {
        public bool HasAutoLayoutViewports;
        public bool AutoLayoutViewports;

        public bool HasUseFullScreenViewport;
        public bool UseFullScreenViewport;

        public bool HasLabelFontSize;
        public int LabelFontSize;

        public bool HasLabelScreenSize;
        public float LabelScreenSize;

        public UnisisMapViewSettings MapViews = new UnisisMapViewSettings();
    }

    public static bool TryLoad(
        string fileName,
        out List<UnisisConnectionEntry> connections,
        out LayoutSettings layout,
        out string loadedPath)
    {
        connections = new List<UnisisConnectionEntry>();
        layout = new LayoutSettings();
        loadedPath = null;

        if (string.IsNullOrWhiteSpace(fileName))
            fileName = DefaultFileName;

        var missing = new List<string>();
        foreach (string candidate in SyncRuntimeConfig.SearchPathsFor(fileName))
        {
            if (!File.Exists(candidate))
            {
                missing.Add(candidate);
                continue;
            }

            try
            {
                Parse(File.ReadAllText(candidate), connections, layout);
                loadedPath = candidate.Replace('\\', '/');
                if (connections.Count > 0)
                {
                    Debug.Log($"[UnisisConnectionManager] Loaded {fileName} from {loadedPath}");
                    return true;
                }
                Debug.LogWarning($"[UnisisConnectionManager] {loadedPath} parsed but connections list is empty.");
            }
            catch (Exception ex)
            {
                Debug.LogWarning($"[UnisisConnectionManager] Failed to parse {candidate}: {ex.Message}");
            }
        }

        if (missing.Count > 0)
        {
            Debug.LogWarning(
                $"[UnisisConnectionManager] {fileName} not found. Searched:\n- " +
                string.Join("\n- ", missing));
        }

        return false;
    }

    static void Parse(string text, List<UnisisConnectionEntry> connections, LayoutSettings layout)
    {
        if (string.IsNullOrWhiteSpace(text))
            return;

        string section = null;
        UnisisConnectionEntry current = null;
        string connectionSubSection = null;
        UnisisSceneMirrorEntry currentMirror = null;
        string mapViewSubSection = null;
        UnisisMapViewPose currentMapRegion = null;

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

            if (indent == 0 && trimmed.EndsWith(":", StringComparison.Ordinal)
                && trimmed.IndexOf(':') == trimmed.Length - 1)
            {
                section = trimmed.Substring(0, trimmed.Length - 1).Trim().ToLowerInvariant();
                current = null;
                connectionSubSection = null;
                currentMirror = null;
                mapViewSubSection = null;
                currentMapRegion = null;
                continue;
            }

            if (section == "map_views")
            {
                if (indent == 2 && trimmed.Equals("global:", StringComparison.OrdinalIgnoreCase))
                {
                    mapViewSubSection = "global";
                    currentMapRegion = null;
                    continue;
                }

                if (indent == 2 && trimmed.Equals("regions:", StringComparison.OrdinalIgnoreCase))
                {
                    mapViewSubSection = "regions";
                    currentMapRegion = null;
                    continue;
                }

                if (mapViewSubSection == "global" && layout.MapViews.global != null &&
                    indent >= 4 && TrySplitKeyValue(trimmed, out string globalKey, out string globalValue))
                {
                    string normalizedGlobalKey = globalKey.Trim().ToLowerInvariant().Replace('-', '_');
                    if (normalizedGlobalKey == "shuffle_connections" || normalizedGlobalKey == "shuffle")
                    {
                        if (TryParseBool(StripInlineComment(Unquote(globalValue)), out bool shuffle))
                            layout.MapViews.shuffleConnections = shuffle;
                        continue;
                    }

                    ApplyMapViewPoseField(layout.MapViews.global, globalKey, globalValue);
                    continue;
                }

                if (mapViewSubSection == "regions")
                {
                    if (indent >= 4 && trimmed.StartsWith("-", StringComparison.Ordinal))
                    {
                        currentMapRegion = new UnisisMapViewPose();
                        layout.MapViews.regions.Add(currentMapRegion);

                        string itemBody = trimmed.Substring(1).Trim();
                        if (!string.IsNullOrEmpty(itemBody))
                            ApplyMapViewRegionKeyValue(currentMapRegion, itemBody);
                        continue;
                    }

                    if (currentMapRegion != null && indent >= 6 &&
                        TrySplitKeyValue(trimmed, out string regionKey, out string regionValue))
                    {
                        ApplyMapViewPoseField(currentMapRegion, regionKey, regionValue);
                        continue;
                    }
                }

                continue;
            }

            if (section == "connections")
            {
                if (indent <= 2 && trimmed.StartsWith("-", StringComparison.Ordinal))
                {
                    current = new UnisisConnectionEntry();
                    connections.Add(current);
                    connectionSubSection = null;
                    currentMirror = null;

                    string itemBody = trimmed.Substring(1).Trim();
                    if (!string.IsNullOrEmpty(itemBody))
                        ApplyKeyValue(current, itemBody);
                    continue;
                }

                if (current != null && indent >= 4 && trimmed.Equals("mirrors:", StringComparison.OrdinalIgnoreCase))
                {
                    connectionSubSection = "mirrors";
                    currentMirror = null;
                    continue;
                }

                if (connectionSubSection == "mirrors" && current != null)
                {
                    if (indent >= 4 && trimmed.StartsWith("-", StringComparison.Ordinal))
                    {
                        currentMirror = new UnisisSceneMirrorEntry();
                        current.mirrors.Add(currentMirror);

                        string itemBody = trimmed.Substring(1).Trim();
                        if (!string.IsNullOrEmpty(itemBody))
                            ApplyMirrorKeyValue(currentMirror, itemBody);
                        continue;
                    }

                    if (currentMirror != null && indent >= 6 &&
                        TrySplitKeyValue(trimmed, out string mirrorKey, out string mirrorValue))
                    {
                        ApplyMirrorField(currentMirror, mirrorKey, mirrorValue);
                        continue;
                    }
                }

                if (current != null && indent >= 2 && indent < 6 &&
                    TrySplitKeyValue(trimmed, out string key, out string value))
                {
                    connectionSubSection = null;
                    currentMirror = null;
                    ApplyField(current, key, value);
                    continue;
                }
            }

            if (section == "layout" && indent >= 2 && TrySplitKeyValue(trimmed, out string layoutKey, out string layoutValue))
            {
                ApplyLayoutField(layout, layoutKey, layoutValue);
            }
        }
    }

    static void ApplyKeyValue(UnisisConnectionEntry entry, string line)
    {
        if (!TrySplitKeyValue(line, out string key, out string value))
            return;
        ApplyField(entry, key, value);
    }

    static void ApplyMirrorKeyValue(UnisisSceneMirrorEntry mirror, string line)
    {
        if (!TrySplitKeyValue(line, out string key, out string value))
            return;
        ApplyMirrorField(mirror, key, value);
    }

    static void ApplyMapViewRegionKeyValue(UnisisMapViewPose pose, string line)
    {
        if (!TrySplitKeyValue(line, out string key, out string value))
            return;
        ApplyMapViewPoseField(pose, key, value);
    }

    static void ApplyMapViewPoseField(UnisisMapViewPose pose, string key, string value)
    {
        if (pose == null)
            return;

        key = key.Trim().ToLowerInvariant().Replace('-', '_');
        value = StripInlineComment(value);
        value = Unquote(value);

        switch (key)
        {
            case "key":
                if (int.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out int regionKey))
                    pose.key = regionKey;
                break;
            case "label":
                pose.label = value;
                break;
            case "camera_position":
            case "camera_pos":
            case "position":
                if (TryParseVector3(value, out Vector3 camPos))
                {
                    pose.cameraPosition = camPos;
                    pose.hasCameraPosition = true;
                }
                break;
            case "look_at":
            case "lookat":
            case "target":
                if (TryParseVector3(value, out Vector3 lookAt))
                {
                    pose.lookAt = lookAt;
                    pose.hasLookAt = true;
                }
                break;
            case "camera_rotation":
            case "camera_euler":
            case "rotation":
            case "euler":
                if (TryParseVector3(value, out Vector3 euler))
                {
                    pose.cameraRotationEuler = euler;
                    pose.hasExplicitRotation = true;
                }
                break;
        }
    }

    static void ApplyMirrorField(UnisisSceneMirrorEntry mirror, string key, string value)
    {
        key = key.Trim().ToLowerInvariant().Replace('-', '_');
        value = StripInlineComment(value);
        value = Unquote(value);

        switch (key)
        {
            case "label":
                mirror.label = value;
                break;
            case "task":
            case "task_description":
            case "title":
            case "name":
                mirror.task = value;
                break;
            case "region":
            case "region_key":
                if (int.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out int mirrorRegion))
                    mirror.region = mirrorRegion;
                break;
            case "label_offset":
            case "text_offset":
                if (TryParseVector3(value, out Vector3 mirrorLabelOffset))
                    mirror.labelOffset = mirrorLabelOffset;
                break;
            case "position":
            case "world_position":
                if (TryParseVector3(value, out Vector3 pos))
                    mirror.worldPosition = pos;
                break;
            case "rotation":
            case "world_rotation":
            case "world_euler":
                if (TryParseVector3(value, out Vector3 rot))
                    mirror.worldEuler = rot;
                break;
        }
    }

    static void ApplyField(UnisisConnectionEntry entry, string key, string value)
    {
        key = key.Trim().ToLowerInvariant().Replace('-', '_');
        value = StripInlineComment(value);
        value = Unquote(value);

        switch (key)
        {
            case "label":
                entry.label = value;
                break;
            case "task":
            case "task_description":
            case "description":
                entry.task = value;
                break;
            case "target":
            case "target_object":
            case "task_target":
                entry.target = value;
                break;
            case "host":
                entry.host = value;
                break;
            case "port":
                if (int.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out int port))
                    entry.port = port;
                break;
            case "cache_profile":
            case "offline_cache_profile":
                entry.cacheProfile = value;
                break;
            case "region":
            case "region_key":
                if (int.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out int entryRegion))
                    entry.region = entryRegion;
                break;
            case "focus_hotkey":
            case "hotkey":
            case "focus_shortcut":
            case "shortcut":
                entry.focusHotkey = value != null ? value.Trim() : "";
                break;
            case "label_offset":
            case "text_offset":
                if (TryParseVector3(value, out Vector3 labelOffset))
                    entry.labelOffset = labelOffset;
                break;
            case "scene_offset":
                if (TryParseVector3(value, out Vector3 offset))
                {
                    entry.sceneOffset = offset;
                    entry.sceneOffsetConfigured = true;
                }
                break;
            case "scene_rotation":
            case "rotation":
                if (TryParseVector3(value, out Vector3 sceneRot))
                {
                    entry.sceneRotationEuler = sceneRot;
                    entry.sceneRotationConfigured = true;
                }
                break;
            case "focus_camera_offset":
            case "focus_camera_world_offset":
                if (TryParseVector3(value, out Vector3 camOffset))
                {
                    entry.focusCameraWorldOffset = camOffset;
                    entry.HasFocusCameraOffset = true;
                }
                break;
            case "focus_look_at_offset":
            case "focus_lookat_offset":
            case "look_at_offset":
                if (TryParseVector3(value, out Vector3 lookOffset))
                {
                    entry.focusLookAtWorldOffset = lookOffset;
                    entry.HasFocusCameraOffset = true;
                }
                break;
            case "focus_camera_local_position":
            case "focus_camera_position":
                if (TryParseVector3(value, out Vector3 focusPos))
                    entry.focusCameraLocalPosition = focusPos;
                break;
            case "focus_camera_local_euler":
            case "focus_camera_euler":
                if (TryParseVector3(value, out Vector3 focusEuler))
                    entry.focusCameraLocalEuler = focusEuler;
                break;
            case "override_viewport":
                if (TryParseBool(value, out bool overrideViewport))
                    entry.overrideViewport = overrideViewport;
                break;
            case "viewport_rect":
                if (TryParseRect(value, out Rect rect))
                    entry.viewportRect = rect;
                break;
        }
    }

    static void ApplyLayoutField(LayoutSettings layout, string key, string value)
    {
        key = key.Trim().ToLowerInvariant().Replace('-', '_');
        value = StripInlineComment(value);
        value = Unquote(value);

        switch (key)
        {
            case "auto_layout_viewports":
                if (TryParseBool(value, out bool autoLayout))
                {
                    layout.HasAutoLayoutViewports = true;
                    layout.AutoLayoutViewports = autoLayout;
                }
                break;
            case "use_full_screen_viewport":
                if (TryParseBool(value, out bool fullScreen))
                {
                    layout.HasUseFullScreenViewport = true;
                    layout.UseFullScreenViewport = fullScreen;
                }
                break;
            case "label_font_size":
            case "label_fontsize":
                if (int.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out int labelFontSize))
                {
                    layout.HasLabelFontSize = true;
                    layout.LabelFontSize = labelFontSize;
                }
                break;
            case "label_screen_size":
            case "label_size":
                if (float.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out float labelScreenSize))
                {
                    layout.HasLabelScreenSize = true;
                    layout.LabelScreenSize = labelScreenSize;
                }
                break;
        }
    }

    static bool TrySplitKeyValue(string trimmed, out string key, out string value)
    {
        key = null;
        value = null;
        int colon = trimmed.IndexOf(':');
        if (colon <= 0)
            return false;
        key = trimmed.Substring(0, colon).Trim();
        value = trimmed.Substring(colon + 1).Trim();
        return true;
    }

    static bool TryParseVector3(string value, out Vector3 result)
    {
        result = Vector3.zero;
        if (string.IsNullOrWhiteSpace(value))
            return false;

        value = value.Trim();
        if (value.StartsWith("[", StringComparison.Ordinal) && value.EndsWith("]", StringComparison.Ordinal))
            value = value.Substring(1, value.Length - 2);

        string[] parts = value.Split(new[] { ',', ' ' }, StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length < 3)
            return false;

        if (!float.TryParse(parts[0], NumberStyles.Float, CultureInfo.InvariantCulture, out float x))
            return false;
        if (!float.TryParse(parts[1], NumberStyles.Float, CultureInfo.InvariantCulture, out float y))
            return false;
        if (!float.TryParse(parts[2], NumberStyles.Float, CultureInfo.InvariantCulture, out float z))
            return false;

        result = new Vector3(x, y, z);
        return true;
    }

    static bool TryParseRect(string value, out Rect result)
    {
        result = new Rect(0f, 0f, 1f, 1f);
        if (string.IsNullOrWhiteSpace(value))
            return false;

        value = value.Trim();
        if (value.StartsWith("[", StringComparison.Ordinal) && value.EndsWith("]", StringComparison.Ordinal))
            value = value.Substring(1, value.Length - 2);

        string[] parts = value.Split(new[] { ',', ' ' }, StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length < 4)
            return false;

        if (!float.TryParse(parts[0], NumberStyles.Float, CultureInfo.InvariantCulture, out float x))
            return false;
        if (!float.TryParse(parts[1], NumberStyles.Float, CultureInfo.InvariantCulture, out float y))
            return false;
        if (!float.TryParse(parts[2], NumberStyles.Float, CultureInfo.InvariantCulture, out float w))
            return false;
        if (!float.TryParse(parts[3], NumberStyles.Float, CultureInfo.InvariantCulture, out float h))
            return false;

        result = new Rect(x, y, w, h);
        return true;
    }

    static bool TryParseBool(string value, out bool result)
    {
        result = false;
        if (string.IsNullOrWhiteSpace(value))
            return false;

        value = value.Trim().ToLowerInvariant();
        if (value == "1" || value == "true" || value == "yes" || value == "on")
        {
            result = true;
            return true;
        }
        if (value == "0" || value == "false" || value == "no" || value == "off")
        {
            result = false;
            return true;
        }
        return bool.TryParse(value, out result);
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
}
