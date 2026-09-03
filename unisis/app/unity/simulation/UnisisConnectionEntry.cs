using System;
using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// One Unisis Python sync endpoint and its Unity-side presentation settings.
/// Used by <see cref="UnisisConnectionManager"/> to spawn dynamic <see cref="Sync"/> instances.
/// </summary>
[Serializable]
public class UnisisConnectionEntry
{
    [Tooltip("Optional label for the spawned GameObject (e.g. LeftTop). Empty → UnisisSync_<port>.")]
    public string label = "";

    [Tooltip("Short task description shown on the world-space scene label (line 2).")]
    public string task = "";

    [Tooltip("Target object keyword(s) for the left-panel Target row (substring match on entity id). Comma-separated allowed.")]
    public string target = "";

    [Tooltip("Python sync TCP host.")]
    public string host = "127.0.0.1";

    [Tooltip("Python sync TCP port (must match Unisis service.port / --port).")]
    public int port = 8888;

    [Tooltip("Client offline scene cache profile (matches scene.unity.cache_profile in YAML).")]
    public string cacheProfile = "";

    [Tooltip("Parent map region key (matches a map_views.regions[].key). ESC after focus returns to this region's view. 0 = global.")]
    public int region = 0;

    [Tooltip("Optional keyboard shortcut to focus this workstation (YAML: focus_hotkey). Examples: q, f, f1. Empty = none.")]
    public string focusHotkey = "";

    [Tooltip("World-space billboard label offset in UnisisScene local axes (YAML: label_offset).")]
    public Vector3 labelOffset = Vector3.zero;

    [Tooltip("UnisisScene root local position (same meaning as scene.offset in YAML).")]
    public Vector3 sceneOffset = Vector3.zero;

    [Tooltip("True when connections.yaml explicitly sets scene_offset for this connection.")]
    public bool sceneOffsetConfigured;

    [Tooltip("UnisisScene root local euler (degrees). YAML: scene_rotation or rotation.")]
    public Vector3 sceneRotationEuler = Vector3.zero;

    [Tooltip("True when connections.yaml explicitly sets scene_rotation for this connection.")]
    public bool sceneRotationConfigured;

    [Header("Focus camera (observation view on scene select)")]
    [Tooltip("World-space offset from clicked scene/mirage root position to camera.")]
    public Vector3 focusCameraWorldOffset = new Vector3(0f, 2f, -2f);

    [Tooltip("World-space offset from renderer bounds center to look-at point.")]
    public Vector3 focusLookAtWorldOffset = Vector3.zero;

    [Tooltip("Legacy: camera local position on Sync root (used when focus_camera_offset is omitted).")]
    public Vector3 focusCameraLocalPosition = new Vector3(2f, 1.4f, -2f);

    [Tooltip("Legacy: camera local euler on Sync root (used when focus_camera_offset is omitted).")]
    public Vector3 focusCameraLocalEuler = new Vector3(40f, 179f, 0f);

    public bool HasFocusCameraOffset;

    [Header("Viewport (optional)")]
    [Tooltip("When true, assign Camera.rect on the spawned instance (see manager auto-layout).")]
    public bool overrideViewport = false;

    [Tooltip("Normalized viewport rect (0–1): x, y, width, height.")]
    public Rect viewportRect = new Rect(0f, 0f, 1f, 1f);

    [Header("Mirage renders (world-space copies)")]
    [Tooltip("Render-only duplicates at fixed world position/rotation; share meshes with the main scene.")]
    public List<UnisisSceneMirrorEntry> mirrors = new List<UnisisSceneMirrorEntry>();
}
