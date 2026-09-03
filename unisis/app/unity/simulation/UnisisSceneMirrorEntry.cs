using System;
using UnityEngine;

/// <summary>
/// World-space pose for a mirage copy of a synced scene (render-only duplicate).
/// </summary>
[Serializable]
public class UnisisSceneMirrorEntry
{
    [Tooltip("Optional label (e.g. Mirage_A). Used as mirage mount name, not billboard text.")]
    public string label = "";

    [Tooltip("Billboard text for this mirror (YAML: task). When empty, falls back to the main connection label/task.")]
    public string task = "";

    [Tooltip("Parent map region key for this mirror (matches a map_views.regions[].key). 0 = inherit/global.")]
    public int region = 0;

    [Tooltip("World-space billboard label offset in mirage root local axes (YAML: label_offset).")]
    public Vector3 labelOffset = Vector3.zero;

    [Tooltip("World-axis offset from the live UnisisScene origin position (not rotated with scene root).")]
    public Vector3 worldPosition = Vector3.zero;

    [Tooltip("Euler rotation relative to the UnisisScene root orientation.")]
    public Vector3 worldEuler = Vector3.zero;
}
