using System;
using UnityEngine;

/// <summary>
/// World-space pose for a mirage copy of a synced scene (render-only duplicate).
/// </summary>
[Serializable]
public class UnisisSceneMirrorEntry
{
    [Tooltip("Optional label (e.g. Mirage_A).")]
    public string label = "";

    [Tooltip("Offset from the live UnisisScene origin (follows scene.offset), not absolute world zero.")]
    public Vector3 worldPosition = Vector3.zero;

    [Tooltip("Euler rotation relative to the UnisisScene root orientation.")]
    public Vector3 worldEuler = Vector3.zero;
}
