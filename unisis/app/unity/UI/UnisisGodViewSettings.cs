using UnityEngine;

/// <summary>
/// Global god-view camera pose (shared by all Sync instances). Press ESC to fly here.
/// Add once to the scene (e.g. on a Canvas or scene root) and fill world Position + Rotation.
/// </summary>
[DisallowMultipleComponent]
public sealed class UnisisGodViewSettings : MonoBehaviour
{
    public static UnisisGodViewSettings Instance { get; private set; }

    [Header("God View Camera (world space, shared)")]
    [Tooltip("World position of the overview camera when ESC is pressed.")]
    public Vector3 godViewWorldPosition;

    [Tooltip("World rotation of the overview camera when ESC is pressed.")]
    public Quaternion godViewWorldRotation = Quaternion.identity;

    [Header("Behavior")]
    public bool enableGodViewOnEscape = true;

    void Awake()
    {
        if (Instance != null && Instance != this)
        {
            Debug.LogWarning("[UnisisGodViewSettings] Duplicate instance ignored.", this);
            return;
        }

        Instance = this;
    }

    void OnDestroy()
    {
        if (Instance == this)
            Instance = null;
    }

    public bool TryGetGodViewPose(out Vector3 worldPosition, out Quaternion worldRotation)
    {
        worldPosition = godViewWorldPosition;
        worldRotation = godViewWorldRotation;
        if (worldRotation.x == 0f && worldRotation.y == 0f && worldRotation.z == 0f && worldRotation.w == 0f)
            worldRotation = Quaternion.identity;
        else
            worldRotation = worldRotation.normalized;
        return enableGodViewOnEscape;
    }
}
