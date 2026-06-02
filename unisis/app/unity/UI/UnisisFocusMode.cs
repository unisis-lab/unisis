using System;
using UnityEngine;
using UnityEngine.InputSystem;

/// <summary>
/// Coordinates scene-focus vs god-view (ESC). Raises events for UI layout scripts.
/// Auto-created at runtime if missing.
/// </summary>
[DisallowMultipleComponent]
public sealed class UnisisFocusModeInput : MonoBehaviour
{
    public static UnisisFocusModeInput Instance { get; private set; }

    /// <summary>Last viewport camera used for scene click (used for ESC god-view fly).</summary>
    public static Camera LastViewCamera { get; private set; }

    /// <summary>True after ESC until a scene is clicked again.</summary>
    public static bool IsGodView { get; private set; }

    /// <summary>Scene clicked — UI should return to rest layout; camera flies to Sync pose elsewhere.</summary>
    public static event Action SceneFocusEntered;

    /// <summary>ESC pressed — UI should move to god-view layout; camera flies to global god pose.</summary>
    public static event Action GodViewEntered;

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void EnsureHost()
    {
        if (FindObjectOfType<UnisisFocusModeInput>(true) != null)
            return;
        var go = new GameObject("UnisisFocusMode");
        go.AddComponent<UnisisFocusModeInput>();
    }

    void Awake()
    {
        if (Instance != null && Instance != this)
        {
            Destroy(gameObject);
            return;
        }

        Instance = this;
    }

    void OnDestroy()
    {
        if (Instance == this)
            Instance = null;
    }

    void Update()
    {
        if (Keyboard.current == null || !Keyboard.current.escapeKey.wasPressedThisFrame)
            return;

        UnisisGodViewSettings settings = UnisisGodViewSettings.Instance;
        if (settings == null)
        {
            Debug.LogWarning("[UnisisFocusMode] ESC: no UnisisGodViewSettings in scene.");
            return;
        }

        if (!settings.TryGetGodViewPose(out Vector3 pos, out Quaternion rot))
            return;

        Camera cam = LastViewCamera;
        if (cam == null)
            cam = Camera.main;

        RequestGodView(cam);
    }

    /// <summary>Fly to global god pose and enter god-view UI/dimming mode (same as ESC).</summary>
    public static void RequestGodView(Camera viewCamera)
    {
        UnisisGodViewSettings settings = UnisisGodViewSettings.Instance;
        if (settings == null)
        {
            Debug.LogWarning("[UnisisFocusMode] God view: no UnisisGodViewSettings in scene.");
            return;
        }

        if (!settings.TryGetGodViewPose(out Vector3 pos, out Quaternion rot))
            return;

        Camera cam = viewCamera;
        if (cam == null)
            cam = Camera.main;

        UnisisObservationCameraFly.RequestFlyToWorldPose(pos, rot, cam);
        EnterGodView(cam);
    }

    public static void NotifySceneFocused(Camera viewCamera)
    {
        if (viewCamera != null)
            LastViewCamera = viewCamera;
        IsGodView = false;
        SceneFocusEntered?.Invoke();
    }

    static void EnterGodView(Camera viewCamera)
    {
        if (viewCamera != null)
            LastViewCamera = viewCamera;
        IsGodView = true;
        GodViewEntered?.Invoke();
    }
}
