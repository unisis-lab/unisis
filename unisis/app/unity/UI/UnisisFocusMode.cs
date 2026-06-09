using System;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.InputSystem;
using UnityEngine.UI;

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

    /// <summary>True in global overview; false after selecting a scene. Only ESC returns to god view.</summary>
    public static bool IsGodView { get; private set; } = true;

    /// <summary>God-view scene mode (YAML click_mode: god_view): M toggled focus-style menu layout while camera stays free.</summary>
    public static bool IsGodViewMenuOverlayVisible { get; private set; }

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

        // Start in god-view UI/dimming; camera stays put until ESC or first scene pick.
        if (IsGodView)
            GodViewEntered?.Invoke();
    }

    void OnDestroy()
    {
        if (Instance == this)
            Instance = null;
    }

    void Update()
    {
        if (Keyboard.current == null)
            return;

        if (Keyboard.current.mKey.wasPressedThisFrame)
            TryToggleGodViewMenuOverlay();

        if (Keyboard.current.escapeKey.wasPressedThisFrame)
            TryEnterGodViewFromEsc();
    }

    static void TryEnterGodViewFromEsc()
    {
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

    static void TryToggleGodViewMenuOverlay()
    {
        if (!IsGodViewSceneModeActive() || !IsGodView || IsUiTextInputFocused())
            return;

        SetGodViewMenuOverlayVisible(!IsGodViewMenuOverlayVisible);
    }

    /// <summary>Show/hide focus-style menu layout without leaving god-view scene mode.</summary>
    public static void SetGodViewMenuOverlayVisible(bool visible)
    {
        if (!IsGodViewSceneModeActive() || !IsGodView)
            return;

        if (IsGodViewMenuOverlayVisible == visible)
            return;

        IsGodViewMenuOverlayVisible = visible;
        if (visible)
            SceneFocusEntered?.Invoke();
        else
            GodViewEntered?.Invoke();
    }

    static bool IsGodViewSceneModeActive()
    {
        Sync sync = Sync.DefaultSync;
        if (sync != null && sync.ShouldClickOpenGodView)
            return true;

        Sync[] all = UnityEngine.Object.FindObjectsOfType<Sync>(true);
        Sync sole = null;
        int count = 0;
        for (int i = 0; i < all.Length; i++)
        {
            Sync s = all[i];
            if (s == null || !s.isActiveAndEnabled)
                continue;
            count++;
            sole = s;
        }

        return count == 1 && sole != null && sole.ShouldClickOpenGodView;
    }

    static bool IsUiTextInputFocused()
    {
        EventSystem es = EventSystem.current;
        if (es == null || es.currentSelectedGameObject == null)
            return false;
        return es.currentSelectedGameObject.GetComponent<InputField>() != null;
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

    public static void RememberViewCamera(Camera viewCamera)
    {
        if (viewCamera != null)
            LastViewCamera = viewCamera;
    }

    public static void NotifySceneFocused(Camera viewCamera)
    {
        RememberViewCamera(viewCamera);
        IsGodViewMenuOverlayVisible = false;
        IsGodView = false;
        SceneFocusEntered?.Invoke();
        Sync.DefaultSync?.RefreshRobotTelemetry();
    }

    static void EnterGodView(Camera viewCamera)
    {
        if (viewCamera != null)
            LastViewCamera = viewCamera;
        IsGodViewMenuOverlayVisible = false;
        IsGodView = true;
        GodViewEntered?.Invoke();
    }
}
