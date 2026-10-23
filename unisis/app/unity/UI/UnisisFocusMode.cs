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

    /// <summary>True in region overview; false after selecting a workstation. ESC returns to region overview.</summary>
    public static bool IsGodView { get; private set; } = true;

    /// <summary>UnisisScene root or a mirage mount root last focused within the selected Sync.</summary>
    public static Transform FocusedSceneRoot { get; private set; }

    /// <summary>God-view scene mode (YAML click_mode: god_view): M toggled focus-style menu layout while camera stays free.</summary>
    public static bool IsGodViewMenuOverlayVisible { get; private set; }

    /// <summary>Scene clicked — UI should return to rest layout; camera flies to Sync pose elsewhere.</summary>
    public static event Action SceneFocusEntered;

    /// <summary>ESC pressed — UI returns to region overview; camera flies to the active region.</summary>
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
        bool remoteEsc = UnisisRemoteHotkeyBus.WasEscapeThisFrame();
        bool remoteM = UnisisRemoteHotkeyBus.WasPressedThisFrame("m");

        if (Keyboard.current == null && !remoteEsc && !remoteM)
            return;

        if (remoteM || (Keyboard.current != null && Keyboard.current.mKey.wasPressedThisFrame))
            TryToggleGodViewMenuOverlay();

        bool esc =
            remoteEsc ||
            (Keyboard.current != null && Keyboard.current.escapeKey.wasPressedThisFrame);
        if (esc)
        {
            // If the M-summoned menu ring is up in god view, ESC just dismisses it (camera stays put).
            if (IsGodView && IsGodViewMenuOverlayVisible)
                SetGodViewMenuOverlayVisible(false);
            else
                TryEnterGodViewFromEsc();
        }
    }

    static void TryEnterGodViewFromEsc()
    {
        Vector2 screen = Vector2.zero;
        if (Mouse.current != null)
            screen = Mouse.current.position.ReadValue();

        Camera cam = UnisisScreenPick.GetControllableViewCamera(screen);
        if (cam == null)
            cam = LastViewCamera;
        if (cam == null)
            cam = Camera.main;

        bool flew = false;
        UnisisMapViewController mapViews = UnisisMapViewController.Instance;
        if (mapViews != null && mapViews.HasConfiguredViews)
        {
            flew = mapViews.TryFlyToActiveRegion(cam);
            if (!flew)
            {
                int key = mapViews.GetDefaultRegionKey();
                if (key >= 1)
                    flew = mapViews.RequestRegionView(key, forceFly: true);
            }
        }

        if (!flew)
        {
            UnisisGodViewSettings settings = UnisisGodViewSettings.Instance;
            if (settings != null && settings.TryGetGodViewPose(out Vector3 pos, out Quaternion rot))
                UnisisObservationCameraFly.RequestFlyToWorldPose(pos, rot, cam);
            else if (settings == null && (mapViews == null || !mapViews.HasConfiguredViews))
                Debug.LogWarning("[UnisisFocusMode] ESC: no map_views.regions and no UnisisGodViewSettings.");
        }

        EnterGodView(cam);
        RobotScenePreviewUi.ResetClickRoutingState();
    }

    /// <summary>Same as pressing ESC: leave workstation focus and return to the active region / god overview.</summary>
    public static void RequestEscToOverview()
    {
        if (IsGodView && IsGodViewMenuOverlayVisible)
        {
            SetGodViewMenuOverlayVisible(false);
            return;
        }

        TryEnterGodViewFromEsc();
    }

    static void TryToggleGodViewMenuOverlay()
    {
        // Any global god-view (single click_god_view scene OR multi-connection overview) can summon
        // the focus-style menu ring with M; ESC dismisses it via EnterGodView.
        if (!IsGodView || IsUiTextInputFocused())
            return;

        SetGodViewMenuOverlayVisible(!IsGodViewMenuOverlayVisible);
    }

    /// <summary>Show/hide focus-style menu layout without leaving god-view scene mode.</summary>
    public static void SetGodViewMenuOverlayVisible(bool visible)
    {
        if (!IsGodView)
            return;

        if (IsGodViewMenuOverlayVisible == visible)
            return;

        IsGodViewMenuOverlayVisible = visible;
        if (visible)
            SceneFocusEntered?.Invoke();
        else
            GodViewEntered?.Invoke();
    }

    static bool IsUiTextInputFocused()
    {
        EventSystem es = EventSystem.current;
        if (es == null || es.currentSelectedGameObject == null)
            return false;
        return es.currentSelectedGameObject.GetComponent<InputField>() != null;
    }

    /// <summary>Enter region overview (active/default region). Same UI mode as ESC from workstation focus.</summary>
    public static void RequestGodView(Camera viewCamera)
    {
        Vector2 screen = Vector2.zero;
        if (Mouse.current != null)
            screen = Mouse.current.position.ReadValue();

        Camera cam = UnisisScreenPick.GetControllableViewCamera(screen);
        if (cam == null)
            cam = viewCamera;
        if (cam == null)
            cam = LastViewCamera;
        if (cam == null)
            cam = Camera.main;

        EnterGodView(cam);
        RobotScenePreviewUi.ResetClickRoutingState();

        UnisisMapViewController mapViews = UnisisMapViewController.Instance;
        if (mapViews != null && mapViews.HasConfiguredViews)
        {
            int key = mapViews.ActiveRegionKey;
            if (key < 1)
                key = mapViews.GetDefaultRegionKey();
            if (key >= 1)
                mapViews.RequestRegionView(key, forceFly: true);
            return;
        }

        UnisisGodViewSettings settings = UnisisGodViewSettings.Instance;
        if (settings == null)
        {
            Debug.LogWarning("[UnisisFocusMode] Region overview: no map_views.regions and no UnisisGodViewSettings.");
            return;
        }

        if (!settings.TryGetGodViewPose(out Vector3 pos, out Quaternion rot))
            return;

        UnisisObservationCameraFly.RequestFlyToWorldPose(pos, rot, cam);
    }

    public static void RememberViewCamera(Camera viewCamera)
    {
        if (viewCamera != null)
            LastViewCamera = viewCamera;
    }

    public static void NotifySceneFocused(Camera viewCamera)
    {
        NotifySceneFocused(viewCamera, null);
    }

    public static void NotifySceneFocused(Camera viewCamera, Transform focusRoot)
    {
        BeginSceneFocus(viewCamera, focusRoot);
        EndSceneFocus();
    }

    /// <summary>Enter scene-focus mode before DefaultSync changes (so isolation runs with IsGodView=false).</summary>
    public static void BeginSceneFocus(Camera viewCamera, Transform focusRoot)
    {
        Camera cam = viewCamera;
        if (cam == null || cam.GetComponentInParent<CameraController>() == null)
            cam = UnisisScreenPick.GetControllableViewCamera(Vector2.zero);
        RememberViewCamera(cam);
        FocusedSceneRoot = focusRoot;
        UnisisMapViewController.Instance?.RememberRegionBeforeSceneFocus();
        IsGodViewMenuOverlayVisible = false;
        IsGodView = false;
        RobotScenePreviewUi.ResetClickRoutingState();
    }

    /// <summary>Notify listeners after DefaultSync is set for the focused scene.</summary>
    public static void EndSceneFocus()
    {
        SceneFocusEntered?.Invoke();
        Sync.DefaultSync?.RefreshRobotTelemetry();
    }

    /// <summary>Map region navigation: numbered region or global overview — clears scene focus.</summary>
    public static void EnsureRegionOverviewMode(Camera viewCamera = null)
    {
        if (viewCamera != null)
            LastViewCamera = viewCamera;
        if (IsGodView && FocusedSceneRoot == null && !IsGodViewMenuOverlayVisible)
            return;
        EnterGodView(viewCamera);
    }

    static void EnterGodView(Camera viewCamera)
    {
        if (viewCamera != null)
            LastViewCamera = viewCamera;
        IsGodViewMenuOverlayVisible = false;
        IsGodView = true;
        FocusedSceneRoot = null;
        GodViewEntered?.Invoke();
    }
}
