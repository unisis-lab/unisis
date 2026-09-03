using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.InputSystem;
using UnityEngine.UI;

/// <summary>
/// Global map camera: digit 0 = macro global, 1–9 = regions (connections.yaml map_views).
/// ESC after scene focus returns to the active region, not necessarily global.
/// </summary>
[DisallowMultipleComponent]
public sealed class UnisisMapViewController : MonoBehaviour
{
    public static UnisisMapViewController Instance { get; private set; }

    /// <summary>Fired after <see cref="ApplySettings"/> completes.</summary>
    public static event Action SettingsApplied;

    /// <summary>Fired when the active map region key changes (0 = global, 1–9 = region).</summary>
    public static event Action RegionViewChanged;

    [SerializeField] UnisisMapViewSettings settings = new UnisisMapViewSettings();

    int _activeRegionKey;
    bool _hasActiveRegion;

    public int ActiveRegionKey => _activeRegionKey;
    public bool HasConfiguredViews => settings != null && settings.HasAnyPose;
    public bool HasGlobalPanorama => settings != null && settings.HasGlobalPose;

    /// <summary>God view at map_views.global (digit 0 / 大全景).</summary>
    public bool IsGlobalPanoramaView =>
        UnisisFocusModeInput.IsGodView && _hasActiveRegion && _activeRegionKey == 0;

    /// <summary>God view at a numbered region (digits 1–9).</summary>
    public bool IsRegionOverviewView =>
        UnisisFocusModeInput.IsGodView && _hasActiveRegion && _activeRegionKey >= 1;

    public bool HasNavigableRegions
    {
        get
        {
            CollectNavigableRegions(_regionScratch);
            return _regionScratch.Count > 0;
        }
    }

    static readonly List<UnisisMapViewPose> _regionScratch = new List<UnisisMapViewPose>();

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

    public void ApplySettings(UnisisMapViewSettings mapViews)
    {
        settings = mapViews ?? new UnisisMapViewSettings();
        _activeRegionKey = 0;
        _hasActiveRegion = settings.HasGlobalPose;

        if (UnisisFocusModeInput.IsGodView && settings.HasGlobalPose)
            RequestRegionView(0, forceFly: true);
        else
            RegionViewChanged?.Invoke();

        SettingsApplied?.Invoke();
    }

    public void CollectNavigableRegions(List<UnisisMapViewPose> dest)
    {
        if (dest == null)
            return;
        dest.Clear();
        if (settings?.regions == null)
            return;

        for (int i = 0; i < settings.regions.Count; i++)
        {
            UnisisMapViewPose region = settings.regions[i];
            if (region == null || !region.IsValid || region.key < 1 || region.key > 9)
                continue;
            dest.Add(region);
        }

        dest.Sort((a, b) => a.key.CompareTo(b.key));
    }

    void Update()
    {
        if (!HasConfiguredViews || !UnisisFocusModeInput.IsGodView || IsUiTextInputFocused())
            return;

        if (Keyboard.current == null)
            return;

        if (Keyboard.current.digit0Key.wasPressedThisFrame)
        {
            RequestRegionView(0, forceFly: true);
            return;
        }

        for (int digit = 1; digit <= 9; digit++)
        {
            if (WasDigitPressed(digit))
            {
                RequestRegionView(digit, forceFly: true);
                return;
            }
        }
    }

    static bool WasDigitPressed(int digit)
    {
        if (Keyboard.current == null || digit < 0 || digit > 9)
            return false;

        switch (digit)
        {
            case 0: return Keyboard.current.digit0Key.wasPressedThisFrame;
            case 1: return Keyboard.current.digit1Key.wasPressedThisFrame;
            case 2: return Keyboard.current.digit2Key.wasPressedThisFrame;
            case 3: return Keyboard.current.digit3Key.wasPressedThisFrame;
            case 4: return Keyboard.current.digit4Key.wasPressedThisFrame;
            case 5: return Keyboard.current.digit5Key.wasPressedThisFrame;
            case 6: return Keyboard.current.digit6Key.wasPressedThisFrame;
            case 7: return Keyboard.current.digit7Key.wasPressedThisFrame;
            case 8: return Keyboard.current.digit8Key.wasPressedThisFrame;
            case 9: return Keyboard.current.digit9Key.wasPressedThisFrame;
            default: return false;
        }
    }

    public void RememberRegionBeforeSceneFocus()
    {
        if (!_hasActiveRegion)
            return;
        // Active region is already stored in _activeRegionKey.
    }

    /// <summary>
    /// Record the parent region of the scene/mirror just focused (no camera fly).
    /// ESC then returns to this region instead of always jumping to global.
    /// </summary>
    public void SetActiveRegionFromFocus(int regionKey)
    {
        _activeRegionKey = regionKey;
        _hasActiveRegion = true;
        RegionViewChanged?.Invoke();
    }

    public bool TryFlyToActiveRegion(Camera viewCamera)
    {
        if (!_hasActiveRegion)
            return false;
        return FlyToRegion(_activeRegionKey, viewCamera);
    }

    public bool RequestRegionView(int key, bool forceFly = false)
    {
        if (settings == null || !settings.TryGetPose(key, out _, out _))
            return false;

        UnisisFocusModeInput.EnsureRegionOverviewMode(ResolveViewCamera());

        _activeRegionKey = key;
        _hasActiveRegion = true;
        RegionViewChanged?.Invoke();

        if (!forceFly && !UnisisFocusModeInput.IsGodView)
            return true;

        Camera cam = ResolveViewCamera();
        return FlyToRegion(key, cam);
    }

    bool FlyToRegion(int key, Camera cam)
    {
        if (settings == null || cam == null)
            return false;
        if (!settings.TryGetPose(key, out Vector3 pos, out Quaternion rot))
            return false;

        UnisisObservationCameraFly.RequestFlyToWorldPose(pos, rot, cam);
        return true;
    }

    static Camera ResolveViewCamera()
    {
        Vector2 screen = Vector2.zero;
        if (Mouse.current != null)
            screen = Mouse.current.position.ReadValue();

        Camera cam = UnisisScreenPick.GetControllableViewCamera(screen);
        if (cam == null)
            cam = UnisisFocusModeInput.LastViewCamera;
        if (cam == null)
            cam = Camera.main;
        return cam;
    }

    static bool IsUiTextInputFocused()
    {
        EventSystem es = EventSystem.current;
        if (es == null || es.currentSelectedGameObject == null)
            return false;
        return es.currentSelectedGameObject.GetComponent<InputField>() != null;
    }
}
