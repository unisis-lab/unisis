using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.InputSystem;
using UnityEngine.UI;

/// <summary>
/// Region overview camera: digits 1–9 fly to <c>map_views.regions</c> (connections.yaml).
/// No top-level global panorama; startup defaults to the first region.
/// ESC after scene focus returns to the active region overview.
/// </summary>
[DisallowMultipleComponent]
public sealed class UnisisMapViewController : MonoBehaviour
{
    public static UnisisMapViewController Instance { get; private set; }

    /// <summary>Fired after <see cref="ApplySettings"/> completes.</summary>
    public static event Action SettingsApplied;

    /// <summary>Fired when the active map region key changes (1–9).</summary>
    public static event Action RegionViewChanged;

    [SerializeField] UnisisMapViewSettings settings = new UnisisMapViewSettings();

    int _activeRegionKey;
    bool _hasActiveRegion;

    public int ActiveRegionKey => _activeRegionKey;
    public bool HasConfiguredViews => settings != null && settings.HasAnyRegion;
    /// <summary>Legacy: global panorama is no longer used.</summary>
    public bool HasGlobalPanorama => false;

    /// <summary>Always false — global panorama removed.</summary>
    public bool IsGlobalPanoramaView => false;

    /// <summary>Region overview (digits 1–9), not workstation focus.</summary>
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

    /// <summary>Count of digit-key regions (1–9) from map_views.</summary>
    public int NavigableRegionCount
    {
        get
        {
            CollectNavigableRegions(_regionScratch);
            return _regionScratch.Count;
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

    /// <summary>First valid region key in YAML order (sorted by key), or -1.</summary>
    public int GetDefaultRegionKey()
    {
        CollectNavigableRegions(_regionScratch);
        return _regionScratch.Count > 0 ? _regionScratch[0].key : -1;
    }

    public void ApplySettings(UnisisMapViewSettings mapViews)
    {
        settings = mapViews ?? new UnisisMapViewSettings();
        int defaultKey = GetDefaultRegionKey();
        if (defaultKey >= 1)
        {
            _activeRegionKey = defaultKey;
            _hasActiveRegion = true;
            if (UnisisFocusModeInput.IsGodView)
                RequestRegionView(defaultKey, forceFly: true);
            else
                RegionViewChanged?.Invoke();
        }
        else
        {
            _activeRegionKey = 0;
            _hasActiveRegion = false;
            RegionViewChanged?.Invoke();
        }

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
        if (Keyboard.current == null || digit < 1 || digit > 9)
            return false;

        switch (digit)
        {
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
        // Key 0 was global panorama; redirect to the default region instead.
        if (key <= 0)
            key = GetDefaultRegionKey();
        if (key < 1 || settings == null || !settings.TryGetPose(key, out _, out _))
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
