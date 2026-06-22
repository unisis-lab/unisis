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

    [SerializeField] UnisisMapViewSettings settings = new UnisisMapViewSettings();

    int _activeRegionKey;
    bool _hasActiveRegion;

    public int ActiveRegionKey => _activeRegionKey;
    public bool HasConfiguredViews => settings != null && settings.HasAnyPose;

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

        _activeRegionKey = key;
        _hasActiveRegion = true;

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
