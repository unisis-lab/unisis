using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.UI;

/// <summary>
/// Attach one per PiP prefab. Creates a small top-right UI button that toggles
/// the target camera between its current viewport rect and fullscreen.
///
/// Works with layouts that are implemented by setting Camera.rect (Viewport Rect).
/// </summary>
public class PiPFullscreenToggle : MonoBehaviour
{
    [Header("Target")]
    [Tooltip("Camera to fullscreen. If empty, uses the first Camera found under this prefab.")]
    public Camera targetCamera;

    [Header("UI")]
    [Tooltip("Optional: provide a canvas to host the button. If empty, a shared overlay canvas is created.")]
    public Canvas overlayCanvas;
    [Tooltip("Top-right button size in pixels.")]
    public Vector2 buttonSize = new Vector2(28, 28);
    [Tooltip("Top-right button margin in pixels.")]
    public Vector2 buttonMargin = new Vector2(8, 8);
    [Tooltip("Button background alpha (0..1).")]
    [Range(0f, 1f)]
    public float buttonBackgroundAlpha = 0.35f;

    [Header("Behavior")]
    [Tooltip("If true, hides other PiP cameras while this one is fullscreen.")]
    public bool hideOtherCamerasWhenFullscreen = true;
    [Tooltip("If true, restores other cameras on exit fullscreen.")]
    public bool restoreOtherCamerasOnExit = true;

    private Rect _baseRect;
    private bool _baseRectCaptured;
    private bool _baseEnabled;
    private bool _baseEnabledCaptured;
    private float _baseDepth;
    private bool _baseDepthCaptured;

    private RectTransform _btnRt;
    private Button _btn;
    private Text _btnText;

    private void Awake()
    {
        if (targetCamera == null)
        {
            targetCamera = GetComponentInChildren<Camera>(includeInactive: true);
        }
    }

    private void Start()
    {
        // Capture after other scripts likely applied layout rects.
        StartCoroutine(CaptureBaseRectEndOfFrame());
        EnsureEventSystem();
        EnsureButton();
        PiPFullscreenManager.Register(this);
        RefreshButtonVisual();
    }

    private System.Collections.IEnumerator CaptureBaseRectEndOfFrame()
    {
        yield return new WaitForEndOfFrame();
        CaptureBaseStateIfNeeded();
    }

    private void OnDestroy()
    {
        PiPFullscreenManager.Unregister(this);
    }

    private void CaptureBaseStateIfNeeded()
    {
        if (targetCamera == null) return;
        if (!_baseEnabledCaptured)
        {
            _baseEnabled = targetCamera.enabled;
            _baseEnabledCaptured = true;
        }
        if (!_baseDepthCaptured)
        {
            _baseDepth = targetCamera.depth;
            _baseDepthCaptured = true;
        }
        if (!_baseRectCaptured)
        {
            _baseRect = targetCamera.rect;
            _baseRectCaptured = true;
        }
    }

    private void EnsureButton()
    {
        if (_btn != null) return;

        Canvas c = overlayCanvas != null ? overlayCanvas : PiPFullscreenManager.GetOrCreateSharedOverlayCanvas();
        overlayCanvas = c;

        GameObject go = new GameObject("PiP_FullscreenButton");
        go.transform.SetParent(c.transform, worldPositionStays: false);
        RectTransform rt = go.AddComponent<RectTransform>();
        // We'll position in screen pixels manually (see LateUpdate), so use bottom-left anchoring.
        rt.anchorMin = new Vector2(0, 0);
        rt.anchorMax = new Vector2(0, 0);
        rt.pivot = new Vector2(0, 0);
        rt.sizeDelta = buttonSize;
        rt.anchoredPosition = Vector2.zero;
        _btnRt = rt;

        Image img = go.AddComponent<Image>();
        img.color = new Color(0f, 0f, 0f, buttonBackgroundAlpha);

        Button b = go.AddComponent<Button>();
        b.onClick.AddListener(OnClickToggle);
        _btn = b;

        GameObject textGo = new GameObject("Icon");
        textGo.transform.SetParent(go.transform, worldPositionStays: false);
        RectTransform tr = textGo.AddComponent<RectTransform>();
        tr.anchorMin = Vector2.zero;
        tr.anchorMax = Vector2.one;
        tr.offsetMin = Vector2.zero;
        tr.offsetMax = Vector2.zero;

        Text t = textGo.AddComponent<Text>();
        t.font = Resources.GetBuiltinResource<Font>("Arial.ttf");
        t.alignment = TextAnchor.MiddleCenter;
        t.color = Color.white;
        t.resizeTextForBestFit = true;
        t.resizeTextMinSize = 10;
        t.resizeTextMaxSize = 20;
        _btnText = t;
    }

    private void EnsureEventSystem()
    {
        // UI click requires an EventSystem. Many Unity scenes don't have one by default.
        if (FindObjectOfType<EventSystem>() != null) return;
        GameObject go = new GameObject("EventSystem");
        go.AddComponent<EventSystem>();
        go.AddComponent<StandaloneInputModule>();
    }

    private void LateUpdate()
    {
        // Keep the button at the top-right corner of this camera's viewport rect.
        if (_btnRt == null || targetCamera == null) return;
        Rect r = targetCamera.rect; // normalized 0..1
        float x0 = r.x * Screen.width;
        float y0 = r.y * Screen.height;
        float x1 = (r.x + r.width) * Screen.width;
        float y1 = (r.y + r.height) * Screen.height;

        float x = x1 - buttonMargin.x - buttonSize.x;
        float y = y1 - buttonMargin.y - buttonSize.y;

        // Clamp inside the viewport rect.
        x = Mathf.Max(x0, Mathf.Min(x, x1 - buttonSize.x));
        y = Mathf.Max(y0, Mathf.Min(y, y1 - buttonSize.y));
        _btnRt.anchoredPosition = new Vector2(x, y);
    }

    private void OnClickToggle()
    {
        if (PiPFullscreenManager.IsFullscreen(this))
        {
            ExitFullscreen();
        }
        else
        {
            EnterFullscreen();
        }
    }

    public void EnterFullscreen()
    {
        if (targetCamera == null) return;
        CaptureBaseStateIfNeeded();

        PiPFullscreenManager.EnterFullscreen(this);
        targetCamera.rect = new Rect(0, 0, 1, 1);
        // Ensure this camera renders on top even if others stay enabled.
        targetCamera.depth = 9999f;
        targetCamera.enabled = true;
        RefreshButtonVisual();
    }

    public void ExitFullscreen()
    {
        if (targetCamera == null) return;
        CaptureBaseStateIfNeeded();

        targetCamera.rect = _baseRectCaptured ? _baseRect : targetCamera.rect;
        if (_baseDepthCaptured)
        {
            targetCamera.depth = _baseDepth;
        }
        if (_baseEnabledCaptured)
        {
            targetCamera.enabled = _baseEnabled;
        }
        PiPFullscreenManager.ExitFullscreen(this);
        RefreshButtonVisual();
    }

    public void SetOtherCameraVisibility(bool visible)
    {
        if (targetCamera == null) return;
        // When any PiP is fullscreen, we must force-hide other cameras to prevent overlay.
        // Do not respect per-instance flags here; those are for future configurability.
        if (!visible)
        {
            CaptureBaseStateIfNeeded();
            targetCamera.enabled = false;
        }
        else
        {
            // Restore only if requested; otherwise leave it disabled (caller controls).
            if (restoreOtherCamerasOnExit && _baseEnabledCaptured)
            {
                targetCamera.enabled = _baseEnabled;
            }
        }
    }

    private void RefreshButtonVisual()
    {
        if (_btnText == null) return;
        bool fs = PiPFullscreenManager.IsFullscreen(this);
        // Placeholder icons (text): expand / restore.
        _btnText.text = fs ? "⤡" : "⤢";
    }
}

internal static class PiPFullscreenManager
{
    private static readonly HashSet<PiPFullscreenToggle> _all = new HashSet<PiPFullscreenToggle>();
    private static PiPFullscreenToggle _current;
    private static Canvas _sharedCanvas;

    public static void Register(PiPFullscreenToggle t)
    {
        if (t == null) return;
        _all.Add(t);
    }

    public static void Unregister(PiPFullscreenToggle t)
    {
        if (t == null) return;
        if (_current == t) _current = null;
        _all.Remove(t);
    }

    public static bool IsFullscreen(PiPFullscreenToggle t)
    {
        return t != null && _current == t;
    }

    public static void EnterFullscreen(PiPFullscreenToggle t)
    {
        if (t == null) return;

        // If another is fullscreen, restore it first.
        if (_current != null && _current != t)
        {
            _current.ExitFullscreen();
        }
        _current = t;

        foreach (var other in _all)
        {
            if (other == null || other == t) continue;
            other.SetOtherCameraVisibility(visible: false);
        }
    }

    public static void ExitFullscreen(PiPFullscreenToggle t)
    {
        if (t == null) return;
        if (_current == t) _current = null;

        foreach (var other in _all)
        {
            if (other == null || other == t) continue;
            other.SetOtherCameraVisibility(visible: true);
        }
    }

    public static Canvas GetOrCreateSharedOverlayCanvas()
    {
        if (_sharedCanvas != null) return _sharedCanvas;
        GameObject go = new GameObject("PiP_SharedOverlayCanvas");
        Canvas c = go.AddComponent<Canvas>();
        c.renderMode = RenderMode.ScreenSpaceOverlay;
        c.sortingOrder = 5000;
        go.AddComponent<CanvasScaler>();
        go.AddComponent<GraphicRaycaster>();
        _sharedCanvas = c;
        return _sharedCanvas;
    }
}

