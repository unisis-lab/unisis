using System;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.UI;
#if UNITY_EDITOR
using UnityEditor;
#endif

/// <summary>
/// PiP corner chrome: toggles <see cref="targetCamera"/> rect between PiP viewport and full screen.
/// Uses one shared overlay canvas unless <see cref="overlayCanvas"/> is assigned.
/// Assign <see cref="fullscreenExpandUiPrefab"/> and <see cref="fullscreenExitUiPrefab"/> together to use third-party prefabs instead of the built-in icon.
/// Optional <see cref="pipLightControlUiPrefab"/> / <see cref="pipMaterialToolbarUiPrefab"/> / <see cref="pipMatrixLogToolbarUiPrefab"/> / <see cref="pipReplayToolbarUiPrefab"/>
/// replace the built-in toolbar chips for those actions (fullscreen mode only).
/// Works with layouts that use Camera.rect (Viewport Rect).
/// </summary>
public class PiPFullscreenToggle : MonoBehaviour
{
    [Header("Target")]
    [Tooltip("Camera to fullscreen. If empty, uses the first Camera found under this prefab.")]
    public Camera targetCamera;

    [Header("UI")]
    [Tooltip("Optional canvas for THIS PiP only. When empty, all PiPFullscreenToggle instances share PiP_SharedOverlayCanvas — one Screen Space Overlay for everyone, children are stacked per-camera controls. Assign a Canvas to isolate third‑party hierarchy or sorting.")]
    public Canvas overlayCanvas;

    [Header("Fullscreen UI (prefab pair, optional)")]
    [Tooltip(
        "Prefab when PiP shows the small viewport — pair with Exit. **Each** PiPFullscreenToggle instance (each sub-scene prefab) needs BOTH fields set to use third-party UI; one side empty → built-in chrome. After editing a prefab variant, Apply to override.")]
    public GameObject fullscreenExpandUiPrefab;
    [Tooltip("Shown while viewport rect fills the screen. Must be paired with fullscreenExpandUiPrefab on the **same PiPFullscreenToggle** (each PiP prefab/instance needs BOTH filled, or BOTH empty → built‑in chrome). Drag an **original prefab asset** or scene prefab variant; then Apply.")]
    public GameObject fullscreenExitUiPrefab;

    [Tooltip(
        "When prefab fullscreen is enabled: chrome slot width/height in pixels. If width or height is ≤ 0, falls back to **Button Size** (often only 28×28 and will squash large custom buttons/icons). Prefer match your authored prefab size.")]
    public Vector2 fullscreenPrefabChromePixelSize;

    [Tooltip(
        "If true: prefab root stretches to fill the chrome slot. If false: keeps prefab RectTransform as authored (often needs correct fullscreenPrefabChromePixelSize + layout). Default true so the control stays visible when reparented.")]
    public bool stretchFullscreenPrefabRootIntoSlot = true;

    [Header("Built‑in fullscreen fallback")]
    [Tooltip("Top-right button size in pixels.")]
    public Vector2 buttonSize = new Vector2(28, 28);
    [Tooltip("Fixed pixel inset from this PiP viewport top/right edges (same value for every PiP).")]
    public Vector2 buttonMargin = new Vector2(8, 8);
    [Tooltip("Additional inset (pixels), added ON TOP OF Button Margin, so the fullscreen toolbar strip is never flush with the viewport edge.")]
    public Vector2 pipToolbarExtraViewportInset = new Vector2(14f, 14f);

    [Tooltip("Minimum vertical spacing between fullscreen chrome and the first stacked chip / between stacked chips (pixels). Enforced ≥ 10 at runtime.")]
    [Min(0f)]
    public float pipToolbarChipVerticalSpacing = 12f;

    [Tooltip("Extra breathing room below fullscreen chrome before the first stacked toolbar chip.")]
    [Min(0f)]
    public float pipToolbarFirstGapBelowFullscreenChrome = 10f;

    [Tooltip("Button background alpha (0..1).")]
    [Range(0f, 1f)]
    public float buttonBackgroundAlpha = 0.35f;
    [Tooltip("Inset from the button edge for the icon graphic (pixels).")]
    [Min(0f)]
    public float iconPadding = 4f;

    [Tooltip("Vertical gap between stacked fullscreen-mode toolbar chips (pixels). Older field; spacing is clamped against PiP Toolbar Chip Vertical Spacing so values like 0 do not squash the column.")]
    [Min(0f)]
    public float lightIconStackGap = 10f;

    [Header("PiP toolbar prefabs (fullscreen only, stacked below fullscreen)")]
    [Tooltip("Replace built-in light button. Root should have RectTransform; all Button children receive the light gizmo toggle.")]
    public GameObject pipLightControlUiPrefab;
    [Tooltip("Toggle visibility of RuntimeMaterialPalette. Replace built-in material chip when set.")]
    public GameObject pipMaterialToolbarUiPrefab;
    [Tooltip("Replace built-in Matrix log chip when set.")]
    public GameObject pipMatrixLogToolbarUiPrefab;
    [Tooltip("Replay control (stub); replace built-in chip when set.")]
    public GameObject pipReplayToolbarUiPrefab;
    [Tooltip("Pixel size for each optional toolbar prefab slot. If width or height ≤ 0, uses Button Size.")]
    public Vector2 pipToolbarPrefabSlotPixelSize;
    [Tooltip("If true: prefab root fills the toolbar slot.")]
    public bool stretchPipToolbarPrefabRootIntoSlot = true;

    [Tooltip("If set, toggled by PiP material button; otherwise first RuntimeMaterialPalette under this object is used.")]
    public RuntimeMaterialPalette runtimeMaterialPalette;

    [Tooltip("Screen-space size of the light-direction gizmo panel (pixels).")]
    public Vector2 lightGizmoPanelSize = new Vector2(440f, 664f);

    [Tooltip("Horizontal gap between the gizmo panel and the PiP icon column (pixels).")]
    [Min(0f)]
    public float lightGizmoGapFromIcons = 10f;

    [Tooltip("Extra shift of the light gizmo panel to the left (pixels), so it does not cover the PiP toolbar.")]
    [Min(0f)]
    public float lightGizmoPanelOffsetLeft = 100f;

    [Tooltip("Matrix-style telemetry panel size when the log icon is open (pixels).")]
    public Vector2 matrixLogPanelSize = new Vector2(248f, 312f);

    [Tooltip("When both lighting and Matrix panels are open, extra horizontal spacing between them (pixels).")]
    [Min(0f)]
    public float matrixLogPanelSpacingFromNeighbor = 8f;

    [Header("Icon graphics")]
    [Tooltip("Fullscreen affordance icon, e.g. Assets/UI/Icons/fullscreen.png (drag into this field in the Inspector).")]
    public Sprite fullscreenExpandSprite;
    [Tooltip("Exit-fullscreen affordance; default: Assets/UI/Icons/exit-fullscreen.png (Editor) or Resources/UI/Icons/exit-fullscreen.")]
    public Sprite fullscreenExitSprite;
    [Tooltip("Optional: light-direction gizmo; shown above the fullscreen stack. Uses Resources/UI/Icons/light if empty.")]
    public Sprite lightControlIconSprite;

    [Tooltip("Optional: Matrix-style log panel; Uses Resources/UI/Icons/matrix-log if empty.")]
    public Sprite matrixLogIconSprite;
    [Tooltip("Built-in PiP material toolbar icon; optional.")]
    public Sprite materialToolbarIconSprite;
    [Tooltip("Built-in PiP replay toolbar icon; optional.")]
    public Sprite replayToolbarIconSprite;

    [Header("Lighting gizmo")]
    [Tooltip("If set, this directional light is rotated by the light gizmo. If empty, first Directional Light under this prefab is used.")]
    public Light directionalLight;

    [Tooltip("Camera viewport rect transition duration when entering or leaving PiP fullscreen (seconds).")]
    [Min(0f)]
    public float pipTransitionDuration = 0.18f;

    [Header("Behavior")]
    [Tooltip("If true, hides other PiP cameras while this one is fullscreen.")]
    public bool hideOtherCamerasWhenFullscreen = true;
    [Tooltip("If true, restores other cameras on exit fullscreen.")]
    public bool restoreOtherCamerasOnExit = true;

    [Tooltip("Light / material panels can stay open without PiP fullscreen (for UnisisSceneConfigUi).")]
    public bool allowFloatersOutsideFullscreen = true;

    private Rect _baseRect;
    private bool _baseRectCaptured;
    private bool _baseEnabled;
    private bool _baseEnabledCaptured;
    private float _baseDepth;
    private bool _baseDepthCaptured;

    private RectTransform _btnRt;
    private Button _btn;
    private Text _btnText;
    private Image _btnIconImage;
    private CanvasGroup _btnCanvasGroup;

    private RectTransform _lightBtnRt;
    private CanvasGroup _lightBtnCanvasGroup;
    private bool _lightGizmoExpanded;
    private PiPLightDirectionGizmo _lightGizmo;

    private RectTransform _matrixLogBtnRt;
    private CanvasGroup _matrixLogBtnCanvasGroup;
    private bool _matrixLogExpanded;
    private PiPMatrixLogPanel _matrixLogPanel;

    private RectTransform _materialBtnRt;
    private CanvasGroup _materialBtnCanvasGroup;
    private bool _materialPaletteExpanded;

    private RectTransform _replayBtnRt;
    private CanvasGroup _replayBtnCanvasGroup;

    GameObject _instExpandChrome;
    GameObject _instExitChrome;

    /// <summary>Cached runtime sprite when the PNG is imported as Texture2D (not Sprite).</summary>
    private static Sprite s_runtimeFullscreenSprite;
    private static Sprite s_runtimeExitFullscreenSprite;
    private static bool s_loggedFullscreenLoadFailure;

    private Coroutine _rectAnimCoroutine;
    private bool _rectAnimating;

    private static readonly Rect kFullViewportRect = new Rect(0f, 0f, 1f, 1f);

    /// <summary>Built-in font for overlay UI Text (avoid missing font warnings).</summary>
    static Font BuiltinUiFont()
    {
        Font f = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        return f != null ? f : Resources.GetBuiltinResource<Font>("Arial.ttf");
    }

    private void Awake()
    {
        TryResolveDefaultSprites();
        if (targetCamera == null)
        {
            targetCamera = GetComponentInChildren<Camera>(includeInactive: true);
        }
    }

#if UNITY_EDITOR
    void OnValidate()
    {
        if ((fullscreenExpandUiPrefab != null) ^ (fullscreenExitUiPrefab != null))
            Debug.LogWarning("[PiPFullscreenToggle] Prefab fullscreen needs BOTH Expand and Exit assigned on this component, or BOTH empty.", this);
    }
#endif

    private void Start()
    {
        // Capture after other scripts likely applied layout rects.
        StartCoroutine(CaptureBaseRectEndOfFrame());
        EnsureEventSystem();
        PiPFullscreenManager.Register(this);
        RefreshButtonVisual();
        PiPFullscreenManager.RefreshButtonsVisibility();
    }

    private System.Collections.IEnumerator CaptureBaseRectEndOfFrame()
    {
        yield return new WaitForEndOfFrame();
        CaptureBaseStateIfNeeded();
    }

    private void OnDestroy()
    {
        StopRectAnimationIfRunning();
        PiPFullscreenManager.Unregister(this);
        if (_btnRt != null)
        {
            Destroy(_btnRt.gameObject);
            _btnRt = null;
            _btn = null;
            _btnCanvasGroup = null;
            _btnIconImage = null;
            _btnText = null;
            _instExpandChrome = null;
            _instExitChrome = null;
        }
        if (_lightGizmo != null)
        {
            Destroy(_lightGizmo.gameObject);
            _lightGizmo = null;
        }
        if (_matrixLogPanel != null)
        {
            Destroy(_matrixLogPanel.gameObject);
            _matrixLogPanel = null;
        }
        if (_lightBtnRt != null)
        {
            Destroy(_lightBtnRt.gameObject);
            _lightBtnRt = null;
            _lightBtnCanvasGroup = null;
        }
        if (_materialBtnRt != null)
        {
            Destroy(_materialBtnRt.gameObject);
            _materialBtnRt = null;
            _materialBtnCanvasGroup = null;
        }
        if (_matrixLogBtnRt != null)
        {
            Destroy(_matrixLogBtnRt.gameObject);
            _matrixLogBtnRt = null;
            _matrixLogBtnCanvasGroup = null;
        }
        if (_replayBtnRt != null)
        {
            Destroy(_replayBtnRt.gameObject);
            _replayBtnRt = null;
            _replayBtnCanvasGroup = null;
        }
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
        if (_btnRt != null) return;

        Canvas c = overlayCanvas != null ? overlayCanvas : PiPFullscreenManager.GetOrCreateSharedOverlayCanvas();
        overlayCanvas = c;

        if ((fullscreenExpandUiPrefab != null) ^ (fullscreenExitUiPrefab != null))
        {
            Debug.LogWarning(
                "[PiPFullscreenToggle] Assign BOTH fullscreenExpandUiPrefab and fullscreenExitUiPrefab, or leave BOTH empty to use built‑in chrome.");
        }

        if (fullscreenExpandUiPrefab != null && fullscreenExitUiPrefab != null)
        {
            InstantiatePrefabFullscreenChrome(c);
#if UNITY_EDITOR
            Debug.Log(
                $"[PiPFullscreenToggle] Prefab fullscreen UI active on \"{gameObject.name}\" " +
                $"(Expand={fullscreenExpandUiPrefab.name}, Exit={fullscreenExitUiPrefab.name}). " +
                "If you expected this but see built-in sprites, Unity is compiling a different PiPFullscreenToggle.cs or overrides cleared these refs.",
                this);
#endif
            return;
        }

        InstantiateBuiltInFullscreenButton(c);
    }

    Vector2 ResolveFullscreenPrefabChromePixelSize()
    {
        if (fullscreenPrefabChromePixelSize.x > 0f && fullscreenPrefabChromePixelSize.y > 0f)
            return fullscreenPrefabChromePixelSize;
        float w = Mathf.Max(buttonSize.x, 80f);
        float h = Mathf.Max(buttonSize.y, 80f);
        return new Vector2(w, h);
    }

    Vector2 GetFullscreenCornerChromeSize()
    {
        if (_btnRt == null)
            return buttonSize;
        Rect rr = _btnRt.rect;
        float rw = Mathf.Abs(rr.width);
        float rh = Mathf.Abs(rr.height);
        if (rw >= 4f && rh >= 4f)
            return new Vector2(Mathf.Max(rw, 4f), Mathf.Max(rh, 4f));
        Vector2 sd = _btnRt.sizeDelta;
        return new Vector2(
            Mathf.Max(sd.x >= 4f ? sd.x : buttonSize.x, 4f),
            Mathf.Max(sd.y >= 4f ? sd.y : buttonSize.y, 4f));
    }

    static Vector2 ClampCornerToViewportExtents(Vector2 extents, float viewportW, float viewportH, Vector2 margins)
    {
        float mh = Mathf.Max(margins.x, 2f);
        float mv = Mathf.Max(margins.y, 2f);
        float maxW = Mathf.Max(viewportW - mh * 2f, 8f);
        float maxH = Mathf.Max(viewportH - mv * 2f, 8f);
        return new Vector2(
            Mathf.Clamp(extents.x, 8f, maxW),
            Mathf.Clamp(extents.y, 8f, maxH));
    }

    void InstantiatePrefabFullscreenChrome(Canvas c)
    {
        GameObject wrap = new GameObject("PiP_FullscreenPrefabChrome", typeof(RectTransform));
        wrap.transform.SetParent(c.transform, worldPositionStays: false);
        _btnRt = wrap.GetComponent<RectTransform>();
        _btnRt.anchorMin = _btnRt.anchorMax = new Vector2(0f, 0f);
        _btnRt.pivot = new Vector2(0f, 0f);
        _btnRt.sizeDelta = ResolveFullscreenPrefabChromePixelSize();
        _btnRt.anchoredPosition = Vector2.zero;

        _btnCanvasGroup = wrap.AddComponent<CanvasGroup>();
        _instExpandChrome = Instantiate(fullscreenExpandUiPrefab, wrap.transform, false);
        _instExitChrome = Instantiate(fullscreenExitUiPrefab, wrap.transform, false);

        if (stretchFullscreenPrefabRootIntoSlot)
        {
            StretchChildToFullscreenSlot(_instExpandChrome);
            StretchChildToFullscreenSlot(_instExitChrome);
        }

        WireAllButtonsUnder(_instExpandChrome, OnClickToggle);
        WireAllButtonsUnder(_instExitChrome, OnClickToggle);

        _instExpandChrome.SetActive(true);
        _instExitChrome.SetActive(false);

        _btn = null;
        _btnIconImage = null;
        _btnText = null;
    }

    static void StretchChildToFullscreenSlot(GameObject root)
    {
        var rt = root.GetComponent<RectTransform>();
        if (rt == null)
        {
            Debug.LogWarning("[PiPFullscreenToggle] Fullscreen UI prefab root should include a RectTransform.");
            return;
        }
        rt.anchorMin = Vector2.zero;
        rt.anchorMax = Vector2.one;
        rt.pivot = new Vector2(0.5f, 0.5f);
        rt.offsetMin = Vector2.zero;
        rt.offsetMax = Vector2.zero;
        rt.anchoredPosition = Vector2.zero;
        rt.localRotation = Quaternion.identity;
        rt.localScale = Vector3.one;
    }

    static void WireAllButtonsUnder(GameObject root, UnityEngine.Events.UnityAction handler)
    {
        if (root == null || handler == null)
            return;
        foreach (var b in root.GetComponentsInChildren<Button>(true))
            b.onClick.AddListener(handler);
    }

    void InstantiateBuiltInFullscreenButton(Canvas c)
    {
        TryResolveDefaultSprites();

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

        _btnCanvasGroup = go.AddComponent<CanvasGroup>();

        Button b = go.AddComponent<Button>();
        b.onClick.AddListener(OnClickToggle);
        _btn = b;

        GameObject iconGo = new GameObject("Icon");
        iconGo.transform.SetParent(go.transform, worldPositionStays: false);
        RectTransform tr = iconGo.AddComponent<RectTransform>();
        tr.anchorMin = Vector2.zero;
        tr.anchorMax = Vector2.one;
        float pad = iconPadding;
        tr.offsetMin = new Vector2(pad, pad);
        tr.offsetMax = new Vector2(-pad, -pad);

        if (fullscreenExpandSprite != null || fullscreenExitSprite != null)
        {
            Image iconImg = iconGo.AddComponent<Image>();
            iconImg.sprite = fullscreenExpandSprite != null ? fullscreenExpandSprite : fullscreenExitSprite;
            iconImg.type = Image.Type.Simple;
            iconImg.preserveAspect = true;
            iconImg.color = Color.white;
            iconImg.raycastTarget = false;
            _btnIconImage = iconImg;
        }
        else
        {
            tr.offsetMin = Vector2.zero;
            tr.offsetMax = Vector2.zero;
            Text t = iconGo.AddComponent<Text>();
            t.font = BuiltinUiFont();
            t.alignment = TextAnchor.MiddleCenter;
            t.color = Color.white;
            t.resizeTextForBestFit = true;
            t.resizeTextMinSize = 10;
            t.resizeTextMaxSize = 20;
            _btnText = t;
        }

        iconGo.transform.SetAsLastSibling();

        _instExpandChrome = null;
        _instExitChrome = null;
    }

    Vector2 ResolvePipToolbarSlotPixelSize()
    {
        if (pipToolbarPrefabSlotPixelSize.x > 0f && pipToolbarPrefabSlotPixelSize.y > 0f)
            return pipToolbarPrefabSlotPixelSize;
        return buttonSize;
    }

    static float ToolbarChipHeight(RectTransform rt, Vector2 fallbackSize)
    {
        if (rt == null) return fallbackSize.y;
        float h = Mathf.Abs(rt.rect.height);
        if (h >= 4f)
            return h;
        Vector2 sd = rt.sizeDelta;
        if (sd.y >= 4f)
            return sd.y;
        return Mathf.Max(fallbackSize.y, 4f);
    }

    /// <summary>
    /// Stable width for positioning: sizeDelta is authoritative for our runtime-built chips (rect.width is often 0 before layout).
    /// </summary>
    static float ToolbarChipWidth(RectTransform rt, Vector2 fallbackSize)
    {
        if (rt == null)
            return Mathf.Max(fallbackSize.x, 4f);
        Vector2 sd = rt.sizeDelta;
        if (Mathf.Abs(sd.x) >= 4f)
            return Mathf.Abs(sd.x);
        float w = Mathf.Abs(rt.rect.width);
        if (w >= 4f)
            return w;
        return Mathf.Max(fallbackSize.x, 4f);
    }

    /// <summary>
    /// Fullscreen-mode corner tools and floaters stay available while this PiP owns fullscreen in the manager
    /// or the camera rect already fills the screen (used together so panel layout works during rect animation).
    /// </summary>
    bool ShouldShowFullscreenCornerExtras()
    {
        return PiPFullscreenManager.IsFullscreen(this) || ShouldShowExitIcon();
    }

    /// <summary>
    /// Light gizmo / matrix log / material palette must hide when not in fullscreen session and not full-rect.
    /// </summary>
    bool ShouldForceHideFullscreenFloaterPanels()
    {
        if (allowFloatersOutsideFullscreen)
            return false;
        return !PiPFullscreenManager.IsFullscreen(this) && !ShouldShowExitIcon();
    }

    /// <summary>Toggle light-direction gizmo (for <see cref="UnisisSceneConfigUi"/> or other UI).</summary>
    public void ToggleLightDirectionPanel()
    {
        OnClickLightControl();
    }

    /// <summary>Toggle material palette (for <see cref="UnisisSceneConfigUi"/> or other UI).</summary>
    public void ToggleMaterialPalettePanel()
    {
        OnClickMaterialToolbarToggle();
    }

    void InstantiatePipToolbarPrefabChrome(
        Canvas c,
        string rootName,
        GameObject prefab,
        UnityEngine.Events.UnityAction onClick,
        out RectTransform slotRt,
        out CanvasGroup cg)
    {
        GameObject wrap = new GameObject(rootName, typeof(RectTransform));
        wrap.transform.SetParent(c.transform, worldPositionStays: false);
        slotRt = wrap.GetComponent<RectTransform>();
        slotRt.anchorMin = slotRt.anchorMax = new Vector2(0f, 0f);
        slotRt.pivot = new Vector2(0f, 0f);
        slotRt.sizeDelta = ResolvePipToolbarSlotPixelSize();
        slotRt.anchoredPosition = Vector2.zero;
        cg = wrap.AddComponent<CanvasGroup>();
        if (prefab == null || onClick == null)
            return;
        GameObject inst = Instantiate(prefab, wrap.transform, false);
        if (stretchPipToolbarPrefabRootIntoSlot)
            StretchChildToFullscreenSlot(inst);
        WireAllButtonsUnder(inst, onClick);
    }

    RuntimeMaterialPalette ResolveLinkedMaterialPalette()
    {
        if (runtimeMaterialPalette != null)
            return runtimeMaterialPalette;
        RuntimeMaterialPalette local = GetComponentInChildren<RuntimeMaterialPalette>(true);
        if (local != null)
            return local;

        RuntimeMaterialPalette anyInScene = null;
        RuntimeMaterialPalette[] arr = Resources.FindObjectsOfTypeAll<RuntimeMaterialPalette>();
        if (arr != null)
        {
            for (int i = 0; i < arr.Length; i++)
            {
                RuntimeMaterialPalette rmp = arr[i];
                if (rmp != null &&
                    rmp.gameObject != null &&
                    rmp.gameObject.scene.IsValid())
                {
                    anyInScene = rmp;
                    break;
                }
            }
        }
        return anyInScene;
    }

    private void EnsureLightButton()
    {
        if (_lightBtnRt != null)
            return;

        TryResolveLightIconSprite();

        Canvas c = overlayCanvas != null ? overlayCanvas : PiPFullscreenManager.GetOrCreateSharedOverlayCanvas();
        overlayCanvas = c;

        if (pipLightControlUiPrefab != null)
        {
            InstantiatePipToolbarPrefabChrome(
                c,
                "PiP_LightControlPrefabChrome",
                pipLightControlUiPrefab,
                OnClickLightControl,
                out _lightBtnRt,
                out _lightBtnCanvasGroup);
            _lightBtnRt.gameObject.SetActive(false);
            return;
        }

        GameObject go = new GameObject("PiP_LightControlButton");
        go.transform.SetParent(c.transform, false);
        RectTransform rt = go.AddComponent<RectTransform>();
        rt.anchorMin = new Vector2(0, 0);
        rt.anchorMax = new Vector2(0, 0);
        rt.pivot = new Vector2(0, 0);
        rt.sizeDelta = buttonSize;
        rt.anchoredPosition = Vector2.zero;
        _lightBtnRt = rt;

        Image img = go.AddComponent<Image>();
        img.color = new Color(0f, 0f, 0f, buttonBackgroundAlpha);

        _lightBtnCanvasGroup = go.AddComponent<CanvasGroup>();

        Button b = go.AddComponent<Button>();
        b.onClick.AddListener(OnClickLightControl);
        b.navigation = new Navigation { mode = Navigation.Mode.None };

        GameObject iconGo = new GameObject("Icon");
        iconGo.transform.SetParent(go.transform, false);
        RectTransform tr = iconGo.AddComponent<RectTransform>();
        tr.anchorMin = Vector2.zero;
        tr.anchorMax = Vector2.one;
        float pad = iconPadding;
        tr.offsetMin = new Vector2(pad, pad);
        tr.offsetMax = new Vector2(-pad, -pad);

        if (lightControlIconSprite != null)
        {
            Image iconImg = iconGo.AddComponent<Image>();
            iconImg.sprite = lightControlIconSprite;
            iconImg.type = Image.Type.Simple;
            iconImg.preserveAspect = true;
            iconImg.color = Color.white;
            iconImg.raycastTarget = false;
        }
        else
        {
            Text t = iconGo.AddComponent<Text>();
            t.font = BuiltinUiFont();
            t.alignment = TextAnchor.MiddleCenter;
            t.color = Color.white;
            t.resizeTextForBestFit = true;
            t.resizeTextMinSize = 10;
            t.resizeTextMaxSize = 18;
            t.text = "Lt";
        }

        go.SetActive(false);
    }

    private void EnsureMaterialToolbarButton()
    {
        if (_materialBtnRt != null)
            return;

        Canvas c = overlayCanvas != null ? overlayCanvas : PiPFullscreenManager.GetOrCreateSharedOverlayCanvas();
        overlayCanvas = c;

        if (pipMaterialToolbarUiPrefab != null)
        {
            InstantiatePipToolbarPrefabChrome(
                c,
                "PiP_MaterialToolbarPrefabChrome",
                pipMaterialToolbarUiPrefab,
                OnClickMaterialToolbarToggle,
                out _materialBtnRt,
                out _materialBtnCanvasGroup);
            _materialBtnRt.gameObject.SetActive(false);
            return;
        }

        GameObject go = new GameObject("PiP_MaterialToolbarButton");
        go.transform.SetParent(c.transform, false);
        RectTransform rt = go.AddComponent<RectTransform>();
        rt.anchorMin = new Vector2(0, 0);
        rt.anchorMax = new Vector2(0, 0);
        rt.pivot = new Vector2(0, 0);
        rt.sizeDelta = buttonSize;
        rt.anchoredPosition = Vector2.zero;
        _materialBtnRt = rt;

        Image img = go.AddComponent<Image>();
        img.color = new Color(0f, 0f, 0f, buttonBackgroundAlpha);
        _materialBtnCanvasGroup = go.AddComponent<CanvasGroup>();

        Button b = go.AddComponent<Button>();
        b.onClick.AddListener(OnClickMaterialToolbarToggle);
        b.navigation = new Navigation { mode = Navigation.Mode.None };

        GameObject iconGo = new GameObject("Icon");
        iconGo.transform.SetParent(go.transform, false);
        RectTransform tr = iconGo.AddComponent<RectTransform>();
        tr.anchorMin = Vector2.zero;
        tr.anchorMax = Vector2.one;
        float pad = iconPadding;
        tr.offsetMin = new Vector2(pad, pad);
        tr.offsetMax = new Vector2(-pad, -pad);

        if (materialToolbarIconSprite != null)
        {
            Image iconImg = iconGo.AddComponent<Image>();
            iconImg.sprite = materialToolbarIconSprite;
            iconImg.type = Image.Type.Simple;
            iconImg.preserveAspect = true;
            iconImg.color = Color.white;
            iconImg.raycastTarget = false;
        }
        else
        {
            Text t = iconGo.AddComponent<Text>();
            t.font = BuiltinUiFont();
            t.alignment = TextAnchor.MiddleCenter;
            t.color = Color.white;
            t.resizeTextForBestFit = true;
            t.resizeTextMinSize = 9;
            t.resizeTextMaxSize = 16;
            t.text = "Mat";
        }

        go.SetActive(false);
    }

    private void EnsureReplayToolbarButton()
    {
        if (_replayBtnRt != null)
            return;

        Canvas c = overlayCanvas != null ? overlayCanvas : PiPFullscreenManager.GetOrCreateSharedOverlayCanvas();
        overlayCanvas = c;

        if (pipReplayToolbarUiPrefab != null)
        {
            InstantiatePipToolbarPrefabChrome(
                c,
                "PiP_ReplayToolbarPrefabChrome",
                pipReplayToolbarUiPrefab,
                OnReplayToolbarClicked,
                out _replayBtnRt,
                out _replayBtnCanvasGroup);
            _replayBtnRt.gameObject.SetActive(false);
            return;
        }

        GameObject go = new GameObject("PiP_ReplayToolbarButton");
        go.transform.SetParent(c.transform, false);
        RectTransform rt = go.AddComponent<RectTransform>();
        rt.anchorMin = new Vector2(0, 0);
        rt.anchorMax = new Vector2(0, 0);
        rt.pivot = new Vector2(0, 0);
        rt.sizeDelta = buttonSize;
        rt.anchoredPosition = Vector2.zero;
        _replayBtnRt = rt;

        Image img = go.AddComponent<Image>();
        img.color = new Color(0f, 0f, 0f, buttonBackgroundAlpha);
        _replayBtnCanvasGroup = go.AddComponent<CanvasGroup>();

        Button b = go.AddComponent<Button>();
        b.onClick.AddListener(OnReplayToolbarClicked);
        b.navigation = new Navigation { mode = Navigation.Mode.None };

        GameObject iconGo = new GameObject("Icon");
        iconGo.transform.SetParent(go.transform, false);
        RectTransform tr = iconGo.AddComponent<RectTransform>();
        tr.anchorMin = Vector2.zero;
        tr.anchorMax = Vector2.one;
        float pad = iconPadding;
        tr.offsetMin = new Vector2(pad, pad);
        tr.offsetMax = new Vector2(-pad, -pad);

        if (replayToolbarIconSprite != null)
        {
            Image iconImg = iconGo.AddComponent<Image>();
            iconImg.sprite = replayToolbarIconSprite;
            iconImg.type = Image.Type.Simple;
            iconImg.preserveAspect = true;
            iconImg.color = Color.white;
            iconImg.raycastTarget = false;
        }
        else
        {
            Text t = iconGo.AddComponent<Text>();
            t.font = BuiltinUiFont();
            t.alignment = TextAnchor.MiddleCenter;
            t.color = Color.white;
            t.resizeTextForBestFit = true;
            t.resizeTextMinSize = 9;
            t.resizeTextMaxSize = 16;
            t.text = "▶";
        }

        go.SetActive(false);
    }

    private void EnsureMatrixLogButton()
    {
        if (_matrixLogBtnRt != null)
            return;

        TryResolveMatrixLogIconSprite();

        Canvas c = overlayCanvas != null ? overlayCanvas : PiPFullscreenManager.GetOrCreateSharedOverlayCanvas();
        overlayCanvas = c;

        if (pipMatrixLogToolbarUiPrefab != null)
        {
            InstantiatePipToolbarPrefabChrome(
                c,
                "PiP_MatrixLogPrefabChrome",
                pipMatrixLogToolbarUiPrefab,
                OnClickMatrixLogToggle,
                out _matrixLogBtnRt,
                out _matrixLogBtnCanvasGroup);
            _matrixLogBtnRt.gameObject.SetActive(false);
            return;
        }

        GameObject go = new GameObject("PiP_MatrixLogButton");
        go.transform.SetParent(c.transform, false);
        RectTransform rt = go.AddComponent<RectTransform>();
        rt.anchorMin = new Vector2(0, 0);
        rt.anchorMax = new Vector2(0, 0);
        rt.pivot = new Vector2(0, 0);
        rt.sizeDelta = buttonSize;
        rt.anchoredPosition = Vector2.zero;
        _matrixLogBtnRt = rt;

        Image img = go.AddComponent<Image>();
        img.color = new Color(0f, 0f, 0f, buttonBackgroundAlpha);

        _matrixLogBtnCanvasGroup = go.AddComponent<CanvasGroup>();

        Button b = go.AddComponent<Button>();
        b.onClick.AddListener(OnClickMatrixLogToggle);
        b.navigation = new Navigation { mode = Navigation.Mode.None };

        GameObject iconGo = new GameObject("Icon");
        iconGo.transform.SetParent(go.transform, false);
        RectTransform tr = iconGo.AddComponent<RectTransform>();
        tr.anchorMin = Vector2.zero;
        tr.anchorMax = Vector2.one;
        float pad = iconPadding;
        tr.offsetMin = new Vector2(pad, pad);
        tr.offsetMax = new Vector2(-pad, -pad);

        if (matrixLogIconSprite != null)
        {
            Image iconImg = iconGo.AddComponent<Image>();
            iconImg.sprite = matrixLogIconSprite;
            iconImg.type = Image.Type.Simple;
            iconImg.preserveAspect = true;
            iconImg.color = new Color(0.65f, 1f, 0.45f, 1f);
            iconImg.raycastTarget = false;
        }
        else
        {
            Text t = iconGo.AddComponent<Text>();
            t.font = BuiltinUiFont();
            t.alignment = TextAnchor.MiddleCenter;
            t.color = new Color(0.65f, 1f, 0.45f, 1f);
            t.resizeTextForBestFit = true;
            t.resizeTextMinSize = 9;
            t.resizeTextMaxSize = 16;
            t.text = ">>";
        }

        go.SetActive(false);
    }

    private void TryResolveMatrixLogIconSprite()
    {
        if (matrixLogIconSprite != null)
            return;
        matrixLogIconSprite = Resources.Load<Sprite>("UI/Icons/matrix-log");
        if (matrixLogIconSprite == null)
        {
            Texture2D tex = Resources.Load<Texture2D>("UI/Icons/matrix-log");
            if (tex != null)
            {
                matrixLogIconSprite = Sprite.Create(
                    tex,
                    new Rect(0f, 0f, tex.width, tex.height),
                    new Vector2(0.5f, 0.5f),
                    100f);
            }
        }
#if UNITY_EDITOR
        if (matrixLogIconSprite == null)
        {
            const string kPath = "Assets/UI/Icons/matrix-log.png";
            matrixLogIconSprite = AssetDatabase.LoadAssetAtPath<Sprite>(kPath);
            if (matrixLogIconSprite == null)
            {
                Texture2D tex = AssetDatabase.LoadAssetAtPath<Texture2D>(kPath);
                if (tex != null)
                {
                    matrixLogIconSprite = Sprite.Create(
                        tex,
                        new Rect(0f, 0f, tex.width, tex.height),
                        new Vector2(0.5f, 0.5f),
                        100f);
                }
            }
        }
#endif
    }

    private void TryResolveLightIconSprite()
    {
        if (lightControlIconSprite != null)
            return;
        lightControlIconSprite = Resources.Load<Sprite>("UI/Icons/light");
        if (lightControlIconSprite == null)
        {
            Texture2D tex = Resources.Load<Texture2D>("UI/Icons/light");
            if (tex != null)
            {
                lightControlIconSprite = Sprite.Create(
                    tex,
                    new Rect(0f, 0f, tex.width, tex.height),
                    new Vector2(0.5f, 0.5f),
                    100f);
            }
        }
#if UNITY_EDITOR
        if (lightControlIconSprite == null)
        {
            const string kPath = "Assets/UI/Icons/light.png";
            lightControlIconSprite = AssetDatabase.LoadAssetAtPath<Sprite>(kPath);
            if (lightControlIconSprite == null)
            {
                Texture2D tex = AssetDatabase.LoadAssetAtPath<Texture2D>(kPath);
                if (tex != null)
                {
                    lightControlIconSprite = Sprite.Create(
                        tex,
                        new Rect(0f, 0f, tex.width, tex.height),
                        new Vector2(0.5f, 0.5f),
                        100f);
                }
            }
        }
#endif
    }

    Light ResolveDirectionalLight()
    {
        if (directionalLight != null && directionalLight.type == LightType.Directional)
            return directionalLight;
        Light sceneSun = PiPLightDirectionGizmo.ResolveSceneSunLight();
        if (sceneSun != null)
            return sceneSun;
        Light[] lights = GetComponentsInChildren<Light>(true);
        for (int i = 0; i < lights.Length; i++)
        {
            if (lights[i] != null && lights[i].type == LightType.Directional)
                return lights[i];
        }
        return null;
    }

    private void OnClickLightControl()
    {
        Light L = ResolveDirectionalLight();
        if (L == null)
        {
            Debug.LogWarning("[PiPFullscreenToggle] No Directional Light found under this prefab (assign Directional Light).");
            return;
        }

        if (_lightGizmo == null)
        {
            Canvas c = overlayCanvas != null ? overlayCanvas : PiPFullscreenManager.GetOrCreateSharedOverlayCanvas();
            overlayCanvas = c;
            _lightGizmo = PiPLightDirectionGizmo.Create(c, L, lightGizmoPanelSize);
            _lightGizmo.BindLight(L);
        }
        else
            _lightGizmo.BindLight(L);

        _lightGizmoExpanded = !_lightGizmoExpanded;
        _lightGizmo.SetVisible(_lightGizmoExpanded);
    }

    private void OnClickMatrixLogToggle()
    {
        if (_matrixLogPanel == null)
        {
            Canvas c = overlayCanvas != null ? overlayCanvas : PiPFullscreenManager.GetOrCreateSharedOverlayCanvas();
            overlayCanvas = c;
            _matrixLogPanel = PiPMatrixLogPanel.Create(c, matrixLogPanelSize);
        }

        _matrixLogExpanded = !_matrixLogExpanded;
        _matrixLogPanel.SetVisible(_matrixLogExpanded);
    }

    private void OnClickMaterialToolbarToggle()
    {
        RuntimeMaterialPalette palette = ResolveLinkedMaterialPalette();
        if (palette == null)
        {
            Debug.LogWarning(
                "[PiPFullscreenToggle] Material toolbar requires RuntimeMaterialPalette on this object or Runtime Material Palette assigned.",
                this);
            return;
        }

        palette.EnsureUIReady();
        _materialPaletteExpanded = !_materialPaletteExpanded;
        palette.SetVisible(_materialPaletteExpanded);
    }

    private void OnReplayToolbarClicked()
    {
        // Replay feature: UI only for now.
    }

    /// <summary>
    /// If no sprite is assigned in the Inspector, load fullscreen.png from the default project path
    /// (Editor: Assets/UI/Icons/fullscreen.png) or from Resources at UI/Icons/fullscreen.
    /// Supports PNG imported as Sprite or as Texture2D (Sprite load is null for Default texture type).
    /// </summary>
    private void TryResolveDefaultSprites()
    {
        TryResolveExpandSprite();
        TryResolveExitSprite();
    }

    private void TryResolveExpandSprite()
    {
        if (fullscreenExpandSprite != null) return;
#if UNITY_EDITOR
        const string kAssetPath = "Assets/UI/Icons/fullscreen.png";
        fullscreenExpandSprite = AssetDatabase.LoadAssetAtPath<Sprite>(kAssetPath);
        if (fullscreenExpandSprite == null)
        {
            Texture2D tex = AssetDatabase.LoadAssetAtPath<Texture2D>(kAssetPath);
            if (tex != null)
            {
                if (s_runtimeFullscreenSprite == null)
                {
                    s_runtimeFullscreenSprite = Sprite.Create(
                        tex,
                        new Rect(0f, 0f, tex.width, tex.height),
                        new Vector2(0.5f, 0.5f),
                        100f);
                }
                fullscreenExpandSprite = s_runtimeFullscreenSprite;
            }
        }
#endif
        if (fullscreenExpandSprite == null)
            fullscreenExpandSprite = Resources.Load<Sprite>("UI/Icons/fullscreen");
        if (fullscreenExpandSprite == null)
        {
            Texture2D texRes = Resources.Load<Texture2D>("UI/Icons/fullscreen");
            if (texRes != null)
            {
                if (s_runtimeFullscreenSprite == null)
                {
                    s_runtimeFullscreenSprite = Sprite.Create(
                        texRes,
                        new Rect(0f, 0f, texRes.width, texRes.height),
                        new Vector2(0.5f, 0.5f),
                        100f);
                }
                fullscreenExpandSprite = s_runtimeFullscreenSprite;
            }
        }

        if (!s_loggedFullscreenLoadFailure && fullscreenExpandSprite == null && Application.isPlaying)
        {
            s_loggedFullscreenLoadFailure = true;
            Debug.LogWarning(
                "[PiPFullscreenToggle] No fullscreen icon: assign Fullscreen Expand Sprite in the Inspector, " +
                "or place fullscreen.png at Assets/UI/Icons/fullscreen.png (Editor) or Resources/UI/Icons/fullscreen.* (builds). " +
                "If the file exists but stays invisible, set its Texture Type to Sprite (2D and UI) or rely on automatic Texture2D fallback.");
        }
    }

    private void TryResolveExitSprite()
    {
        if (fullscreenExitSprite != null) return;
#if UNITY_EDITOR
        const string kExitPath = "Assets/UI/Icons/exit-fullscreen.png";
        fullscreenExitSprite = AssetDatabase.LoadAssetAtPath<Sprite>(kExitPath);
        if (fullscreenExitSprite == null)
        {
            Texture2D tex = AssetDatabase.LoadAssetAtPath<Texture2D>(kExitPath);
            if (tex != null)
            {
                if (s_runtimeExitFullscreenSprite == null)
                {
                    s_runtimeExitFullscreenSprite = Sprite.Create(
                        tex,
                        new Rect(0f, 0f, tex.width, tex.height),
                        new Vector2(0.5f, 0.5f),
                        100f);
                }
                fullscreenExitSprite = s_runtimeExitFullscreenSprite;
            }
        }
#endif
        if (fullscreenExitSprite == null)
            fullscreenExitSprite = Resources.Load<Sprite>("UI/Icons/exit-fullscreen");
        if (fullscreenExitSprite == null)
        {
            Texture2D texRes = Resources.Load<Texture2D>("UI/Icons/exit-fullscreen");
            if (texRes != null)
            {
                if (s_runtimeExitFullscreenSprite == null)
                {
                    s_runtimeExitFullscreenSprite = Sprite.Create(
                        texRes,
                        new Rect(0f, 0f, texRes.width, texRes.height),
                        new Vector2(0.5f, 0.5f),
                        100f);
                }
                fullscreenExitSprite = s_runtimeExitFullscreenSprite;
            }
        }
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
        if (targetCamera == null) return;

        Rect r = targetCamera.rect; // normalized 0..1
        float x0 = r.x * Screen.width;
        float y0 = r.y * Screen.height;
        float x1 = (r.x + r.width) * Screen.width;
        float y1 = (r.y + r.height) * Screen.height;

        float vw = Mathf.Max(x1 - x0, 1f);
        float vh = Mathf.Max(y1 - y0, 1f);
        Vector2 cornerRaw = GetFullscreenCornerChromeSize();
        Vector2 effectiveMargin = new Vector2(
            Mathf.Max(buttonMargin.x + Mathf.Max(0f, pipToolbarExtraViewportInset.x), 2f),
            Mathf.Max(buttonMargin.y + Mathf.Max(0f, pipToolbarExtraViewportInset.y), 2f));

        Vector2 corner = ClampCornerToViewportExtents(cornerRaw, vw, vh, effectiveMargin);
        if (_btnRt != null &&
            (_btnRt.sizeDelta - corner).sqrMagnitude > 0.25f)
            _btnRt.sizeDelta = corner;

        float x = x1 - effectiveMargin.x - corner.x;
        float y = y1 - effectiveMargin.y - corner.y;

        float xMax = Mathf.Max(x0, x1 - corner.x);
        float yMax = Mathf.Max(y0, y1 - corner.y);
        x = Mathf.Clamp(x, x0, Mathf.Max(x0, xMax));
        y = Mathf.Clamp(y, y0, Mathf.Max(y0, yMax));

        if (_btnRt != null)
            _btnRt.anchoredPosition = new Vector2(x, y);

        if (_lightGizmo != null && _lightGizmoExpanded && ShouldForceHideFullscreenFloaterPanels())
        {
            _lightGizmoExpanded = false;
            _lightGizmo.SetVisible(false);
        }

        if (_matrixLogPanel != null && _matrixLogExpanded && ShouldForceHideFullscreenFloaterPanels())
        {
            _matrixLogExpanded = false;
            _matrixLogPanel.SetVisible(false);
        }

        RuntimeMaterialPalette matPalLate = ResolveLinkedMaterialPalette();
        if (matPalLate != null && _materialPaletteExpanded && ShouldForceHideFullscreenFloaterPanels())
        {
            _materialPaletteExpanded = false;
            matPalLate.SetVisible(false);
        }

        if (_btnRt != null)
            UpdateLightControlsVisibility(_btnRt.gameObject.activeSelf);

        float gx = Mathf.Max(
            Mathf.Max(lightIconStackGap, pipToolbarChipVerticalSpacing),
            10f);
        float stackY = y;

        stackY -= Mathf.Max(0f, pipToolbarFirstGapBelowFullscreenChrome);

        void PlaceToolbarChip(RectTransform rt)
        {
            if (rt == null)
                return;
            float h = ToolbarChipHeight(rt, buttonSize);
            stackY -= gx;
            stackY -= h;
            if (rt.gameObject.activeSelf && rt.gameObject.activeInHierarchy)
            {
                // Align by horizontal center with the fullscreen chrome slot to avoid drifting left/right
                // when prefab/button widths differ.
                float w = ToolbarChipWidth(rt, buttonSize);
                float chipLeftX = x + (corner.x - w) * 0.5f;
                rt.anchoredPosition = new Vector2(chipLeftX, stackY);
            }
        }

        PlaceToolbarChip(_lightBtnRt);
        PlaceToolbarChip(_materialBtnRt);
        PlaceToolbarChip(_matrixLogBtnRt);
        PlaceToolbarChip(_replayBtnRt);

        float gtop = y + corner.y;
        float gright = x + corner.x - lightGizmoGapFromIcons - Mathf.Max(0f, lightGizmoPanelOffsetLeft);

        if (_lightGizmo != null && _lightGizmo.PanelRect != null)
        {
            var pr = _lightGizmo.PanelRect;
            pr.anchorMin = pr.anchorMax = new Vector2(0f, 0f);
            pr.pivot = new Vector2(1f, 1f);
            pr.anchoredPosition = new Vector2(gright, gtop);
        }

        if (_matrixLogPanel != null && _matrixLogPanel.PanelRect != null)
        {
            float grightMatrix = gright;
            if (_lightGizmo != null &&
                _lightGizmo.PanelRect != null &&
                _lightGizmo.PanelRect.gameObject.activeSelf &&
                _lightGizmoExpanded)
                grightMatrix = gright - lightGizmoPanelSize.x - matrixLogPanelSpacingFromNeighbor;

            var mr = _matrixLogPanel.PanelRect;
            mr.anchorMin = mr.anchorMax = new Vector2(0f, 0f);
            mr.pivot = new Vector2(1f, 1f);
            mr.anchoredPosition = new Vector2(grightMatrix, gtop);
        }

        RefreshButtonVisual();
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
        StopRectAnimationIfRunning();

        PiPFullscreenManager.EnterFullscreen(this);
        // Ensure this camera renders on top even if others stay enabled.
        targetCamera.depth = 9999f;
        targetCamera.enabled = true;

        Rect from = targetCamera.rect;
        Rect to = kFullViewportRect;
        float d = Mathf.Max(0f, pipTransitionDuration);
        _rectAnimCoroutine = StartCoroutine(AnimateCameraRectCoroutine(from, to, d, onComplete: null));
        RefreshButtonVisual();
    }

    public void ExitFullscreen()
    {
        if (targetCamera == null) return;
        CaptureBaseStateIfNeeded();
        StopRectAnimationIfRunning();

        Rect from = targetCamera.rect;
        Rect to = _baseRectCaptured ? _baseRect : from;
        float d = Mathf.Max(0f, pipTransitionDuration);
        _rectAnimCoroutine = StartCoroutine(AnimateCameraRectCoroutine(from, to, d, onComplete: OnExitFullscreenAnimationComplete));
        RefreshButtonVisual();
    }

    /// <summary>
    /// Used when another PiP enters fullscreen: snap this one out with no transition and without re-entering ExitFullscreen flow.
    /// </summary>
    internal void SnapExitWhenSupersededByAnotherPiP()
    {
        StopRectAnimationIfRunning();
        if (targetCamera == null) return;
        CaptureBaseStateIfNeeded();
        if (_baseRectCaptured)
            targetCamera.rect = _baseRect;
        if (_baseDepthCaptured)
            targetCamera.depth = _baseDepth;
        if (_baseEnabledCaptured)
            targetCamera.enabled = _baseEnabled;
        RefreshButtonVisual();
    }

    private void OnExitFullscreenAnimationComplete()
    {
        if (targetCamera == null) return;
        if (_baseDepthCaptured)
            targetCamera.depth = _baseDepth;
        if (_baseEnabledCaptured)
            targetCamera.enabled = _baseEnabled;
        PiPFullscreenManager.ExitFullscreen(this);
        RefreshButtonVisual();
    }

    private void StopRectAnimationIfRunning()
    {
        if (_rectAnimCoroutine != null)
        {
            StopCoroutine(_rectAnimCoroutine);
            _rectAnimCoroutine = null;
        }
        _rectAnimating = false;
    }

    private IEnumerator AnimateCameraRectCoroutine(Rect from, Rect to, float duration, Action onComplete)
    {
        _rectAnimating = true;
        if (duration <= 0f || targetCamera == null)
        {
            if (targetCamera != null)
                targetCamera.rect = to;
            _rectAnimating = false;
            _rectAnimCoroutine = null;
            onComplete?.Invoke();
            RefreshButtonVisual();
            yield break;
        }

        float elapsed = 0f;
        while (elapsed < duration)
        {
            elapsed += Time.unscaledDeltaTime;
            float u = Mathf.Clamp01(elapsed / duration);
            u = Mathf.SmoothStep(0f, 1f, u);
            targetCamera.rect = LerpRect(from, to, u);
            yield return null;
        }

        targetCamera.rect = to;
        _rectAnimating = false;
        _rectAnimCoroutine = null;
        onComplete?.Invoke();
        RefreshButtonVisual();
    }

    private static Rect LerpRect(Rect a, Rect b, float t)
    {
        return new Rect(
            Mathf.Lerp(a.x, b.x, t),
            Mathf.Lerp(a.y, b.y, t),
            Mathf.Lerp(a.width, b.width, t),
            Mathf.Lerp(a.height, b.height, t));
    }

    /// <summary>
    /// Exit icon when the camera rect is effectively full viewport (not only when manager still tracks _current).
    /// </summary>
    private bool ShouldShowExitIcon()
    {
        if (targetCamera == null) return false;
        Rect r = targetCamera.rect;
        const float eps = 0.02f;
        return r.width >= 1f - eps && r.height >= 1f - eps && r.x <= eps && r.y <= eps;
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
        bool showExit = ShouldShowExitIcon();
        if (_instExpandChrome != null && _instExitChrome != null)
        {
            _instExpandChrome.SetActive(!showExit);
            _instExitChrome.SetActive(showExit);
            return;
        }
        if (_btnIconImage != null)
        {
            Sprite exitSpr = fullscreenExitSprite != null ? fullscreenExitSprite : fullscreenExpandSprite;
            Sprite s = showExit ? exitSpr : fullscreenExpandSprite;
            _btnIconImage.sprite = s;
            _btnIconImage.enabled = s != null;
        }
        if (_btnText != null)
        {
            _btnText.text = showExit ? "⤡" : "⤢";
        }
    }

    internal void SetButtonVisible(bool visible)
    {
        if (_btnRt == null) return;
        _btnRt.gameObject.SetActive(visible);
        if (_btnCanvasGroup != null)
        {
            _btnCanvasGroup.alpha = visible ? 1f : 0f;
            _btnCanvasGroup.interactable = visible;
            _btnCanvasGroup.blocksRaycasts = visible;
        }
        if (_btn != null)
        {
            _btn.interactable = visible;
        }
        UpdateLightControlsVisibility(visible);
    }

    void UpdateLightControlsVisibility(bool pipChromeVisible)
    {
        bool showExtras = pipChromeVisible && ShouldShowFullscreenCornerExtras();

        if (_lightBtnRt != null)
        {
            bool show = showExtras && ResolveDirectionalLight() != null;
            _lightBtnRt.gameObject.SetActive(show);
            if (_lightBtnCanvasGroup != null)
            {
                _lightBtnCanvasGroup.alpha = show ? 1f : 0f;
                _lightBtnCanvasGroup.interactable = show;
                _lightBtnCanvasGroup.blocksRaycasts = show;
            }
            if (!show)
            {
                _lightGizmoExpanded = false;
                if (_lightGizmo != null)
                    _lightGizmo.SetVisible(false);
            }
        }

        RuntimeMaterialPalette matPal = ResolveLinkedMaterialPalette();
        if (_materialBtnRt != null)
        {
            bool showMatBtn = showExtras;
            _materialBtnRt.gameObject.SetActive(showMatBtn);
            if (_materialBtnCanvasGroup != null)
            {
                _materialBtnCanvasGroup.alpha = showMatBtn ? 1f : 0f;
                _materialBtnCanvasGroup.interactable = showMatBtn;
                _materialBtnCanvasGroup.blocksRaycasts = showMatBtn;
            }
            // Do not SetVisible(false) when pipChromeVisible is false: other PiP instances would kill a shared palette.
            if (matPal != null && pipChromeVisible && !showExtras && _materialPaletteExpanded)
            {
                _materialPaletteExpanded = false;
                matPal.SetVisible(false);
            }
        }

        if (_matrixLogBtnRt != null)
        {
            bool showM = showExtras;
            _matrixLogBtnRt.gameObject.SetActive(showM);
            if (_matrixLogBtnCanvasGroup != null)
            {
                _matrixLogBtnCanvasGroup.alpha = showM ? 1f : 0f;
                _matrixLogBtnCanvasGroup.interactable = showM;
                _matrixLogBtnCanvasGroup.blocksRaycasts = showM;
            }
            if (!showM)
            {
                _matrixLogExpanded = false;
                if (_matrixLogPanel != null)
                    _matrixLogPanel.SetVisible(false);
            }
        }

        if (_replayBtnRt != null)
        {
            bool showR = showExtras;
            _replayBtnRt.gameObject.SetActive(showR);
            if (_replayBtnCanvasGroup != null)
            {
                _replayBtnCanvasGroup.alpha = showR ? 1f : 0f;
                _replayBtnCanvasGroup.interactable = showR;
                _replayBtnCanvasGroup.blocksRaycasts = showR;
            }
        }
    }
}

internal static class PiPFullscreenManager
{
    private static readonly HashSet<PiPFullscreenToggle> _all = new HashSet<PiPFullscreenToggle>();
    private static PiPFullscreenToggle _current;
    private static Canvas _sharedCanvas;
    private static PiPFullscreenEnforcer _enforcer;

    /// <summary>
    /// All toggles in loaded scenes (include inactive behaviours). Prefer this over the register set so
    /// icons stay in sync even if Start/Register order is odd or instances were missed.
    /// </summary>
    private static PiPFullscreenToggle[] FindAllTogglesInScenes()
    {
        return UnityEngine.Object.FindObjectsOfType<PiPFullscreenToggle>(true);
    }

    public static void Register(PiPFullscreenToggle t)
    {
        if (t == null) return;
        _all.Add(t);
        if (UnisisConnectionLoadGate.IsInitialQueueActive)
            return;
        EnsureEnforcerExists();
        RefreshButtonsVisibility();
    }

    public static void Unregister(PiPFullscreenToggle t)
    {
        if (t == null) return;
        if (_current == t) _current = null;
        _all.Remove(t);
        RefreshButtonsVisibility();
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
            PiPFullscreenToggle prev = _current;
            prev.SnapExitWhenSupersededByAnotherPiP();
            ExitFullscreen(prev);
        }
        _current = t;

        foreach (var other in FindAllTogglesInScenes())
        {
            if (other == null || other == t) continue;
            other.SetOtherCameraVisibility(visible: false);
        }
        RefreshButtonsVisibility();
    }

    public static void ExitFullscreen(PiPFullscreenToggle t)
    {
        if (t == null) return;
        if (_current == t) _current = null;

        foreach (var other in FindAllTogglesInScenes())
        {
            if (other == null || other == t) continue;
            other.SetOtherCameraVisibility(visible: true);
        }
        RefreshButtonsVisibility();
    }

    public static void RefreshButtonsVisibility()
    {
        if (UnisisConnectionLoadGate.IsInitialQueueActive)
            return;
        foreach (var p in FindAllTogglesInScenes())
        {
            if (p == null) continue;
            // When one PiP is fullscreen, hide other PiP corner icons (GameObject count unchanged; inactive in Hierarchy).
            bool visible = (_current == null || _current == p);
            p.SetButtonVisible(visible);
        }
    }

    public static void EnforceRuntimeState()
    {
        if (UnisisConnectionLoadGate.IsInitialQueueActive)
            return;
        if (_current != null && Input.GetKeyDown(KeyCode.Escape))
        {
            _current.ExitFullscreen();
            return;
        }

        RefreshButtonsVisibility();

        if (_current == null) return;
        foreach (var other in FindAllTogglesInScenes())
        {
            if (other == null || other == _current) continue;
            other.SetOtherCameraVisibility(visible: false);
        }
    }

    private static void EnsureEnforcerExists()
    {
        if (_enforcer != null) return;
        var go = new GameObject("PiPFullscreen_Enforcer");
        UnityEngine.Object.DontDestroyOnLoad(go);
        _enforcer = go.AddComponent<PiPFullscreenEnforcer>();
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

/// <summary>
/// Single per-domain LateUpdate so icon visibility stays correct even when
/// some PiP cameras (and their PiPFullscreenToggle) stop receiving updates.
/// </summary>
internal sealed class PiPFullscreenEnforcer : MonoBehaviour
{
    private void LateUpdate()
    {
        PiPFullscreenManager.EnforceRuntimeState();
    }
}

