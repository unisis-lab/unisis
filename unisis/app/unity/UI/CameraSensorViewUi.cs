using System.Collections.Generic;
using System.Reflection;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.UI;
#if UNITY_EDITOR
using UnityEditor;
#endif

/// <summary>
/// Shared camera PiP UI for the selected Unisis Sync.
/// Prefer <see cref="cameraItemTemplate"/> (dynamic list). Legacy <see cref="viewSlots"/> still works.
/// </summary>
public class CameraSensorViewUi : MonoBehaviour
{
    public const int SlotsPerSensor = 3;

    static readonly CameraItemView.Kind[] DefaultOutputs =
    {
        CameraItemView.Kind.Rgb,
        CameraItemView.Kind.Depth,
        CameraItemView.Kind.Segment,
    };

    [Header("References")]
    [Tooltip("Optional. Leave empty on the Canvas UI — selection uses Sync.DefaultSync.")]
    public Sync sync;

    [Tooltip("Keep enabled on the Canvas host with View Slots / Item Template bound.")]
    public bool bindToDefaultSync = true;

    [Header("Dynamic List (preferred)")]
    [Tooltip("The single CameraItem left under Content. Code clones it; leave Kind=Rgb on the template.")]
    public CameraItemView cameraItemTemplate;

    [Header("View Slots (legacy)")]
    [Tooltip("Triplets per camera: +0 RGB, +1 depth, +2 semantic. Used only when template is null.")]
    public RawImage[] viewSlots = new RawImage[16];

    [Header("Unused Slots")]
    public bool disableUnusedSlots = true;

    [Header("Fallback Overlay (legacy; off by default — bind View Slots instead)")]
    public bool enableFallbackOverlay = false;
    public Vector2 fallbackViewSize = new Vector2(160, 120);
    public float fallbackViewSpacing = 10f;
    public Vector2 fallbackViewOffset = new Vector2(20, -20);

    [Header("Runtime code layout")]
    [Tooltip("Built by EnsureRuntimeCodeHost when no Canvas View Slots / template exist.")]
    [Range(0.12f, 0.4f)]
    public float runtimeWidthScreenFraction = 0.22f;
    [Range(0.01f, 0.08f)]
    public float runtimeTopPadScreenFraction = 0.03f;
    [Range(0.01f, 0.08f)]
    public float runtimeBottomPadScreenFraction = 0.03f;
    [Range(0.005f, 0.04f)]
    public float runtimeRightPadScreenFraction = 0.012f;

    bool _runtimeCodeHost;
    Canvas _runtimeCanvas;
    RectTransform _runtimeVisibleRoot;
    RectTransform _runtimeRightColumn;
    int _lastLayoutCount;
    Vector2 _appliedDockPx;
    Vector2 _pendingDockPx;
    int _pendingDockAgree;
    Vector2 _lockedTargetPx;
    const int DockResizeConfirmFrames = 8;
    const float DockResizeEpsilonPx = 32f;
#if UNITY_EDITOR
    static Vector2 s_gameViewTargetPx;
    static EditorWindow s_cachedGameView;
#endif

    [Header("Render")]
    [Tooltip("Exclude this layer from sensor cameras (31 = JointVisualizer PiP).")]
    public int excludeCullingLayer = 31;

    [Header("Temp calib photo overlay")]
    [Tooltip("Opaque lab photos (StreamingAssets/calib_ref/1..3.png) on RGB PiP for manual pose align.")]
    public bool enableCalibPhotoOverlay = true;

    [Header("Debug")]
    public bool showDebugLog;

    sealed class SensorCameraInfo
    {
        public string handleId;
        public Sync ownerSync;
        public Camera camera;
        public RenderTexture rgbTexture;
        public RenderTexture depthTexture;
        public RenderTexture semanticTexture;
        public Camera semanticCamera;
        public RawImage rgbRawImage;
        public RawImage depthRawImage;
        public RawImage semanticRawImage;
        public bool ownsRgbRawImage;
        public bool ownsDepthRawImage;
        public bool ownsSemanticRawImage;
        public GameObject cameraRoot;
        public CameraSensorDepthBlit depthBlit;
        public CameraSensorSemanticRender semanticRender;
        public Sync.CameraSensorEntry sensorEntry;
    }

    readonly List<SensorCameraInfo> _sensorCameras = new List<SensorCameraInfo>();
    readonly Dictionary<string, RenderTexture> _renderTexturesByHandleId = new Dictionary<string, RenderTexture>();
    readonly List<CameraItemView> _spawnedItems = new List<CameraItemView>();
    Transform _itemContent;
    Canvas _fallbackCanvas;

    static readonly Dictionary<Sync, Sync.CameraSensorsMessage> s_pendingBySync =
        new Dictionary<Sync, Sync.CameraSensorsMessage>();
    static CameraSensorViewUi s_activeDisplayOwner;
    static CameraSensorViewUi s_displayHost;

    static int BuildSensorCullingMask(int excludeLayer, Sync sceneSync)
    {
        int syncLayer = sceneSync != null ? sceneSync.gameObject.layer : -1;
        int mask = ~(1 << excludeLayer);
        mask &= ~(1 << TactileProbeGenesisVisual.ProbeMatrixLayer);
        mask &= ~(1 << CameraSensorMarker.CalibLayer);
        // RobotScenePreview clones use 24..30; never hide the live UnisisScene on the Sync layer.
        for (int layer = 24; layer <= 30; layer++)
        {
            if (layer == syncLayer)
                continue;
            mask &= ~(1 << layer);
        }
        if (syncLayer >= 0 && syncLayer <= 31)
            mask |= 1 << syncLayer;
        return mask;
    }

    public bool IsDisplayHost()
    {
        return _runtimeCodeHost || cameraItemTemplate != null || HasAnyBoundSlot();
    }

    /// <summary>Canvas object with View Slots / Item Template — the only UI that draws camera feeds.</summary>
    public static CameraSensorViewUi ResolveDisplayHost()
    {
        if (s_displayHost != null && s_displayHost.IsDisplayHost())
            return s_displayHost;

        CameraSensorViewUi[] all = Object.FindObjectsOfType<CameraSensorViewUi>(true);
        for (int i = 0; i < all.Length; i++)
        {
            if (all[i] != null && all[i].IsDisplayHost())
            {
                s_displayHost = all[i];
                return s_displayHost;
            }
        }

        s_displayHost = null;
        return null;
    }

    /// <summary>
    /// When the HDRP/demo scene has no hand-made camera Canvas, build a right-side PiP strip in code.
    /// </summary>
    public static CameraSensorViewUi EnsureRuntimeCodeHost()
    {
        CameraSensorViewUi existing = ResolveDisplayHost();
        if (existing != null)
            return existing;

        GameObject root = new GameObject("CameraSensorViewUi_Runtime");
        Object.DontDestroyOnLoad(root);
        CameraSensorViewUi ui = root.AddComponent<CameraSensorViewUi>();
        ui.bindToDefaultSync = true;
        ui.enableFallbackOverlay = false;
        ui.enableCalibPhotoOverlay = false;
        ui.showDebugLog = true;
        ui._runtimeCodeHost = true;
        ui.BuildRuntimeCodeLayout();
        s_displayHost = ui;
        Debug.Log("[CameraSensorViewUi] Runtime code host created (no Canvas slots bound).");
        return ui;
    }

    void BuildRuntimeCodeLayout()
    {
        GameObject canvasGo = new GameObject("CameraSensorRuntimeCanvas");
        canvasGo.transform.SetParent(transform, false);
        Canvas canvas = canvasGo.AddComponent<Canvas>();
        _runtimeCanvas = canvas;
        canvas.renderMode = RenderMode.WorldSpace;
        canvas.sortingOrder = 500;
        canvas.pixelPerfect = false;
        RectTransform canvasRt = canvasGo.GetComponent<RectTransform>();
        canvasRt.anchorMin = new Vector2(0.5f, 0.5f);
        canvasRt.anchorMax = new Vector2(0.5f, 0.5f);
        canvasRt.pivot = new Vector2(0.5f, 0.5f);
        canvasRt.sizeDelta = new Vector2(1920f, 1080f);
        CanvasScaler scaler = canvasGo.AddComponent<CanvasScaler>();
        scaler.uiScaleMode = CanvasScaler.ScaleMode.ConstantPixelSize;
        scaler.scaleFactor = 1f;
        GraphicRaycaster raycaster = canvasGo.AddComponent<GraphicRaycaster>();
        raycaster.ignoreReversedGraphics = true;

        GameObject visibleGo = new GameObject("VisibleRoot");
        visibleGo.transform.SetParent(canvasGo.transform, false);
        _runtimeVisibleRoot = visibleGo.AddComponent<RectTransform>();
        _runtimeVisibleRoot.anchorMin = Vector2.zero;
        _runtimeVisibleRoot.anchorMax = Vector2.one;
        _runtimeVisibleRoot.pivot = new Vector2(0.5f, 0.5f);
        _runtimeVisibleRoot.offsetMin = Vector2.zero;
        _runtimeVisibleRoot.offsetMax = Vector2.zero;

        GameObject columnGo = new GameObject("RightColumn");
        columnGo.transform.SetParent(visibleGo.transform, false);
        _runtimeRightColumn = columnGo.AddComponent<RectTransform>();
        _runtimeRightColumn.anchorMin = new Vector2(1f, 1f);
        _runtimeRightColumn.anchorMax = new Vector2(1f, 1f);
        _runtimeRightColumn.pivot = new Vector2(1f, 1f);

        GameObject templateGo = BuildRuntimeCameraItemTemplate(columnGo.transform);
        templateGo.SetActive(false);
        cameraItemTemplate = templateGo.GetComponent<CameraItemView>();
        _itemContent = columnGo.transform;
        _lastLayoutCount = -1;
        _appliedDockPx = Vector2.zero;
        _pendingDockPx = Vector2.zero;
        _pendingDockAgree = 0;
        BindRuntimeCanvasToViewCamera();
    }

    static Camera FindViewCamera()
    {
        GameObject named = GameObject.Find("UnisisViewCamera");
        if (named != null)
        {
            Camera namedCam = named.GetComponent<Camera>();
            if (namedCam != null && namedCam.enabled && namedCam.targetTexture == null)
                return namedCam;
        }

        CameraController[] controllers = Object.FindObjectsOfType<CameraController>();
        for (int i = 0; i < controllers.Length; i++)
        {
            CameraController cc = controllers[i];
            if (cc == null)
                continue;
            Camera cam = cc.GetComponent<Camera>() ?? cc.GetComponentInChildren<Camera>(true);
            if (cam != null && cam.enabled && cam.targetTexture == null)
                return cam;
        }

        Camera[] all = Camera.allCameras;
        for (int i = 0; i < all.Length; i++)
        {
            Camera cam = all[i];
            if (cam == null || !cam.enabled || cam.targetTexture != null)
                continue;
            if (cam.name.IndexOf("UnisisSensor", System.StringComparison.Ordinal) >= 0)
                continue;
            return cam;
        }

        return Camera.main;
    }

    void BindRuntimeCanvasToViewCamera()
    {
        if (_runtimeCanvas == null)
            return;
        Camera cam = FindViewCamera();
        if (cam == null)
            return;

        _runtimeCanvas.renderMode = RenderMode.WorldSpace;
        _runtimeCanvas.worldCamera = cam;
        if (_runtimeCanvas.transform.parent != transform)
            _runtimeCanvas.transform.SetParent(transform, false);

        Vector2 dock = _appliedDockPx.x > 8f ? _appliedDockPx : new Vector2(1920f, 1080f);
        Vector2 target = _lockedTargetPx.x > 8f ? _lockedTargetPx : dock;
        float dist = Mathf.Max(0.45f, cam.nearClipPlane + 0.2f);
        float fullH = 2f * dist * Mathf.Tan(cam.fieldOfView * 0.5f * Mathf.Deg2Rad);
        float fracH = Mathf.Clamp(dock.y / Mathf.Max(target.y, dock.y), 0.05f, 1f);
        float visH = fullH * fracH;
        float visW = visH * (dock.x / Mathf.Max(8f, dock.y));

        RectTransform canvasRt = _runtimeCanvas.transform as RectTransform;
        if (canvasRt != null)
            canvasRt.sizeDelta = dock;

        Transform ct = cam.transform;
        _runtimeCanvas.transform.SetPositionAndRotation(
            ct.position + ct.forward * dist,
            ct.rotation);
        float sx = visW / Mathf.Max(8f, dock.x);
        _runtimeCanvas.transform.localScale = new Vector3(sx, sx, sx);
    }

    static bool DockNearlyEqual(Vector2 a, Vector2 b)
    {
        return Mathf.Abs(a.x - b.x) < DockResizeEpsilonPx
            && Mathf.Abs(a.y - b.y) < DockResizeEpsilonPx;
    }

#if UNITY_EDITOR
    static EditorWindow FindGameViewWindow()
    {
        if (s_cachedGameView != null)
            return s_cachedGameView;
        System.Type t = System.Type.GetType("UnityEditor.GameView,UnityEditor");
        if (t == null)
            return null;
        Object[] views = Resources.FindObjectsOfTypeAll(t);
        for (int i = 0; i < views.Length; i++)
        {
            EditorWindow w = views[i] as EditorWindow;
            if (w != null)
            {
                s_cachedGameView = w;
                return w;
            }
        }
        return null;
    }

    static Vector2 ReadGameViewTargetPixels(EditorWindow gv)
    {
        if (gv == null)
            return Vector2.zero;
        try
        {
            PropertyInfo p = gv.GetType().GetProperty(
                "targetRenderSize", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);
            if (p != null)
            {
                Vector2 size = (Vector2)p.GetValue(gv, null);
                if (size.x > 8f && size.y > 8f)
                    return size;
            }
        }
        catch
        {
        }
        return Vector2.zero;
    }

    static bool TryGetGameViewWindowPixels(out Vector2 windowPx)
    {
        windowPx = Vector2.zero;
        EditorWindow gv = FindGameViewWindow();
        if (gv == null)
            return false;
        float ppp = EditorGUIUtility.pixelsPerPoint;
        if (ppp < 0.1f)
            ppp = 1f;
        Rect pos = gv.position;
        // Toolbar ~18 points; crop to the drawable Game area.
        windowPx = new Vector2(pos.width * ppp, Mathf.Max(64f, (pos.height - 18f) * ppp));
        return windowPx.x > 8f && windowPx.y > 8f;
    }

    /// <summary>
    /// Visible Overlay crop from GameView dock size only (stable under key/teleop).
    /// Does not read ZoomArea.shownArea — that jitters every input frame in the Editor.
    /// </summary>
    static bool TryGetEditorStableVisibleRect(out Rect canvasRect, out Vector2 windowPx)
    {
        canvasRect = default;
        windowPx = Vector2.zero;
        EditorWindow gv = FindGameViewWindow();
        if (gv == null || !TryGetGameViewWindowPixels(out windowPx))
            return false;

        Vector2 targetPx = ReadGameViewTargetPixels(gv);
        bool inputBusy = Input.anyKey
            || Input.GetMouseButton(0) || Input.GetMouseButton(1) || Input.GetMouseButton(2);
        if (!inputBusy && targetPx.x > 8f && targetPx.y > 8f)
            s_gameViewTargetPx = targetPx;
        if (s_gameViewTargetPx.x < 8f || s_gameViewTargetPx.y < 8f)
            s_gameViewTargetPx = windowPx;

        float sw = s_gameViewTargetPx.x;
        float sh = s_gameViewTargetPx.y;
        float visW = Mathf.Min(sw, windowPx.x);
        float visH = Mathf.Min(sh, windowPx.y);
        canvasRect = new Rect((sw - visW) * 0.5f, (sh - visH) * 0.5f, visW, visH);
        return canvasRect.width > 8f && canvasRect.height > 8f;
    }
#endif

    bool TryGetVisibleCanvasPixelRect(out Rect vis, out Vector2 dockPx)
    {
        dockPx = Vector2.zero;
#if UNITY_EDITOR
        if (!TryGetEditorStableVisibleRect(out vis, out dockPx))
            return false;
        return true;
#else
        dockPx = new Vector2(Screen.width, Screen.height);
        vis = new Rect(0f, 0f, dockPx.x, dockPx.y);
        return vis.width > 8f && vis.height > 8f;
#endif
    }

    static GameObject BuildRuntimeCameraItemTemplate(Transform parent)
    {
        GameObject itemGo = new GameObject("CameraItemTemplate");
        itemGo.transform.SetParent(parent, false);
        RectTransform itemRect = itemGo.AddComponent<RectTransform>();
        itemRect.anchorMin = new Vector2(0f, 1f);
        itemRect.anchorMax = new Vector2(1f, 1f);
        itemRect.pivot = new Vector2(1f, 1f);
        itemRect.sizeDelta = Vector2.zero;

        Image bg = itemGo.AddComponent<Image>();
        bg.color = new Color(0.04f, 0.05f, 0.07f, 0.85f);
        bg.raycastTarget = false;

        GameObject titleGo = new GameObject("Title");
        titleGo.transform.SetParent(itemGo.transform, false);
        Text title = titleGo.AddComponent<Text>();
        title.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        title.fontSize = 16;
        title.color = Color.white;
        title.alignment = TextAnchor.MiddleLeft;
        title.horizontalOverflow = HorizontalWrapMode.Overflow;
        title.verticalOverflow = VerticalWrapMode.Truncate;
        title.text = "RGB";
        title.raycastTarget = false;
        RectTransform titleRt = titleGo.GetComponent<RectTransform>();
        titleRt.anchorMin = new Vector2(0f, 1f);
        titleRt.anchorMax = new Vector2(1f, 1f);
        titleRt.pivot = new Vector2(0f, 1f);

        GameObject subGo = new GameObject("SubTitle");
        subGo.transform.SetParent(itemGo.transform, false);
        Text sub = subGo.AddComponent<Text>();
        sub.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        sub.fontSize = 13;
        sub.color = new Color(0.75f, 0.8f, 0.85f, 1f);
        sub.alignment = TextAnchor.MiddleLeft;
        sub.horizontalOverflow = HorizontalWrapMode.Overflow;
        sub.verticalOverflow = VerticalWrapMode.Truncate;
        sub.text = "camera";
        sub.raycastTarget = false;
        RectTransform subRt = subGo.GetComponent<RectTransform>();
        subRt.anchorMin = new Vector2(0f, 1f);
        subRt.anchorMax = new Vector2(1f, 1f);
        subRt.pivot = new Vector2(0f, 1f);

        GameObject videoGo = new GameObject("VideoImage");
        videoGo.transform.SetParent(itemGo.transform, false);
        RawImage video = videoGo.AddComponent<RawImage>();
        video.color = Color.white;
        video.raycastTarget = false;
        RectTransform videoRt = videoGo.GetComponent<RectTransform>();
        videoRt.anchorMin = new Vector2(0f, 0f);
        videoRt.anchorMax = new Vector2(1f, 0f);
        videoRt.pivot = new Vector2(0.5f, 0f);

        itemGo.AddComponent<RuntimePipCardLayout>();
        itemGo.AddComponent<CameraItemView>().kind = CameraItemView.Kind.Rgb;
        return itemGo;
    }

    void RelayoutRuntimeItems(bool force = false)
    {
        if (!_runtimeCodeHost || _runtimeRightColumn == null || _runtimeVisibleRoot == null)
            return;

        int n = 0;
        for (int i = 0; i < _spawnedItems.Count; i++)
        {
            if (_spawnedItems[i] != null && _spawnedItems[i].gameObject.activeSelf)
                n++;
        }
        if (n <= 0)
            return;

        if (!TryGetVisibleCanvasPixelRect(out _, out Vector2 dockNow))
            return;

        bool inputBusy = Input.anyKey
            || Input.GetMouseButton(0) || Input.GetMouseButton(1) || Input.GetMouseButton(2);
        if (inputBusy && _appliedDockPx.x > 8f && n == _lastLayoutCount && !force)
            dockNow = _appliedDockPx;

        if (_appliedDockPx.x < 8f)
            _appliedDockPx = dockNow;
        if (_lockedTargetPx.x < 8f)
        {
#if UNITY_EDITOR
            _lockedTargetPx = s_gameViewTargetPx.x > 8f ? s_gameViewTargetPx : dockNow;
#else
            _lockedTargetPx = dockNow;
#endif
        }

        BindRuntimeCanvasToViewCamera();
        if (_runtimeCanvas == null || _runtimeCanvas.renderMode != RenderMode.WorldSpace)
            return;

        _runtimeVisibleRoot.anchorMin = Vector2.zero;
        _runtimeVisibleRoot.anchorMax = Vector2.one;
        _runtimeVisibleRoot.pivot = new Vector2(0.5f, 0.5f);
        _runtimeVisibleRoot.offsetMin = Vector2.zero;
        _runtimeVisibleRoot.offsetMax = Vector2.zero;

        bool needApply = force || _appliedDockPx.x < 8f || n != _lastLayoutCount;
        if (!needApply)
        {
            if (DockNearlyEqual(dockNow, _appliedDockPx))
            {
                _pendingDockAgree = 0;
                return;
            }

            if (inputBusy)
                return;

            if (!DockNearlyEqual(dockNow, _pendingDockPx))
            {
                _pendingDockPx = dockNow;
                _pendingDockAgree = 1;
                return;
            }
            _pendingDockAgree++;
            if (_pendingDockAgree < DockResizeConfirmFrames)
                return;
        }

        _lastLayoutCount = n;
        _appliedDockPx = dockNow;
#if UNITY_EDITOR
        if (!inputBusy && s_gameViewTargetPx.x > 8f)
            _lockedTargetPx = s_gameViewTargetPx;
#endif
        if (_lockedTargetPx.x < 8f)
            _lockedTargetPx = dockNow;
        _pendingDockAgree = 0;
        RuntimePipCardLayout.SuppressChildLayout = true;

        float wFrac = Mathf.Clamp(runtimeWidthScreenFraction, 0.12f, 0.4f);
        float rFrac = Mathf.Clamp(runtimeRightPadScreenFraction, 0.005f, 0.04f);
        float tFrac = Mathf.Clamp(runtimeTopPadScreenFraction, 0.01f, 0.08f);
        float bFrac = Mathf.Clamp(runtimeBottomPadScreenFraction, 0.01f, 0.08f);
        float spacing = 8f;
        float viewW = dockNow.x;
        float viewH = dockNow.y;
        float availH = Mathf.Max(64f, viewH * (1f - tFrac - bFrac));
        float itemW = viewW * wFrac;
        float itemH = RuntimePipCardLayout.HeightForWidth(itemW);
        float stackH = n * itemH + spacing * (n - 1);
        if (stackH > availH && stackH > 1f)
        {
            float fit = availH / stackH;
            itemW = Mathf.Max(64f, itemW * fit);
            itemH = RuntimePipCardLayout.HeightForWidth(itemW);
            stackH = n * itemH + spacing * (n - 1);
        }

        _runtimeRightColumn.localScale = Vector3.one;
        _runtimeRightColumn.anchorMin = new Vector2(1f, 1f);
        _runtimeRightColumn.anchorMax = new Vector2(1f, 1f);
        _runtimeRightColumn.pivot = new Vector2(1f, 1f);
        _runtimeRightColumn.anchoredPosition = new Vector2(-viewW * rFrac, -viewH * tFrac);
        _runtimeRightColumn.sizeDelta = new Vector2(itemW, stackH);

        int slot = 0;
        for (int i = 0; i < _spawnedItems.Count; i++)
        {
            CameraItemView item = _spawnedItems[i];
            if (item == null || !item.gameObject.activeSelf)
                continue;
            RectTransform rt = item.transform as RectTransform;
            if (rt == null)
                continue;
            rt.anchorMin = new Vector2(0f, 1f);
            rt.anchorMax = new Vector2(0f, 1f);
            rt.pivot = new Vector2(0f, 1f);
            rt.anchoredPosition = new Vector2(0f, -slot * (itemH + spacing));
            rt.sizeDelta = new Vector2(itemW, itemH);
            RuntimePipCardLayout card = item.GetComponent<RuntimePipCardLayout>();
            if (card != null)
                card.ApplyChildren();
            slot++;
        }

        RuntimePipCardLayout.SuppressChildLayout = false;
        BindRuntimeCanvasToViewCamera();
    }

    /// <summary>Store sensors for a scene; refresh shared slots if that scene is selected.</summary>
    public static void ReceiveCameraSensors(Sync.CameraSensorsMessage message, Sync source)
    {
        if (message == null || message.sensors == null || message.sensors.Length == 0 || source == null)
            return;

        s_pendingBySync[source] = message;
        CameraSensorViewUi host = ResolveDisplayHost() ?? EnsureRuntimeCodeHost();
        if (host != null)
            host.RefreshCameraViews();
    }

    public static CameraSensorViewUi ResolveForSync(Sync hitSync)
    {
        return ResolveDisplayHost();
    }

    void Awake()
    {
        if (IsDisplayHost())
            s_displayHost = this;
        else if (sync == null)
            sync = GetComponentInParent<Sync>();

        if (cameraItemTemplate == null)
            cameraItemTemplate = GetComponentInChildren<CameraItemView>(true);
        if (cameraItemTemplate != null)
        {
            _itemContent = cameraItemTemplate.transform.parent;
            cameraItemTemplate.gameObject.SetActive(false);
            if (IsDisplayHost())
                s_displayHost = this;
        }
    }

    void OnEnable()
    {
        Sync.DefaultSyncChanged += OnDefaultSyncChanged;
        if (IsDisplayHost())
            RefreshCameraViews();
    }

    void LateUpdate()
    {
        if (_runtimeCodeHost)
            RelayoutRuntimeItems();

        if (!IsDisplayHost() || _sensorCameras.Count == 0)
            return;

        for (int i = 0; i < _sensorCameras.Count; i++)
        {
            SensorCameraInfo info = _sensorCameras[i];
            if (info?.cameraRoot == null || info.sensorEntry == null)
                continue;
            Sync owner = info.ownerSync != null ? info.ownerSync : Sync.DefaultSync;
            if (owner == null)
                continue;
            if (info.sensorEntry.kind == "entity_sensor")
                AttachCameraTransform(owner, info.cameraRoot, info.sensorEntry);
            else
            {
                CameraSensorMarker calib = CameraSensorMarker.FindForEntry(owner, info.sensorEntry);
                if (calib != null && (calib.SuppressAutoPose || calib.CalibEditActive))
                    AttachCameraTransform(owner, info.cameraRoot, info.sensorEntry);
            }

            Camera cam = info.camera;
            if (cam == null || info.rgbTexture == null)
                continue;
            if (cam.enabled)
                cam.enabled = false;
            // Re-pin near each frame — HDRP / physical cam paths can widen it.
            cam.usePhysicalProperties = false;
            if (cam.nearClipPlane > 0.0001f)
                cam.nearClipPlane = 0.0001f;
            cam.Render();
        }
    }

    /// <summary>Push one sensor entry pose to Unisis so Python memory matches Unity calib.</summary>
    public static void PushCameraSensorPoseToPython(Sync.CameraSensorEntry entry)
    {
        if (entry == null || string.IsNullOrEmpty(entry.handle_id))
            return;
        if (entry.pos == null || entry.pos.Length < 3 || entry.lookat == null || entry.lookat.Length < 3)
            return;
        var msg = new CameraSensorPoseMessage
        {
            type = "camera_sensor_pose",
            handle_id = entry.handle_id,
            pos = new[] { entry.pos[0], entry.pos[1], entry.pos[2] },
            lookat = new[] { entry.lookat[0], entry.lookat[1], entry.lookat[2] },
            fov = entry.fov,
        };
        if (entry.up != null && entry.up.Length >= 3)
            msg.up = new[] { entry.up[0], entry.up[1], entry.up[2] };
        if (entry.unity_euler != null && entry.unity_euler.Length >= 3)
            msg.unity_euler = new[] { entry.unity_euler[0], entry.unity_euler[1], entry.unity_euler[2] };
        if (!Sync.TrySendJsonCommand(JsonUtility.ToJson(msg), out string err))
            Debug.LogWarning($"[CameraCalib] Push pose failed handle={entry.handle_id}: {err}");
    }

    [System.Serializable]
    sealed class CameraSensorPoseMessage
    {
        public string type;
        public string handle_id;
        public float[] pos;
        public float[] lookat;
        public float[] up;
        public float[] unity_euler;
        public float fov;
    }

    /// <summary>Commit marker poses, push to Python, write so101_obs_cameras.yaml.</summary>
    public static void ExportCalibOverrideYamlActive()
    {
        if (s_activeDisplayOwner == null)
        {
            Debug.LogWarning("[CameraCalib] No active CameraSensorViewUi.");
            return;
        }
        s_activeDisplayOwner.TryExportCalibOverrideYaml();
    }

    /// <summary>
    /// Explicit Save only: push live poses to Python and write
    /// examples/teleop/realsense/so101_obs_cameras.yaml (does not edit .py).
    /// </summary>
    public void TryExportCalibOverrideYaml()
    {
        if (_sensorCameras.Count == 0)
        {
            Debug.LogWarning("[CameraCalib] No sensors to export.");
            return;
        }

        for (int i = 0; i < _sensorCameras.Count; i++)
        {
            Sync.CameraSensorEntry e = _sensorCameras[i].sensorEntry;
            if (e == null)
                continue;
            Sync owner = _sensorCameras[i].ownerSync != null
                ? _sensorCameras[i].ownerSync
                : Sync.DefaultSync;
            CameraSensorMarker marker = CameraSensorMarker.FindForEntry(owner, e);
            if (marker != null)
                marker.WriteWorldTransformToEntry();
            PushCameraSensorPoseToPython(e);
        }

        var sb = new System.Text.StringBuilder(1024);
        sb.AppendLine("# Unity calib dump (Save poses → YAML). Loaded by so101_purple_die on start.");
        sb.AppendLine("# Roles: camera1=front scene, camera2=wrist entity, camera3=side scene.");
        int n = Mathf.Min(3, _sensorCameras.Count);
        for (int i = 0; i < n; i++)
        {
            Sync.CameraSensorEntry e = _sensorCameras[i].sensorEntry;
            if (e == null || e.pos == null || e.pos.Length < 3 || e.lookat == null || e.lookat.Length < 3)
                continue;
            string role = $"camera{i + 1}";
            sb.Append(role).AppendLine(":");
            sb.Append("  kind: ").AppendLine(string.IsNullOrEmpty(e.kind) ? "scene_camera" : e.kind);
            if (!string.IsNullOrEmpty(e.link_name))
                sb.Append("  link: ").AppendLine(e.link_name);
            sb.Append("  pos: ").AppendLine(FormatYamlFloatList(e.pos, 3));
            sb.Append("  lookat: ").AppendLine(FormatYamlFloatList(e.lookat, 3));
            if (e.up != null && e.up.Length >= 3)
                sb.Append("  up: ").AppendLine(FormatYamlFloatList(e.up, 3));
            if (e.unity_euler != null && e.unity_euler.Length >= 3)
                sb.Append("  unity_euler: ").AppendLine(FormatYamlFloatList(e.unity_euler, 3));
            if (e.fov > 1e-3f)
                sb.Append("  fov: ").AppendLine(e.fov.ToString("0.###", System.Globalization.CultureInfo.InvariantCulture));
            if (e.res != null && e.res.Length >= 2)
                sb.Append("  res: [").Append(e.res[0]).Append(", ").Append(e.res[1]).AppendLine("]");
            sb.AppendLine("  outputs: [rgb]");
        }

        string text = sb.ToString();
        string path = ResolveCalibYamlPath();
        try
        {
            string dir = System.IO.Path.GetDirectoryName(path);
            if (!string.IsNullOrEmpty(dir))
                System.IO.Directory.CreateDirectory(dir);
            System.IO.File.WriteAllText(path, text);
            Debug.Log($"[CameraCalib] Saved YAML → {path}\n{text}");
        }
        catch (System.Exception ex)
        {
            Debug.LogError($"[CameraCalib] Failed to write {path}: {ex.Message}\n{text}");
        }
    }

    static string FormatYamlFloatList(float[] v, int n)
    {
        var inv = System.Globalization.CultureInfo.InvariantCulture;
        var parts = new string[n];
        for (int i = 0; i < n; i++)
            parts[i] = v[i].ToString("0.######", inv);
        return "[" + string.Join(", ", parts) + "]";
    }

    /// <summary>
    /// Repo file: examples/teleop/realsense/so101_obs_cameras.yaml
    /// (Assets → app → unity_demo → … → repo root = five levels up from Assets).
    /// </summary>
    static string ResolveCalibYamlPath()
    {
        string assets = Application.dataPath;
        string repo = System.IO.Path.GetFullPath(
            System.IO.Path.Combine(assets, "..", "..", "..", "..", ".."));
        return System.IO.Path.Combine(
            repo, "examples", "teleop", "realsense", "so101_obs_cameras.yaml");
    }

    /// <summary>Re-pose observation cameras after Unity-side calib edits (same entry objects).</summary>
    public void RefreshObservationPosesFromEntries()
    {
        for (int i = 0; i < _sensorCameras.Count; i++)
        {
            SensorCameraInfo info = _sensorCameras[i];
            if (info?.cameraRoot == null || info.sensorEntry == null)
                continue;
            Sync owner = info.ownerSync != null ? info.ownerSync : Sync.DefaultSync;
            if (owner == null)
                continue;
            AttachCameraTransform(owner, info.cameraRoot, info.sensorEntry);
            if (info.camera != null && info.sensorEntry.fov > 1f && info.sensorEntry.fov < 170f)
                info.camera.fieldOfView = info.sensorEntry.fov;
            if (info.semanticCamera != null && info.sensorEntry.fov > 1f && info.sensorEntry.fov < 170f)
                info.semanticCamera.fieldOfView = info.sensorEntry.fov;
            if (info.depthBlit != null && info.sensorEntry.pos != null && info.sensorEntry.lookat != null)
                info.depthBlit.ConfigureVisualizationRange(info.sensorEntry.pos, info.sensorEntry.lookat);
        }
    }

    public static void NotifyPoseEdited(Sync sceneSync)
    {
        CameraSensorViewUi host = ResolveDisplayHost();
        if (host == null)
            return;
        // Do not overwrite host.sync — display host stays on Canvas; poses use each cam's ownerSync.
        host.RefreshObservationPosesFromEntries();
    }

    void OnDisable()
    {
        Sync.DefaultSyncChanged -= OnDefaultSyncChanged;
        ReleaseActiveDisplayOwnership(this);
        ClearSensorCameras();
    }

    void OnDefaultSyncChanged(Sync newDefault)
    {
        TryRefreshDisplay();
    }

    public bool HasAnyBoundSlot()
    {
        if (viewSlots == null || viewSlots.Length == 0)
            return false;
        for (int i = 0; i < viewSlots.Length; i++)
        {
            if (viewSlots[i] != null)
                return true;
        }
        return false;
    }

    public void ApplyCameraSensors(Sync.CameraSensorsMessage message)
    {
        ReceiveCameraSensors(message, sync != null ? sync : Sync.DefaultSync);
    }

    public void ApplyCameraSensors(Sync.CameraSensorsMessage message, Sync source)
    {
        ReceiveCameraSensors(message, source);
    }

    /// <summary>Refresh slots for the currently selected scene (call after clicking a scene).</summary>
    public void RefreshCameraViews()
    {
        TryRefreshDisplay();
    }

    void TryRefreshDisplay()
    {
        if (!IsDisplayHost())
            return;

        Sync active = Sync.DefaultSync;
        if (active == null || !bindToDefaultSync)
        {
            ClearSensorCameras();
            return;
        }

        if (!s_pendingBySync.TryGetValue(active, out Sync.CameraSensorsMessage message) ||
            message == null || message.sensors == null || message.sensors.Length == 0)
        {
            ClearSensorCameras();
            return;
        }

        ClaimActiveDisplayOwnership();
        ApplyCameraSensorsInternal(message, active);
    }

    static void ReleaseActiveDisplayOwnership(CameraSensorViewUi owner)
    {
        if (s_activeDisplayOwner == owner)
            s_activeDisplayOwner = null;
    }

    void ClaimActiveDisplayOwnership()
    {
        CameraSensorViewUi[] all = Object.FindObjectsOfType<CameraSensorViewUi>(true);
        for (int i = 0; i < all.Length; i++)
        {
            CameraSensorViewUi other = all[i];
            if (other == null || other == this) continue;
            other.ClearSensorCameras();
        }
        s_activeDisplayOwner = this;
    }

    void ApplyCameraSensorsInternal(Sync.CameraSensorsMessage message, Sync source)
    {
        if (source == null)
            return;

        ClearSensorCameras();

        bool useTemplateList = cameraItemTemplate != null;
        bool useBoundSlots = !useTemplateList && HasAnyBoundSlot();
        if (useBoundSlots)
            ClearAllSlots();
        else if (!useTemplateList && enableFallbackOverlay)
            EnsureFallbackCanvas();

        int sensorIndex = 0;
        int spawnedRows = 0;
        for (int i = 0; i < message.sensors.Length; i++)
        {
            var s = message.sensors[i];
            if (s.pos == null || s.pos.Length < 3 || s.lookat == null || s.lookat.Length < 3)
                continue;

            CameraItemView.Kind[] kinds = ResolveOutputKinds(s);
            bool wantRgb = ContainsKind(kinds, CameraItemView.Kind.Rgb);
            bool wantDepth = ContainsKind(kinds, CameraItemView.Kind.Depth);
            bool wantSegment = ContainsKind(kinds, CameraItemView.Kind.Segment);
            // tactile stays on TactileSensorViewUi for now; ignore if listed in outputs.

            int resW = (s.res != null && s.res.Length >= 2) ? Mathf.Max(64, s.res[0]) : 320;
            int resH = (s.res != null && s.res.Length >= 2) ? Mathf.Max(64, s.res[1]) : 240;
            float fov = s.fov > 0 ? s.fov : 60f;

            GameObject camRoot = new GameObject($"UnisisSensorCamera_{s.handle_id ?? i.ToString()}");
            Transform sensorParent = source.GetOrCreateUnisisSceneRoot() != null
                ? source.GetOrCreateUnisisSceneRoot().transform
                : transform;
            camRoot.transform.SetParent(sensorParent, false);
            Camera cam = camRoot.AddComponent<Camera>();
            EnsurePipelineCameraData(cam);
            cam.fieldOfView = fov;
            // Wrist cams sit ~cm from jaws/die; 1cm near clips the grasp. Keep tiny.
            const float sensorNear = 0.0001f;
            bool wristLike = s.kind == "entity_sensor";
            cam.nearClipPlane = sensorNear;
            cam.farClipPlane = wristLike ? 3f : CameraSensorDepthBlit.DepthVisFarMaxMeters;
            cam.depth = 1;
            cam.clearFlags = CameraClearFlags.Skybox;
            cam.backgroundColor = Color.black;
            cam.cullingMask = BuildSensorCullingMask(excludeCullingLayer, source);
            cam.forceIntoRenderTexture = true;
            cam.allowMSAA = false;
            cam.allowHDR = true;
            // Classic frustum only — copying the view cam's physical lens overrides near/FOV.
            cam.usePhysicalProperties = false;
            // HDRP planar probes keep one realtime texture: auto-render batches all
            // sensor cams onto the first camera's capture. Render() each ourselves.
            cam.enabled = false;
            ConfigureHdrpSensorCamera(cam, FindViewCamera(), fov);
            cam.nearClipPlane = sensorNear;
            cam.usePhysicalProperties = false;
            cam.fieldOfView = fov;

            RenderTexture rtRgb = null;
            if (wantRgb || wantDepth)
            {
                rtRgb = new RenderTexture(resW, resH, 24, RenderTextureFormat.DefaultHDR);
                rtRgb.name = $"UnisisSensorRGB_{i}";
                rtRgb.antiAliasing = 1;
                cam.targetTexture = rtRgb;
            }

            RenderTexture rtDepth = null;
            CameraSensorDepthBlit depthBlit = null;
            if (wantDepth)
            {
                rtDepth = new RenderTexture(resW, resH, 0, RenderTextureFormat.ARGB32);
                rtDepth.name = $"UnisisSensorDepth_{i}";
                depthBlit = camRoot.AddComponent<CameraSensorDepthBlit>();
                depthBlit.depthDisplayTexture = rtDepth;
                depthBlit.sceneSync = source;
                depthBlit.excludeSubtree = camRoot.transform;
                depthBlit.ConfigureVisualizationRange(s.pos, s.lookat);
            }

            RenderTexture rtSemantic = null;
            Camera semCam = null;
            CameraSensorSemanticRender semanticRender = null;
            if (wantSegment)
            {
                rtSemantic = new RenderTexture(resW, resH, 24, RenderTextureFormat.ARGB32);
                rtSemantic.name = $"UnisisSensorSemantic_{i}";
                GameObject semRoot = new GameObject("Semantic");
                semRoot.transform.SetParent(camRoot.transform, false);
                semCam = semRoot.AddComponent<Camera>();
                EnsurePipelineCameraData(semCam);
                semCam.fieldOfView = fov;
                semCam.nearClipPlane = cam.nearClipPlane;
                semCam.farClipPlane = cam.farClipPlane;
                semCam.depth = cam.depth + 0.001f;
                semCam.clearFlags = CameraClearFlags.SolidColor;
                semCam.backgroundColor = Color.black;
                semCam.cullingMask = cam.cullingMask;
                semCam.targetTexture = rtSemantic;
                semCam.enabled = false;
                semanticRender = semRoot.AddComponent<CameraSensorSemanticRender>();
                semanticRender.sceneSync = source;
                semanticRender.excludeSubtree = camRoot.transform;
            }

            RawImage rgbImage = null;
            RawImage depthImage = null;
            RawImage semanticImage = null;
            bool ownsRgb = false;
            bool ownsDepth = false;
            bool ownsSemantic = false;

            if (useTemplateList)
            {
                string camLabel = string.IsNullOrEmpty(s.handle_id)
                    ? $"Camera {sensorIndex + 1}"
                    : s.handle_id;
                for (int k = 0; k < kinds.Length; k++)
                {
                    CameraItemView.Kind kind = kinds[k];
                    if (kind == CameraItemView.Kind.Tactile)
                        continue;
                    CameraItemView item = SpawnCameraItem(kind, camLabel);
                    if (item == null)
                        continue;
                    Texture tex = null;
                    if (kind == CameraItemView.Kind.Rgb)
                    {
                        tex = rtRgb;
                        rgbImage = item.VideoImage;
                        if (enableCalibPhotoOverlay)
                            CameraCalibPhotoOverlay.AttachIfMapped(
                                rgbImage, sensorIndex, 1f);
                    }
                    else if (kind == CameraItemView.Kind.Depth)
                    {
                        tex = rtDepth;
                        depthImage = item.VideoImage;
                    }
                    else if (kind == CameraItemView.Kind.Segment)
                    {
                        tex = rtSemantic;
                        semanticImage = item.VideoImage;
                    }
                    item.SetTexture(tex);
                    spawnedRows++;
                }
            }
            else
            {
                int rgbSlot = sensorIndex * SlotsPerSensor;
                int depthSlot = rgbSlot + 1;
                int semanticSlot = rgbSlot + 2;
                if (wantRgb)
                    rgbImage = AcquireRawImage(rgbSlot, useBoundSlots);
                if (wantDepth)
                    depthImage = AcquireRawImage(depthSlot, useBoundSlots);
                if (wantSegment)
                    semanticImage = AcquireRawImage(semanticSlot, useBoundSlots);
                ownsRgb = rgbImage != null && !IsBoundSlot(rgbImage);
                ownsDepth = depthImage != null && !IsBoundSlot(depthImage);
                ownsSemantic = semanticImage != null && !IsBoundSlot(semanticImage);
                if (rgbImage != null)
                {
                    rgbImage.texture = rtRgb;
                    rgbImage.enabled = true;
                    if (enableCalibPhotoOverlay)
                        CameraCalibPhotoOverlay.AttachIfMapped(
                            rgbImage, sensorIndex, 1f);
                }
                if (depthImage != null)
                {
                    depthImage.texture = rtDepth;
                    depthImage.enabled = true;
                }
                if (semanticImage != null)
                {
                    semanticImage.texture = rtSemantic;
                    semanticImage.enabled = true;
                }
            }

            AttachCameraTransform(source, camRoot, s);
            CameraSensorMarker.EnsureInScene(source, s);

            _sensorCameras.Add(new SensorCameraInfo
            {
                handleId = s.handle_id,
                ownerSync = source,
                sensorEntry = s,
                camera = cam,
                rgbTexture = rtRgb,
                depthTexture = rtDepth,
                semanticTexture = rtSemantic,
                semanticCamera = semCam,
                rgbRawImage = rgbImage,
                depthRawImage = depthImage,
                semanticRawImage = semanticImage,
                ownsRgbRawImage = ownsRgb,
                ownsDepthRawImage = ownsDepth,
                ownsSemanticRawImage = ownsSemantic,
                cameraRoot = camRoot,
                depthBlit = depthBlit,
                semanticRender = semanticRender,
            });

            if (!string.IsNullOrEmpty(s.handle_id))
            {
                if (rtRgb != null)
                    _renderTexturesByHandleId[s.handle_id] = rtRgb;
                if (rtDepth != null)
                    _renderTexturesByHandleId[s.handle_id + ":depth"] = rtDepth;
                if (rtSemantic != null)
                    _renderTexturesByHandleId[s.handle_id + ":semantic"] = rtSemantic;
            }

            sensorIndex++;
        }

        if (useBoundSlots)
            ApplyUsedCount(sensorIndex * SlotsPerSensor);

        if (_runtimeCodeHost)
        {
            _appliedDockPx = Vector2.zero;
            RelayoutRuntimeItems(force: true);
        }

        if (showDebugLog)
        {
            string target = useTemplateList
                ? "dynamic CameraItem list"
                : (useBoundSlots ? "designer view slots" : "fallback overlay");
            Debug.Log(
                $"[CameraSensorViewUi] {_sensorCameras.Count} sensor(s), rows={spawnedRows} -> {target}");
        }
    }

    static CameraItemView.Kind[] ResolveOutputKinds(Sync.CameraSensorEntry s)
    {
        if (s == null || s.outputs == null || s.outputs.Length == 0)
            return DefaultOutputs;

        var list = new List<CameraItemView.Kind>(s.outputs.Length);
        for (int i = 0; i < s.outputs.Length; i++)
        {
            string raw = s.outputs[i];
            if (string.IsNullOrWhiteSpace(raw))
                continue;
            switch (raw.Trim().ToLowerInvariant())
            {
                case "rgb":
                case "color":
                    list.Add(CameraItemView.Kind.Rgb);
                    break;
                case "depth":
                    list.Add(CameraItemView.Kind.Depth);
                    break;
                case "segment":
                case "semantic":
                case "seg":
                    list.Add(CameraItemView.Kind.Segment);
                    break;
                case "tactile":
                case "force":
                    list.Add(CameraItemView.Kind.Tactile);
                    break;
            }
        }
        return list.Count > 0 ? list.ToArray() : DefaultOutputs;
    }

    static bool ContainsKind(CameraItemView.Kind[] kinds, CameraItemView.Kind want)
    {
        if (kinds == null)
            return false;
        for (int i = 0; i < kinds.Length; i++)
        {
            if (kinds[i] == want)
                return true;
        }
        return false;
    }

    static string KindTitle(CameraItemView.Kind kind)
    {
        switch (kind)
        {
            case CameraItemView.Kind.Depth: return "深度视觉";
            case CameraItemView.Kind.Segment: return "语义分割";
            case CameraItemView.Kind.Tactile: return "力觉反馈";
            default: return "RGB视觉";
        }
    }

    CameraItemView SpawnCameraItem(CameraItemView.Kind kind, string cameraLabel)
    {
        if (cameraItemTemplate == null)
            return null;
        Transform parent = _itemContent != null
            ? _itemContent
            : cameraItemTemplate.transform.parent;
        CameraItemView item = Instantiate(cameraItemTemplate, parent);
        item.gameObject.SetActive(true);
        item.gameObject.name = $"CameraItem_{cameraLabel}_{kind}";
        item.Configure(kind, KindTitle(kind), cameraLabel);
        _spawnedItems.Add(item);
        return item;
    }

    void ClearSpawnedCameraItems()
    {
        for (int i = 0; i < _spawnedItems.Count; i++)
        {
            if (_spawnedItems[i] != null)
                Destroy(_spawnedItems[i].gameObject);
        }
        _spawnedItems.Clear();
    }

    void AttachCameraTransform(Sync sceneSync, GameObject camRoot, Sync.CameraSensorEntry s)
    {
        if (sceneSync == null || s == null || camRoot == null)
            return;

        CameraSensorMarker calib = CameraSensorMarker.FindForEntry(sceneSync, s);
        if (calib != null && (calib.SuppressAutoPose || calib.CalibEditActive))
        {
            Transform parent = calib.transform.parent;
            if (parent != null)
            {
                camRoot.transform.SetParent(parent, false);
                camRoot.transform.localPosition = calib.transform.localPosition;
                camRoot.transform.localRotation = calib.transform.localRotation;
                return;
            }
        }

        bool entitySensor = s.kind == "entity_sensor" && s.entity_idx >= 0;

        // Entity cameras: link-local (unchanged — this path is what other backends already rely on).
        if (entitySensor)
        {
            Vector3 posG = new Vector3(s.pos[0], s.pos[1], s.pos[2]);
            Vector3 lookG = new Vector3(s.lookat[0], s.lookat[1], s.lookat[2]);
            Vector3 dirG = lookG - posG;
            if (dirG.sqrMagnitude < 1e-8f)
                dirG = new Vector3(0f, -1f, 0f);
            else
                dirG.Normalize();

            Vector3 pos = GenesisLinkLocalToUnity(posG);
            Vector3 forward = GenesisLinkLocalToUnity(dirG);

            GameObject linkGo = null;
            // Prefer name over idx — USD/Genesis link_idx_local mismatch mounts on wrong link.
            if (!string.IsNullOrEmpty(s.link_name))
                linkGo = sceneSync.GetLinkGameObjectByName(s.entity_idx, s.link_name);
            if (linkGo == null && s.link_idx_local >= 0)
                linkGo = sceneSync.GetLinkGameObject(s.entity_idx, s.link_idx_local);

            if (linkGo != null)
            {
                camRoot.transform.SetParent(linkGo.transform, false);
                camRoot.transform.localPosition = pos;
                if (s.unity_euler != null && s.unity_euler.Length >= 3)
                {
                    camRoot.transform.localRotation = Quaternion.Euler(
                        s.unity_euler[0], s.unity_euler[1], s.unity_euler[2]);
                }
                else
                {
                    Vector3 upHint;
                    if (s.up != null && s.up.Length >= 3)
                        upHint = GenesisLinkLocalToUnity(new Vector3(s.up[0], s.up[1], s.up[2]));
                    else
                        upHint = GenesisLinkLocalToUnity(new Vector3(0f, 0f, 1f));
                    upHint = Vector3.ProjectOnPlane(upHint, forward);
                    if (upHint.sqrMagnitude < 1e-6f)
                        upHint = GenesisLinkLocalToUnity(new Vector3(0f, 1f, 0f));
                    upHint = Vector3.ProjectOnPlane(upHint, forward);
                    if (upHint.sqrMagnitude < 1e-6f)
                        upHint = Vector3.Cross(forward, Vector3.right);
                    camRoot.transform.localRotation = Quaternion.LookRotation(forward, upHint.normalized);
                }
                return;
            }

            if (showDebugLog)
            {
                Debug.LogWarning(
                    $"[CameraSensorViewUi] No link for entity {s.entity_idx} " +
                    $"(idx={s.link_idx_local}, name={s.link_name ?? ""}); camera uses world pose (likely wrong).");
            }

            ApplySceneCameraPose(sceneSync, camRoot, s.pos, s.lookat, s.up, s.unity_euler);
            return;
        }

        // Scene cameras: same Genesis→Unity local frame as Sync.PoseSmoothing (parent = UnisisScene).
        ApplySceneCameraPose(sceneSync, camRoot, s.pos, s.lookat, s.up, s.unity_euler);
    }

    static void ApplySceneCameraPose(
        Sync sceneSync, GameObject camRoot, float[] posG, float[] lookG,
        float[] upG = null, float[] unityEuler = null)
    {
        if (sceneSync == null || camRoot == null || posG == null || lookG == null)
            return;

        Transform unisisScene = sceneSync.GetOrCreateUnisisSceneRoot() != null
            ? sceneSync.GetOrCreateUnisisSceneRoot().transform
            : sceneSync.GetEntityGameObject(0)?.transform?.parent;
        if (unisisScene == null)
            return;

        Vector3 localPos = UnisisCoordinates.GenesisToUnityPosition(posG[0], posG[1], posG[2]);
        Vector3 localLook = UnisisCoordinates.GenesisToUnityPosition(lookG[0], lookG[1], lookG[2]);
        Vector3 localForward = localLook - localPos;
        if (localForward.sqrMagnitude < 1e-6f)
            localForward = Vector3.forward;
        else
            localForward.Normalize();

        camRoot.transform.SetParent(unisisScene, false);
        camRoot.transform.localPosition = localPos;

        if (unityEuler != null && unityEuler.Length >= 3)
        {
            camRoot.transform.localRotation = Quaternion.Euler(
                unityEuler[0], unityEuler[1], unityEuler[2]);
            return;
        }

        Vector3 upHint;
        if (upG != null && upG.Length >= 3)
            upHint = UnisisCoordinates.GenesisToUnityDirection(new Vector3(upG[0], upG[1], upG[2]));
        else
            upHint = Vector3.up;
        upHint = Vector3.ProjectOnPlane(upHint, localForward);
        if (upHint.sqrMagnitude < 1e-6f)
            upHint = Vector3.ProjectOnPlane(Vector3.forward, localForward);
        if (upHint.sqrMagnitude < 1e-6f)
            upHint = Vector3.Cross(localForward, Vector3.right);
        camRoot.transform.localRotation = Quaternion.LookRotation(localForward, upHint.normalized);
    }

    /// <summary>RGB render target (Python frame requests use this handle_id).</summary>
    public RenderTexture GetRenderTexture(string handleId)
    {
        if (s_activeDisplayOwner != this)
            return null;
        if (string.IsNullOrEmpty(handleId))
            return null;
        return _renderTexturesByHandleId.TryGetValue(handleId, out RenderTexture rt) ? rt : null;
    }

    public RenderTexture GetDepthRenderTexture(string handleId)
    {
        if (s_activeDisplayOwner != this)
            return null;
        if (string.IsNullOrEmpty(handleId))
            return null;
        return _renderTexturesByHandleId.TryGetValue(handleId + ":depth", out RenderTexture rt) ? rt : null;
    }

    public RenderTexture GetSemanticRenderTexture(string handleId)
    {
        if (s_activeDisplayOwner != this)
            return null;
        if (string.IsNullOrEmpty(handleId))
            return null;
        return _renderTexturesByHandleId.TryGetValue(handleId + ":semantic", out RenderTexture rt) ? rt : null;
    }

    void ResolveSyncReference()
    {
        if (sync != null)
            return;
        sync = GetComponent<Sync>();
        if (sync == null)
            sync = GetComponentInParent<Sync>();
    }

    void ClearSensorCameras()
    {
        ClearSpawnedCameraItems();
        foreach (var info in _sensorCameras)
        {
            // Disable first so a released RT cannot leave an enabled camera painting
            // fullscreen black into the Game view for a frame.
            if (info.camera != null)
            {
                info.camera.enabled = false;
                info.camera.targetTexture = null;
            }
            if (info.semanticCamera != null)
            {
                info.semanticCamera.enabled = false;
                info.semanticCamera.targetTexture = null;
            }
            if (info.rgbRawImage != null && info.ownsRgbRawImage && info.rgbRawImage.gameObject != null)
                Destroy(info.rgbRawImage.gameObject);
            else if (info.rgbRawImage != null)
                info.rgbRawImage.texture = null;
            if (info.depthRawImage != null && info.ownsDepthRawImage && info.depthRawImage.gameObject != null)
                Destroy(info.depthRawImage.gameObject);
            else if (info.depthRawImage != null)
                info.depthRawImage.texture = null;
            if (info.semanticRawImage != null && info.ownsSemanticRawImage && info.semanticRawImage.gameObject != null)
                Destroy(info.semanticRawImage.gameObject);
            else if (info.semanticRawImage != null)
                info.semanticRawImage.texture = null;
            if (info.cameraRoot != null)
                Destroy(info.cameraRoot);
            if (info.rgbTexture != null)
            {
                info.rgbTexture.Release();
                UnityEngine.Object.Destroy(info.rgbTexture);
            }
            if (info.depthTexture != null)
            {
                info.depthTexture.Release();
                UnityEngine.Object.Destroy(info.depthTexture);
            }
            if (info.semanticTexture != null)
            {
                info.semanticTexture.Release();
                UnityEngine.Object.Destroy(info.semanticTexture);
            }
        }
        _sensorCameras.Clear();
        _renderTexturesByHandleId.Clear();
        ClearAllSlots();
        DestroyFallbackCanvas();
        CameraCalibPhotoOverlay.ReleaseCachedTextures();
    }

    void DestroyFallbackCanvas()
    {
        if (_fallbackCanvas == null)
            return;
        Destroy(_fallbackCanvas.gameObject);
        _fallbackCanvas = null;
    }

    public bool TryGetSlot(int index, out RawImage rawImage)
    {
        rawImage = null;
        if (viewSlots == null || index < 0 || index >= viewSlots.Length)
            return false;
        rawImage = viewSlots[index];
        return rawImage != null;
    }

    bool IsBoundSlot(RawImage rawImage)
    {
        if (rawImage == null || viewSlots == null)
            return false;
        for (int i = 0; i < viewSlots.Length; i++)
        {
            if (viewSlots[i] == rawImage)
                return true;
        }
        return false;
    }

    public void ClearAllSlots()
    {
        if (viewSlots == null)
            return;
        for (int i = 0; i < viewSlots.Length; i++)
            ClearSlot(i);
    }

    void ClearSlot(int index)
    {
        if (!TryGetSlot(index, out RawImage img))
            return;
        img.texture = null;
        if (disableUnusedSlots)
            img.enabled = false;
    }

    public void ApplyUsedCount(int usedSlotCount)
    {
        if (viewSlots == null)
            return;
        for (int i = 0; i < viewSlots.Length; i++)
        {
            if (i >= usedSlotCount)
                ClearSlot(i);
        }
    }

    RawImage AcquireRawImage(int index, bool useBoundSlots)
    {
        if (useBoundSlots)
            return TryGetSlot(index, out RawImage bound) ? bound : null;
        if (!enableFallbackOverlay)
            return null;
        return CreateFallbackRawImage(index);
    }

    /// <summary>
    /// Sensor cams are spawned at runtime with HDRP defaults (volume mask = Default only,
    /// LDR ARGB32, TAA). That makes PiP lighting/planar look rotated vs the main view and
    /// clips highlights. Copy the view camera's HDRP data and keep the sensor FOV.
    /// </summary>
    static void ConfigureHdrpSensorCamera(Camera sensor, Camera viewCam, float fov)
    {
        if (sensor == null || GraphicsSettings.currentRenderPipeline == null)
            return;
        string rpName = GraphicsSettings.currentRenderPipeline.GetType().Name;
        if (rpName.IndexOf("HighDefinition", System.StringComparison.Ordinal) < 0
            && rpName.IndexOf("HDRenderPipeline", System.StringComparison.Ordinal) < 0)
            return;

        System.Type hdType = System.Type.GetType(
            "UnityEngine.Rendering.HighDefinition.HDAdditionalCameraData, Unity.RenderPipelines.HighDefinition.Runtime");
        if (hdType == null)
            return;
        Component dst = sensor.GetComponent(hdType);
        if (dst == null)
            dst = sensor.gameObject.AddComponent(hdType);
        if (dst == null)
            return;

        if (viewCam != null)
        {
            Component src = viewCam.GetComponent(hdType);
            System.Reflection.MethodInfo copyTo = hdType.GetMethod("CopyTo");
            if (src != null && copyTo != null)
                copyTo.Invoke(src, new object[] { dst });

            // Exposure only — do not copy physical lens (that fights nearClip / FOV).
            try
            {
                sensor.iso = viewCam.iso;
                sensor.aperture = viewCam.aperture;
                sensor.shutterSpeed = viewCam.shutterSpeed;
            }
            catch
            {
            }
        }

        sensor.usePhysicalProperties = false;
        sensor.fieldOfView = fov;
        hdType.GetField("volumeLayerMask")?.SetValue(dst, (LayerMask)(-1));
        hdType.GetField("probeLayerMask")?.SetValue(dst, (LayerMask)(-1));
        System.Type aaType = hdType.GetNestedType("AntialiasingMode");
        if (aaType != null)
            hdType.GetField("antialiasing")?.SetValue(dst, System.Enum.ToObject(aaType, 0));
        hdType.GetField("dithering")?.SetValue(dst, true);
        hdType.GetField("stopNaNs")?.SetValue(dst, true);
        DisableHdrpScreenSpaceLighting(dst, hdType);
    }

    static void DisableHdrpScreenSpaceLighting(Component hdData, System.Type hdType)
    {
        if (hdData == null || hdType == null)
            return;
        try
        {
        hdType.GetField("customRenderingSettings")?.SetValue(hdData, true);
        System.Reflection.FieldInfo fsField = hdType.GetField(
            "m_RenderingPathCustomFrameSettings",
            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic);
        if (fsField == null)
            return;
        object fs = fsField.GetValue(hdData);
        if (fs == null)
            return;
        System.Reflection.MethodInfo setEnabled = fs.GetType().GetMethod("SetEnabled");
        if (setEnabled == null)
            return;
        System.Type fieldEnum = setEnabled.GetParameters()[0].ParameterType;
        // SSR=23, ScreenSpaceShadows=34, ContactShadows=21, SSGI=95 — low-res PiP
        // reconstructs these from the wrong view and looks like lighting rotated ~90°.
        int[] off = { 23, 34, 21, 95 };
        for (int i = 0; i < off.Length; i++)
        {
            object boxed = fs;
            setEnabled.Invoke(boxed, new object[] { System.Enum.ToObject(fieldEnum, off[i]), false });
            fs = boxed;
        }
        fsField.SetValue(hdData, fs);

        System.Reflection.FieldInfo maskField = hdType.GetField("renderingPathCustomFrameSettingsOverrideMask");
        if (maskField == null)
            return;
        object maskObj = maskField.GetValue(hdData);
        if (maskObj == null)
            return;
        System.Reflection.FieldInfo bits = maskObj.GetType().GetField("mask");
        if (bits == null)
            return;
        object bitArray = bits.GetValue(maskObj);
        if (bitArray == null)
            return;
        var indexer = bitArray.GetType().GetProperty("Item");
        if (indexer == null)
            return;
        for (int i = 0; i < off.Length; i++)
            indexer.SetValue(bitArray, true, new object[] { off[i] });
        bits.SetValue(maskObj, bitArray);
        maskField.SetValue(hdData, maskObj);
        }
        catch
        {
        }
    }

    static void EnsurePipelineCameraData(Camera camera)
    {
        if (camera == null || GraphicsSettings.currentRenderPipeline == null)
            return;

        System.Reflection.MethodInfo mi = typeof(Sync).GetMethod(
            "EnsureRenderPipelineCameraData",
            System.Reflection.BindingFlags.Static
                | System.Reflection.BindingFlags.Public
                | System.Reflection.BindingFlags.NonPublic);
        if (mi != null)
        {
            mi.Invoke(null, new object[] { camera });
            return;
        }

        string rpName = GraphicsSettings.currentRenderPipeline.GetType().Name;
        if (rpName.IndexOf("HighDefinition", System.StringComparison.Ordinal) >= 0
            || rpName.IndexOf("HDRenderPipeline", System.StringComparison.Ordinal) >= 0)
        {
            System.Type hdType = System.Type.GetType(
                "UnityEngine.Rendering.HighDefinition.HDAdditionalCameraData, Unity.RenderPipelines.HighDefinition.Runtime");
            if (hdType != null && camera.GetComponent(hdType) == null)
                camera.gameObject.AddComponent(hdType);
            return;
        }

        if (rpName.IndexOf("Universal", System.StringComparison.Ordinal) < 0)
            return;
        System.Type urpType = System.Type.GetType(
            "UnityEngine.Rendering.Universal.UniversalAdditionalCameraData, Unity.RenderPipelines.Universal.Runtime");
        if (urpType == null || camera.GetComponent(urpType) != null)
            return;
        camera.gameObject.AddComponent(urpType);
    }

    void EnsureFallbackCanvas()
    {
        if (_fallbackCanvas != null)
            return;

        GameObject canvasObj = new GameObject("CameraSensorFallbackCanvas");
        canvasObj.transform.SetParent(transform, false);
        _fallbackCanvas = canvasObj.AddComponent<Canvas>();
        _fallbackCanvas.renderMode = RenderMode.ScreenSpaceOverlay;
        _fallbackCanvas.sortingOrder = 60;
        CanvasScaler scaler = canvasObj.AddComponent<CanvasScaler>();
        scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
        scaler.referenceResolution = new Vector2(1920, 1080);
        scaler.matchWidthOrHeight = 0.5f;
        canvasObj.AddComponent<GraphicRaycaster>();
    }

    RawImage CreateFallbackRawImage(int index)
    {
        EnsureFallbackCanvas();
        GameObject rawImageObj = new GameObject($"CameraSensorFallback_{index}");
        rawImageObj.transform.SetParent(_fallbackCanvas.transform, false);
        RawImage rawImage = rawImageObj.AddComponent<RawImage>();
        rawImage.color = Color.white;
        RectTransform rect = rawImageObj.GetComponent<RectTransform>();
        rect.anchorMin = new Vector2(0, 1);
        rect.anchorMax = new Vector2(0, 1);
        rect.pivot = new Vector2(0, 1);
        rect.sizeDelta = fallbackViewSize;
        float yOffset = fallbackViewOffset.y - (index * (fallbackViewSize.y + fallbackViewSpacing));
        rect.anchoredPosition = new Vector2(fallbackViewOffset.x, yOffset);
        return rawImage;
    }

    /// <summary>Genesis world position → Unity world (x, y, z)_G → (x, z, -y)_U.</summary>
    static Vector3 GenesisToUnityPosition(float x, float y, float z)
    {
        return new Vector3(x, z, -y);
    }

    /// <summary>Genesis link-local vector → Unity link-local (same axis remap as mesh geoms).</summary>
    static Vector3 GenesisLinkLocalToUnity(Vector3 genesisLocal)
    {
        return new Vector3(genesisLocal.x, genesisLocal.z, -genesisLocal.y);
    }
}

/// <summary>
/// Runtime PiP card: width fills the right column; height is 4:3 video plus title band.
/// </summary>
sealed class RuntimePipCardLayout : MonoBehaviour
{
    const float Pad = 6f;
    const float TitleH = 20f;
    const float SubH = 16f;
    const float Gap = 3f;
    public const float VideoAspectHOverW = 0.75f;
    public static bool SuppressChildLayout;

    RectTransform _rt;

    public static float HeightForWidth(float width)
    {
        float videoW = Mathf.Max(8f, width - Pad * 2f);
        return Pad + TitleH + Gap + SubH + Gap + videoW * VideoAspectHOverW + Pad;
    }

    void OnEnable()
    {
        _rt = transform as RectTransform;
        ApplyChildren();
    }

    void OnRectTransformDimensionsChange()
    {
        if (SuppressChildLayout)
            return;
        ApplyChildren();
    }

    public void ApplyChildren()
    {
        if (_rt == null)
            _rt = transform as RectTransform;
        if (_rt == null)
            return;
        float w = _rt.rect.width;
        if (w < 8f)
            return;
        float videoH = Mathf.Max(8f, w - Pad * 2f) * VideoAspectHOverW;

        ApplyBand(_rt.Find("Title"), 8f, -Pad, TitleH, 15);
        ApplyBand(_rt.Find("SubTitle"), 8f, -(Pad + TitleH + Gap), SubH, 12);

        Transform video = _rt.Find("VideoImage");
        if (video is RectTransform videoRt)
        {
            videoRt.anchorMin = new Vector2(0f, 0f);
            videoRt.anchorMax = new Vector2(1f, 0f);
            videoRt.pivot = new Vector2(0.5f, 0f);
            videoRt.anchoredPosition = new Vector2(0f, Pad);
            videoRt.sizeDelta = new Vector2(-(Pad * 2f), videoH);
        }
    }

    static void ApplyBand(Transform t, float x, float y, float height, int fontSize)
    {
        if (!(t is RectTransform rt))
            return;
        rt.anchoredPosition = new Vector2(x, y);
        rt.sizeDelta = new Vector2(-(x + 8f), height);
        Text text = t.GetComponent<Text>();
        if (text != null)
            text.fontSize = fontSize;
    }
}

/// <summary>
/// Added at runtime by <see cref="CameraSensorViewUi"/> on each sensor camera. Do not attach manually.
/// </summary>
[RequireComponent(typeof(Camera))]
public class CameraSensorDepthBlit : MonoBehaviour
{
    public const float DepthVisFarMaxMeters = 15f;
    public const float DefaultVisNearMeters = 0.05f;
    public const float DefaultVisFarMeters = 3f;

    public RenderTexture depthDisplayTexture;
    public Sync sceneSync;
    public Transform excludeSubtree;

    static Shader s_visualizeShader;
    static Shader s_replacementShader;
    Material _visualizeMaterial;
    Material _replacementMaterial;
    Camera _camera;
    bool _urp;
    bool _renderingDepthPass;
    bool _pendingBlit;
    float _visNearMeters = DefaultVisNearMeters;
    float _visFarMeters = DefaultVisFarMeters;

    readonly List<(int entityIdx, Renderer renderer)> _depthRenderers = new List<(int, Renderer)>();
    readonly List<DepthMatSwap> _depthSwaps = new List<DepthMatSwap>();

    struct DepthMatSwap
    {
        public Renderer renderer;
        public Material[] original;
    }

    public void ConfigureVisualizationRange(float[] pos, float[] lookat)
    {
        _visNearMeters = DefaultVisNearMeters;
        _visFarMeters = DefaultVisFarMeters;

        if (pos == null || pos.Length < 3 || lookat == null || lookat.Length < 3)
            return;

        Vector3 p = new Vector3(pos[0], pos[1], pos[2]);
        Vector3 l = new Vector3(lookat[0], lookat[1], lookat[2]);
        float lookDist = Vector3.Distance(p, l);
        if (lookDist > 1e-4f)
            _visFarMeters = Mathf.Clamp(Mathf.Max(lookDist * 2.5f, 0.6f), 0.6f, 8f);
    }

    void OnEnable()
    {
        _camera = GetComponent<Camera>();
        _urp = GraphicsSettings.currentRenderPipeline != null;
        EnsureShaders();
        EnsureReplacementMaterial();
        if (s_visualizeShader != null)
            _visualizeMaterial = new Material(s_visualizeShader);

        if (_camera != null)
        {
            _camera.depthTextureMode = DepthTextureMode.Depth;
            EnsureUrpDepthTexture(_camera);
        }

        if (_urp)
            RenderPipelineManager.endCameraRendering += OnEndCameraRendering;
    }

    static void EnsureShaders()
    {
        if (s_visualizeShader == null)
        {
            s_visualizeShader = Shader.Find("Unisis/DepthVisualize");
            if (s_visualizeShader == null)
            {
                Debug.LogWarning(
                    "[CameraSensorDepthBlit] Missing Unisis/DepthVisualize shader.");
            }
        }
        if (s_replacementShader == null)
            s_replacementShader = Shader.Find("Unisis/DepthReplacement");
    }

    void EnsureReplacementMaterial()
    {
        if (_replacementMaterial == null && s_replacementShader != null)
            _replacementMaterial = new Material(s_replacementShader) { hideFlags = HideFlags.HideAndDontSave };
    }

    void OnDisable()
    {
        if (_urp)
            RenderPipelineManager.endCameraRendering -= OnEndCameraRendering;
        RestoreDepthMaterials();
        if (_visualizeMaterial != null)
        {
            Destroy(_visualizeMaterial);
            _visualizeMaterial = null;
        }
        if (_replacementMaterial != null)
        {
            Destroy(_replacementMaterial);
            _replacementMaterial = null;
        }
    }

    void OnPostRender()
    {
        if (_urp)
            return;
        BlitDepth();
    }

    void OnEndCameraRendering(ScriptableRenderContext context, Camera camera)
    {
        if (!_urp || camera != _camera || _renderingDepthPass)
            return;
        // Never blit / Camera.Render here — URP is still iterating the camera stack.
        _pendingBlit = true;
    }

    void LateUpdate()
    {
        if (!_pendingBlit || _camera == null || !isActiveAndEnabled)
            return;
        _pendingBlit = false;
        BlitDepth();
    }

    void BlitDepth()
    {
        if (_camera == null || depthDisplayTexture == null)
            return;

        // URP depth textures are often flat/invalid; material-swap eye-depth pass is reliable.
        if (_urp && TryReplacementDepthPass())
            return;
        if (TryBlitFromDepthTexture())
            return;
        if (!_urp && TryReplacementDepthPass())
            return;

        ClearDepthDisplayBlack();
    }

    bool TryBlitFromDepthTexture()
    {
        if (_visualizeMaterial == null)
            return false;

        ApplyVisualizationUniforms(_visualizeMaterial);

        RenderTexture rgb = _camera.targetTexture;
        if (TryBlitDepthSource(Shader.GetGlobalTexture("_CameraDepthTexture"), rgb))
            return true;
        if (TryBlitDepthSource(Shader.GetGlobalTexture("_CameraDepthAttachment"), rgb))
            return true;
        if (rgb != null && rgb.depth > 0)
        {
            var depthId = new RenderTargetIdentifier(rgb, 0, CubemapFace.Unknown, -1);
            return TryBlitDepthSource(depthId, rgb);
        }
        return false;
    }

    bool TryBlitDepthSource(Texture depthSource, RenderTexture rgb)
    {
        if (depthSource == null || _visualizeMaterial == null)
            return false;
        if (rgb != null && !DepthSourceMatchesTarget(depthSource, rgb))
            return false;

        _visualizeMaterial.EnableKeyword("BLIT_SOURCE");
        Graphics.Blit(depthSource, depthDisplayTexture, _visualizeMaterial);
        _visualizeMaterial.DisableKeyword("BLIT_SOURCE");
        return true;
    }

    bool TryBlitDepthSource(RenderTargetIdentifier depthSource, RenderTexture rgb)
    {
        if (_visualizeMaterial == null || rgb == null || depthDisplayTexture == null)
            return false;

        _visualizeMaterial.EnableKeyword("BLIT_SOURCE");
        var cmd = new CommandBuffer { name = "UnisisSensorDepthBlit" };
        cmd.Blit(depthSource, depthDisplayTexture, _visualizeMaterial, 0);
        Graphics.ExecuteCommandBuffer(cmd);
        cmd.Release();
        _visualizeMaterial.DisableKeyword("BLIT_SOURCE");
        return true;
    }

    static bool DepthSourceMatchesTarget(Texture depthSource, RenderTexture rgb)
    {
        if (depthSource == null || rgb == null)
            return false;
        return depthSource.width == rgb.width && depthSource.height == rgb.height;
    }

    bool TryReplacementDepthPass()
    {
        if (s_replacementShader == null || depthDisplayTexture == null || _camera == null)
            return false;

        _renderingDepthPass = true;
        try
        {
            ApplyVisualizationUniformsGlobal();

            RenderTexture prevTarget = _camera.targetTexture;
            CameraClearFlags prevClear = _camera.clearFlags;
            Color prevBg = _camera.backgroundColor;
            bool prevEnabled = _camera.enabled;

            _camera.targetTexture = depthDisplayTexture;
            _camera.clearFlags = CameraClearFlags.SolidColor;
            _camera.backgroundColor = Color.black;

            bool drew = false;
            if (_urp && sceneSync != null)
                drew = TryMaterialSwapDepthRender();
            if (!drew)
            {
                _camera.SetReplacementShader(s_replacementShader, string.Empty);
                _camera.Render();
                _camera.ResetReplacementShader();
                drew = true;
            }

            _camera.targetTexture = prevTarget;
            _camera.clearFlags = prevClear;
            _camera.backgroundColor = prevBg;
            _camera.enabled = prevEnabled;
            return drew;
        }
        finally
        {
            _renderingDepthPass = false;
        }
    }

    bool TryMaterialSwapDepthRender()
    {
        if (_replacementMaterial == null || sceneSync == null || _camera == null)
            return false;

        sceneSync.CollectEntityRenderersForSemantic(_depthRenderers, excludeSubtree);
        if (_depthRenderers.Count == 0)
            return false;

        ApplyVisualizationUniforms(_replacementMaterial);
        RestoreDepthMaterials();
        for (int i = 0; i < _depthRenderers.Count; i++)
        {
            Renderer r = _depthRenderers[i].renderer;
            if (r == null)
                continue;

            Material[] original = r.sharedMaterials;
            if (original == null || original.Length == 0)
                continue;

            var replacement = new Material[original.Length];
            for (int m = 0; m < replacement.Length; m++)
                replacement[m] = _replacementMaterial;

            _depthSwaps.Add(new DepthMatSwap { renderer = r, original = original });
            r.sharedMaterials = replacement;
        }

        if (_depthSwaps.Count == 0)
            return false;

        _camera.enabled = true;
        _camera.Render();
        RestoreDepthMaterials();
        _depthRenderers.Clear();
        return true;
    }

    void RestoreDepthMaterials()
    {
        for (int i = 0; i < _depthSwaps.Count; i++)
        {
            Renderer r = _depthSwaps[i].renderer;
            if (r != null && _depthSwaps[i].original != null)
                r.sharedMaterials = _depthSwaps[i].original;
        }
        _depthSwaps.Clear();
    }

    void ApplyVisualizationUniformsGlobal()
    {
        float nearVis = _visNearMeters;
        float farVis = Mathf.Max(_visFarMeters, nearVis + 0.05f);
        Shader.SetGlobalFloat("_VisNear", nearVis);
        Shader.SetGlobalFloat("_VisFar", farVis);
    }

    void ApplyVisualizationUniforms(Material material)
    {
        float nearVis = _visNearMeters;
        float farVis = Mathf.Max(_visFarMeters, nearVis + 0.05f);
        float clipNear = Mathf.Max(_camera.nearClipPlane, 0.0001f);
        float clipFar = Mathf.Max(_camera.farClipPlane, clipNear + 0.05f);
        material.SetFloat("_ClipNear", clipNear);
        material.SetFloat("_ClipFar", clipFar);
        material.SetFloat("_VisNear", nearVis);
        material.SetFloat("_VisFar", farVis);
        ApplyVisualizationUniformsGlobal();
    }

    void ClearDepthDisplayBlack()
    {
        if (_visualizeMaterial == null)
            return;
        _visualizeMaterial.DisableKeyword("BLIT_SOURCE");
        Graphics.Blit(Texture2D.blackTexture, depthDisplayTexture, _visualizeMaterial);
    }

    static void EnsureUrpDepthTexture(Camera camera)
    {
        if (camera == null || GraphicsSettings.currentRenderPipeline == null)
            return;

        const string urpTypeName =
            "UnityEngine.Rendering.Universal.UniversalAdditionalCameraData, Unity.RenderPipelines.Universal.Runtime";
        System.Type urpType = System.Type.GetType(urpTypeName);
        if (urpType == null)
            return;

        Component data = camera.GetComponent(urpType);
        if (data == null)
            data = camera.gameObject.AddComponent(urpType);

        var requiresDepth = urpType.GetProperty("requiresDepthTexture");
        if (requiresDepth != null && requiresDepth.CanWrite)
            requiresDepth.SetValue(data, true);

        var depthOption = urpType.GetProperty("requiresDepthOption");
        if (depthOption != null && depthOption.CanWrite)
        {
            System.Type optionType = depthOption.PropertyType;
            if (optionType.IsEnum)
            {
                try
                {
                    object on = System.Enum.Parse(optionType, "On");
                    depthOption.SetValue(data, on);
                }
                catch
                {
                    // Ignore if enum name differs across URP versions.
                }
            }
        }
    }
}

/// <summary>
/// SAM-style semantic view: swap mesh materials to flat unlit colors, then Camera.Render (works in URP).
/// </summary>
[RequireComponent(typeof(Camera))]
public class CameraSensorSemanticRender : MonoBehaviour
{
    public Sync sceneSync;
    public Transform excludeSubtree;

    static Shader s_builtInShader;
    static Shader s_urpShader;
    static bool s_loggedMissingShader;
    static bool s_loggedEmptyRenderers;
    static bool s_loggedDrawOk;

    static readonly Dictionary<int, Material> s_materialByRendererId = new Dictionary<int, Material>();

    readonly List<(int entityIdx, Renderer renderer)> _renderers = new List<(int, Renderer)>();
    readonly List<MatSwap> _swaps = new List<MatSwap>();

    struct MatSwap
    {
        public Renderer renderer;
        public Material[] original;
    }

    Camera _camera;
    bool _urp;

    void OnEnable()
    {
        _camera = GetComponent<Camera>();
        _urp = GraphicsSettings.currentRenderPipeline != null;
    }

    void OnDisable()
    {
        RestoreMaterials();
    }

    void LateUpdate()
    {
        DrawSemanticView();
    }

    void DrawSemanticView()
    {
        if (sceneSync == null || _camera == null)
            return;

        if (Sync.DefaultSync != null && Sync.DefaultSync != sceneSync)
            return;

        RenderTexture rt = _camera.targetTexture;
        if (rt == null || !rt.IsCreated())
            return;

        Shader shader = ResolveSemanticShader(_urp);
        if (shader == null)
        {
            if (!s_loggedMissingShader)
            {
                Debug.LogWarning(
                    "[CameraSensorSemanticRender] Missing Unisis/SemanticFlatURP (or URP Unlit). Semantic view disabled.");
                s_loggedMissingShader = true;
            }
            return;
        }

        sceneSync.CollectEntityRenderersForSemantic(_renderers, excludeSubtree);
        if (_renderers.Count == 0)
        {
            if (!s_loggedEmptyRenderers)
            {
                Debug.LogWarning("[CameraSensorSemanticRender] No scene renderers collected for semantic view.");
                s_loggedEmptyRenderers = true;
            }
            return;
        }

        ApplyMaterialSwaps(shader, _urp);
        int swapCount = _swaps.Count;
        bool wasEnabled = _camera.enabled;
        _camera.enabled = true;
        _camera.Render();
        _camera.enabled = wasEnabled;
        RestoreMaterials();
        _renderers.Clear();

        if (!s_loggedDrawOk)
        {
            Debug.Log(
                $"[CameraSensorSemanticRender] Semantic pass OK: {swapCount} renderer(s), urp={_urp}.");
            s_loggedDrawOk = true;
        }
    }

    void ApplyMaterialSwaps(Shader shader, bool urp)
    {
        RestoreMaterials();
        for (int i = 0; i < _renderers.Count; i++)
        {
            Renderer r = _renderers[i].renderer;
            if (r == null)
                continue;

            Material[] original = r.sharedMaterials;
            if (original == null || original.Length == 0)
                continue;

            Material semantic = GetOrCreateSemanticMaterial(_renderers[i].entityIdx, r, shader, urp);
            if (semantic == null)
                continue;

            var replacement = new Material[original.Length];
            for (int m = 0; m < replacement.Length; m++)
                replacement[m] = semantic;

            _swaps.Add(new MatSwap { renderer = r, original = original });
            r.sharedMaterials = replacement;
        }
    }

    void RestoreMaterials()
    {
        for (int i = 0; i < _swaps.Count; i++)
        {
            Renderer r = _swaps[i].renderer;
            if (r != null && _swaps[i].original != null)
                r.sharedMaterials = _swaps[i].original;
        }
        _swaps.Clear();
    }

    static Shader ResolveSemanticShader(bool urp)
    {
        if (urp)
        {
            if (s_urpShader != null)
                return s_urpShader;
            s_urpShader = Shader.Find("Unisis/SemanticFlatURP");
            if (s_urpShader == null)
                s_urpShader = Shader.Find("Universal Render Pipeline/Unlit");
            if (s_urpShader == null)
                s_urpShader = Shader.Find("Unlit/Color");
            return s_urpShader;
        }

        if (s_builtInShader != null)
            return s_builtInShader;
        s_builtInShader = Shader.Find("Unisis/SemanticFlat");
        if (s_builtInShader == null)
            s_builtInShader = Shader.Find("Unlit/Color");
        return s_builtInShader;
    }

    public static void ClearSemanticMaterialCache()
    {
        foreach (var kv in s_materialByRendererId)
        {
            if (kv.Value != null)
                UnityEngine.Object.DestroyImmediate(kv.Value);
        }
        s_materialByRendererId.Clear();
    }

    Material GetOrCreateSemanticMaterial(int entityIdx, Renderer r, Shader shader, bool urp)
    {
        int key = r.GetInstanceID();
        if (s_materialByRendererId.TryGetValue(key, out Material cached) && cached != null)
            return cached;

        Color color = SemanticColorForRenderer(entityIdx, r);
        var mat = new Material(shader) { hideFlags = HideFlags.HideAndDontSave };
        if (mat.HasProperty("_BaseColor"))
            mat.SetColor("_BaseColor", color);
        if (mat.HasProperty("_Color"))
            mat.SetColor("_Color", color);

        s_materialByRendererId[key] = mat;
        return mat;
    }

    static Color SemanticColorForRenderer(int entityIdx, Renderer r)
    {
        int rid = r != null ? r.GetInstanceID() : 0;
        float h = Mathf.Repeat((rid * 0.0137f) + (entityIdx + 1) * 0.6180339887f, 1f);
        return Color.HSVToRGB(h, 0.92f, 0.96f);
    }
}
