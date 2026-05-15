using System.Collections.Generic;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.UI;

/// <summary>
/// Off-screen RT preview: two RGB axis rings only (no mesh sphere, no direction lines).
/// Thin slider track with a very small handle.
/// </summary>
public sealed class PiPLightDirectionGizmo : MonoBehaviour
{
    const int kGizmoLayer = 30;
    static readonly Vector3 kFar = new Vector3(100000f, 100000f, 100000f);

    Light _targetLight;
    Camera _gizmoCamera;
    RenderTexture _renderTexture;
    RawImage _rawImage;
    RectTransform _panelRt;

    Transform _rigRoot;
    float _ringRadius = 0.62f;

    Slider _sunSlider;
    Slider _ambientSlider;
    const float MaxSunIntensity = 3.5f;
    /// <summary>Max ambient RGB contribution when slider is at white (scaled from black).</summary>
    const float MaxAmbientRgb = 0.55f;

    enum DragMode { None, RingX, RingY }
    DragMode _dragMode = DragMode.None;
    Vector3 _lastPlanePoint;

    readonly Dictionary<Camera, int> _savedCullingMasks = new Dictionary<Camera, int>();
    bool _excludeApplied;

    public RectTransform PanelRect => _panelRt;
    public bool IsVisible => _panelRt != null && _panelRt.gameObject.activeSelf;

    public static PiPLightDirectionGizmo Create(Canvas parent, Light directional, Vector2 panelPixelSize)
    {
        var root = new GameObject("PiP_LightGizmoRoot", typeof(RectTransform));
        root.transform.SetParent(parent.transform, false);
        var p = root.AddComponent<PiPLightDirectionGizmo>();
        p._targetLight = directional;
        p._panelRt = root.GetComponent<RectTransform>();
        p._panelRt.anchorMin = new Vector2(0f, 0f);
        p._panelRt.anchorMax = new Vector2(0f, 0f);
        p._panelRt.pivot = new Vector2(1f, 1f);
        p._panelRt.sizeDelta = panelPixelSize;

        var frame = root.AddComponent<Image>();
        frame.color = new Color(0f, 0f, 0f, 0.45f);
        frame.raycastTarget = false;

        float sliderBlock = 92f;
        float padSide = 6f;
        float topPad = 6f;
        float rowH = 30f;
        float bottomPad = 8f;
        Font uiFont = GetBuiltinUiFont();

        float innerWidth = Mathf.Max(panelPixelSize.x - 2f * padSide, 64f);
        float availAboveSliders = Mathf.Max(0f, panelPixelSize.y - sliderBlock - topPad - bottomPad);
        float squareViewport = Mathf.Min(innerWidth, Mathf.Max(72f, availAboveSliders));

        var viewportWrap = new GameObject("LightGizmoViewport", typeof(RectTransform));
        viewportWrap.transform.SetParent(root.transform, false);
        var vwRt = viewportWrap.GetComponent<RectTransform>();
        vwRt.anchorMin = new Vector2(0.5f, 1f);
        vwRt.anchorMax = new Vector2(0.5f, 1f);
        vwRt.pivot = new Vector2(0.5f, 1f);
        vwRt.sizeDelta = new Vector2(squareViewport, squareViewport);
        vwRt.anchoredPosition = new Vector2(0f, -topPad);

        var rawGo = new GameObject("LightGizmoRT");
        rawGo.transform.SetParent(viewportWrap.transform, false);
        var rawRt = rawGo.AddComponent<RectTransform>();
        rawRt.anchorMin = Vector2.zero;
        rawRt.anchorMax = Vector2.one;
        rawRt.offsetMin = Vector2.zero;
        rawRt.offsetMax = Vector2.zero;
        p._rawImage = rawGo.AddComponent<RawImage>();
        p._rawImage.color = Color.white;
        p._rawImage.raycastTarget = true;
        var forwarder = rawGo.AddComponent<PiPGizmoRawReceiver>();
        forwarder.controller = p;

        float y0 = bottomPad + rowH + 6f;
        p._sunSlider = CreateLabeledWideSliderRow(
            root.transform, padSide, y0, rowH, uiFont, "Light brightness", trackHeight: 3f);
        p._sunSlider.onValueChanged.AddListener(p.ApplySunBrightness);

        p._ambientSlider = CreateLabeledWideSliderRow(
            root.transform, padSide, bottomPad, rowH, uiFont, "Ambient light", trackHeight: 3f);
        p._ambientSlider.onValueChanged.AddListener(p.ApplyAmbientBrightness);

        root.SetActive(false);
        return p;
    }

    static Slider CreateLabeledWideSliderRow(
        Transform parent,
        float padX,
        float anchoredYFromBottom,
        float rowHeight,
        Font font,
        string labelText,
        float trackHeight)
    {
        var row = new GameObject("SliderRow", typeof(RectTransform));
        row.transform.SetParent(parent, false);
        var rowRt = row.GetComponent<RectTransform>();
        rowRt.anchorMin = new Vector2(0f, 0f);
        rowRt.anchorMax = new Vector2(1f, 0f);
        rowRt.pivot = new Vector2(0.5f, 0f);
        rowRt.sizeDelta = new Vector2(-padX * 2f, rowHeight);
        rowRt.anchoredPosition = new Vector2(0f, anchoredYFromBottom);

        var lblGo = new GameObject("Label", typeof(RectTransform));
        lblGo.transform.SetParent(row.transform, false);
        var lblRt = lblGo.GetComponent<RectTransform>();
        lblRt.anchorMin = new Vector2(0f, 0f);
        lblRt.anchorMax = new Vector2(0f, 1f);
        lblRt.pivot = new Vector2(0f, 0.5f);
        lblRt.sizeDelta = new Vector2(104f, 0f);
        lblRt.anchoredPosition = Vector2.zero;

        Text txt = lblGo.AddComponent<Text>();
        txt.font = font;
        txt.text = labelText;
        txt.fontSize = 13;
        txt.color = new Color(0.9f, 0.9f, 0.9f, 1f);
        txt.alignment = TextAnchor.MiddleLeft;
        txt.horizontalOverflow = HorizontalWrapMode.Overflow;

        Slider sl = BuildRuntimeSlider(row.transform, trackHeight);
        RectTransform slRoot = sl.GetComponent<RectTransform>();
        slRoot.anchorMin = new Vector2(0f, 0f);
        slRoot.anchorMax = new Vector2(1f, 1f);
        slRoot.pivot = new Vector2(0.5f, 0.5f);
        slRoot.offsetMin = new Vector2(110f, 2f);
        slRoot.offsetMax = new Vector2(-6f, -2f);
        return sl;
    }

    /// <summary>Minimal slider: track + light-blue fill; handle height locked to strip (never full row).</summary>
    static Slider BuildRuntimeSlider(Transform parent, float trackHeight)
    {
        trackHeight = Mathf.Max(3f, trackHeight);
        float hPad = 8f;

        var root = new GameObject("Slider", typeof(RectTransform));
        root.transform.SetParent(parent, false);
        RectTransform rt = root.GetComponent<RectTransform>();

        GameObject bg = new GameObject("Background", typeof(RectTransform));
        bg.transform.SetParent(root.transform, false);
        RectTransform bgRt = bg.GetComponent<RectTransform>();
        bgRt.anchorMin = new Vector2(0f, 0.5f);
        bgRt.anchorMax = new Vector2(1f, 0.5f);
        bgRt.pivot = new Vector2(0.5f, 0.5f);
        bgRt.sizeDelta = new Vector2(0f, trackHeight);
        bgRt.anchoredPosition = Vector2.zero;
        bg.AddComponent<Image>().color = new Color(0.12f, 0.12f, 0.12f, 1f);

        GameObject fa = new GameObject("Fill Area", typeof(RectTransform));
        fa.transform.SetParent(root.transform, false);
        RectTransform faRt = fa.GetComponent<RectTransform>();
        faRt.anchorMin = new Vector2(0f, 0.5f);
        faRt.anchorMax = new Vector2(1f, 0.5f);
        faRt.pivot = new Vector2(0.5f, 0.5f);
        faRt.sizeDelta = new Vector2(-2f * hPad, Mathf.Max(2f, trackHeight - 1f));
        faRt.anchoredPosition = Vector2.zero;

        GameObject fi = new GameObject("Fill", typeof(RectTransform));
        fi.transform.SetParent(fa.transform, false);
        RectTransform fiRt = fi.GetComponent<RectTransform>();
        fiRt.anchorMin = new Vector2(0f, 0f);
        fiRt.anchorMax = new Vector2(0f, 1f);
        fiRt.pivot = new Vector2(0f, 0.5f);
        fiRt.sizeDelta = Vector2.zero;
        fiRt.anchoredPosition = Vector2.zero;
        Image fiImg = fi.AddComponent<Image>();
        fiImg.color = new Color(0.42f, 0.72f, 1f, 0.72f);
        fiImg.raycastTarget = false;

        GameObject ha = new GameObject("Handle Slide Area", typeof(RectTransform));
        ha.transform.SetParent(root.transform, false);
        RectTransform haRt = ha.GetComponent<RectTransform>();
        haRt.anchorMin = new Vector2(0f, 0.5f);
        haRt.anchorMax = new Vector2(1f, 0.5f);
        haRt.pivot = new Vector2(0.5f, 0.5f);
        haRt.sizeDelta = new Vector2(-2f * hPad, trackHeight);
        haRt.anchoredPosition = Vector2.zero;

        GameObject hd = new GameObject("Handle", typeof(RectTransform));
        hd.transform.SetParent(ha.transform, false);
        RectTransform hdRt = hd.GetComponent<RectTransform>();
        hdRt.anchorMin = new Vector2(0f, 0f);
        hdRt.anchorMax = new Vector2(0f, 1f);
        hdRt.pivot = new Vector2(0.5f, 0.5f);
        hdRt.sizeDelta = new Vector2(3f, 0f);
        hdRt.anchoredPosition = Vector2.zero;
        Image hdImg = hd.AddComponent<Image>();
        hdImg.color = new Color(0.98f, 0.98f, 0.98f, 1f);

        Slider s = root.AddComponent<Slider>();
        s.fillRect = fiRt;
        s.targetGraphic = hdImg;
        s.handleRect = hdRt;
        s.direction = Slider.Direction.LeftToRight;
        s.minValue = 0f;
        s.maxValue = 1f;
        s.wholeNumbers = false;
        s.navigation = new Navigation { mode = Navigation.Mode.None };
        s.transition = Selectable.Transition.None;
        return s;
    }

    static Font GetBuiltinUiFont()
    {
        Font f = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        if (f != null)
            return f;
        return Resources.GetBuiltinResource<Font>("Arial.ttf");
    }

    /// <summary>Minimal line material for offscreen LineRenderer (prefers Internal-Colored over broken URT combos).</summary>
    static Material NewGizmoLineMaterial(Color rgba)
    {
        Shader sh =
            Shader.Find("Hidden/Internal-Colored") ??
            Shader.Find("Unlit/Color") ??
            Shader.Find("Universal Render Pipeline/Unlit") ??
            Shader.Find("Sprites/Default");
        Material mat = new Material(sh)
        {
            hideFlags = HideFlags.HideAndDontSave,
            color = rgba
        };
        if (mat.HasProperty("_Color"))
            mat.SetColor("_Color", rgba);
        if (mat.HasProperty("_BaseColor"))
            mat.SetColor("_BaseColor", rgba);
        return mat;
    }

    static void SetupGizmoLineRenderer(LineRenderer lr, Color rgba, float widthWorld, bool closedLoop)
    {
        lr.useWorldSpace = false;
        lr.loop = closedLoop;
        lr.numCornerVertices = 0;
        lr.numCapVertices = 0;
        lr.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
        lr.receiveShadows = false;
        lr.textureMode = LineTextureMode.Stretch;
        lr.startWidth = lr.endWidth = widthWorld;
        lr.startColor = lr.endColor = rgba;
        lr.material = NewGizmoLineMaterial(rgba);
    }

    void Awake()
    {
        if (_rawImage == null)
            _rawImage = GetComponentInChildren<RawImage>();
    }

    void Start()
    {
        EnsureRigIfNeeded();
    }

    /// <summary>Legacy builds parented rigs/cams at scene root near <see cref="kFar"/> without destroying them → multiple rings stack.</summary>
    void DestroyStaleStandaloneGizmoObjectsNearFarForThisLayer()
    {
        float thresh = 900f * 900f;
        UnityEngine.SceneManagement.Scene scene = gameObject.scene;
        GameObject[] roots = scene.GetRootGameObjects();
        for (int i = 0; i < roots.Length; i++)
        {
            Transform tr = roots[i].transform;
            if (tr.parent != null)
                continue;
            if ((float)(tr.position - kFar).sqrMagnitude > thresh)
                continue;
            string n = roots[i].name;
            if (n.StartsWith("PiP_LightGizmoCamera") || n.StartsWith("LightDirGizmo"))
                Destroy(roots[i]);
        }
    }
    public void BindLight(Light directional)
    {
        _targetLight = directional;
        if (IsVisible)
            SyncSlidersFromLighting();
    }

    void ApplySunBrightness(float v)
    {
        if (_targetLight == null)
            return;
        _targetLight.intensity = Mathf.Lerp(0f, MaxSunIntensity, Mathf.Clamp01(v));
    }

    void ApplyAmbientBrightness(float v)
    {
        float t = Mathf.Clamp01(v);
        RenderSettings.ambientLight = Color.Lerp(Color.black, new Color(MaxAmbientRgb, MaxAmbientRgb, MaxAmbientRgb, 1f), t);
    }

    void SyncSlidersFromLighting()
    {
        if (_sunSlider != null && _targetLight != null)
            _sunSlider.SetValueWithoutNotify(Mathf.Clamp01(_targetLight.intensity / Mathf.Max(MaxSunIntensity, 0.0001f)));
        if (_ambientSlider != null)
        {
            float mx = Mathf.Max(RenderSettings.ambientLight.r, Mathf.Max(RenderSettings.ambientLight.g, RenderSettings.ambientLight.b));
            _ambientSlider.SetValueWithoutNotify(Mathf.Clamp01(mx / Mathf.Max(MaxAmbientRgb, 0.0001f)));
        }
    }

    public void SetVisible(bool visible)
    {
        EnsureRigIfNeeded();
        if (_panelRt != null)
            _panelRt.gameObject.SetActive(visible);
        if (!visible)
            _dragMode = DragMode.None;
        if (visible)
        {
            ApplyLayerExclusion();
            if (_gizmoCamera != null)
                _gizmoCamera.enabled = true;
            SyncSlidersFromLighting();
        }
    }

    void LateUpdate()
    {
        if (!IsVisible || _targetLight == null || _rigRoot == null)
            return;
        _rigRoot.rotation = _targetLight.transform.rotation;
    }

    void OnDisable()
    {
        RestoreLayerExclusion();
    }

    void OnDestroy()
    {
        RestoreLayerExclusion();
        if (_rigRoot != null)
        {
            Destroy(_rigRoot.gameObject);
            _rigRoot = null;
        }
        if (_gizmoCamera != null)
        {
            Destroy(_gizmoCamera.gameObject);
            _gizmoCamera = null;
        }
        if (_renderTexture != null)
        {
            _renderTexture.Release();
            Destroy(_renderTexture);
        }
    }

    void EnsureRigIfNeeded()
    {
        if (_rigRoot != null)
            return;

        DestroyStaleStandaloneGizmoObjectsNearFarForThisLayer();

        _rawImage = GetComponentInChildren<RawImage>(true);

        // --- Offscreen camera + RT only (no mesh / no sphere primitive) ---
        int rtSize = 256;
        _renderTexture = new RenderTexture(rtSize, rtSize, 16, RenderTextureFormat.ARGB32);
        _renderTexture.Create();

        _gizmoCamera = new GameObject("PiP_LightGizmoCamera").AddComponent<Camera>();
        _gizmoCamera.transform.SetParent(transform, true);
        // View from +Z toward origin (stand at x=0,y=0,z=1 in the gizmo’s Unity space).
        _gizmoCamera.transform.position = kFar + new Vector3(0f, 0f, 1f);
        _gizmoCamera.transform.LookAt(kFar);
        _gizmoCamera.orthographic = true;
        _gizmoCamera.orthographicSize = 1.05f;
        _gizmoCamera.nearClipPlane = 0.05f;
        _gizmoCamera.farClipPlane = 24f;
        _gizmoCamera.clearFlags = CameraClearFlags.SolidColor;
        _gizmoCamera.backgroundColor = new Color(0.06f, 0.06f, 0.07f, 1f);
        _gizmoCamera.cullingMask = 1 << kGizmoLayer;
        _gizmoCamera.targetTexture = _renderTexture;
        _gizmoCamera.depth = -50;
        _gizmoCamera.allowMSAA = false;
        _gizmoCamera.enabled = true;
        _gizmoCamera.gameObject.hideFlags = HideFlags.HideAndDontSave;
        var al = _gizmoCamera.GetComponent<AudioListener>();
        if (al != null)
            Destroy(al);

        // --- Rig: two axis circles (rotations around X and Y); ring in XY omitted as redundant for 2-DOF direction.
        var rig = new GameObject("LightDirGizmoRingsOnly");
        rig.transform.SetParent(transform, true);
        rig.transform.position = kFar;
        _rigRoot = rig.transform;
        rig.layer = kGizmoLayer;

        const int seg = 32;
        float wRing = 0.011f;
        float rr = _ringRadius;

        AppendAxisRing(rig.transform, "RingX", new Color(1f, 0.2f, 0.14f, 1f), rr, seg, wRing, t => new Vector3(0f, Mathf.Cos(t), Mathf.Sin(t)));
        AppendAxisRing(rig.transform, "RingY", new Color(0.12f, 1f, 0.18f, 1f), rr, seg, wRing, t => new Vector3(Mathf.Cos(t), 0f, Mathf.Sin(t)));

        if (_rawImage != null)
            _rawImage.texture = _renderTexture;

        ApplyLayerExclusion();
    }

    static void AppendAxisRing(Transform parent, string name, Color c, float radius, int segments, float width, System.Func<float, Vector3> dirOnUnitCircle)
    {
        GameObject go = new GameObject(name);
        go.transform.SetParent(parent, false);
        go.layer = kGizmoLayer;
        LineRenderer lr = go.AddComponent<LineRenderer>();
        lr.positionCount = segments + 1;
        SetupGizmoLineRenderer(lr, c, width, closedLoop: true);
        float step = Mathf.PI * 2f / segments;
        for (int i = 0; i <= segments; i++)
        {
            float t = i * step;
            lr.SetPosition(i, dirOnUnitCircle(t) * radius);
        }
    }

    static void SetLayerRecursively(GameObject go, int layer)
    {
        go.layer = layer;
        foreach (Transform c in go.transform)
            SetLayerRecursively(c.gameObject, layer);
    }

    void ApplyLayerExclusion()
    {
        if (_excludeApplied || _gizmoCamera == null)
            return;
        int mask = ~(1 << kGizmoLayer);
        foreach (Camera cam in Camera.allCameras)
        {
            if (cam == null || cam == _gizmoCamera)
                continue;
            if (!_savedCullingMasks.ContainsKey(cam))
                _savedCullingMasks[cam] = cam.cullingMask;
            cam.cullingMask &= mask;
        }
        _excludeApplied = true;
    }

    void RestoreLayerExclusion()
    {
        if (!_excludeApplied)
            return;
        foreach (var kv in _savedCullingMasks)
        {
            if (kv.Key != null)
                kv.Key.cullingMask = kv.Value;
        }
        _savedCullingMasks.Clear();
        _excludeApplied = false;
    }

    public bool ScreenPointToRay(Vector2 screenPixels, out Ray worldRay)
    {
        worldRay = default;
        if (_gizmoCamera == null || _rawImage == null)
            return false;
        RectTransform rt = _rawImage.rectTransform;
        if (!RectTransformUtility.ScreenPointToLocalPointInRectangle(rt, screenPixels, null, out Vector2 local))
            return false;
        Rect r = rt.rect;
        float nx = Mathf.InverseLerp(r.xMin, r.xMax, local.x);
        float ny = Mathf.InverseLerp(r.yMin, r.yMax, local.y);
        if (nx < 0f || nx > 1f || ny < 0f || ny > 1f)
            return false;
        worldRay = _gizmoCamera.ViewportPointToRay(new Vector3(nx, ny, 0f));
        return true;
    }

    Vector3 AxisWorld(DragMode m)
    {
        Transform t = _targetLight.transform;
        switch (m)
        {
            case DragMode.RingX: return t.right;
            case DragMode.RingY: return t.up;
            default: return t.right;
        }
    }

    bool TryPlaneHit(Ray ray, DragMode mode, out Vector3 hit)
    {
        hit = default;
        Vector3 n = AxisWorld(mode);
        Vector3 p0 = _rigRoot.position;
        var plane = new Plane(n, p0);
        if (!plane.Raycast(ray, out float dist))
            return false;
        hit = ray.GetPoint(dist);
        return true;
    }

    bool TryPickAxis(Ray ray, out DragMode mode, out Vector3 planeHit)
    {
        mode = DragMode.None;
        planeHit = default;
        float best = float.MaxValue;
        DragMode bestM = DragMode.None;
        Vector3 bestPt = default;

        foreach (DragMode candidate in new[] { DragMode.RingX, DragMode.RingY })
        {
            if (!TryPlaneHit(ray, candidate, out Vector3 hitPt))
                continue;
            Vector3 axis = AxisWorld(candidate);
            Vector3 center = _rigRoot.position;
            Vector3 v = Vector3.ProjectOnPlane(hitPt - center, axis);
            float d = Mathf.Abs(v.magnitude - _ringRadius);
            if (d < best && d < 0.2f)
            {
                best = d;
                bestM = candidate;
                bestPt = hitPt;
            }
        }

        mode = bestM;
        planeHit = bestPt;
        return bestM != DragMode.None;
    }

    public void OnPointerDown(PointerEventData eventData)
    {
        if (_targetLight == null || !ScreenPointToRay(eventData.position, out Ray ray))
            return;
        if (!TryPickAxis(ray, out DragMode mode, out Vector3 planeHit))
            return;
        _dragMode = mode;
        _lastPlanePoint = planeHit;
    }

    public void OnDrag(PointerEventData eventData)
    {
        if (_dragMode == DragMode.None || _targetLight == null)
            return;
        if (!ScreenPointToRay(eventData.position, out Ray ray))
            return;
        if (!TryPlaneHit(ray, _dragMode, out Vector3 hit))
            return;

        Vector3 axisWorld = AxisWorld(_dragMode);
        Vector3 center = _rigRoot.position;
        Vector3 axisN = axisWorld.normalized;
        Vector3 v0 = Vector3.ProjectOnPlane(_lastPlanePoint - center, axisN);
        Vector3 v1 = Vector3.ProjectOnPlane(hit - center, axisN);
        const float eps = 1e-6f;
        if (v0.sqrMagnitude < eps || v1.sqrMagnitude < eps)
        {
            _lastPlanePoint = hit;
            return;
        }

        Vector3 prev = v0.normalized;
        Vector3 curr = v1.normalized;
        float sinA = Vector3.Dot(axisN, Vector3.Cross(prev, curr));
        float cosA = Mathf.Clamp(Vector3.Dot(prev, curr), -1f, 1f);
        float deltaDeg = Mathf.Atan2(sinA, cosA) * Mathf.Rad2Deg;

        if (!float.IsFinite(deltaDeg))
        {
            _lastPlanePoint = hit;
            return;
        }

        _targetLight.transform.Rotate(axisN, deltaDeg, Space.World);
        _lastPlanePoint = hit;
    }

    public void OnPointerUp(PointerEventData eventData)
    {
        _dragMode = DragMode.None;
    }
}

/// <summary>Forwards pointer events from RawImage to the controller on the parent panel root.</summary>
sealed class PiPGizmoRawReceiver : MonoBehaviour, IPointerDownHandler, IPointerUpHandler, IDragHandler
{
    public PiPLightDirectionGizmo controller;

    public void OnPointerDown(PointerEventData eventData) => controller?.OnPointerDown(eventData);

    public void OnDrag(PointerEventData eventData) => controller?.OnDrag(eventData);

    public void OnPointerUp(PointerEventData eventData) => controller?.OnPointerUp(eventData);
}
