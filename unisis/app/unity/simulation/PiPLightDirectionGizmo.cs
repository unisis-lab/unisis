using System.Collections.Generic;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.UI;

/// <summary>
/// Off-screen RT preview: shaded sphere + RGB axis cylinders; arcball drag rotates the directional light.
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
    float _sphereRadius = 0.34f;

    Slider _sunSlider;
    Slider _ambientSlider;
    const float MaxSunIntensity = 3.5f;
    /// <summary>Max ambient RGB contribution when slider is at white (scaled from black).</summary>
    const float MaxAmbientRgb = 0.55f;

    bool _dragging;
    Quaternion _dragStartLightRotation;
    Vector3 _dragStartTrackballCam;

    readonly Dictionary<Camera, int> _savedCullingMasks = new Dictionary<Camera, int>();
    bool _excludeApplied;
    float _uiScale = 1f;
    readonly List<Material> _ownedMaterials = new List<Material>();

    public RectTransform PanelRect => _panelRt;
    public bool IsVisible => _panelRt != null && _panelRt.gameObject.activeSelf;

    public static PiPLightDirectionGizmo Create(Canvas parent, Light directional, Vector2 panelPixelSize)
    {
        const float kRefWidth = 220f;
        float uiScale = panelPixelSize.x / kRefWidth;

        var root = new GameObject("PiP_LightGizmoRoot", typeof(RectTransform));
        root.transform.SetParent(parent.transform, false);
        var p = root.AddComponent<PiPLightDirectionGizmo>();
        p._uiScale = uiScale;
        p._panelRt = root.GetComponent<RectTransform>();
        p._panelRt.anchorMin = new Vector2(0f, 0f);
        p._panelRt.anchorMax = new Vector2(0f, 0f);
        p._panelRt.pivot = new Vector2(1f, 1f);
        p._panelRt.sizeDelta = panelPixelSize;

        var frame = root.AddComponent<Image>();
        frame.color = new Color(0f, 0f, 0f, 0.45f);
        frame.raycastTarget = false;

        float sliderBlock = 92f * uiScale;
        float padSide = 6f * uiScale;
        float topPad = 6f * uiScale;
        float rowH = 30f * uiScale;
        float bottomPad = 8f * uiScale;
        Font uiFont = GetBuiltinUiFont();

        float innerWidth = Mathf.Max(panelPixelSize.x - 2f * padSide, 64f * uiScale);
        float availAboveSliders = Mathf.Max(0f, panelPixelSize.y - sliderBlock - topPad - bottomPad);
        float squareViewport = Mathf.Min(innerWidth, Mathf.Max(72f * uiScale, availAboveSliders));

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

        float y0 = bottomPad + rowH + 6f * uiScale;
        p._sunSlider = CreateLabeledWideSliderRow(
            root.transform, padSide, y0, rowH, uiFont, "Light brightness", 3f * uiScale, uiScale);
        p._sunSlider.onValueChanged.AddListener(p.ApplySunBrightness);

        p._ambientSlider = CreateLabeledWideSliderRow(
            root.transform, padSide, bottomPad, rowH, uiFont, "Ambient light", 3f * uiScale, uiScale);
        p._ambientSlider.onValueChanged.AddListener(p.ApplyAmbientBrightness);

        CreatePanelCloseButton(
            root.transform,
            () => p.SetVisible(false),
            22f * uiScale,
            topPad,
            padSide);

        p.BindLight(directional);

        root.SetActive(false);
        return p;
    }

    /// <summary>Small × button anchored to the panel's top-right corner.</summary>
    public static Button CreatePanelCloseButton(
        Transform parent,
        UnityEngine.Events.UnityAction onClose,
        float sizePixels,
        float insetFromTop,
        float insetFromRight)
    {
        var go = new GameObject("Close", typeof(RectTransform));
        go.transform.SetParent(parent, false);
        var rt = go.GetComponent<RectTransform>();
        rt.anchorMin = rt.anchorMax = new Vector2(1f, 1f);
        rt.pivot = new Vector2(1f, 1f);
        rt.sizeDelta = new Vector2(sizePixels, sizePixels);
        rt.anchoredPosition = new Vector2(-insetFromRight, -insetFromTop);

        var img = go.AddComponent<Image>();
        img.color = new Color(0.15f, 0.15f, 0.15f, 0.85f);

        var btn = go.AddComponent<Button>();
        btn.targetGraphic = img;
        btn.onClick.AddListener(onClose);

        var lblGo = new GameObject("Label", typeof(RectTransform));
        lblGo.transform.SetParent(go.transform, false);
        var lblRt = lblGo.GetComponent<RectTransform>();
        lblRt.anchorMin = Vector2.zero;
        lblRt.anchorMax = Vector2.one;
        lblRt.offsetMin = Vector2.zero;
        lblRt.offsetMax = Vector2.zero;

        Text txt = lblGo.AddComponent<Text>();
        txt.font = GetBuiltinUiFont();
        txt.text = "\u00d7";
        txt.fontSize = Mathf.Max(12, Mathf.RoundToInt(sizePixels * 0.72f));
        txt.alignment = TextAnchor.MiddleCenter;
        txt.color = new Color(0.95f, 0.95f, 0.95f, 1f);
        txt.raycastTarget = false;

        return btn;
    }

    static Slider CreateLabeledWideSliderRow(
        Transform parent,
        float padX,
        float anchoredYFromBottom,
        float rowHeight,
        Font font,
        string labelText,
        float trackHeight,
        float uiScale)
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
        lblRt.sizeDelta = new Vector2(104f * uiScale, 0f);
        lblRt.anchoredPosition = Vector2.zero;

        Text txt = lblGo.AddComponent<Text>();
        txt.font = font;
        txt.text = labelText;
        txt.fontSize = Mathf.Max(12, Mathf.RoundToInt(13f * uiScale));
        txt.color = new Color(0.9f, 0.9f, 0.9f, 1f);
        txt.alignment = TextAnchor.MiddleLeft;
        txt.horizontalOverflow = HorizontalWrapMode.Overflow;

        Slider sl = BuildRuntimeSlider(row.transform, trackHeight, uiScale);
        RectTransform slRoot = sl.GetComponent<RectTransform>();
        slRoot.anchorMin = new Vector2(0f, 0f);
        slRoot.anchorMax = new Vector2(1f, 1f);
        slRoot.pivot = new Vector2(0.5f, 0.5f);
        slRoot.offsetMin = new Vector2(110f * uiScale, 2f * uiScale);
        slRoot.offsetMax = new Vector2(-6f * uiScale, -2f * uiScale);
        return sl;
    }

    /// <summary>Minimal slider: track + light-blue fill; handle height locked to strip (never full row).</summary>
    static Slider BuildRuntimeSlider(Transform parent, float trackHeight, float uiScale)
    {
        trackHeight = Mathf.Max(3f, trackHeight);
        float hPad = 8f * uiScale;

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
        hdRt.sizeDelta = new Vector2(3f * uiScale, 0f);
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
        _targetLight = directional != null ? directional : ResolveSceneSunLight();
        if (_targetLight != null && _targetLight.type == LightType.Directional && RenderSettings.sun == null)
            RenderSettings.sun = _targetLight;
        if (IsVisible)
            SyncSlidersFromLighting();
    }

    /// <summary>Scene sun for lighting: RenderSettings.sun, then named Directional, skipping PiP/preview lights.</summary>
    public static Light ResolveSceneSunLight()
    {
        Light sun = RenderSettings.sun;
        if (sun != null && sun.type == LightType.Directional && !IsAuxiliaryDirectionalLight(sun))
            return sun;

        Light[] all = Object.FindObjectsOfType<Light>(true);
        Light fallback = null;
        for (int i = 0; i < all.Length; i++)
        {
            Light l = all[i];
            if (l == null || l.type != LightType.Directional || !l.gameObject.activeInHierarchy)
                continue;
            if (IsAuxiliaryDirectionalLight(l))
                continue;

            string n = l.gameObject.name;
            if (n.IndexOf("Sun", System.StringComparison.OrdinalIgnoreCase) >= 0)
                return l;
            if (n.IndexOf("Directional", System.StringComparison.OrdinalIgnoreCase) >= 0)
                return l;
            if (fallback == null)
                fallback = l;
        }

        return fallback;
    }

    static bool IsAuxiliaryDirectionalLight(Light l)
    {
        if (l.gameObject.layer == kGizmoLayer)
            return true;

        string n = l.gameObject.name;
        if (n.StartsWith("PiP_") ||
            n.IndexOf("Preview", System.StringComparison.OrdinalIgnoreCase) >= 0 ||
            n.IndexOf("PictureInPicture", System.StringComparison.OrdinalIgnoreCase) >= 0 ||
            n.IndexOf("KeyLight", System.StringComparison.OrdinalIgnoreCase) >= 0 ||
            n.IndexOf("FillLight", System.StringComparison.OrdinalIgnoreCase) >= 0)
            return true;

        if (l.GetComponentInParent<RuntimeMaterialPalette>(true) != null)
            return true;

        return false;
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
        if (visible && (_targetLight == null || !_targetLight.isActiveAndEnabled))
            BindLight(ResolveSceneSunLight());

        if (_panelRt != null)
            _panelRt.gameObject.SetActive(visible);
        if (!visible)
            _dragging = false;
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
        if (!IsVisible || _targetLight == null || _rigRoot == null || _dragging)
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
            _gizmoCamera = null;
        }
        else if (_gizmoCamera != null)
        {
            Destroy(_gizmoCamera.gameObject);
            _gizmoCamera = null;
        }
        if (_renderTexture != null)
        {
            _renderTexture.Release();
            Destroy(_renderTexture);
        }

        for (int i = 0; i < _ownedMaterials.Count; i++)
        {
            if (_ownedMaterials[i] != null)
                Destroy(_ownedMaterials[i]);
        }

        _ownedMaterials.Clear();
    }

    void EnsureRigIfNeeded()
    {
        if (_rigRoot != null)
            return;

        DestroyStaleStandaloneGizmoObjectsNearFarForThisLayer();

        _rawImage = GetComponentInChildren<RawImage>(true);

        var rig = new GameObject("LightDirGizmoRig");
        rig.transform.SetParent(transform, true);
        rig.transform.position = kFar;
        _rigRoot = rig.transform;
        rig.layer = kGizmoLayer;

        BuildSphereAndAxisCylinders(_rigRoot);

        int rtSize = Mathf.Clamp(Mathf.RoundToInt(256f * _uiScale), 256, 512);
        _renderTexture = new RenderTexture(rtSize, rtSize, 24, RenderTextureFormat.ARGB32);
        _renderTexture.antiAliasing = 4;
        _renderTexture.Create();

        _gizmoCamera = new GameObject("PiP_LightGizmoCamera").AddComponent<Camera>();
        _gizmoCamera.transform.SetParent(transform, true);
        Vector3 camPos = kFar + new Vector3(0.55f, 0.42f, 1.85f);
        _gizmoCamera.transform.position = camPos;
        _gizmoCamera.transform.LookAt(kFar, Vector3.up);
        _gizmoCamera.orthographic = false;
        _gizmoCamera.fieldOfView = 28f;
        _gizmoCamera.nearClipPlane = 0.08f;
        _gizmoCamera.farClipPlane = 24f;
        _gizmoCamera.clearFlags = CameraClearFlags.SolidColor;
        _gizmoCamera.backgroundColor = new Color(0.07f, 0.07f, 0.08f, 1f);
        _gizmoCamera.cullingMask = 1 << kGizmoLayer;
        _gizmoCamera.targetTexture = _renderTexture;
        _gizmoCamera.depth = -50;
        _gizmoCamera.allowMSAA = true;
        _gizmoCamera.enabled = true;
        _gizmoCamera.gameObject.hideFlags = HideFlags.HideAndDontSave;
        var al = _gizmoCamera.GetComponent<AudioListener>();
        if (al != null)
            Destroy(al);

        BuildGizmoSceneLighting(_gizmoCamera.transform);

        if (_rawImage != null)
            _rawImage.texture = _renderTexture;

        ApplyLayerExclusion();
    }

    void BuildSphereAndAxisCylinders(Transform rig)
    {
        Material sphereMat = CreateGizmoSurfaceMaterial(new Color(0.72f, 0.74f, 0.78f, 1f), smoothness: 0.62f, metallic: 0.08f);
        GameObject sphere = GameObject.CreatePrimitive(PrimitiveType.Sphere);
        sphere.name = "GizmoSphere";
        sphere.transform.SetParent(rig, false);
        sphere.transform.localPosition = Vector3.zero;
        sphere.transform.localScale = Vector3.one * (_sphereRadius * 2f);
        sphere.layer = kGizmoLayer;
        Object.Destroy(sphere.GetComponent<Collider>());
        sphere.GetComponent<MeshRenderer>().sharedMaterial = sphereMat;

        float cylLen = _sphereRadius * 1.55f;
        float cylRad = 0.028f;
        CreateAxisCylinder(rig, "AxisX", Vector3.right, new Color(0.95f, 0.22f, 0.18f), cylLen, cylRad);
        CreateAxisCylinder(rig, "AxisY", Vector3.up, new Color(0.18f, 0.92f, 0.28f), cylLen, cylRad);
        CreateAxisCylinder(rig, "AxisZ", Vector3.forward, new Color(0.28f, 0.52f, 1f), cylLen, cylRad);
    }

    void CreateAxisCylinder(Transform rig, string name, Vector3 localAxis, Color color, float length, float radius)
    {
        GameObject cyl = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
        cyl.name = name;
        cyl.transform.SetParent(rig, false);
        cyl.layer = kGizmoLayer;
        Object.Destroy(cyl.GetComponent<Collider>());

        Vector3 axis = localAxis.normalized;
        cyl.transform.localRotation = Quaternion.FromToRotation(Vector3.up, axis);
        float bodyLen = length - _sphereRadius;
        cyl.transform.localScale = new Vector3(radius * 2f, bodyLen * 0.5f, radius * 2f);
        cyl.transform.localPosition = axis * (_sphereRadius + bodyLen * 0.5f);

        Material mat = CreateGizmoSurfaceMaterial(color, smoothness: 0.35f, metallic: 0f);
        cyl.GetComponent<MeshRenderer>().sharedMaterial = mat;
    }

    void BuildGizmoSceneLighting(Transform parent)
    {
        var key = new GameObject("GizmoKeyLight");
        key.transform.SetParent(parent, false);
        key.transform.localRotation = Quaternion.Euler(35f, -40f, 0f);
        Light keyL = key.AddComponent<Light>();
        keyL.type = LightType.Directional;
        keyL.intensity = 0.95f;
        keyL.color = new Color(1f, 0.98f, 0.94f);
        keyL.cullingMask = 1 << kGizmoLayer;
        key.gameObject.layer = kGizmoLayer;

        var fill = new GameObject("GizmoFillLight");
        fill.transform.SetParent(parent, false);
        fill.transform.localRotation = Quaternion.Euler(-25f, 130f, 0f);
        Light fillL = fill.AddComponent<Light>();
        fillL.type = LightType.Directional;
        fillL.intensity = 0.42f;
        fillL.color = new Color(0.75f, 0.82f, 1f);
        fillL.cullingMask = 1 << kGizmoLayer;
        fill.gameObject.layer = kGizmoLayer;
    }

    Material CreateGizmoSurfaceMaterial(Color baseColor, float smoothness, float metallic)
    {
        Shader sh =
            Shader.Find("Universal Render Pipeline/Lit") ??
            Shader.Find("Universal Render Pipeline/Simple Lit") ??
            Shader.Find("Standard") ??
            Shader.Find("Unlit/Color");
        var mat = new Material(sh) { hideFlags = HideFlags.HideAndDontSave };
        if (mat.HasProperty("_BaseColor"))
            mat.SetColor("_BaseColor", baseColor);
        if (mat.HasProperty("_Color"))
            mat.SetColor("_Color", baseColor);
        if (mat.HasProperty("_Smoothness"))
            mat.SetFloat("_Smoothness", smoothness);
        if (mat.HasProperty("_Metallic"))
            mat.SetFloat("_Metallic", metallic);
        _ownedMaterials.Add(mat);
        return mat;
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

    public void OnPointerDown(PointerEventData eventData)
    {
        if (_targetLight == null || _rigRoot == null || _gizmoCamera == null)
            return;
        if (!ScreenPointToTrackballCam(eventData.position, out Vector3 trackball))
            return;

        _dragging = true;
        _dragStartLightRotation = _targetLight.transform.rotation;
        _dragStartTrackballCam = trackball;
    }

    public void OnDrag(PointerEventData eventData)
    {
        if (!_dragging || _targetLight == null || _rigRoot == null || _gizmoCamera == null)
            return;
        if (!ScreenPointToTrackballCam(eventData.position, out Vector3 trackball))
            return;

        ApplyTrackballRotation(_dragStartTrackballCam, trackball, _dragStartLightRotation);
    }

    public void OnPointerUp(PointerEventData eventData)
    {
        _dragging = false;
    }

    /// <summary>Map screen point to a unit direction on a virtual trackball in gizmo-camera space (+Z toward viewer).</summary>
    bool ScreenPointToTrackballCam(Vector2 screenPixels, out Vector3 trackballCam)
    {
        trackballCam = default;
        if (_rawImage == null)
            return false;

        RectTransform rt = _rawImage.rectTransform;
        if (!RectTransformUtility.ScreenPointToLocalPointInRectangle(rt, screenPixels, null, out Vector2 local))
            return false;

        Rect r = rt.rect;
        float halfW = Mathf.Max(r.width * 0.5f, 1f);
        float halfH = Mathf.Max(r.height * 0.5f, 1f);
        float x = (local.x - r.center.x) / halfW;
        float y = (local.y - r.center.y) / halfH;
        float lenSq = x * x + y * y;

        Vector3 v;
        if (lenSq <= 1f)
            v = new Vector3(x, y, Mathf.Sqrt(Mathf.Max(0f, 1f - lenSq)));
        else
        {
            float len = Mathf.Sqrt(lenSq);
            v = new Vector3(x / len, y / len, 0f);
        }

        trackballCam = v.normalized;
        return trackballCam.sqrMagnitude > 1e-8f;
    }

    void ApplyTrackballRotation(Vector3 fromCam, Vector3 toCam, Quaternion baseLightRotation)
    {
        if (fromCam.sqrMagnitude < 1e-8f || toCam.sqrMagnitude < 1e-8f)
            return;

        fromCam.Normalize();
        toCam.Normalize();
        if (Vector3.Dot(fromCam, toCam) > 0.99999f)
            return;

        Quaternion deltaCam = Quaternion.FromToRotation(fromCam, toCam);
        Quaternion camWorld = _gizmoCamera.transform.rotation;
        Quaternion deltaWorld = camWorld * deltaCam * Quaternion.Inverse(camWorld);
        _targetLight.transform.rotation = deltaWorld * baseLightRotation;
        _rigRoot.rotation = _targetLight.transform.rotation;
        if (RenderSettings.sun != _targetLight)
            RenderSettings.sun = _targetLight;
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
