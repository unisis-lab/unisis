using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.UI;

/// <summary>
/// One shared UI: <c>viewSlots</c> show the <b>currently selected</b> Unisis scene's cameras (RGB+depth+semantic per sensor).
/// Put this on your Canvas; bind RawImages once. Prefab children may omit slots.
/// Shaders (once): unisis/app/unity/Shaders/UnisisDepthVisualize.shader, UnisisSemanticFlat.shader, UnisisSemanticFlatURP.shader
/// </summary>
public class CameraSensorViewUi : MonoBehaviour
{
    public const int SlotsPerSensor = 3;

    [Header("References")]
    [Tooltip("Optional. Leave empty on the Canvas UI — selection uses Sync.DefaultSync.")]
    public Sync sync;

    [Tooltip("Keep enabled on the Canvas host with View Slots bound.")]
    public bool bindToDefaultSync = true;

    [Header("View Slots")]
    [Tooltip("Triplets per camera: +0 RGB, +1 depth, +2 semantic (flat color per entity).")]
    public RawImage[] viewSlots = new RawImage[16];

    [Header("Unused Slots")]
    public bool disableUnusedSlots = true;

    [Header("Fallback Overlay (legacy; off by default — bind View Slots instead)")]
    public bool enableFallbackOverlay = false;
    public Vector2 fallbackViewSize = new Vector2(160, 120);
    public float fallbackViewSpacing = 10f;
    public Vector2 fallbackViewOffset = new Vector2(20, -20);

    [Header("Render")]
    [Tooltip("Exclude this layer from sensor cameras (31 = JointVisualizer PiP).")]
    public int excludeCullingLayer = 31;

    [Header("Debug")]
    public bool showDebugLog;

    sealed class SensorCameraInfo
    {
        public string handleId;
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
    Canvas _fallbackCanvas;

    static readonly Dictionary<Sync, Sync.CameraSensorsMessage> s_pendingBySync =
        new Dictionary<Sync, Sync.CameraSensorsMessage>();
    static CameraSensorViewUi s_activeDisplayOwner;
    static CameraSensorViewUi s_displayHost;

    static int BuildSensorCullingMask(int excludeLayer)
    {
        int mask = ~(1 << excludeLayer);
        mask &= ~(1 << TactileProbeGenesisVisual.ProbeMatrixLayer);
        for (int layer = 24; layer <= 30; layer++)
            mask &= ~(1 << layer);
        return mask;
    }

    public bool IsDisplayHost()
    {
        return HasAnyBoundSlot();
    }

    /// <summary>Canvas object with View Slots bound — the only UI that draws camera feeds.</summary>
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

    /// <summary>Store sensors for a scene; refresh shared slots if that scene is selected.</summary>
    public static void ReceiveCameraSensors(Sync.CameraSensorsMessage message, Sync source)
    {
        if (message == null || message.sensors == null || message.sensors.Length == 0 || source == null)
            return;

        s_pendingBySync[source] = message;
        CameraSensorViewUi host = ResolveDisplayHost();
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
    }

    void OnEnable()
    {
        Sync.DefaultSyncChanged += OnDefaultSyncChanged;
        if (IsDisplayHost())
            RefreshCameraViews();
    }

    void LateUpdate()
    {
        if (!IsDisplayHost() || _sensorCameras.Count == 0)
            return;

        Sync active = Sync.DefaultSync;
        if (active == null)
            return;

        for (int i = 0; i < _sensorCameras.Count; i++)
        {
            SensorCameraInfo info = _sensorCameras[i];
            if (info?.cameraRoot == null || info.sensorEntry == null)
                continue;
            if (info.sensorEntry.kind != "entity_sensor")
                continue;
            if (info.cameraRoot.transform.parent != transform)
                continue;
            AttachCameraTransform(active, info.cameraRoot, info.sensorEntry);
        }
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

        bool useBoundSlots = HasAnyBoundSlot();
        if (useBoundSlots)
            ClearAllSlots();
        else if (enableFallbackOverlay)
            EnsureFallbackCanvas();

        int sensorIndex = 0;
        for (int i = 0; i < message.sensors.Length; i++)
        {
            var s = message.sensors[i];
            if (s.pos == null || s.pos.Length < 3 || s.lookat == null || s.lookat.Length < 3)
                continue;

            int resW = (s.res != null && s.res.Length >= 2) ? Mathf.Max(64, s.res[0]) : 320;
            int resH = (s.res != null && s.res.Length >= 2) ? Mathf.Max(64, s.res[1]) : 240;
            float fov = s.fov > 0 ? s.fov : 60f;

            GameObject camRoot = new GameObject($"UnisisSensorCamera_{s.handle_id ?? i.ToString()}");
            camRoot.transform.SetParent(transform, false);
            Camera cam = camRoot.AddComponent<Camera>();
            cam.fieldOfView = fov;
            cam.nearClipPlane = 0.01f;
            cam.farClipPlane = CameraSensorDepthBlit.DepthVisFarMaxMeters;
            cam.depth = 1;
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = Color.black;
            cam.cullingMask = BuildSensorCullingMask(excludeCullingLayer);

            RenderTexture rtRgb = new RenderTexture(resW, resH, 24, RenderTextureFormat.ARGB32);
            rtRgb.name = $"UnisisSensorRGB_{i}";
            cam.targetTexture = rtRgb;

            RenderTexture rtDepth = new RenderTexture(resW, resH, 0, RenderTextureFormat.ARGB32);
            rtDepth.name = $"UnisisSensorDepth_{i}";

            var depthBlit = camRoot.AddComponent<CameraSensorDepthBlit>();
            depthBlit.depthDisplayTexture = rtDepth;
            depthBlit.sceneSync = source;
            depthBlit.excludeSubtree = camRoot.transform;
            depthBlit.ConfigureVisualizationRange(s.pos, s.lookat);
            cam.forceIntoRenderTexture = true;
            cam.allowMSAA = false;

            RenderTexture rtSemantic = new RenderTexture(resW, resH, 24, RenderTextureFormat.ARGB32);
            rtSemantic.name = $"UnisisSensorSemantic_{i}";

            GameObject semRoot = new GameObject("Semantic");
            semRoot.transform.SetParent(camRoot.transform, false);
            Camera semCam = semRoot.AddComponent<Camera>();
            semCam.fieldOfView = fov;
            semCam.nearClipPlane = cam.nearClipPlane;
            semCam.farClipPlane = cam.farClipPlane;
            semCam.depth = cam.depth + 0.001f;
            semCam.clearFlags = CameraClearFlags.SolidColor;
            semCam.backgroundColor = Color.black;
            semCam.cullingMask = cam.cullingMask;
            semCam.targetTexture = rtSemantic;
            semCam.enabled = false;

            var semanticRender = semRoot.AddComponent<CameraSensorSemanticRender>();
            semanticRender.sceneSync = source;
            semanticRender.excludeSubtree = camRoot.transform;

            int rgbSlot = sensorIndex * SlotsPerSensor;
            int depthSlot = rgbSlot + 1;
            int semanticSlot = rgbSlot + 2;

            RawImage rgbImage = AcquireRawImage(rgbSlot, useBoundSlots);
            RawImage depthImage = AcquireRawImage(depthSlot, useBoundSlots);
            RawImage semanticImage = AcquireRawImage(semanticSlot, useBoundSlots);
            bool ownsRgb = rgbImage != null && !IsBoundSlot(rgbImage);
            bool ownsDepth = depthImage != null && !IsBoundSlot(depthImage);
            bool ownsSemantic = semanticImage != null && !IsBoundSlot(semanticImage);

            if (rgbImage != null)
            {
                rgbImage.texture = rtRgb;
                rgbImage.enabled = true;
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

            if (showDebugLog && rgbImage != null && semanticImage != null && rgbImage.texture == semanticImage.texture)
            {
                Debug.LogWarning(
                    $"[CameraSensorViewUi] Slot {semanticSlot} shares the same texture as RGB — bind a separate RawImage for semantic.");
            }

            AttachCameraTransform(source, camRoot, s);

            _sensorCameras.Add(new SensorCameraInfo
            {
                handleId = s.handle_id,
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
                _renderTexturesByHandleId[s.handle_id] = rtRgb;
                _renderTexturesByHandleId[s.handle_id + ":depth"] = rtDepth;
                _renderTexturesByHandleId[s.handle_id + ":semantic"] = rtSemantic;
            }

            sensorIndex++;
        }

        if (useBoundSlots)
            ApplyUsedCount(sensorIndex * SlotsPerSensor);

        if (showDebugLog)
        {
            string target = useBoundSlots ? "designer view slots" : "fallback overlay";
            Debug.Log(
                $"[CameraSensorViewUi] {_sensorCameras.Count} sensor(s), {_sensorCameras.Count * SlotsPerSensor} view(s) (RGB+depth+semantic) -> {target}");
        }
    }

    void AttachCameraTransform(Sync sceneSync, GameObject camRoot, Sync.CameraSensorEntry s)
    {
        if (sceneSync == null || s == null || camRoot == null)
            return;

        bool entitySensor = s.kind == "entity_sensor" && s.entity_idx >= 0;
        Vector3 pos;
        Vector3 forward;
        Vector3 upHint;

        if (entitySensor)
        {
            Vector3 posG = new Vector3(s.pos[0], s.pos[1], s.pos[2]);
            Vector3 lookG = new Vector3(s.lookat[0], s.lookat[1], s.lookat[2]);
            Vector3 dirG = lookG - posG;
            if (dirG.sqrMagnitude < 1e-8f)
                dirG = new Vector3(0f, -1f, 0f);
            else
                dirG.Normalize();

            pos = GenesisLinkLocalToUnity(posG);
            forward = GenesisLinkLocalToUnity(dirG);
            upHint = GenesisLinkLocalToUnity(new Vector3(0f, 0f, 1f));
        }
        else
        {
            pos = GenesisToUnityPosition(s.pos[0], s.pos[1], s.pos[2]);
            Vector3 lookUnity = GenesisToUnityPosition(s.lookat[0], s.lookat[1], s.lookat[2]);
            forward = lookUnity - pos;
            if (forward.sqrMagnitude < 1e-6f)
                forward = Vector3.forward;
            else
                forward.Normalize();
            upHint = Vector3.up;
        }

        if (entitySensor)
        {
            GameObject linkGo = null;
            if (s.link_idx_local >= 0)
                linkGo = sceneSync.GetLinkGameObject(s.entity_idx, s.link_idx_local);
            if (linkGo == null && !string.IsNullOrEmpty(s.link_name))
                linkGo = sceneSync.GetLinkGameObjectByName(s.entity_idx, s.link_name);

            if (linkGo != null)
            {
                camRoot.transform.SetParent(linkGo.transform, false);
                camRoot.transform.localPosition = pos;
                if (Vector3.Cross(forward, upHint).sqrMagnitude < 1e-6f)
                    upHint = GenesisLinkLocalToUnity(new Vector3(0f, 1f, 0f));
                camRoot.transform.localRotation = Quaternion.LookRotation(forward, upHint);
                return;
            }

            if (showDebugLog)
            {
                Debug.LogWarning(
                    $"[CameraSensorViewUi] No link for entity {s.entity_idx} " +
                    $"(idx={s.link_idx_local}, name={s.link_name ?? ""}); camera uses world pose (likely wrong).");
            }
        }

        Transform unisisScene = sceneSync.GetEntityGameObject(0)?.transform?.parent;
        if (unisisScene != null)
            camRoot.transform.SetParent(unisisScene, false);
        camRoot.transform.position = pos;
        camRoot.transform.rotation = Quaternion.LookRotation(forward, upHint);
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
        foreach (var info in _sensorCameras)
        {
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
            if (info.rgbTexture != null)
                info.rgbTexture.Release();
            if (info.depthTexture != null)
                info.depthTexture.Release();
            if (info.semanticTexture != null)
                info.semanticTexture.Release();
            if (info.cameraRoot != null)
                Destroy(info.cameraRoot);
        }
        _sensorCameras.Clear();
        _renderTexturesByHandleId.Clear();
        ClearAllSlots();
        DestroyFallbackCanvas();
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
        float clipNear = Mathf.Max(_camera.nearClipPlane, 0.01f);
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
