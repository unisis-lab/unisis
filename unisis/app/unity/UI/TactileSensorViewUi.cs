using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;

/// <summary>
/// PiP tactile probe-matrix only (no scene geometry): link-local 3D markers + displacement arrows
/// rendered to isolated-layer orthographic cameras that auto-fit the probe grid into each View Slot.
/// </summary>
public class TactileSensorViewUi : MonoBehaviour
{
    public const int SlotsPerSensor = 2;

    [Header("References")]
    public Sync sync;
    public bool bindToDefaultSync = true;

    [Header("View Slots")]
    [Tooltip("Per sensor: +0 vector matrix (primary), +1 magnitude matrix (same framing).")]
    public RawImage[] viewSlots = new RawImage[8];

    [Header("Unused Slots")]
    public bool disableUnusedSlots = true;

    [Header("Probe Matrix PiP")]
    public int pipWidth = 320;
    public int pipHeight = 240;
    [Tooltip("Light panel background like tactile_plot popup.")]
    public Color pipBackgroundColor = new Color(0.96f, 0.96f, 0.98f, 1f);
    [Tooltip("Padding around probe bounds when auto-framing (fraction of span).")]
    public float frameMarginFraction = 0.08f;
    [Tooltip("Marker dot size as fraction of nearest-neighbor probe spacing.")]
    public float markerSpacingFraction = 0.30f;
    [Tooltip("Arrow length multiplier: 1 ≈ one probe-spacing at max_magnitude displacement.")]
    public float arrowVisualGain = 0.35f;
    [Tooltip("Color-only boost for weak signals (does not change arrow length).")]
    public float signalGain = 1f;
    [Tooltip("Horizontal stretch of probe matrix in the PiP view (1.2 = 20% wider).")]
    public float horizontalWiden = 1.2f;

    [Header("Live Tweaks (Play Mode)")]
    [Tooltip("If enabled, apply Inspector changes immediately while playing.")]
    public bool liveTweakInPlayMode = true;

    [Header("Fallback Overlay")]
    public bool enableFallbackOverlay = false;
    public Vector2 fallbackViewSize = new Vector2(160, 120);
    public float fallbackViewSpacing = 10f;
    public Vector2 fallbackViewOffset = new Vector2(-20, -20);

    [Header("Debug")]
    public bool showDebugLog;

    sealed class TactileSensorInfo
    {
        public string handleId;
        public Sync.TactileSensorEntry entry;
        public Vector3[] probeRestLocal;
        public Vector3 normalLocal;
        public Vector3 tangent;
        public Vector3 bitangent;
        public float probeRadius;
        public float maxMagnitude;
        public float markerDiameter;
        public float minNeighborSpacing;
        public Vector3 planeCenter;
        public float lastAppliedMarkerSpacingFraction;
        public float lastAppliedArrowVisualGain;
        public float lastAppliedSignalGain;
        public float lastAppliedHorizontalWiden;
        public Color lastAppliedBackground;
        public GameObject rigRoot;
        public GameObject probeRoot;
        public Transform[] markers;
        public Material[] markerMaterials;
        public Transform[] arrowRoots;
        public Transform[] arrowShafts;
        public Transform[] arrowHeads;
        public Material[] arrowMaterials;
        public float shaftRadius;
        public Camera vectorCamera;
        public Camera magnitudeCamera;
        public RenderTexture vectorRt;
        public RenderTexture magnitudeRt;
        public RawImage vectorRawImage;
        public RawImage magnitudeRawImage;
        public bool ownsVectorRawImage;
        public bool ownsMagnitudeRawImage;
        public float[] latestDisplacement;
    }

    readonly List<TactileSensorInfo> _sensors = new List<TactileSensorInfo>();
    Sync _activeSync;
    Canvas _fallbackCanvas;

    static readonly Dictionary<Sync, Sync.TactileSensorsMessage> s_pendingSensorsBySync =
        new Dictionary<Sync, Sync.TactileSensorsMessage>();
    static TactileSensorViewUi s_activeDisplayOwner;
    static TactileSensorViewUi s_displayHost;

    public bool IsDisplayHost() => HasAnyBoundSlot();

    public static TactileSensorViewUi ResolveDisplayHost()
    {
        if (s_displayHost != null && s_displayHost.IsDisplayHost())
            return s_displayHost;

        TactileSensorViewUi[] all = Object.FindObjectsOfType<TactileSensorViewUi>(true);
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

    public static void ReceiveTactileSensors(Sync.TactileSensorsMessage message, Sync source)
    {
        if (message == null || message.sensors == null || message.sensors.Length == 0 || source == null)
            return;
        s_pendingSensorsBySync[source] = message;
        TactileSensorViewUi host = ResolveDisplayHost();
        if (host != null)
            host.RefreshTactileViews();
    }

    public static void ReceiveTactileData(Sync.TactileDataEntry[] entries, Sync source)
    {
        if (entries == null || entries.Length == 0 || source == null)
            return;
        TactileSensorViewUi host = ResolveDisplayHost();
        if (host != null && Sync.DefaultSync == source)
            host.ApplyTactileData(entries);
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
            RefreshTactileViews();
    }

    void LateUpdate()
    {
        if (!IsDisplayHost() || _sensors.Count == 0)
            return;

        for (int i = 0; i < _sensors.Count; i++)
        {
            TactileSensorInfo info = _sensors[i];
            if (info?.rigRoot == null)
                continue;

            SyncRigToLink(_activeSync, info);

            if (info.latestDisplacement != null)
                UpdateProbeVisuals(info, info.latestDisplacement);

            if (liveTweakInPlayMode && Application.isPlaying)
                ApplyLiveTweakParameters(info);

            FitMatrixCameras(info);
        }
    }

    void OnDisable()
    {
        Sync.DefaultSyncChanged -= OnDefaultSyncChanged;
        ReleaseActiveDisplayOwnership(this);
        ClearSensors();
    }

    void OnDefaultSyncChanged(Sync newDefault) => TryRefreshDisplay();

    public bool HasAnyBoundSlot()
    {
        if (viewSlots == null)
            return false;
        for (int i = 0; i < viewSlots.Length; i++)
        {
            if (viewSlots[i] != null)
                return true;
        }
        return false;
    }

    public void RefreshTactileViews() => TryRefreshDisplay();

    void TryRefreshDisplay()
    {
        if (!IsDisplayHost())
            return;

        Sync active = Sync.DefaultSync;
        _activeSync = active;
        if (active == null || !bindToDefaultSync)
        {
            ClearSensors();
            return;
        }

        if (!s_pendingSensorsBySync.TryGetValue(active, out Sync.TactileSensorsMessage message) ||
            message == null || message.sensors == null || message.sensors.Length == 0)
        {
            ClearSensors();
            return;
        }

        ClaimActiveDisplayOwnership();
        ApplyTactileSensorsInternal(active, message);
    }

    static void ReleaseActiveDisplayOwnership(TactileSensorViewUi owner)
    {
        if (s_activeDisplayOwner == owner)
            s_activeDisplayOwner = null;
    }

    void ClaimActiveDisplayOwnership()
    {
        TactileSensorViewUi[] all = Object.FindObjectsOfType<TactileSensorViewUi>(true);
        for (int i = 0; i < all.Length; i++)
        {
            if (all[i] != null && all[i] != this)
                all[i].ClearSensors();
        }
        s_activeDisplayOwner = this;
    }

    void ApplyTactileSensorsInternal(Sync sceneSync, Sync.TactileSensorsMessage message)
    {
        ClearSensors();

        bool useBoundSlots = HasAnyBoundSlot();
        if (useBoundSlots)
            ClearAllSlots();
        else if (enableFallbackOverlay)
            EnsureFallbackCanvas();

        int sensorIndex = 0;

        for (int i = 0; i < message.sensors.Length; i++)
        {
            Sync.TactileSensorEntry s = message.sensors[i];
            if (s.probe_positions == null || s.probe_positions.Length < 3 ||
                s.normal == null || s.normal.Length < 3)
                continue;

            int n = s.probe_positions.Length / 3;
            var probeRest = new Vector3[n];
            for (int k = 0; k < n; k++)
            {
                probeRest[k] = TactileProbeGenesisVisual.GenesisLinkLocalToUnity(new Vector3(
                    s.probe_positions[k * 3],
                    s.probe_positions[k * 3 + 1],
                    s.probe_positions[k * 3 + 2]));
            }

            Vector3 normalLocal = TactileProbeGenesisVisual.GenesisLinkLocalToUnity(
                new Vector3(s.normal[0], s.normal[1], s.normal[2])).normalized;
            TactileProbeGenesisVisual.PlaneAxes(normalLocal, out Vector3 tangent, out Vector3 bitangent);

            float radius = s.probe_radius > 0f ? s.probe_radius : 0.005f;
            float minSpacing = ComputeMinNeighborSpacing(probeRest);
            float markerDiameter = Mathf.Clamp(
                minSpacing * markerSpacingFraction,
                minSpacing * 0.18f,
                minSpacing * 0.42f);

            var info = new TactileSensorInfo
            {
                handleId = s.handle_id ?? ("tactile_" + i),
                entry = s,
                probeRestLocal = probeRest,
                normalLocal = normalLocal,
                tangent = tangent,
                bitangent = bitangent,
                probeRadius = radius,
                maxMagnitude = s.max_magnitude > 0f ? s.max_magnitude : 1e-4f,
                markerDiameter = markerDiameter,
                minNeighborSpacing = minSpacing,
                planeCenter = ComputePlaneCenter(probeRest),
                lastAppliedMarkerSpacingFraction = markerSpacingFraction,
                lastAppliedArrowVisualGain = arrowVisualGain,
                lastAppliedSignalGain = signalGain,
                lastAppliedHorizontalWiden = horizontalWiden,
                lastAppliedBackground = pipBackgroundColor,
            };

            GameObject rigRoot = new GameObject($"UnisisTactileMatrix_{info.handleId}");
            rigRoot.transform.SetParent(transform, false);
            TactileProbeGenesisVisual.SetLayerRecursive(rigRoot, TactileProbeGenesisVisual.ProbeMatrixLayer);
            info.rigRoot = rigRoot;

            GameObject probeRoot = new GameObject("ProbeMatrix");
            probeRoot.transform.SetParent(rigRoot.transform, false);
            info.probeRoot = probeRoot;
            info.markers = new Transform[n];
            info.markerMaterials = new Material[n];
            info.arrowRoots = new Transform[n];
            info.arrowShafts = new Transform[n];
            info.arrowHeads = new Transform[n];
            info.arrowMaterials = new Material[n];
            info.shaftRadius = markerDiameter * 0.18f;

            Color idle = TactileProbeGenesisVisual.PlasmaColor(0f);
            for (int k = 0; k < n; k++)
            {
                GameObject markerGo = GameObject.CreatePrimitive(PrimitiveType.Sphere);
                markerGo.name = $"M_{k}";
                Object.Destroy(markerGo.GetComponent<Collider>());
                markerGo.transform.SetParent(probeRoot.transform, false);
                markerGo.transform.localPosition = WidenInPlane(probeRest[k], info);
                markerGo.transform.localScale = Vector3.one * markerDiameter;
                Material mMat = TactileProbeGenesisVisual.CreateMarkerMaterial(idle);
                var markerRenderer = markerGo.GetComponent<Renderer>();
                markerRenderer.material = mMat;
                info.markers[k] = markerGo.transform;
                info.markerMaterials[k] = mMat;
                TactileProbeGenesisVisual.SetLayerRecursive(markerGo, TactileProbeGenesisVisual.ProbeMatrixLayer);

                GameObject arrowGo = new GameObject($"A_{k}");
                arrowGo.transform.SetParent(probeRoot.transform, false);
                arrowGo.transform.localPosition = WidenInPlane(probeRest[k], info);
                Material aMat = TactileProbeGenesisVisual.CreateMarkerMaterial(idle);
                TactileProbeGenesisVisual.BuildArrow(arrowGo, aMat,
                    out Transform shaftT, out Transform headT);
                arrowGo.SetActive(false);
                info.arrowRoots[k] = arrowGo.transform;
                info.arrowShafts[k] = shaftT;
                info.arrowHeads[k] = headT;
                info.arrowMaterials[k] = aMat;
                TactileProbeGenesisVisual.SetLayerRecursive(arrowGo, TactileProbeGenesisVisual.ProbeMatrixLayer);
            }

            int vectorSlot = sensorIndex * SlotsPerSensor;
            int magnitudeSlot = vectorSlot + 1;
            RawImage vectorImage = AcquireRawImage(vectorSlot, useBoundSlots, sensorIndex, second: false);
            RawImage magnitudeImage = AcquireRawImage(magnitudeSlot, useBoundSlots, sensorIndex, second: true);
            info.vectorRawImage = vectorImage;
            info.magnitudeRawImage = magnitudeImage;
            info.ownsVectorRawImage = vectorImage != null && !IsBoundSlot(vectorImage);
            info.ownsMagnitudeRawImage = magnitudeImage != null && !IsBoundSlot(magnitudeImage);

            ResolvePipResolution(vectorImage, magnitudeImage, out int resW, out int resH);

            info.vectorRt = CreateRt($"TactileVec_{info.handleId}", resW, resH, pipBackgroundColor);
            info.magnitudeRt = CreateRt($"TactileMag_{info.handleId}", resW, resH, pipBackgroundColor);

            info.vectorCamera = CreateMatrixCamera(rigRoot.transform, "Cam_Vector", info.vectorRt);
            info.magnitudeCamera = CreateMatrixCamera(rigRoot.transform, "Cam_Magnitude", info.magnitudeRt);

            if (vectorImage != null)
            {
                vectorImage.texture = info.vectorRt;
                vectorImage.color = Color.white;
                vectorImage.enabled = true;
            }
            if (magnitudeImage != null)
            {
                magnitudeImage.texture = info.magnitudeRt;
                magnitudeImage.color = Color.white;
                magnitudeImage.enabled = true;
            }

            SyncRigToLink(sceneSync, info);
            FitMatrixCameras(info);

            _sensors.Add(info);
            sensorIndex++;
        }

        if (useBoundSlots)
            ApplyUsedCount(sensorIndex * SlotsPerSensor);

        if (showDebugLog)
            Debug.Log($"[TactileSensorViewUi] {_sensors.Count} isolated probe-matrix PiP view(s) ready.");
    }

    void ResolvePipResolution(RawImage primary, RawImage secondary, out int w, out int h)
    {
        w = Mathf.Max(64, pipWidth);
        h = Mathf.Max(64, pipHeight);
        RawImage img = primary != null ? primary : secondary;
        if (img == null)
            return;
        RectTransform rt = img.rectTransform;
        float pw = rt.rect.width;
        float ph = rt.rect.height;
        if (pw > 8f) w = Mathf.Clamp(Mathf.RoundToInt(pw), 64, 1024);
        if (ph > 8f) h = Mathf.Clamp(Mathf.RoundToInt(ph), 64, 1024);
    }

    static Vector3 ComputePlaneCenter(Vector3[] points)
    {
        Vector3 c = Vector3.zero;
        for (int i = 0; i < points.Length; i++)
            c += points[i];
        return points.Length > 0 ? c / points.Length : Vector3.zero;
    }

    Vector3 WidenInPlane(Vector3 p, TactileSensorInfo info)
    {
        if (Mathf.Approximately(horizontalWiden, 1f))
            return p;
        Vector3 d = p - info.planeCenter;
        float u = Vector3.Dot(d, info.tangent);
        float v = Vector3.Dot(d, info.bitangent);
        float n = Vector3.Dot(d, info.normalLocal);
        return info.planeCenter
            + info.tangent * (u * horizontalWiden)
            + info.bitangent * v
            + info.normalLocal * n;
    }

    void ApplyLiveTweakParameters(TactileSensorInfo info)
    {
        // Background color can be updated live.
        if (info.lastAppliedBackground != pipBackgroundColor)
        {
            if (info.vectorCamera != null) info.vectorCamera.backgroundColor = pipBackgroundColor;
            if (info.magnitudeCamera != null) info.magnitudeCamera.backgroundColor = pipBackgroundColor;
            info.lastAppliedBackground = pipBackgroundColor;
        }

        // MarkerSpacingFraction affects marker + arrow thickness; update live.
        if (!Mathf.Approximately(info.lastAppliedMarkerSpacingFraction, markerSpacingFraction))
        {
            float d = Mathf.Clamp(
                info.minNeighborSpacing * markerSpacingFraction,
                info.minNeighborSpacing * 0.18f,
                info.minNeighborSpacing * 0.42f);
            info.markerDiameter = d;
            info.shaftRadius = d * 0.18f;
            for (int i = 0; i < info.markers.Length; i++)
            {
                if (info.markers[i] != null)
                    info.markers[i].localScale = Vector3.one * d;
            }
            info.lastAppliedMarkerSpacingFraction = markerSpacingFraction;
        }

        bool gainChanged =
            !Mathf.Approximately(info.lastAppliedArrowVisualGain, arrowVisualGain)
            || !Mathf.Approximately(info.lastAppliedSignalGain, signalGain)
            || !Mathf.Approximately(info.lastAppliedHorizontalWiden, horizontalWiden);
        if (gainChanged)
        {
            info.lastAppliedArrowVisualGain = arrowVisualGain;
            info.lastAppliedSignalGain = signalGain;
            info.lastAppliedHorizontalWiden = horizontalWiden;
            if (info.latestDisplacement != null)
                UpdateProbeVisuals(info, info.latestDisplacement);
        }
    }

    static float ComputeMinNeighborSpacing(Vector3[] points)
    {
        float minSq = float.MaxValue;
        for (int i = 0; i < points.Length; i++)
        {
            for (int j = i + 1; j < points.Length; j++)
            {
                float sq = (points[i] - points[j]).sqrMagnitude;
                if (sq < minSq)
                    minSq = sq;
            }
        }
        if (minSq >= float.MaxValue * 0.5f)
            return 1e-3f;
        return Mathf.Sqrt(minSq);
    }

    static float ComputePlaneExtent(Vector3[] points, Vector3 tangent, Vector3 bitangent)
    {
        float minU = float.MaxValue, maxU = float.MinValue;
        float minV = float.MaxValue, maxV = float.MinValue;
        for (int i = 0; i < points.Length; i++)
        {
            TactileProbeGenesisVisual.ProjectOnPlane(points[i], tangent, bitangent, out float u, out float v);
            if (u < minU) minU = u;
            if (u > maxU) maxU = u;
            if (v < minV) minV = v;
            if (v > maxV) maxV = v;
        }
        return Mathf.Max(maxU - minU, maxV - minV, 1e-5f);
    }

    Camera CreateMatrixCamera(Transform parent, string name, RenderTexture rt)
    {
        GameObject go = new GameObject(name);
        go.transform.SetParent(parent, false);
        go.layer = 0;
        Camera cam = go.AddComponent<Camera>();
        cam.orthographic = true;
        cam.targetTexture = rt;
        cam.clearFlags = CameraClearFlags.SolidColor;
        cam.backgroundColor = pipBackgroundColor;
        cam.cullingMask = 1 << TactileProbeGenesisVisual.ProbeMatrixLayer;
        cam.nearClipPlane = 0.0001f;
        cam.farClipPlane = 0.5f;
        cam.depth = 1;
        cam.forceIntoRenderTexture = true;
        cam.allowMSAA = false;
        cam.useOcclusionCulling = false;
        return cam;
    }

    static RenderTexture CreateRt(string name, int w, int h, Color clearColor)
    {
        var rt = new RenderTexture(w, h, 16, RenderTextureFormat.ARGB32);
        rt.name = name;
        rt.Create();
        var prev = RenderTexture.active;
        RenderTexture.active = rt;
        GL.Clear(true, true, clearColor);
        RenderTexture.active = prev;
        return rt;
    }

    void FitMatrixCameras(TactileSensorInfo info)
    {
        if (info.probeRestLocal == null || info.probeRestLocal.Length == 0)
            return;

        float minU = float.MaxValue, maxU = float.MinValue;
        float minV = float.MaxValue, maxV = float.MinValue;

        for (int i = 0; i < info.probeRestLocal.Length; i++)
        {
            Vector3 restW = WidenInPlane(info.probeRestLocal[i], info);
            IncludePoint(restW, ref minU, ref maxU, ref minV, ref maxV, info.tangent, info.bitangent);
        }

        float pad = info.minNeighborSpacing * 0.35f;
        float spanU = Mathf.Max(maxU - minU, pad);
        float spanV = Mathf.Max(maxV - minV, pad);
        float margin = frameMarginFraction * Mathf.Max(spanU, spanV);
        float halfU = spanU * 0.5f + margin;
        float halfV = spanV * 0.5f + margin;
        float centerU = (minU + maxU) * 0.5f;
        float centerV = (minV + maxV) * 0.5f;
        Vector3 planeCenter = info.tangent * centerU + info.bitangent * centerV;

        float aspect = 1f;
        if (info.vectorRawImage != null)
        {
            Rect r = info.vectorRawImage.rectTransform.rect;
            if (r.width > 8f && r.height > 8f)
                aspect = r.width / r.height;
        }
        if (aspect < 0.25f || aspect > 4f)
            aspect = (float)Mathf.Max(64, pipWidth) / Mathf.Max(64, pipHeight);
        float orthoHalfHeight = Mathf.Max(halfV, halfU / aspect);

        void PlaceCamera(Camera cam)
        {
            if (cam == null)
                return;
            cam.orthographicSize = orthoHalfHeight;
            Transform t = cam.transform;
            t.localPosition = planeCenter - info.normalLocal * 0.02f;
            t.localRotation = Quaternion.LookRotation(info.normalLocal, info.bitangent);
        }

        PlaceCamera(info.vectorCamera);
        PlaceCamera(info.magnitudeCamera);
    }

    static void IncludePoint(
        Vector3 p, ref float minU, ref float maxU, ref float minV, ref float maxV,
        Vector3 tangent, Vector3 bitangent)
    {
        TactileProbeGenesisVisual.ProjectOnPlane(p, tangent, bitangent, out float u, out float v);
        if (u < minU) minU = u;
        if (u > maxU) maxU = u;
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
    }

    float ComputeArrowLength(float rawMagnitude, TactileSensorInfo info)
    {
        float denom = Mathf.Max(info.maxMagnitude, 1e-9f);
        return rawMagnitude * Mathf.Max(0f, arrowVisualGain) * info.minNeighborSpacing / denom * 3f;
    }

    void SyncRigToLink(Sync sceneSync, TactileSensorInfo info)
    {
        if (sceneSync == null || info?.rigRoot == null || info.entry == null || info.entry.entity_idx < 0)
            return;

        GameObject linkGo = null;
        if (info.entry.link_idx_local >= 0)
            linkGo = sceneSync.GetLinkGameObject(info.entry.entity_idx, info.entry.link_idx_local);
        if (linkGo == null && !string.IsNullOrEmpty(info.entry.link_name))
            linkGo = sceneSync.GetLinkGameObjectByName(info.entry.entity_idx, info.entry.link_name);
        if (linkGo == null)
            return;

        Transform rigT = info.rigRoot.transform;
        if (rigT.parent != transform)
            rigT.SetParent(transform, true);

        Transform linkT = linkGo.transform;
        rigT.SetPositionAndRotation(linkT.position, linkT.rotation);
        rigT.localScale = linkT.lossyScale;
    }

    void ApplyTactileData(Sync.TactileDataEntry[] entries)
    {
        if (entries == null || _sensors.Count == 0)
            return;

        for (int e = 0; e < entries.Length; e++)
        {
            Sync.TactileDataEntry entry = entries[e];
            if (entry?.displacement == null || entry.displacement.Length < 3)
                continue;

            for (int i = 0; i < _sensors.Count; i++)
            {
                if (_sensors[i].handleId != entry.handle_id)
                    continue;
                if (entry.displacement.Length / 3 != _sensors[i].probeRestLocal.Length)
                    break;
                _sensors[i].latestDisplacement = entry.displacement;
                UpdateProbeVisuals(_sensors[i], entry.displacement);
                break;
            }
        }
    }

    void UpdateProbeVisuals(TactileSensorInfo info, float[] displacement)
    {
        int n = info.probeRestLocal.Length;
        float colorGain = Mathf.Max(signalGain, 0f);

        for (int i = 0; i < n; i++)
        {
            Vector3 disp = TactileProbeGenesisVisual.GenesisLinkLocalToUnity(new Vector3(
                displacement[i * 3],
                displacement[i * 3 + 1],
                displacement[i * 3 + 2]));
            float rawMag = disp.magnitude;
            Color color = TactileProbeGenesisVisual.ColorForMagnitude(
                rawMag * colorGain, info.maxMagnitude);

            if (info.markerMaterials[i] != null)
                TactileProbeGenesisVisual.SetMaterialColor(info.markerMaterials[i], color);
            if (info.markers[i] != null)
                info.markers[i].localPosition = WidenInPlane(info.probeRestLocal[i], info);

            Transform root = info.arrowRoots[i];
            if (root == null)
                continue;

            float length = ComputeArrowLength(rawMag, info);
            if (rawMag > TactileProbeGenesisVisual.ContactEpsilon && length > info.shaftRadius)
            {
                root.localPosition = WidenInPlane(info.probeRestLocal[i], info);
                TactileProbeGenesisVisual.OrientArrow(
                    root, info.arrowShafts[i], info.arrowHeads[i],
                    disp, length, info.shaftRadius);
                if (info.arrowMaterials[i] != null)
                    TactileProbeGenesisVisual.SetMaterialColor(info.arrowMaterials[i], color);
                if (!root.gameObject.activeSelf)
                    root.gameObject.SetActive(true);
            }
            else if (root.gameObject.activeSelf)
            {
                root.gameObject.SetActive(false);
            }
        }
    }

    RawImage AcquireRawImage(int index, bool useBoundSlots, int sensorIndex, bool second)
    {
        if (useBoundSlots)
            return TryGetSlot(index, out RawImage bound) ? bound : null;
        if (!enableFallbackOverlay)
            return null;
        return CreateFallbackRawImage(sensorIndex, second);
    }

    void EnsureFallbackCanvas()
    {
        if (_fallbackCanvas != null)
            return;
        GameObject canvasObj = new GameObject("TactileSensorFallbackCanvas");
        canvasObj.transform.SetParent(transform, false);
        _fallbackCanvas = canvasObj.AddComponent<Canvas>();
        _fallbackCanvas.renderMode = RenderMode.ScreenSpaceOverlay;
        _fallbackCanvas.sortingOrder = 61;
        var scaler = canvasObj.AddComponent<CanvasScaler>();
        scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
        scaler.referenceResolution = new Vector2(1920, 1080);
        canvasObj.AddComponent<GraphicRaycaster>();
    }

    RawImage CreateFallbackRawImage(int sensorIndex, bool second)
    {
        EnsureFallbackCanvas();
        float strideY = (fallbackViewSize.y * 2f) + fallbackViewSpacing;
        float yOffset = fallbackViewOffset.y - (sensorIndex * strideY);
        float yWithin = second ? 0f : fallbackViewSize.y;
        GameObject go = new GameObject(second ? $"TactileMag_{sensorIndex}" : $"TactileVec_{sensorIndex}");
        go.transform.SetParent(_fallbackCanvas.transform, false);
        RawImage raw = go.AddComponent<RawImage>();
        raw.color = Color.white;
        RectTransform rect = go.GetComponent<RectTransform>();
        rect.anchorMin = new Vector2(1, 1);
        rect.anchorMax = new Vector2(1, 1);
        rect.pivot = new Vector2(1, 1);
        rect.sizeDelta = fallbackViewSize;
        rect.anchoredPosition = new Vector2(fallbackViewOffset.x, yOffset - yWithin);
        return raw;
    }

    void ClearSensors()
    {
        for (int i = 0; i < _sensors.Count; i++)
        {
            TactileSensorInfo info = _sensors[i];
            if (info.vectorRawImage != null && info.ownsVectorRawImage && info.vectorRawImage.gameObject != null)
                Destroy(info.vectorRawImage.gameObject);
            else if (info.vectorRawImage != null)
                info.vectorRawImage.texture = null;

            if (info.magnitudeRawImage != null && info.ownsMagnitudeRawImage &&
                info.magnitudeRawImage.gameObject != null)
                Destroy(info.magnitudeRawImage.gameObject);
            else if (info.magnitudeRawImage != null)
                info.magnitudeRawImage.texture = null;

            if (info.vectorRt != null) Destroy(info.vectorRt);
            if (info.magnitudeRt != null) Destroy(info.magnitudeRt);

            if (info.markerMaterials != null)
            {
                for (int m = 0; m < info.markerMaterials.Length; m++)
                    if (info.markerMaterials[m] != null) Destroy(info.markerMaterials[m]);
            }
            if (info.arrowMaterials != null)
            {
                for (int m = 0; m < info.arrowMaterials.Length; m++)
                    if (info.arrowMaterials[m] != null) Destroy(info.arrowMaterials[m]);
            }
            if (info.rigRoot != null)
                Destroy(info.rigRoot);
        }
        _sensors.Clear();
        _activeSync = null;
        ClearAllSlots();
        DestroyFallbackCanvas();
    }

    void DestroyFallbackCanvas()
    {
        if (_fallbackCanvas == null) return;
        Destroy(_fallbackCanvas.gameObject);
        _fallbackCanvas = null;
    }

    bool IsBoundSlot(RawImage rawImage)
    {
        if (rawImage == null || viewSlots == null) return false;
        for (int i = 0; i < viewSlots.Length; i++)
            if (viewSlots[i] == rawImage) return true;
        return false;
    }

    public bool TryGetSlot(int index, out RawImage rawImage)
    {
        rawImage = null;
        if (viewSlots == null || index < 0 || index >= viewSlots.Length)
            return false;
        rawImage = viewSlots[index];
        return rawImage != null;
    }

    public void ClearAllSlots()
    {
        if (viewSlots == null) return;
        for (int i = 0; i < viewSlots.Length; i++)
            ClearSlot(i);
    }

    void ClearSlot(int index)
    {
        if (!TryGetSlot(index, out RawImage img)) return;
        img.texture = null;
        if (disableUnusedSlots) img.enabled = false;
    }

    public void ApplyUsedCount(int usedSlotCount)
    {
        if (viewSlots == null) return;
        for (int i = 0; i < viewSlots.Length; i++)
            if (i >= usedSlotCount) ClearSlot(i);
    }
}
