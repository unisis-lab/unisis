using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;

/// <summary>
/// Parallel to <see cref="CameraSensorViewUi"/>: bind RawImage pairs (vector + heatmap) per tactile sensor.
/// Vector view: pooled UI arrows (one per probe). Heatmap: native grid texture (e.g. 16x16), point-filtered upscale.
/// </summary>
public class TactileSensorViewUi : MonoBehaviour
{
    public const int SlotsPerSensor = 2;

    [Header("References")]
    [Tooltip("Optional. Leave empty on the Canvas UI — selection uses Sync.DefaultSync.")]
    public Sync sync;

    [Tooltip("Keep enabled on the Canvas host with View Slots bound.")]
    public bool bindToDefaultSync = true;

    [Header("View Slots")]
    [Tooltip("Pairs per tactile sensor: +0 vector field, +1 heatmap.")]
    public RawImage[] viewSlots = new RawImage[8];

    [Header("Unused Slots")]
    public bool disableUnusedSlots = true;

    [Header("Fallback Overlay (legacy; off by default — bind View Slots instead)")]
    public bool enableFallbackOverlay = false;
    public Vector2 fallbackViewSize = new Vector2(160, 120);
    public float fallbackViewSpacing = 10f;
    public Vector2 fallbackViewOffset = new Vector2(-20, -20);

    [Header("Vector Field (UI arrows)")]
    public Color vectorBackgroundColor = new Color(0.08f, 0.06f, 0.12f, 1f);
    public float probeDotSize = 6f;
    public float arrowShaftWidth = 2.5f;
    public float maxArrowLengthPixels = 22f;

    [Header("Debug")]
    public bool showDebugLog;

    static Sprite s_whiteSprite;

    sealed class ProbeArrowWidget
    {
        public RectTransform root;
        public Image dot;
        public RectTransform arrowRect;
        public Image arrowImage;
    }

    sealed class TactileSensorInfo
    {
        public string handleId;
        public string displayName;
        public Texture2D heatmapTexture;
        public RawImage vectorRawImage;
        public RawImage heatmapRawImage;
        public RectTransform vectorOverlay;
        public bool ownsVectorRawImage;
        public bool ownsHeatmapRawImage;
        public GameObject container;
        public Vector2[] probeNorm;
        public ProbeArrowWidget[] probes;
        public Color32[] heatmapPixels;
        public Vector3 ortho1;
        public Vector3 ortho2;
        public float maxMagnitude;
        public int heatmapGridSize;
        public float rangeU;
        public float rangeV;
        public float minU;
        public float minV;
        public float margin;
    }

    readonly List<TactileSensorInfo> _sensors = new List<TactileSensorInfo>();
    Canvas _fallbackCanvas;

    static readonly Dictionary<Sync, Sync.TactileSensorsMessage> s_pendingSensorsBySync =
        new Dictionary<Sync, Sync.TactileSensorsMessage>();
    static TactileSensorViewUi s_activeDisplayOwner;
    static TactileSensorViewUi s_displayHost;

    public bool IsDisplayHost()
    {
        return HasAnyBoundSlot();
    }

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

    void OnDisable()
    {
        Sync.DefaultSyncChanged -= OnDefaultSyncChanged;
        ReleaseActiveDisplayOwnership(this);
        ClearSensors();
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

    public void RefreshTactileViews()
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
        ApplyTactileSensorsInternal(message);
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
            TactileSensorViewUi other = all[i];
            if (other == null || other == this)
                continue;
            other.ClearSensors();
        }
        s_activeDisplayOwner = this;
    }

    void ApplyTactileSensorsInternal(Sync.TactileSensorsMessage message)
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
            {
                continue;
            }

            Vector3 normal = new Vector3(s.normal[0], s.normal[2], -s.normal[1]);
            Orthogonals(normal, out Vector3 ortho1, out Vector3 ortho2);

            int n = s.probe_positions.Length / 3;
            Vector2[] probeNorm = new Vector2[n];
            float minU = float.MaxValue;
            float maxU = float.MinValue;
            float minV = float.MaxValue;
            float maxV = float.MinValue;
            for (int k = 0; k < n; k++)
            {
                float x = s.probe_positions[k * 3];
                float y = s.probe_positions[k * 3 + 1];
                float z = s.probe_positions[k * 3 + 2];
                Vector3 p = new Vector3(x, z, -y);
                float u = Vector3.Dot(p, ortho1);
                float v = Vector3.Dot(p, ortho2);
                if (u < minU) minU = u;
                if (u > maxU) maxU = u;
                if (v < minV) minV = v;
                if (v > maxV) maxV = v;
            }

            float rangeU = Mathf.Max(maxU - minU, 1e-6f);
            float rangeV = Mathf.Max(maxV - minV, 1e-6f);
            float margin = 0.1f * Mathf.Max(rangeU, rangeV);
            float padU = rangeU + 2f * margin;
            float padV = rangeV + 2f * margin;
            float baseU = minU - margin;
            float baseV = minV - margin;

            for (int k = 0; k < n; k++)
            {
                float x = s.probe_positions[k * 3];
                float y = s.probe_positions[k * 3 + 1];
                float z = s.probe_positions[k * 3 + 2];
                Vector3 p = new Vector3(x, z, -y);
                float u = Vector3.Dot(p, ortho1);
                float v = Vector3.Dot(p, ortho2);
                probeNorm[k] = new Vector2((u - baseU) / padU, (v - baseV) / padV);
            }

            int gridSize = InferGridSize(n);

            var info = new TactileSensorInfo
            {
                handleId = s.handle_id ?? ("tactile_" + i),
                displayName = !string.IsNullOrEmpty(s.link_name) ? s.link_name : ("Tactile " + (i + 1)),
                probeNorm = probeNorm,
                ortho1 = ortho1,
                ortho2 = ortho2,
                maxMagnitude = s.max_magnitude > 0 ? s.max_magnitude : 1e-4f,
                heatmapGridSize = gridSize,
                rangeU = rangeU,
                rangeV = rangeV,
                minU = minU,
                minV = minV,
                margin = margin,
                heatmapTexture = new Texture2D(gridSize, gridSize, TextureFormat.RGBA32, false),
                heatmapPixels = new Color32[gridSize * gridSize],
            };
            info.heatmapTexture.filterMode = FilterMode.Point;
            info.heatmapTexture.wrapMode = TextureWrapMode.Clamp;

            int vectorSlot = sensorIndex * SlotsPerSensor;
            int heatmapSlot = vectorSlot + 1;

            RawImage vectorImage = AcquireRawImage(vectorSlot, useBoundSlots, sensorIndex, isHeatmap: false);
            RawImage heatmapImage = AcquireRawImage(heatmapSlot, useBoundSlots, sensorIndex, isHeatmap: true);
            info.vectorRawImage = vectorImage;
            info.heatmapRawImage = heatmapImage;
            info.ownsVectorRawImage = vectorImage != null && !IsBoundSlot(vectorImage);
            info.ownsHeatmapRawImage = heatmapImage != null && !IsBoundSlot(heatmapImage);

            if (vectorImage != null)
            {
                vectorImage.texture = null;
                vectorImage.color = vectorBackgroundColor;
                vectorImage.enabled = true;
                info.vectorOverlay = CreateVectorOverlay(vectorImage, info);
            }

            if (heatmapImage != null)
            {
                heatmapImage.texture = info.heatmapTexture;
                heatmapImage.color = Color.white;
                heatmapImage.enabled = true;
            }

            _sensors.Add(info);
            sensorIndex++;
        }

        if (useBoundSlots)
            ApplyUsedCount(sensorIndex * SlotsPerSensor);

        if (showDebugLog)
        {
            string target = useBoundSlots ? "designer view slots" : "fallback overlay";
            Debug.Log(
                $"[TactileSensorViewUi] {_sensors.Count} tactile sensor(s), UI arrow pools -> {target}");
        }
    }

    static int InferGridSize(int probeCount)
    {
        int side = Mathf.Max(1, Mathf.RoundToInt(Mathf.Sqrt(probeCount)));
        while (side * side < probeCount)
            side++;
        return side;
    }

    RectTransform CreateVectorOverlay(RawImage host, TactileSensorInfo info)
    {
        GameObject overlayGo = new GameObject("VectorOverlay");
        overlayGo.transform.SetParent(host.transform, false);
        RectTransform overlay = overlayGo.AddComponent<RectTransform>();
        StretchFull(overlay);

        int n = info.probeNorm.Length;
        info.probes = new ProbeArrowWidget[n];
        Sprite sprite = GetWhiteSprite();

        for (int i = 0; i < n; i++)
        {
            Vector2 norm = info.probeNorm[i];

            GameObject rootGo = new GameObject($"Probe_{i}");
            rootGo.transform.SetParent(overlay, false);
            RectTransform root = rootGo.AddComponent<RectTransform>();
            root.anchorMin = norm;
            root.anchorMax = norm;
            root.pivot = new Vector2(0.5f, 0.5f);
            root.anchoredPosition = Vector2.zero;
            root.sizeDelta = Vector2.zero;

            GameObject dotGo = new GameObject("Dot");
            dotGo.transform.SetParent(root, false);
            RectTransform dotRect = dotGo.AddComponent<RectTransform>();
            dotRect.anchorMin = new Vector2(0.5f, 0.5f);
            dotRect.anchorMax = new Vector2(0.5f, 0.5f);
            dotRect.pivot = new Vector2(0.5f, 0.5f);
            dotRect.anchoredPosition = Vector2.zero;
            dotRect.sizeDelta = new Vector2(probeDotSize, probeDotSize);
            Image dotImage = dotGo.AddComponent<Image>();
            dotImage.sprite = sprite;
            dotImage.raycastTarget = false;

            GameObject arrowGo = new GameObject("Arrow");
            arrowGo.transform.SetParent(root, false);
            RectTransform arrowRect = arrowGo.AddComponent<RectTransform>();
            arrowRect.anchorMin = new Vector2(0.5f, 0.5f);
            arrowRect.anchorMax = new Vector2(0.5f, 0.5f);
            arrowRect.pivot = new Vector2(0.5f, 0f);
            arrowRect.anchoredPosition = Vector2.zero;
            arrowRect.sizeDelta = new Vector2(arrowShaftWidth, maxArrowLengthPixels);
            Image arrowImage = arrowGo.AddComponent<Image>();
            arrowImage.sprite = sprite;
            arrowImage.raycastTarget = false;

            info.probes[i] = new ProbeArrowWidget
            {
                root = root,
                dot = dotImage,
                arrowRect = arrowRect,
                arrowImage = arrowImage,
            };
        }

        return overlay;
    }

    void ApplyTactileData(Sync.TactileDataEntry[] entries)
    {
        if (entries == null || _sensors.Count == 0)
            return;

        for (int e = 0; e < entries.Length; e++)
        {
            Sync.TactileDataEntry entry = entries[e];
            if (entry == null || entry.displacement == null || entry.displacement.Length < 3)
                continue;

            TactileSensorInfo info = null;
            for (int i = 0; i < _sensors.Count; i++)
            {
                if (_sensors[i].handleId == entry.handle_id)
                {
                    info = _sensors[i];
                    break;
                }
            }
            if (info == null || info.probes == null)
                continue;

            int n = info.probeNorm.Length;
            if (entry.displacement.Length / 3 != n)
                continue;

            UpdateProbeArrows(info, entry.displacement);
            UpdateHeatmap(info, entry.displacement);
        }
    }

    void UpdateProbeArrows(TactileSensorInfo info, float[] displacement)
    {
        int n = info.probes.Length;
        float scaleFactor = info.maxMagnitude > 1e-12f ? (maxArrowLengthPixels / info.maxMagnitude) : 0f;

        for (int i = 0; i < n; i++)
        {
            ProbeArrowWidget widget = info.probes[i];
            if (widget == null || widget.dot == null || widget.arrowRect == null)
                continue;

            float dx = displacement[i * 3];
            float dy = displacement[i * 3 + 1];
            float dz = displacement[i * 3 + 2];
            Vector3 disp = new Vector3(dx, dz, -dy);
            float mag = disp.magnitude;
            float t = info.maxMagnitude > 0f ? Mathf.Clamp01(mag / info.maxMagnitude) : 0f;
            Color color = MagnitudeToPlasmaColor(t);
            widget.dot.color = color;
            widget.arrowImage.color = color;

            if (mag <= 1e-9f)
            {
                widget.arrowRect.gameObject.SetActive(false);
                continue;
            }

            float du = Vector3.Dot(disp, info.ortho1);
            float dv = Vector3.Dot(disp, info.ortho2);
            float dirLen = Mathf.Sqrt(du * du + dv * dv);
            if (dirLen < 1e-9f)
            {
                widget.arrowRect.gameObject.SetActive(false);
                continue;
            }

            float lenPx = Mathf.Max(4f, Mathf.Min(maxArrowLengthPixels, scaleFactor * mag));
            widget.arrowRect.sizeDelta = new Vector2(arrowShaftWidth, lenPx);
            float angleDeg = Mathf.Atan2(dv, du) * Mathf.Rad2Deg;
            widget.arrowRect.localRotation = Quaternion.Euler(0f, 0f, angleDeg - 90f);
            widget.arrowRect.gameObject.SetActive(true);
        }
    }

    static void UpdateHeatmap(TactileSensorInfo info, float[] displacement)
    {
        if (info.heatmapTexture == null || info.heatmapPixels == null)
            return;

        int n = info.probeNorm.Length;
        int grid = info.heatmapGridSize;
        Color32[] pixels = info.heatmapPixels;
        Color32 bg = new Color32(5, 8, 20, 255);
        for (int p = 0; p < pixels.Length; p++)
            pixels[p] = bg;

        for (int i = 0; i < n; i++)
        {
            float dx = displacement[i * 3];
            float dy = displacement[i * 3 + 1];
            float dz = displacement[i * 3 + 2];
            Vector3 disp = new Vector3(dx, dz, -dy);
            float mag = disp.magnitude;
            float t = info.maxMagnitude > 0f ? Mathf.Clamp01(mag / info.maxMagnitude) : 0f;

            int gx = i % grid;
            int gy = i / grid;
            if (gy >= grid)
                continue;
            pixels[gy * grid + gx] = (Color32)MagnitudeToPlasmaColor(t);
        }

        info.heatmapTexture.SetPixels32(pixels);
        info.heatmapTexture.Apply(false);
    }

    static Sprite GetWhiteSprite()
    {
        if (s_whiteSprite != null)
            return s_whiteSprite;
        Texture2D tex = new Texture2D(1, 1, TextureFormat.RGBA32, false);
        tex.SetPixel(0, 0, Color.white);
        tex.Apply(false);
        s_whiteSprite = Sprite.Create(tex, new Rect(0, 0, 1, 1), new Vector2(0.5f, 0.5f), 1f);
        return s_whiteSprite;
    }

    static void StretchFull(RectTransform rect)
    {
        rect.anchorMin = Vector2.zero;
        rect.anchorMax = Vector2.one;
        rect.offsetMin = Vector2.zero;
        rect.offsetMax = Vector2.zero;
        rect.pivot = new Vector2(0.5f, 0.5f);
    }

    RawImage AcquireRawImage(int index, bool useBoundSlots, int sensorIndex, bool isHeatmap)
    {
        if (useBoundSlots)
            return TryGetSlot(index, out RawImage bound) ? bound : null;
        if (!enableFallbackOverlay)
            return null;
        return CreateFallbackRawImage(sensorIndex, isHeatmap);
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
        CanvasScaler scaler = canvasObj.AddComponent<CanvasScaler>();
        scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
        scaler.referenceResolution = new Vector2(1920, 1080);
        scaler.matchWidthOrHeight = 0.5f;
        canvasObj.AddComponent<GraphicRaycaster>();
    }

    RawImage CreateFallbackRawImage(int sensorIndex, bool isHeatmap)
    {
        EnsureFallbackCanvas();

        float strideY = (fallbackViewSize.y * 2f) + fallbackViewSpacing;
        float yOffset = fallbackViewOffset.y - (sensorIndex * strideY);
        float yWithin = isHeatmap ? 0f : fallbackViewSize.y;

        GameObject rawImageObj = new GameObject(
            isHeatmap ? $"TactileHeatmap_{sensorIndex}" : $"TactileVector_{sensorIndex}");
        rawImageObj.transform.SetParent(_fallbackCanvas.transform, false);
        RawImage rawImage = rawImageObj.AddComponent<RawImage>();
        rawImage.color = Color.white;
        RectTransform rect = rawImageObj.GetComponent<RectTransform>();
        rect.anchorMin = new Vector2(1, 1);
        rect.anchorMax = new Vector2(1, 1);
        rect.pivot = new Vector2(1, 1);
        rect.sizeDelta = fallbackViewSize;
        rect.anchoredPosition = new Vector2(fallbackViewOffset.x, yOffset - yWithin);
        return rawImage;
    }

    void ClearSensors()
    {
        for (int i = 0; i < _sensors.Count; i++)
        {
            TactileSensorInfo info = _sensors[i];
            if (info.vectorOverlay != null)
                Destroy(info.vectorOverlay.gameObject);

            if (info.vectorRawImage != null && info.ownsVectorRawImage && info.vectorRawImage.gameObject != null)
                Destroy(info.vectorRawImage.gameObject);
            else if (info.vectorRawImage != null)
            {
                info.vectorRawImage.texture = null;
                info.vectorRawImage.color = Color.white;
            }

            if (info.heatmapRawImage != null && info.ownsHeatmapRawImage && info.heatmapRawImage.gameObject != null)
                Destroy(info.heatmapRawImage.gameObject);
            else if (info.heatmapRawImage != null)
                info.heatmapRawImage.texture = null;

            if (info.heatmapTexture != null)
                Destroy(info.heatmapTexture);
            if (info.container != null)
                Destroy(info.container);
        }
        _sensors.Clear();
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

    static void Orthogonals(Vector3 normal, out Vector3 ortho1, out Vector3 ortho2)
    {
        Vector3 n = normal.normalized;
        if (Mathf.Abs(n.y) < 0.5f)
            ortho1 = new Vector3(-n.x * n.y, 1f - n.y * n.y, -n.z * n.y);
        else
            ortho1 = new Vector3(-n.x * n.z, -n.y * n.z, 1f - n.z * n.z);
        ortho1 = ortho1.normalized;
        ortho2 = Vector3.Cross(n, ortho1);
    }

    static Color MagnitudeToPlasmaColor(float t)
    {
        t = Mathf.Clamp01(t);
        if (t <= 0.25f)
        {
            float s = t / 0.25f;
            return Color.Lerp(new Color(0.05f, 0.03f, 0.53f), new Color(0.28f, 0.02f, 0.72f), s);
        }
        if (t <= 0.5f)
        {
            float s = (t - 0.25f) / 0.25f;
            return Color.Lerp(new Color(0.28f, 0.02f, 0.72f), new Color(0.77f, 0.11f, 0.49f), s);
        }
        if (t <= 0.75f)
        {
            float s = (t - 0.5f) / 0.25f;
            return Color.Lerp(new Color(0.77f, 0.11f, 0.49f), new Color(0.98f, 0.44f, 0.17f), s);
        }
        float u = (t - 0.75f) / 0.25f;
        return Color.Lerp(new Color(0.98f, 0.44f, 0.17f), new Color(0.94f, 0.98f, 0.13f), u);
    }
}
