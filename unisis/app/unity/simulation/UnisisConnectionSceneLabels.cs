using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

/// <summary>
/// World-space labels for connection sub-scenes: vertical line + semi-transparent tag
/// (e.g. Rizon-Main, Rizon-Mirage_1). Skips background connections such as LabEnvironment.
/// </summary>
[DisallowMultipleComponent]
public class UnisisConnectionSceneLabels : MonoBehaviour
{
    const string LabelsRootName = "ConnectionSceneLabels";

    [SerializeField] float labelLiftHeight = 1.2f;
    [SerializeField] float lineWidth = 0.012f;
    [Tooltip("Fixed vertical offset from scene/mirage root origin to the label anchor.")]
    [SerializeField] float labelAnchorHeight = 0.32f;
    [Tooltip("Vertical white connector from anchor to label. Also shown in region overview (far camera).")]
    [SerializeField] bool showConnectorLine = false;
    [SerializeField] float labelCharWidth = 0.077f;
    [SerializeField] float labelPaddingX = 0.096f;
    [SerializeField] float labelPaddingY = 0.07f;
    [SerializeField] int labelFontSize = 34;
    [SerializeField] float labelCharacterSize = 0.0312f;
    [Tooltip("Extra gap between the two text lines (world units).")]
    [SerializeField] float labelLineGap = 0.085f;
    [Tooltip("Fixed semi-transparent panel height (two-line labels).")]
    [SerializeField] float fixedTwoLineBackgroundHeight = 0.3f;
    [Tooltip("Fixed semi-transparent panel height (single-line labels).")]
    [SerializeField] float fixedOneLineBackgroundHeight = 0.19f;
    [Tooltip("Per-label lift random spread in region overview (fraction of labelLiftHeight).")]
    [SerializeField] float regionOverviewLiftJitter = 0.38f;

    const int DefaultLabelFontSize = 34;
    const float DefaultLabelCharacterSize = 0.0312f;
    const float DefaultLabelScreenSize = 0.1f;

    static int s_labelFontSize = DefaultLabelFontSize;
    static float s_labelCharacterSize = DefaultLabelCharacterSize;
    static float s_labelScreenSize = DefaultLabelScreenSize;

    /// <summary>Apply label typography from connections.yaml layout section (before instances spawn).</summary>
    public static void ApplyLayoutFromYaml(UnisisConnectionConfig.LayoutSettings layout)
    {
        if (layout == null)
            return;

        if (layout.HasLabelFontSize && layout.LabelFontSize > 0)
            s_labelFontSize = layout.LabelFontSize;
        if (layout.HasLabelScreenSize && layout.LabelScreenSize > 0f)
            s_labelScreenSize = layout.LabelScreenSize;
    }

    Sync _sync;
    string _connectionLabel;
    string _connectionTask;
    Transform _labelsRoot;
    SceneLabelMarker _mainMarker;
    readonly Dictionary<string, SceneLabelMarker> _mirrorMarkers =
        new Dictionary<string, SceneLabelMarker>(StringComparer.Ordinal);
    Material _lineMaterial;
    Material _backgroundMaterial;
    Font _labelFont;

    /// <summary>God-view manual toggle (N key): show all labels while in global mode.</summary>
    public static bool LabelsVisible { get; private set; }

    public static void ToggleLabelsVisible()
    {
        LabelsVisible = !LabelsVisible;
    }

    static bool IsGodViewLabelMode => UnisisFocusModeInput.IsGodView;

    static bool IsGlobalPanoramaView()
    {
        UnisisMapViewController map = UnisisMapViewController.Instance;
        return map != null && map.IsGlobalPanoramaView;
    }

    static bool IsRegionOverviewView()
    {
        UnisisMapViewController map = UnisisMapViewController.Instance;
        return map != null && map.IsRegionOverviewView;
    }

    static bool ActiveRegionMatches(int markerRegion)
    {
        if (markerRegion <= 0)
            return false;
        UnisisMapViewController map = UnisisMapViewController.Instance;
        return map != null && map.ActiveRegionKey == markerRegion;
    }

    bool IsFocusedSync => !IsGodViewLabelMode && _sync != null && _sync == Sync.DefaultSync;

    bool ShowAllMarkersInGodView => IsGodViewLabelMode && LabelsVisible && !IsGlobalPanoramaView();

    sealed class SceneLabelMarker
    {
        public string TitleLine1;
        public string TitleLine2;
        public int RegionKey;
        public float LiftHeight;
        public Transform Root;
        public LineRenderer Line;
        public Transform LabelRoot;
        public Transform Background;
        public TextMesh TitleLine1Mesh;
        public TextMesh TitleLine2Mesh;
        public bool BackgroundFitted;
    }

    public static bool IsBackgroundConnection(UnisisConnectionEntry entry)
    {
        if (entry == null)
            return true;

        if (!string.IsNullOrWhiteSpace(entry.label) &&
            entry.label.Trim().Equals("LabEnvironment", StringComparison.OrdinalIgnoreCase))
            return true;

        if (!string.IsNullOrWhiteSpace(entry.cacheProfile) &&
            entry.cacheProfile.Trim().Equals("lab_environment", StringComparison.OrdinalIgnoreCase))
            return true;

        return false;
    }

    public void Configure(Sync sync, UnisisConnectionEntry entry)
    {
        _sync = sync;
        ClearAll();

        if (sync == null || entry == null || IsBackgroundConnection(entry))
        {
            enabled = false;
            return;
        }

        _connectionLabel = string.IsNullOrWhiteSpace(entry.label) ? "" : entry.label.Trim();
        _connectionTask = string.IsNullOrWhiteSpace(entry.task) ? "" : entry.task.Trim();

        EnsureResources();
        EnsureLabelsRoot();
        _mainMarker = CreateMarker(_connectionLabel, _connectionTask, entry.region, "main");

        if (entry.mirrors != null)
        {
            for (int i = 0; i < entry.mirrors.Count; i++)
            {
                UnisisSceneMirrorEntry mirror = entry.mirrors[i];
                if (mirror == null)
                    continue;

                string mirrorKey = ResolveMirrorKey(mirror, i);
                int mirrorRegion = mirror.region != 0 ? mirror.region : entry.region;
                _mirrorMarkers[mirrorKey] = CreateMarker(
                    _connectionLabel,
                    _connectionTask,
                    mirrorRegion,
                    mirrorKey);
            }
        }

        ApplyLabelsVisibility();
        enabled = true;
    }

    void LateUpdate()
    {
        if (_sync == null || _mainMarker == null)
            return;

        ApplyLabelsVisibility();

        if (_mainMarker.Root != null && _mainMarker.Root.gameObject.activeInHierarchy)
            UpdateMainMarker();

        if (_mirrorMarkers.Count > 0)
            UpdateMirrorMarkers();
    }

    void ApplyLabelsVisibility()
    {
        if (_labelsRoot == null)
            return;

        bool showMain = ShouldShowMainMarker();
        bool anyMirror = false;

        SetMarkerVisible(_mainMarker, showMain);

        foreach (KeyValuePair<string, SceneLabelMarker> kv in _mirrorMarkers)
        {
            bool showMirror = ShouldShowMirrorMarker(kv.Key);
            SetMarkerVisible(kv.Value, showMirror);
            if (showMirror)
                anyMirror = true;
        }

        _labelsRoot.gameObject.SetActive(showMain || anyMirror);
    }

    bool ShouldShowMainMarker()
    {
        if (IsGlobalPanoramaView())
            return false;
        if (IsRegionOverviewView())
            return _mainMarker != null && ActiveRegionMatches(_mainMarker.RegionKey);
        if (ShowAllMarkersInGodView)
            return true;
        if (!IsFocusedSync)
            return false;

        Transform focusedRoot = UnisisFocusModeInput.FocusedSceneRoot;
        return focusedRoot == null || IsMainFocusRoot(focusedRoot);
    }

    bool ShouldShowMirrorMarker(string mirrorKey)
    {
        if (IsGlobalPanoramaView())
            return false;
        if (IsRegionOverviewView())
        {
            if (!_mirrorMarkers.TryGetValue(mirrorKey, out SceneLabelMarker marker))
                return false;
            return ActiveRegionMatches(marker.RegionKey);
        }
        if (ShowAllMarkersInGodView)
            return true;
        if (!IsFocusedSync)
            return false;

        Transform focusedRoot = UnisisFocusModeInput.FocusedSceneRoot;
        if (focusedRoot == null || IsMainFocusRoot(focusedRoot))
            return false;

        return string.Equals(focusedRoot.name, mirrorKey, StringComparison.Ordinal);
    }

    bool IsMainFocusRoot(Transform focusedRoot)
    {
        if (focusedRoot == null || _sync == null)
            return true;

        GameObject sceneRootGo = _sync.GetOrCreateUnisisSceneRoot();
        Transform mainRoot = sceneRootGo != null ? sceneRootGo.transform : null;
        if (mainRoot == null)
            return true;
        if (focusedRoot == mainRoot)
            return true;
        return focusedRoot.IsChildOf(mainRoot);
    }

    static void SetMarkerVisible(SceneLabelMarker marker, bool visible)
    {
        if (marker?.Root != null)
            marker.Root.gameObject.SetActive(visible);
    }

    void UpdateMainMarker()
    {
        GameObject sceneRoot = _sync.GetOrCreateUnisisSceneRoot();
        if (sceneRoot == null)
            return;

        Transform focusRoot = sceneRoot.transform;
        Vector3 anchor = ComputeFixedLabelAnchor(focusRoot);
        UpdateMarker(_mainMarker, anchor);
    }

    void UpdateMirrorMarkers()
    {
        if (_mirrorMarkers.Count == 0)
            return;

        SyncMirageRenderer.ForEachMountRoot(_sync, mount =>
        {
            if (mount == null)
                return;
            if (!_mirrorMarkers.TryGetValue(mount.name, out SceneLabelMarker marker))
                return;
            if (marker.Root == null || !marker.Root.gameObject.activeInHierarchy)
                return;

            Vector3 anchor = ComputeFixedLabelAnchor(mount);
            UpdateMarker(marker, anchor);
        });
    }

    Vector3 ApplyFocusLookAtOffset(Transform focusRoot, Vector3 baseAnchor)
    {
        if (focusRoot == null || _sync == null)
            return baseAnchor;
        return baseAnchor + focusRoot.rotation * _sync.focusLookAtWorldOffset;
    }

    Vector3 ComputeFixedLabelAnchor(Transform focusRoot)
    {
        if (focusRoot == null)
            return Vector3.zero;
        Vector3 anchor = focusRoot.position + focusRoot.rotation * new Vector3(0f, labelAnchorHeight, 0f);
        return ApplyFocusLookAtOffset(focusRoot, anchor);
    }

    void UpdateMarker(SceneLabelMarker marker, Vector3 anchorWorld)
    {
        if (marker?.Root == null)
            return;

        marker.Root.position = anchorWorld;
        float lift = IsRegionOverviewView()
            ? (marker.LiftHeight > 0f ? marker.LiftHeight : labelLiftHeight)
            : labelLiftHeight;
        bool drawConnector = showConnectorLine || IsRegionOverviewView();

        if (marker.Line != null)
        {
            marker.Line.enabled = drawConnector;
            if (drawConnector)
            {
                marker.Line.SetPosition(0, Vector3.zero);
                marker.Line.SetPosition(1, Vector3.up * lift);
            }
        }

        if (marker.LabelRoot != null)
        {
            marker.LabelRoot.localPosition = Vector3.up * lift;
            FaceBillboard(marker.LabelRoot);
            ApplyConstantScreenScale(marker.LabelRoot);
        }
    }

    void ApplyConstantScreenScale(Transform labelRoot)
    {
        if (labelRoot == null)
            return;

        Camera cam = ResolveLabelCamera();
        if (cam == null)
        {
            labelRoot.localScale = Vector3.one;
            return;
        }

        float distance = Vector3.Distance(cam.transform.position, labelRoot.position);
        // scale ∝ distance → on-screen size ≈ characterSize * label_screen_size (constant).
        float scale = Mathf.Max(distance * s_labelScreenSize, 0.01f);
        labelRoot.localScale = new Vector3(scale, scale, scale);
    }

    static Camera ResolveLabelCamera()
    {
        Camera cam = UnisisFocusModeInput.LastViewCamera;
        if (cam != null)
            return cam;
        return Camera.main;
    }

    float SingleLineWorldHeight => s_labelCharacterSize * 1.55f;

    float ComputeTwoLineHalfOffset()
    {
        return (SingleLineWorldHeight + labelLineGap) * 0.5f;
    }

    void FitBackground(SceneLabelMarker marker)
    {
        if (marker?.Background == null || marker.BackgroundFitted)
            return;

        string line1 = marker.TitleLine1 ?? "";
        string line2 = marker.TitleLine2 ?? "";
        int widthChars = Mathf.Max(line1.Length, line2.Length);
        if (widthChars < 1)
            widthChars = 1;

        float width = widthChars * labelCharWidth + labelPaddingX * 2f;
        bool twoLines = !string.IsNullOrWhiteSpace(line2);
        float height = twoLines ? fixedTwoLineBackgroundHeight : fixedOneLineBackgroundHeight;
        marker.Background.localScale = new Vector3(width, height, 1f);
        marker.BackgroundFitted = true;
    }

    void FaceBillboard(Transform labelRoot)
    {
        Camera cam = ResolveLabelCamera();
        if (cam == null || labelRoot == null)
            return;

        Vector3 toCamera = cam.transform.position - labelRoot.position;
        if (toCamera.sqrMagnitude < 1e-6f)
            return;

        labelRoot.rotation = Quaternion.LookRotation(toCamera.normalized, Vector3.up)
            * Quaternion.Euler(0f, 180f, 0f);
    }

    SceneLabelMarker CreateMarker(string titleLine1, string titleLine2, int regionKey, string heightSeed)
    {
        string markerName = string.IsNullOrWhiteSpace(titleLine2)
            ? titleLine1
            : $"{titleLine1} ({titleLine2})";
        if (string.IsNullOrWhiteSpace(markerName))
            markerName = heightSeed ?? "marker";

        float lift = ComputeLiftHeight(heightSeed ?? markerName);
        var markerGo = new GameObject(markerName);
        markerGo.transform.SetParent(_labelsRoot, false);

        var lineGo = new GameObject("Line");
        lineGo.transform.SetParent(markerGo.transform, false);
        LineRenderer line = lineGo.AddComponent<LineRenderer>();
        line.useWorldSpace = false;
        line.positionCount = 2;
        line.startWidth = lineWidth;
        line.endWidth = lineWidth;
        line.numCapVertices = 4;
        line.shadowCastingMode = ShadowCastingMode.Off;
        line.receiveShadows = false;
        line.material = _lineMaterial;
        line.startColor = Color.white;
        line.endColor = Color.white;
        line.enabled = showConnectorLine;

        var labelRoot = new GameObject("Label").transform;
        labelRoot.SetParent(markerGo.transform, false);

        GameObject backgroundGo = GameObject.CreatePrimitive(PrimitiveType.Quad);
        backgroundGo.name = "Background";
        backgroundGo.transform.SetParent(labelRoot, false);
        backgroundGo.transform.localPosition = Vector3.zero;
        Collider bgCollider = backgroundGo.GetComponent<Collider>();
        if (bgCollider != null)
            Destroy(bgCollider);
        MeshRenderer bgRenderer = backgroundGo.GetComponent<MeshRenderer>();
        bgRenderer.sharedMaterial = _backgroundMaterial;
        bgRenderer.shadowCastingMode = ShadowCastingMode.Off;
        bgRenderer.receiveShadows = false;

        bool twoLines = !string.IsNullOrWhiteSpace(titleLine2);
        float halfOffset = twoLines ? ComputeTwoLineHalfOffset() : 0f;
        TextMesh titleMesh = CreateLabelText(labelRoot, "TitleLine1", titleLine1, halfOffset);
        TextMesh taskMesh = null;
        if (twoLines)
            taskMesh = CreateLabelText(labelRoot, "TitleLine2", titleLine2, -halfOffset);

        var marker = new SceneLabelMarker
        {
            TitleLine1 = titleLine1,
            TitleLine2 = titleLine2 ?? "",
            RegionKey = regionKey,
            LiftHeight = lift,
            Root = markerGo.transform,
            Line = line,
            LabelRoot = labelRoot,
            Background = backgroundGo.transform,
            TitleLine1Mesh = titleMesh,
            TitleLine2Mesh = taskMesh,
        };
        FitBackground(marker);
        return marker;
    }

    float ComputeLiftHeight(string seed)
    {
        float jitter = Mathf.Clamp(regionOverviewLiftJitter, 0f, 1f);
        float t = StableRandom01(seed);
        float mul = 1f + (t * 2f - 1f) * jitter;
        return Mathf.Max(labelLiftHeight * mul, labelLiftHeight * 0.55f);
    }

    static float StableRandom01(string seed)
    {
        if (string.IsNullOrEmpty(seed))
            return 0.5f;
        unchecked
        {
            int hash = 17;
            for (int i = 0; i < seed.Length; i++)
                hash = hash * 31 + seed[i];
            return (hash & 0x7FFFFFFF) / (float)int.MaxValue;
        }
    }

    TextMesh CreateLabelText(Transform labelRoot, string objectName, string text, float localY)
    {
        var textGo = new GameObject(objectName);
        textGo.transform.SetParent(labelRoot, false);
        textGo.transform.localPosition = new Vector3(0f, localY, -0.01f);
        TextMesh textMesh = textGo.AddComponent<TextMesh>();
        textMesh.text = text;
        textMesh.font = _labelFont;
        textMesh.fontSize = s_labelFontSize;
        textMesh.characterSize = s_labelCharacterSize;
        textMesh.anchor = TextAnchor.MiddleCenter;
        textMesh.alignment = TextAlignment.Center;
        textMesh.color = Color.white;
        MeshRenderer textRenderer = textGo.GetComponent<MeshRenderer>();
        textRenderer.shadowCastingMode = ShadowCastingMode.Off;
        textRenderer.receiveShadows = false;
        return textMesh;
    }

    static string ResolveMirrorKey(UnisisSceneMirrorEntry mirror, int index)
    {
        if (!string.IsNullOrWhiteSpace(mirror.label))
            return mirror.label.Trim();
        return $"Mirage_{index}";
    }

    void EnsureLabelsRoot()
    {
        if (_labelsRoot != null)
            return;

        var rootGo = new GameObject(LabelsRootName);
        _labelsRoot = rootGo.transform;
        _labelsRoot.SetParent(transform, false);
    }

    void EnsureResources()
    {
        if (_lineMaterial == null)
        {
            Shader lineShader = Shader.Find("Sprites/Default") ?? Shader.Find("Unlit/Color");
            _lineMaterial = new Material(lineShader);
            _lineMaterial.color = Color.white;
        }

        if (_backgroundMaterial == null)
            _backgroundMaterial = CreateSemiTransparentBackgroundMaterial();

        if (_labelFont == null)
            _labelFont = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
    }

    static Material CreateSemiTransparentBackgroundMaterial()
    {
        Shader shader = Shader.Find("Universal Render Pipeline/Unlit")
            ?? Shader.Find("Unlit/Color")
            ?? Shader.Find("Sprites/Default");
        var mat = new Material(shader);
        Color c = new Color(0f, 0f, 0f, 0.6f);
        if (mat.HasProperty("_BaseColor"))
            mat.SetColor("_BaseColor", c);
        else
            mat.color = c;

        if (mat.HasProperty("_Surface"))
            mat.SetFloat("_Surface", 1f);
        if (mat.HasProperty("_Blend"))
            mat.SetFloat("_Blend", 0f);
        if (mat.HasProperty("_SrcBlend"))
            mat.SetFloat("_SrcBlend", (float)BlendMode.SrcAlpha);
        if (mat.HasProperty("_DstBlend"))
            mat.SetFloat("_DstBlend", (float)BlendMode.OneMinusSrcAlpha);
        if (mat.HasProperty("_ZWrite"))
            mat.SetFloat("_ZWrite", 0f);

        mat.renderQueue = 3000;
        return mat;
    }

    void ClearAll()
    {
        _mainMarker = null;
        _mirrorMarkers.Clear();
        if (_labelsRoot != null)
        {
            Destroy(_labelsRoot.gameObject);
            _labelsRoot = null;
        }
    }

    void OnDestroy()
    {
        ClearAll();
        if (_lineMaterial != null)
            Destroy(_lineMaterial);
        if (_backgroundMaterial != null)
            Destroy(_backgroundMaterial);
    }
}
