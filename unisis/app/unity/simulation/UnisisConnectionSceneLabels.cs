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

    [SerializeField] float labelLiftHeight = 0.95f;
    [SerializeField] float lineWidth = 0.012f;
    [Tooltip("Fixed vertical offset from scene/mirage root origin to the label anchor.")]
    [SerializeField] float labelAnchorHeight = 0.32f;
    [Tooltip("Vertical white connector from anchor to label. Off by default.")]
    [SerializeField] bool showConnectorLine = false;
    [SerializeField] float labelCharWidth = 0.077f;
    [SerializeField] float labelPaddingX = 0.096f;
    [SerializeField] float labelPaddingY = 0.048f;
    [SerializeField] int labelFontSize = 34;
    [SerializeField] float labelCharacterSize = 0.0312f;
    [Tooltip("Extra gap between the two text lines (world units).")]
    [SerializeField] float labelLineGap = 0.075f;
    [Tooltip("Fixed semi-transparent panel height (two-line labels).")]
    [SerializeField] float fixedTwoLineBackgroundHeight = 0.2f;
    [Tooltip("Fixed semi-transparent panel height (single-line labels).")]
    [SerializeField] float fixedOneLineBackgroundHeight = 0.13f;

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

    bool IsFocusedSync => !IsGodViewLabelMode && _sync != null && _sync == Sync.DefaultSync;

    bool ShowAllMarkersInGodView => IsGodViewLabelMode && LabelsVisible;

    sealed class SceneLabelMarker
    {
        public string TitleLine1;
        public string TitleLine2;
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

        _connectionLabel = string.IsNullOrWhiteSpace(entry.label)
            ? $"Port{entry.port}"
            : entry.label.Trim();
        _connectionTask = string.IsNullOrWhiteSpace(entry.task) ? "" : entry.task.Trim();

        EnsureResources();
        EnsureLabelsRoot();
        _mainMarker = CreateMarker(_connectionLabel, _connectionTask);

        if (entry.mirrors != null)
        {
            for (int i = 0; i < entry.mirrors.Count; i++)
            {
                UnisisSceneMirrorEntry mirror = entry.mirrors[i];
                if (mirror == null)
                    continue;

                string mirrorKey = ResolveMirrorKey(mirror, i);
                _mirrorMarkers[mirrorKey] = CreateMarker(_connectionLabel, _connectionTask);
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
        if (ShowAllMarkersInGodView)
            return true;
        if (!IsFocusedSync)
            return false;

        Transform focusedRoot = UnisisFocusModeInput.FocusedSceneRoot;
        return focusedRoot == null || IsMainFocusRoot(focusedRoot);
    }

    bool ShouldShowMirrorMarker(string mirrorKey)
    {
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
        if (marker.Line != null)
        {
            marker.Line.enabled = showConnectorLine;
            if (showConnectorLine)
            {
                marker.Line.SetPosition(0, Vector3.zero);
                marker.Line.SetPosition(1, Vector3.up * labelLiftHeight);
            }
        }

        if (marker.LabelRoot != null)
        {
            marker.LabelRoot.localPosition = Vector3.up * labelLiftHeight;
            FaceBillboard(marker.LabelRoot);
        }
    }

    float SingleLineWorldHeight => labelCharacterSize * 1.55f;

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
        Camera cam = Camera.main;
        if (cam == null || labelRoot == null)
            return;

        Vector3 toCamera = cam.transform.position - labelRoot.position;
        if (toCamera.sqrMagnitude < 1e-6f)
            return;

        labelRoot.rotation = Quaternion.LookRotation(toCamera.normalized, Vector3.up)
            * Quaternion.Euler(0f, 180f, 0f);
    }

    SceneLabelMarker CreateMarker(string titleLine1, string titleLine2)
    {
        string markerName = string.IsNullOrWhiteSpace(titleLine2)
            ? titleLine1
            : $"{titleLine1} ({titleLine2})";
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

    TextMesh CreateLabelText(Transform labelRoot, string objectName, string text, float localY)
    {
        var textGo = new GameObject(objectName);
        textGo.transform.SetParent(labelRoot, false);
        textGo.transform.localPosition = new Vector3(0f, localY, -0.01f);
        TextMesh textMesh = textGo.AddComponent<TextMesh>();
        textMesh.text = text;
        textMesh.font = _labelFont;
        textMesh.fontSize = labelFontSize;
        textMesh.characterSize = labelCharacterSize;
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
