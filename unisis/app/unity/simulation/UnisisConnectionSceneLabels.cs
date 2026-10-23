using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

/// <summary>
/// World-space task boards: fixed-orientation plank with task text.
/// Visible only in single-workstation focus (after clicking a bench), not in god/region macro view.
/// </summary>
[DisallowMultipleComponent]
public class UnisisConnectionSceneLabels : MonoBehaviour
{
    const string LabelsRootName = "ConnectionSceneLabels";

    [SerializeField] float labelLiftHeight = 1.25f;
    [Tooltip("Fixed vertical offset from scene/mirage root origin to the board anchor.")]
    [SerializeField] float labelAnchorHeight = 0.35f;
    [Tooltip("Per-label lift random spread (0 = fixed height).")]
    [SerializeField] float regionOverviewLiftJitter = 0f;

    [Header("Task board (procedural plank)")]
    [SerializeField] float boardWidth = 0.62f;
    [SerializeField] float boardHeight = 0.16f;
    [SerializeField] float boardDepth = 0.045f;
    [SerializeField] Color boardColor = new Color(0.52f, 0.26f, 0.18f, 1f);
    [SerializeField] float textForwardInset = 0.004f;
    [SerializeField] float twoLineVerticalGap = 0.055f;
    [Tooltip("Extra yaw (degrees) applied on top of scene/mirror rotation so board front faces outward.")]
    [SerializeField] float boardYawFlipDegrees = 180f;

    const int DefaultLabelFontSize = 9;
    const float DefaultLabelCharacterSize = 0.0312f;

    static int s_labelFontSize = DefaultLabelFontSize;
    static float s_labelCharacterSize = DefaultLabelCharacterSize;

    /// <summary>Apply label typography from connections.yaml layout section (before instances spawn).</summary>
    public static void ApplyLayoutFromYaml(UnisisConnectionConfig.LayoutSettings layout)
    {
        if (layout == null)
            return;

        if (layout.HasLabelFontSize && layout.LabelFontSize > 0)
            s_labelFontSize = layout.LabelFontSize;
        if (layout.HasLabelScreenSize && layout.LabelScreenSize > 0f)
            s_labelCharacterSize = Mathf.Clamp(layout.LabelScreenSize * 0.1f, 0.02f, 0.12f);
    }

    Sync _sync;
    string _connectionLabel;
    string _connectionTask;
    Transform _labelsRoot;
    SceneLabelMarker _mainMarker;
    readonly Dictionary<string, SceneLabelMarker> _mirrorMarkers =
        new Dictionary<string, SceneLabelMarker>(StringComparer.Ordinal);
    Material _boardMaterial;
    Font _labelFont;

    static readonly HashSet<UnisisConnectionSceneLabels> s_instances = new HashSet<UnisisConnectionSceneLabels>();

    /// <summary>God-view manual toggle (N key) — no longer shows floating labels (region boards only).</summary>
    public static bool LabelsVisible { get; private set; }

    public static void ToggleLabelsVisible()
    {
        LabelsVisible = !LabelsVisible;
    }

    static bool IsWorkstationFocusMode()
    {
        return !UnisisFocusModeInput.IsGodView;
    }

    bool IsFocusedSync => _sync != null && _sync == Sync.DefaultSync;

    public static void RefreshAllBoardVisibility()
    {
        foreach (UnisisConnectionSceneLabels labels in s_instances)
        {
            if (labels != null)
                labels.ApplyLabelsVisibility();
        }
    }

    void OnEnable()
    {
        s_instances.Add(this);
        UnisisFocusModeInput.SceneFocusEntered += OnViewContextChanged;
        UnisisFocusModeInput.GodViewEntered += OnViewContextChanged;
        UnisisMapViewController.RegionViewChanged += OnViewContextChanged;
        UnisisMapViewController.SettingsApplied += OnViewContextChanged;
    }

    void OnDisable()
    {
        s_instances.Remove(this);
        UnisisFocusModeInput.SceneFocusEntered -= OnViewContextChanged;
        UnisisFocusModeInput.GodViewEntered -= OnViewContextChanged;
        UnisisMapViewController.RegionViewChanged -= OnViewContextChanged;
        UnisisMapViewController.SettingsApplied -= OnViewContextChanged;
    }

    void OnViewContextChanged()
    {
        ApplyLabelsVisibility();
    }

    sealed class SceneLabelMarker
    {
        public string TitleLine1;
        public string TitleLine2;
        public int RegionKey;
        public float LiftHeight;
        public Vector3 LabelOffset;
        public Transform Root;
        public Transform BoardRoot;
        public TextMesh TitleLine1Mesh;
        public TextMesh TitleLine2Mesh;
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

        if (!EnsureResources())
        {
            Debug.LogWarning(
                "[UnisisConnectionSceneLabels] No Lit shader (URP/HDRP) — skipping scene labels so Sync can still spawn.");
            enabled = false;
            return;
        }

        EnsureLabelsRoot();
        _mainMarker = CreateMarker(
            _connectionLabel,
            _connectionTask,
            entry.region,
            "main",
            entry.labelOffset);

        if (entry.mirrors != null)
        {
            for (int i = 0; i < entry.mirrors.Count; i++)
            {
                UnisisSceneMirrorEntry mirror = entry.mirrors[i];
                if (mirror == null)
                    continue;

                string mirrorKey = ResolveMirrorKey(mirror, i);
                int mirrorRegion = mirror.region != 0 ? mirror.region : entry.region;
                ResolveMirrorTitleLines(mirror, out string mirrorLine1, out string mirrorLine2);
                _mirrorMarkers[mirrorKey] = CreateMarker(
                    mirrorLine1,
                    mirrorLine2,
                    mirrorRegion,
                    mirrorKey,
                    mirror.labelOffset);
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
        if (!IsWorkstationFocusMode() || !IsFocusedSync || _mainMarker == null)
            return false;

        Transform focusedRoot = UnisisFocusModeInput.FocusedSceneRoot;
        return focusedRoot == null || IsMainFocusRoot(focusedRoot);
    }

    bool ShouldShowMirrorMarker(string mirrorKey)
    {
        if (!IsWorkstationFocusMode() || !IsFocusedSync)
            return false;
        if (!_mirrorMarkers.TryGetValue(mirrorKey, out SceneLabelMarker marker))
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
        Vector3 anchor = ComputeFixedLabelAnchor(focusRoot, _mainMarker != null ? _mainMarker.LabelOffset : Vector3.zero);
        UpdateMarker(_mainMarker, anchor, focusRoot);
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

            Vector3 anchor = ComputeFixedLabelAnchor(mount, marker.LabelOffset);
            UpdateMarker(marker, anchor, mount);
        });
    }

    Vector3 ComputeFixedLabelAnchor(Transform focusRoot, Vector3 labelOffset)
    {
        if (focusRoot == null)
            return Vector3.zero;
        Vector3 local = new Vector3(0f, labelAnchorHeight, 0f) + labelOffset;
        Vector3 anchor = focusRoot.position + focusRoot.rotation * local;
        // Bind only XZ of focus_look_at_offset (camera aim); keep board height independent.
        if (_sync != null)
        {
            Vector3 lookAt = _sync.focusLookAtWorldOffset;
            lookAt.y = 0f;
            anchor += focusRoot.rotation * lookAt;
        }
        return anchor;
    }

    void UpdateMarker(SceneLabelMarker marker, Vector3 anchorWorld, Transform focusRoot)
    {
        if (marker?.Root == null || focusRoot == null)
            return;

        marker.Root.position = anchorWorld;
        marker.Root.rotation = focusRoot.rotation * Quaternion.Euler(0f, boardYawFlipDegrees, 0f);

        float lift = marker.LiftHeight > 0f ? marker.LiftHeight : labelLiftHeight;
        if (marker.BoardRoot != null)
            marker.BoardRoot.localPosition = Vector3.up * lift;
    }

    SceneLabelMarker CreateMarker(
        string titleLine1,
        string titleLine2,
        int regionKey,
        string heightSeed,
        Vector3 labelOffset)
    {
        string markerName = string.IsNullOrWhiteSpace(titleLine2)
            ? titleLine1
            : $"{titleLine1} ({titleLine2})";
        if (string.IsNullOrWhiteSpace(markerName))
            markerName = heightSeed ?? "marker";

        float lift = ComputeLiftHeight(heightSeed ?? markerName);
        var markerGo = new GameObject(markerName);
        markerGo.transform.SetParent(_labelsRoot, false);

        var boardRoot = new GameObject("TaskBoard").transform;
        boardRoot.SetParent(markerGo.transform, false);
        boardRoot.localPosition = Vector3.up * lift;
        boardRoot.localRotation = Quaternion.identity;

        CreateBoardMesh(boardRoot);
        bool twoLines = !string.IsNullOrWhiteSpace(titleLine1) && !string.IsNullOrWhiteSpace(titleLine2);
        float halfGap = twoLines ? twoLineVerticalGap * 0.5f : 0f;
        float textZ = boardDepth * 0.5f + textForwardInset;
        TextMesh titleMesh = null;
        TextMesh taskMesh = null;
        if (!string.IsNullOrWhiteSpace(titleLine1))
            titleMesh = CreateLabelText(boardRoot, "TitleLine1", titleLine1, new Vector3(0f, halfGap, textZ));
        if (!string.IsNullOrWhiteSpace(titleLine2))
            taskMesh = CreateLabelText(boardRoot, "TitleLine2", titleLine2, new Vector3(0f, -halfGap, textZ));

        if (titleMesh == null && taskMesh == null)
            CreateLabelText(boardRoot, "Task", "—", new Vector3(0f, 0f, textZ));

        return new SceneLabelMarker
        {
            TitleLine1 = titleLine1,
            TitleLine2 = titleLine2 ?? "",
            RegionKey = regionKey,
            LiftHeight = lift,
            LabelOffset = labelOffset,
            Root = markerGo.transform,
            BoardRoot = boardRoot,
            TitleLine1Mesh = titleMesh,
            TitleLine2Mesh = taskMesh,
        };
    }

    void CreateBoardMesh(Transform boardRoot)
    {
        var boardGo = GameObject.CreatePrimitive(PrimitiveType.Cube);
        boardGo.name = "Plank";
        boardGo.transform.SetParent(boardRoot, false);
        boardGo.transform.localPosition = Vector3.zero;
        boardGo.transform.localRotation = Quaternion.identity;
        boardGo.transform.localScale = new Vector3(boardWidth, boardHeight, boardDepth);

        Collider col = boardGo.GetComponent<Collider>();
        if (col != null)
            Destroy(col);

        MeshRenderer renderer = boardGo.GetComponent<MeshRenderer>();
        renderer.sharedMaterial = _boardMaterial;
        renderer.shadowCastingMode = ShadowCastingMode.Off;
        renderer.receiveShadows = true;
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

    TextMesh CreateLabelText(Transform boardRoot, string objectName, string text, Vector3 localPos)
    {
        var textGo = new GameObject(objectName);
        textGo.transform.SetParent(boardRoot, false);
        textGo.transform.localPosition = localPos;
        textGo.transform.localRotation = Quaternion.identity;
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

    void ResolveMirrorTitleLines(UnisisSceneMirrorEntry mirror, out string line1, out string line2)
    {
        if (mirror != null && !string.IsNullOrWhiteSpace(mirror.task))
        {
            line1 = mirror.task.Trim();
            line2 = "";
            return;
        }

        line1 = _connectionLabel ?? "";
        line2 = _connectionTask ?? "";
    }

    void EnsureLabelsRoot()
    {
        if (_labelsRoot != null)
            return;

        var rootGo = new GameObject(LabelsRootName);
        _labelsRoot = rootGo.transform;
        _labelsRoot.SetParent(transform, false);
    }

    /// <returns>false when no usable shader — caller must skip labels without throwing.</returns>
    bool EnsureResources()
    {
        if (_boardMaterial == null)
        {
            Shader shader = FindLabelBoardShader();
            if (shader == null)
                return false;

            _boardMaterial = new Material(shader);
            if (_boardMaterial.HasProperty("_BaseColor"))
                _boardMaterial.SetColor("_BaseColor", boardColor);
            if (_boardMaterial.HasProperty("_Color"))
                _boardMaterial.SetColor("_Color", boardColor);
            if (_boardMaterial.HasProperty("_UnlitColor"))
                _boardMaterial.SetColor("_UnlitColor", boardColor);
        }

        if (_labelFont == null)
            _labelFont = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        return _boardMaterial != null;
    }

    static Shader FindLabelBoardShader()
    {
        var rp = UnityEngine.Rendering.GraphicsSettings.currentRenderPipeline;
        if (rp != null)
        {
            string n = rp.GetType().Name;
            if (n.IndexOf("HighDefinition", System.StringComparison.Ordinal) >= 0
                || n.IndexOf("HDRenderPipeline", System.StringComparison.Ordinal) >= 0)
            {
                Shader hdrp = Shader.Find("HDRP/Lit") ?? Shader.Find("HDRP/Unlit");
                if (hdrp != null)
                    return hdrp;
            }
        }

        return Shader.Find("Universal Render Pipeline/Lit")
            ?? Shader.Find("Universal Render Pipeline/Unlit")
            ?? Shader.Find("Standard")
            ?? Shader.Find("Unlit/Color");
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
        if (_boardMaterial != null)
            Destroy(_boardMaterial);
    }
}
