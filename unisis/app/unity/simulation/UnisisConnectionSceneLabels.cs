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

    [SerializeField] float lineHeight = 2.5f;
    [SerializeField] float lineWidth = 0.025f;
    [SerializeField] float labelCharWidth = 0.11f;
    [SerializeField] float labelPaddingX = 0.18f;
    [SerializeField] float labelPaddingY = 0.12f;
    [SerializeField] int labelFontSize = 48;
    [SerializeField] float labelCharacterSize = 0.045f;

    Sync _sync;
    string _connectionLabel;
    Transform _labelsRoot;
    SceneLabelMarker _mainMarker;
    readonly Dictionary<string, SceneLabelMarker> _mirrorMarkers =
        new Dictionary<string, SceneLabelMarker>(StringComparer.Ordinal);
    Material _lineMaterial;
    Material _backgroundMaterial;
    Font _labelFont;

    /// <summary>Global toggle for all connection scene labels (default off).</summary>
    public static bool LabelsVisible { get; private set; }

    public static void ToggleLabelsVisible()
    {
        LabelsVisible = !LabelsVisible;
    }

    sealed class SceneLabelMarker
    {
        public string Text;
        public Transform Root;
        public LineRenderer Line;
        public Transform LabelRoot;
        public Transform Background;
        public TextMesh TextMesh;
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

        EnsureResources();
        EnsureLabelsRoot();
        _mainMarker = CreateMarker($"{_connectionLabel}-Main");

        if (entry.mirrors != null)
        {
            for (int i = 0; i < entry.mirrors.Count; i++)
            {
                UnisisSceneMirrorEntry mirror = entry.mirrors[i];
                if (mirror == null)
                    continue;

                string mirrorKey = ResolveMirrorKey(mirror, i);
                string display = $"{_connectionLabel}-{mirrorKey}";
                _mirrorMarkers[mirrorKey] = CreateMarker(display);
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
        if (!LabelsVisible)
            return;

        UpdateMainMarker();
        UpdateMirrorMarkers();
    }

    void ApplyLabelsVisibility()
    {
        if (_labelsRoot != null)
            _labelsRoot.gameObject.SetActive(LabelsVisible);
    }

    void UpdateMainMarker()
    {
        GameObject sceneRoot = _sync.GetOrCreateUnisisSceneRoot();
        if (sceneRoot == null)
            return;

        Transform focusRoot = sceneRoot.transform;
        Vector3 boundsCenter = ComputeRendererBoundsCenter(focusRoot, focusRoot.position);
        Vector3 anchor = ApplyFocusLookAtOffset(focusRoot, boundsCenter);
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
            if (_mirrorMarkers.TryGetValue(mount.name, out SceneLabelMarker marker))
            {
                Vector3 boundsCenter = ComputeRendererBoundsCenter(mount, mount.position);
                Vector3 anchor = ApplyFocusLookAtOffset(mount, boundsCenter);
                UpdateMarker(marker, anchor);
            }
        });
    }

    Vector3 ApplyFocusLookAtOffset(Transform focusRoot, Vector3 baseAnchor)
    {
        if (focusRoot == null || _sync == null)
            return baseAnchor;
        return baseAnchor + focusRoot.rotation * _sync.focusLookAtWorldOffset;
    }

    void UpdateMarker(SceneLabelMarker marker, Vector3 anchorWorld)
    {
        if (marker?.Root == null)
            return;

        marker.Root.position = anchorWorld;
        if (marker.Line != null)
        {
            marker.Line.SetPosition(0, Vector3.zero);
            marker.Line.SetPosition(1, Vector3.up * lineHeight);
        }

        if (marker.LabelRoot != null)
        {
            marker.LabelRoot.localPosition = Vector3.up * lineHeight;
            FaceBillboard(marker.LabelRoot);
            FitBackground(marker);
        }
    }

    void FitBackground(SceneLabelMarker marker)
    {
        if (marker?.Background == null || marker.TextMesh == null)
            return;

        int charCount = string.IsNullOrEmpty(marker.Text) ? 1 : marker.Text.Length;
        float width = charCount * labelCharWidth + labelPaddingX * 2f;
        float height = labelCharacterSize * 1.6f + labelPaddingY * 2f;
        marker.Background.localScale = new Vector3(width, height, 1f);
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

    static Vector3 ComputeRendererBoundsCenter(Transform root, Vector3 fallback)
    {
        if (root == null)
            return fallback;

        Renderer[] renderers = root.GetComponentsInChildren<Renderer>(true);
        bool hasBounds = false;
        Bounds bounds = default;
        for (int i = 0; i < renderers.Length; i++)
        {
            Renderer r = renderers[i];
            if (r == null || !r.enabled || !r.gameObject.activeInHierarchy)
                continue;
            if (r is LineRenderer)
                continue;
            if (r.GetComponent<TextMesh>() != null)
                continue;

            if (!hasBounds)
            {
                bounds = r.bounds;
                hasBounds = true;
            }
            else
            {
                bounds.Encapsulate(r.bounds);
            }
        }

        return hasBounds ? bounds.center : fallback;
    }

    SceneLabelMarker CreateMarker(string text)
    {
        var markerGo = new GameObject(text);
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

        var textGo = new GameObject("Text");
        textGo.transform.SetParent(labelRoot, false);
        textGo.transform.localPosition = new Vector3(0f, 0f, -0.01f);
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

        return new SceneLabelMarker
        {
            Text = text,
            Root = markerGo.transform,
            Line = line,
            LabelRoot = labelRoot,
            Background = backgroundGo.transform,
            TextMesh = textMesh,
        };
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
