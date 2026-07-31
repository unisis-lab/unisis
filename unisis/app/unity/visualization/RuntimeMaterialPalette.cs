using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.EventSystems;
using UnityEngine.UI;

/// <summary>
/// Runtime material palette: loads Materials from Resources, grid of thumbnail tiles + names, drag onto mesh.
/// </summary>
public class RuntimeMaterialPalette : MonoBehaviour
{
    [Header("Source")]
    [Tooltip("Path under Assets/Resources, e.g. RuntimeMaterials")]
    public string resourcesPath = "RuntimeMaterials";

    [Header("Picking / Colliders")]
    public bool ensureMeshCollidersOnStart = true;

    [Header("UI")]
    [Tooltip("If false, palette stays hidden until e.g. PiP material toolbar toggle opens it.")]
    public bool visibleOnStart = false;
    [Tooltip(
        "If true, Visible On Start is ignored and the panel stays hidden until the PiP fullscreen material chip opens it. Turn off when using this palette standalone (no PiP).")]
    public bool deferVisibilityUntilPiPMaterialToolbar = false;
    public Vector2 panelMargin = new Vector2(12, 12);
    public int fontSize = 14;
    public int gridColumns = 2;
    [Tooltip("Each tile: preview square + label below.")]
    public float tilePreviewSize = 72f;
    public float tileLabelHeight = 22f;
    public float tileSpacing = 8f;
    public bool showDebugLog = false;

    public enum PreviewMode
    {
        TextureOrColorFallback,
        RenderSphere3D
    }

    [Header("Preview")]
    public PreviewMode previewMode = PreviewMode.TextureOrColorFallback;
    [Tooltip("Resolution for 3D sphere previews (per material). Higher = nicer, slower.")]
    public int previewResolution = 128;
    [Tooltip("How many previews to bake per frame at startup.")]
    public int previewsPerFrame = 2;

    [Header("Apply Behavior")]
    public bool applyToSubmeshWhenPossible = true;

    private static readonly int IdBaseColor = Shader.PropertyToID("_BaseColor");
    private static readonly int IdColor = Shader.PropertyToID("_Color");
    private static readonly int IdEmissionColor = Shader.PropertyToID("_EmissionColor");

    /// <summary>Hover highlight while dragging a material (shared across all palette instances).</summary>
    private static Renderer s_dragHoverRenderer;
    private static MaterialPropertyBlock s_dragHoverMpb;

    private Canvas _rootCanvas;
    private RectTransform _panelRt;
    private InputField _search;
    private RectTransform _contentRt;
    private ScrollRect _scroll;
    private GridLayoutGroup _grid;
    // Hard-coded UI size (not exposed as public inspector knobs).
    private static readonly Vector2 kPanelSize = new Vector2(380, 920);
    private readonly List<Material> _materials = new List<Material>();
    private readonly List<RuntimeMaterialPaletteEntry> _entries = new List<RuntimeMaterialPaletteEntry>();
    private static Font _builtinFont;
    private readonly Dictionary<Material, Texture2D> _previewCache = new Dictionary<Material, Texture2D>();
    private SpherePreviewBaker _sphereBaker;
    private Coroutine _previewBakeRoutine;
    /// <summary>
    /// Prototype for "restore default Lit" palette tile (matches Sync fallback when defaultMeshMaterial is unset).
    /// Apply clones this so each renderer does not share one instance.
    /// </summary>
    private Material _paletteDefaultLitTemplate;
    private static bool s_applyOverridesCoroutineRunning;

    private void OnDestroy()
    {
        if (_paletteDefaultLitTemplate != null)
        {
            Destroy(_paletteDefaultLitTemplate);
            _paletteDefaultLitTemplate = null;
        }
    }

    /// <summary>Scene palette for toolbar / drag-apply UI (not the headless apply-only instance).</summary>
    public static RuntimeMaterialPalette EnsureForToolbar()
    {
        RuntimeMaterialPalette[] all = UnityEngine.Object.FindObjectsOfType<RuntimeMaterialPalette>(true);
        for (int i = 0; i < all.Length; i++)
        {
            RuntimeMaterialPalette p = all[i];
            if (p == null || !p.gameObject.scene.IsValid())
                continue;
            if ((p.hideFlags & HideFlags.HideAndDontSave) != 0)
                continue;
            return p;
        }

        var go = new GameObject("RuntimeMaterialPalette");
        return go.AddComponent<RuntimeMaterialPalette>();
    }

    private void Awake()
    {
        UnisisMaterialOverrideStore.LoadFromDiskIntoSession(this);
    }

    private void Start()
    {
        EnsureEventSystem();
        if (!s_applyOverridesCoroutineRunning)
        {
            s_applyOverridesCoroutineRunning = true;
            StartCoroutine(ApplyMaterialOverridesWhenReady());
        }

        // EnsureUIReady (PiP material chip) may have built UI before this Start(); never clobber visibility then.
        if (_panelRt != null)
        {
            if (ensureMeshCollidersOnStart)
                EnsureMeshColliders();
            RequestPreviewBake();
            return;
        }

        if (ensureMeshCollidersOnStart)
            EnsureMeshColliders();
        LoadMaterials();
        try
        {
            BuildUI();
            bool show = visibleOnStart && !deferVisibilityUntilPiPMaterialToolbar;
            SetVisible(show);
            RequestPreviewBake();
        }
        catch (Exception e)
        {
            Debug.LogError($"[RuntimeMaterialPalette] UI init failed (disabling): {e.GetType().Name}: {e.Message}\n{e.StackTrace}");
            enabled = false;
        }
    }

    public bool IsPanelVisible =>
        _rootCanvas != null && _rootCanvas.gameObject.activeSelf;

    public void SetVisible(bool on)
    {
        if (_rootCanvas == null)
        {
            if (_panelRt != null)
                _panelRt.gameObject.SetActive(on);
            if (on)
                RequestPreviewBake();
            return;
        }
        if (!on)
        {
            _rootCanvas.gameObject.SetActive(false);
            return;
        }
        _rootCanvas.gameObject.SetActive(true);
        if (_panelRt != null)
            _panelRt.gameObject.SetActive(true);
        RefreshAllTilePreviews();
        RequestPreviewBake();
    }

    private void RefreshAllTilePreviews()
    {
        for (int i = 0; i < _entries.Count; i++)
        {
            RuntimeMaterialPaletteEntry e = _entries[i];
            if (e == null || e.material == null || e.previewRaw == null)
                continue;
            if (previewMode == PreviewMode.RenderSphere3D
                && _previewCache.TryGetValue(e.material, out Texture2D baked)
                && baked != null)
                continue;
            ApplyMaterialPreviewToRawImage(e.material, e.previewRaw);
        }
    }

    private void OnEnable()
    {
        RequestPreviewBake();
    }

    /// <summary>
    /// Lazily builds UI before <see cref="SetVisible"/> so callers (e.g. PiP toolbar) work even if this
    /// component's <c>Start</c> has not run yet.
    /// </summary>
    public void EnsureUIReady()
    {
        if (_panelRt != null)
        {
            RequestPreviewBake();
            return;
        }
        EnsureEventSystem();
        if (ensureMeshCollidersOnStart)
            EnsureMeshColliders();
        LoadMaterials();
        try
        {
            BuildUI();
            RequestPreviewBake();
        }
        catch (Exception e)
        {
            Debug.LogError($"[RuntimeMaterialPalette] EnsureUIReady failed: {e.GetType().Name}: {e.Message}\n{e.StackTrace}");
        }
    }

    private void LoadMaterials()
    {
        _materials.Clear();
        try
        {
            var mats = Resources.LoadAll<Material>(resourcesPath);
            if (mats != null) _materials.AddRange(mats);
        }
        catch (Exception e)
        {
            Debug.LogWarning($"[RuntimeMaterialPalette] Load failed Resources/{resourcesPath}: {e.Message}");
        }
        _materials.Sort((a, b) => string.Compare(a != null ? a.name : "", b != null ? b.name : "", StringComparison.OrdinalIgnoreCase));
        EnsurePaletteDefaultLitTemplate();
        if (_paletteDefaultLitTemplate != null && (_materials.Count == 0 || _materials[0] != _paletteDefaultLitTemplate))
            _materials.Insert(0, _paletteDefaultLitTemplate);

        Debug.Log($"[RuntimeMaterialPalette] Loaded {_materials.Count} material(s) from Resources/{resourcesPath} (+ default Lit)");
    }

    /// <summary>
    /// Same pipeline heuristic as Sync.GetLitShaderForCurrentPipeline / CreateOrCloneMeshMaterial fallback.
    /// </summary>
    private static Shader GetLitShaderForCurrentPipeline()
    {
        var rp = GraphicsSettings.currentRenderPipeline;
        if (rp != null)
        {
            string name = rp.GetType().Name;
            if (name.Contains("HighDefinition") || name.Contains("HDRenderPipeline"))
            {
                Shader s = Shader.Find("HDRP/Lit");
                if (s != null) return s;
                s = Shader.Find("HDRP/Simple Lit");
                if (s != null) return s;
            }
            if (name.Contains("Universal"))
            {
                Shader s = Shader.Find("Universal Render Pipeline/Lit");
                if (s != null) return s;
                s = Shader.Find("Universal Render Pipeline/Simple Lit");
                if (s != null) return s;
            }
        }
        Shader fallback = Shader.Find("Standard");
        return fallback != null ? fallback : Shader.Find("Legacy Shaders/Diffuse");
    }

    private static void ApplyDoubleSidedToPaletteMaterial(Material mat)
    {
        if (mat == null) return;
        if (mat.HasProperty("_Cull"))
            mat.SetInt("_Cull", (int)UnityEngine.Rendering.CullMode.Off);
        if (mat.HasProperty("_CullMode"))
            mat.SetInt("_CullMode", 0);
        if (mat.HasProperty("_DoubleSidedEnable"))
            mat.SetFloat("_DoubleSidedEnable", 1f);
        if (mat.HasProperty("_DoubleSidedNormalMode"))
            mat.SetFloat("_DoubleSidedNormalMode", 0f);
    }

    private void EnsurePaletteDefaultLitTemplate()
    {
        if (_paletteDefaultLitTemplate != null) return;
        Shader litShader = GetLitShaderForCurrentPipeline();
        if (litShader == null)
        {
            Debug.LogWarning("[RuntimeMaterialPalette] No Lit shader for current pipeline; default palette tile unavailable.");
            return;
        }
        _paletteDefaultLitTemplate = new Material(litShader)
        {
            name = "Default (Lit)"
        };
        ApplyDoubleSidedToPaletteMaterial(_paletteDefaultLitTemplate);
    }

    private void EnsureMeshColliders()
    {
        int added = 0;
        foreach (var mf in GameObject.FindObjectsOfType<MeshFilter>())
        {
            if (mf == null || mf.sharedMesh == null) continue;
            if (mf.GetComponentInParent<Canvas>() != null) continue;
            MeshCollider mc = mf.GetComponent<MeshCollider>();
            if (mc != null && mc.sharedMesh != null) continue;
            try
            {
                if (mc == null) mc = mf.gameObject.AddComponent<MeshCollider>();
                mc.sharedMesh = mf.sharedMesh;
                added++;
            }
            catch { /* ignore */ }
        }
        if (showDebugLog) Debug.Log($"[RuntimeMaterialPalette] Added {added} MeshCollider(s)");
    }

    private void BuildUI()
    {
        if (_panelRt != null) return;

        _rootCanvas = CreateOverlayCanvas();

        GameObject panelGo = new GameObject("RuntimeMaterialPalette");
        panelGo.transform.SetParent(_rootCanvas.transform, false);
        _panelRt = panelGo.AddComponent<RectTransform>();
        _panelRt.anchorMin = new Vector2(0, 1);
        _panelRt.anchorMax = new Vector2(0, 1);
        _panelRt.pivot = new Vector2(0, 1);
        _panelRt.sizeDelta = kPanelSize;
        _panelRt.anchoredPosition = new Vector2(panelMargin.x, -(panelMargin.y + 100f));

        var panelBg = panelGo.AddComponent<Image>();
        panelBg.color = new Color(0f, 0f, 0f, 1f);
        panelGo.AddComponent<CanvasGroup>();

        float padL = 10f, padR = 10f, padT = 10f, padB = 10f, gap = 8f;
        float headerH = 26f;
        float searchH = 30f;
        float closeSize = 24f;
        float headerSearchBlock = padT + headerH + gap + searchH + gap;

        // Header
        var headerGo = new GameObject("Header");
        headerGo.transform.SetParent(panelGo.transform, false);
        var headerRt = headerGo.AddComponent<RectTransform>();
        headerRt.anchorMin = new Vector2(0, 1);
        headerRt.anchorMax = new Vector2(1, 1);
        headerRt.pivot = new Vector2(0.5f, 1f);
        headerRt.offsetMin = new Vector2(padL, -(padT + headerH));
        headerRt.offsetMax = new Vector2(-(padR + closeSize + 4f), -padT);
        var headerTxt = headerGo.AddComponent<Text>();
        headerTxt.font = GetBuiltinFont();
        headerTxt.fontSize = Mathf.Max(12, fontSize + 2);
        headerTxt.alignment = TextAnchor.MiddleLeft;
        headerTxt.color = Color.white;
        headerTxt.text = "Materials (drag tile to mesh)";

        PiPLightDirectionGizmo.CreatePanelCloseButton(
            panelGo.transform,
            () => SetVisible(false),
            closeSize,
            padT,
            padR);

        // Search
        var searchGo = new GameObject("Search");
        searchGo.transform.SetParent(panelGo.transform, false);
        var searchRt = searchGo.AddComponent<RectTransform>();
        searchRt.anchorMin = new Vector2(0, 1);
        searchRt.anchorMax = new Vector2(1, 1);
        searchRt.pivot = new Vector2(0.5f, 1f);
        float searchTop = padT + headerH + gap;
        searchRt.offsetMin = new Vector2(padL, -(searchTop + searchH));
        searchRt.offsetMax = new Vector2(-padR, -searchTop);
        searchGo.AddComponent<Image>().color = new Color(0f, 0f, 0f, 0.25f);
        _search = searchGo.AddComponent<InputField>();
        _search.lineType = InputField.LineType.SingleLine;

        var st = CreateTextChild(searchGo.transform, "Text", "");
        st.alignment = TextAnchor.MiddleLeft;
        st.fontSize = fontSize;
        st.color = Color.white;
        st.rectTransform.offsetMin = new Vector2(8, 0);
        st.rectTransform.offsetMax = new Vector2(-8, 0);
        _search.textComponent = st;

        var sph = CreateTextChild(searchGo.transform, "Placeholder", "Search…");
        sph.alignment = TextAnchor.MiddleLeft;
        sph.fontSize = fontSize;
        sph.color = new Color(1f, 1f, 1f, 0.45f);
        sph.rectTransform.offsetMin = new Vector2(8, 0);
        sph.rectTransform.offsetMax = new Vector2(-8, 0);
        _search.placeholder = sph;
        _search.onValueChanged.AddListener(OnSearchChanged);

        // Scroll
        var scrollGo = new GameObject("Scroll");
        scrollGo.transform.SetParent(panelGo.transform, false);
        var scrollRt = scrollGo.AddComponent<RectTransform>();
        scrollRt.anchorMin = new Vector2(0, 0);
        scrollRt.anchorMax = new Vector2(1, 1);
        scrollRt.pivot = new Vector2(0.5f, 0.5f);
        scrollRt.offsetMin = new Vector2(padL, padB);
        scrollRt.offsetMax = new Vector2(-padR, -headerSearchBlock);

        scrollGo.AddComponent<Image>().color = new Color(0f, 0f, 0f, 0.15f);
        _scroll = scrollGo.AddComponent<ScrollRect>();
        _scroll.horizontal = false;
        _scroll.vertical = true;
        _scroll.movementType = ScrollRect.MovementType.Clamped;

        var viewportGo = new GameObject("Viewport");
        viewportGo.transform.SetParent(scrollGo.transform, false);
        var viewportRt = viewportGo.AddComponent<RectTransform>();
        viewportRt.anchorMin = Vector2.zero;
        viewportRt.anchorMax = Vector2.one;
        viewportRt.offsetMin = new Vector2(4, 4);
        viewportRt.offsetMax = new Vector2(-4, -4);
        viewportGo.AddComponent<Image>().color = new Color(0, 0, 0, 0.02f);
        var mask = viewportGo.AddComponent<Mask>();
        mask.showMaskGraphic = false;

        var contentGo = new GameObject("Content");
        contentGo.transform.SetParent(viewportGo.transform, false);
        _contentRt = contentGo.AddComponent<RectTransform>();
        // Stretch full width of viewport, height grows with grid (see RefreshContentHeight).
        _contentRt.anchorMin = new Vector2(0, 1);
        _contentRt.anchorMax = new Vector2(1, 1);
        _contentRt.pivot = new Vector2(0.5f, 1);
        _contentRt.anchoredPosition = Vector2.zero;
        _contentRt.offsetMin = new Vector2(0, 0);
        _contentRt.offsetMax = new Vector2(0, 0);

        float cellW = (kPanelSize.x - padL - padR - 8) / Mathf.Max(1, gridColumns) - tileSpacing;
        float cellH = tilePreviewSize + tileLabelHeight + 4;
        _grid = contentGo.AddComponent<GridLayoutGroup>();
        _grid.cellSize = new Vector2(Mathf.Max(80f, cellW), cellH);
        _grid.spacing = new Vector2(tileSpacing, tileSpacing);
        _grid.padding = new RectOffset(4, 4, 4, 4);
        _grid.startCorner = GridLayoutGroup.Corner.UpperLeft;
        _grid.startAxis = GridLayoutGroup.Axis.Horizontal;
        _grid.childAlignment = TextAnchor.UpperLeft;
        _grid.constraint = GridLayoutGroup.Constraint.FixedColumnCount;
        _grid.constraintCount = Mathf.Max(1, gridColumns);

        _scroll.viewport = viewportRt;
        _scroll.content = _contentRt;

        // Add a visible vertical scrollbar (right side).
        var sbGo = new GameObject("Scrollbar");
        sbGo.transform.SetParent(scrollGo.transform, false);
        var sbRt = sbGo.AddComponent<RectTransform>();
        sbRt.anchorMin = new Vector2(1, 0);
        sbRt.anchorMax = new Vector2(1, 1);
        sbRt.pivot = new Vector2(1, 0.5f);
        sbRt.offsetMin = new Vector2(-14, 4);
        sbRt.offsetMax = new Vector2(-4, -4);
        sbGo.AddComponent<Image>().color = new Color(0f, 0f, 0f, 0.35f);
        var sb = sbGo.AddComponent<Scrollbar>();
        sb.direction = Scrollbar.Direction.BottomToTop;

        var handleGo = new GameObject("Handle");
        handleGo.transform.SetParent(sbGo.transform, false);
        var handleRt = handleGo.AddComponent<RectTransform>();
        handleRt.anchorMin = Vector2.zero;
        handleRt.anchorMax = Vector2.one;
        handleRt.offsetMin = new Vector2(2, 2);
        handleRt.offsetMax = new Vector2(-2, -2);
        handleGo.AddComponent<Image>().color = new Color(1f, 1f, 1f, 0.55f);
        sb.targetGraphic = handleGo.GetComponent<Image>();
        sb.handleRect = handleRt;

        _scroll.verticalScrollbar = sb;
        _scroll.verticalScrollbarVisibility = ScrollRect.ScrollbarVisibility.AutoHideAndExpandViewport;
        _scroll.verticalScrollbarSpacing = -2f;

        BuildEntries();
        RefreshContentHeight();

        Canvas.ForceUpdateCanvases();
        LayoutRebuilder.ForceRebuildLayoutImmediate(_panelRt);
        LayoutRebuilder.ForceRebuildLayoutImmediate(_contentRt);

        panelGo.SetActive(false);
        if (_rootCanvas != null)
            _rootCanvas.gameObject.SetActive(false);
    }

    private void RefreshContentHeight()
    {
        int n = 0;
        for (int i = 0; i < _entries.Count; i++)
            if (_entries[i] != null && _entries[i].gameObject.activeSelf) n++;
        if (n == 0)
        {
            _contentRt.sizeDelta = new Vector2(0, 40f);
            return;
        }
        int cols = Mathf.Max(1, gridColumns);
        int rows = Mathf.CeilToInt(n / (float)cols);
        float h = _grid.padding.top + _grid.padding.bottom
                  + rows * _grid.cellSize.y
                  + Mathf.Max(0, rows - 1) * _grid.spacing.y;
        _contentRt.sizeDelta = new Vector2(0, h);
    }

    private void BuildEntries()
    {
        foreach (var e in _entries)
            if (e != null) Destroy(e.gameObject);
        _entries.Clear();

        foreach (var mat in _materials)
        {
            if (mat == null) continue;

            var tile = new GameObject($"Mat_{mat.name}");
            tile.transform.SetParent(_contentRt, false);

            var bg = tile.AddComponent<Image>();
            bg.color = new Color(0.15f, 0.15f, 0.15f, 0.9f);

            var le = tile.AddComponent<LayoutElement>();
            le.minWidth = _grid.cellSize.x;
            le.minHeight = _grid.cellSize.y;

            // Preview: backing + border + RawImage (separate GameObjects — one Graphic each)
            var prevGo = new GameObject("Preview");
            prevGo.transform.SetParent(tile.transform, false);
            var prevRt = prevGo.AddComponent<RectTransform>();
            prevRt.anchorMin = new Vector2(0.5f, 1f);
            prevRt.anchorMax = new Vector2(0.5f, 1f);
            prevRt.pivot = new Vector2(0.5f, 1f);
            prevRt.sizeDelta = new Vector2(tilePreviewSize, tilePreviewSize);
            prevRt.anchoredPosition = new Vector2(0, -4f);

            var borderGo = new GameObject("Border");
            borderGo.transform.SetParent(prevGo.transform, false);
            var brt = borderGo.AddComponent<RectTransform>();
            brt.anchorMin = Vector2.zero;
            brt.anchorMax = Vector2.one;
            brt.offsetMin = new Vector2(-2, -2);
            brt.offsetMax = new Vector2(2, 2);
            borderGo.AddComponent<Image>().color = new Color(0.4f, 0.4f, 0.4f, 1f);

            var backGo = new GameObject("Back");
            backGo.transform.SetParent(prevGo.transform, false);
            var bkRt = backGo.AddComponent<RectTransform>();
            bkRt.anchorMin = Vector2.zero;
            bkRt.anchorMax = Vector2.one;
            bkRt.offsetMin = Vector2.zero;
            bkRt.offsetMax = Vector2.zero;
            backGo.AddComponent<Image>().color = new Color(0.08f, 0.08f, 0.08f, 1f);

            var rawGo = new GameObject("Thumb");
            rawGo.transform.SetParent(prevGo.transform, false);
            var rwRt = rawGo.AddComponent<RectTransform>();
            rwRt.anchorMin = Vector2.zero;
            rwRt.anchorMax = Vector2.one;
            rwRt.offsetMin = new Vector2(2, 2);
            rwRt.offsetMax = new Vector2(-2, -2);
            var raw = rawGo.AddComponent<RawImage>();
            ApplyMaterialPreviewToRawImage(mat, raw);

            var lblGo = new GameObject("Label");
            lblGo.transform.SetParent(tile.transform, false);
            var lblRt = lblGo.AddComponent<RectTransform>();
            lblRt.anchorMin = new Vector2(0, 0);
            lblRt.anchorMax = new Vector2(1, 0);
            lblRt.pivot = new Vector2(0.5f, 0f);
            lblRt.offsetMin = new Vector2(4, 2);
            lblRt.offsetMax = new Vector2(-4, tileLabelHeight + 2);
            var lbl = lblGo.AddComponent<Text>();
            lbl.font = GetBuiltinFont();
            lbl.fontSize = fontSize - 1;
            lbl.alignment = TextAnchor.MiddleCenter;
            lbl.color = new Color(0.95f, 0.95f, 0.95f);
            lbl.horizontalOverflow = HorizontalWrapMode.Wrap;
            lbl.verticalOverflow = VerticalWrapMode.Truncate;
            lbl.text = mat.name.Length > 18 ? mat.name.Substring(0, 15) + "…" : mat.name;

            var entry = tile.AddComponent<RuntimeMaterialPaletteEntry>();
            entry.owner = this;
            entry.canvasRoot = _rootCanvas;
            entry.material = mat;
            entry.bypassSearchFilterAlwaysShow = _paletteDefaultLitTemplate != null && ReferenceEquals(mat, _paletteDefaultLitTemplate);
            entry.label = lbl;
            entry.previewRaw = raw;
            _entries.Add(entry);
        }

        ApplySearchFilter(_search != null ? _search.text : "");
        RefreshContentHeight();
    }

    internal static void ApplyMaterialPreviewToRawImage(Material mat, RawImage raw)
    {
        if (mat == null || raw == null) return;
        Texture tex = mat.mainTexture;
        if (tex == null) tex = SafeGetTexture(mat, "_Albedo");
        if (tex == null) tex = SafeGetTexture(mat, "_BaseMap");
        if (tex == null) tex = SafeGetTexture(mat, "_MainTex");

        Color tint = Color.white;
        if (mat.HasProperty("_BaseColor")) tint = mat.GetColor("_BaseColor");
        else if (mat.HasProperty("_Color")) tint = mat.GetColor("_Color");

        raw.texture = tex;
        raw.color = tex != null ? Color.white : tint;
    }

    private void EnsureSphereBaker()
    {
        if (_sphereBaker != null) return;
        _sphereBaker = new SpherePreviewBaker(previewResolution);
    }

    private bool NeedsPreviewBake()
    {
        if (previewMode != PreviewMode.RenderSphere3D || _entries.Count == 0)
            return false;
        for (int i = 0; i < _entries.Count; i++)
        {
            RuntimeMaterialPaletteEntry e = _entries[i];
            if (e == null || e.material == null || e.previewRaw == null)
                continue;
            if (e.previewRaw.texture == null)
                return true;
        }
        return false;
    }

    private void RequestPreviewBake()
    {
        if (!isActiveAndEnabled || previewMode != PreviewMode.RenderSphere3D || _entries.Count == 0)
            return;
        if (!NeedsPreviewBake())
            return;
        EnsureSphereBaker();
        if (_previewBakeRoutine != null)
            StopCoroutine(_previewBakeRoutine);
        _previewBakeRoutine = StartCoroutine(BakeAllSpherePreviewsCoroutine());
    }

    private System.Collections.IEnumerator BakeAllSpherePreviewsCoroutine()
    {
        int bakedThisFrame = 0;
        for (int i = 0; i < _entries.Count; i++)
        {
            RuntimeMaterialPaletteEntry e = _entries[i];
            if (e == null || e.material == null || e.previewRaw == null) continue;
            if (e.previewRaw.texture != null) continue;

            if (_previewCache.TryGetValue(e.material, out Texture2D cached) && cached != null)
            {
                e.previewRaw.texture = cached;
                e.previewRaw.color = Color.white;
                continue;
            }

            Texture2D tex = null;
            try
            {
                tex = _sphereBaker.Bake(e.material);
            }
            catch (Exception ex)
            {
                Debug.LogWarning($"[RuntimeMaterialPalette] Sphere preview bake failed for {e.material.name}: {ex.Message}");
            }

            if (tex != null)
            {
                _previewCache[e.material] = tex;
                e.previewRaw.texture = tex;
                e.previewRaw.color = Color.white;
            }
            else
            {
                ApplyMaterialPreviewToRawImage(e.material, e.previewRaw);
            }

            bakedThisFrame++;
            if (bakedThisFrame >= Mathf.Max(1, previewsPerFrame))
            {
                bakedThisFrame = 0;
                yield return null;
            }
        }
        _previewBakeRoutine = null;
    }

    internal static void EnsureUrpCameraData(Camera camera)
    {
        if (camera == null || GraphicsSettings.currentRenderPipeline == null) return;

        const string urpTypeName =
            "UnityEngine.Rendering.Universal.UniversalAdditionalCameraData, Unity.RenderPipelines.Universal.Runtime";
        System.Type urpType = System.Type.GetType(urpTypeName);
        if (urpType == null) return;
        if (camera.GetComponent(urpType) != null) return;
        var data = camera.gameObject.AddComponent(urpType);
        var prop = urpType.GetProperty("renderShadows");
        if (prop != null && prop.CanWrite)
            prop.SetValue(data, false);
    }

    private static Texture SafeGetTexture(Material mat, string prop)
    {
        try
        {
            if (mat.HasProperty(prop)) return mat.GetTexture(prop);
        }
        catch { }
        return null;
    }

    private void OnSearchChanged(string q) => ApplySearchFilter(q);

    private void ApplySearchFilter(string q)
    {
        q = (q ?? "").Trim();
        for (int i = 0; i < _entries.Count; i++)
        {
            var e = _entries[i];
            if (e == null) continue;
            bool show = string.IsNullOrEmpty(q)
                        || e.bypassSearchFilterAlwaysShow
                        || (e.material != null && e.material.name.IndexOf(q, StringComparison.OrdinalIgnoreCase) >= 0);
            e.gameObject.SetActive(show);
        }
        RefreshContentHeight();
    }

    /// <summary>Ray from the camera whose viewport contains this screen pixel.</summary>
    internal static bool TryScreenPointToWorldRay(Vector2 screenPixel, out Ray ray)
    {
        return UnisisScreenPick.TryScreenPointToRay(screenPixel, out ray);
    }

    internal static void UpdateDragHoverFromScreen(Vector2 screenPixel)
    {
        UnisisScreenPick.EnsureMeshCollidersForPicking();

        Renderer r = null;
        if (TryScreenPointToWorldRay(screenPixel, out Ray ray))
        {
            if (Physics.Raycast(ray, out RaycastHit hit, 100000f, Physics.DefaultRaycastLayers, QueryTriggerInteraction.Ignore))
            {
                if (hit.collider != null && hit.collider.GetComponentInParent<Canvas>() == null)
                    r = hit.collider.GetComponentInParent<Renderer>();
            }
        }
        SetStaticDragHoverRenderer(r);
    }

    internal static void ClearDragHover()
    {
        if (s_dragHoverRenderer == null) return;
        int n = s_dragHoverRenderer.sharedMaterials != null ? s_dragHoverRenderer.sharedMaterials.Length : 0;
        for (int i = 0; i < n; i++)
            s_dragHoverRenderer.SetPropertyBlock(null, i);
        s_dragHoverRenderer = null;
    }

    private static void SetStaticDragHoverRenderer(Renderer r)
    {
        if (r == s_dragHoverRenderer) return;
        ClearDragHover();
        s_dragHoverRenderer = r;
        if (r == null) return;

        if (s_dragHoverMpb == null) s_dragHoverMpb = new MaterialPropertyBlock();
        for (int i = 0; i < r.sharedMaterials.Length; i++)
        {
            var sm = r.sharedMaterials[i];
            if (sm == null) continue;
            s_dragHoverMpb.Clear();
            r.GetPropertyBlock(s_dragHoverMpb, i);
            bool tinted = false;
            if (sm.HasProperty(IdBaseColor))
            {
                Color c = sm.GetColor(IdBaseColor);
                if (s_dragHoverMpb.HasColor(IdBaseColor)) c = s_dragHoverMpb.GetColor(IdBaseColor);
                s_dragHoverMpb.SetColor(IdBaseColor, Color.Lerp(c, new Color(1f, 0.9f, 0.35f, c.a), 0.5f));
                tinted = true;
            }
            else if (sm.HasProperty(IdColor))
            {
                Color c = sm.GetColor(IdColor);
                if (s_dragHoverMpb.HasColor(IdColor)) c = s_dragHoverMpb.GetColor(IdColor);
                s_dragHoverMpb.SetColor(IdColor, Color.Lerp(c, new Color(1f, 0.9f, 0.35f, c.a), 0.5f));
                tinted = true;
            }
            if (!tinted && sm.HasProperty(IdEmissionColor))
                s_dragHoverMpb.SetColor(IdEmissionColor, new Color(1f, 0.75f, 0.1f, 1f) * 0.55f);
            r.SetPropertyBlock(s_dragHoverMpb, i);
        }
    }

    internal void ApplyMaterialToHit(GameObject hitObject, int triangleIndex)
    {
        if (hitObject == null || RuntimeMaterialPaletteEntry.CurrentDraggingMaterial == null) return;

        Renderer r = hitObject.GetComponentInParent<Renderer>();
        if (r == null) return;

        if (r.GetComponent<ReflectiveSurface>() != null || r.GetComponentInParent<ReflectiveSurface>() != null)
        {
            if (showDebugLog)
                Debug.Log($"[RuntimeMaterialPalette] Skipped apply on reflective surface: {r.name}");
            return;
        }

        int submesh = -1;
        if (applyToSubmeshWhenPossible)
        {
            Mesh m = null;
            var mf = r.GetComponent<MeshFilter>();
            if (mf != null) m = mf.sharedMesh;
            var smr = r as SkinnedMeshRenderer;
            if (m == null && smr != null) m = smr.sharedMesh;
            if (m != null && triangleIndex >= 0)
                submesh = TriangleIndexToSubmesh(m, triangleIndex);
        }

        Material mat = RuntimeMaterialPaletteEntry.CurrentDraggingMaterial;
        string savedName = mat != null && _paletteDefaultLitTemplate != null && ReferenceEquals(mat, _paletteDefaultLitTemplate)
            ? "Default (Lit)"
            : (mat != null ? mat.name : string.Empty);
        float tile = UnisisMaterialOverrideStore.ReadTileFromMaterial(mat);
        Material matToApply = InstantiateMaterialForRenderer(savedName, tile);
        if (matToApply == null)
            return;
        try
        {
            Material[] mats = r.materials;
            if (mats == null || mats.Length == 0)
            {
                r.material = matToApply;
                return;
            }
            if (submesh >= 0 && submesh < mats.Length)
            {
                mats[submesh] = matToApply;
                r.materials = mats;
            }
            else r.material = matToApply;

            if (showDebugLog) Debug.Log($"[RuntimeMaterialPalette] Applied \"{matToApply.name}\" to {r.name} submesh={submesh}");
            UnisisMaterialOverrideStore.RecordRenderer(r);
        }
        catch (Exception e)
        {
            Debug.LogWarning($"[RuntimeMaterialPalette] Apply failed: {e.Message}");
        }
    }

    /// <summary>Resolve a palette material from a name stored in JSON overrides.</summary>
    public Material ResolveMaterialBySavedName(string savedName)
    {
        if (string.IsNullOrEmpty(savedName))
            return null;

        EnsurePaletteDefaultLitTemplate();
        if (_materials.Count == 0)
            LoadMaterials();

        if (string.Equals(savedName, "Default (Lit)", StringComparison.Ordinal) && _paletteDefaultLitTemplate != null)
            return new Material(_paletteDefaultLitTemplate);

        for (int i = 0; i < _materials.Count; i++)
        {
            Material m = _materials[i];
            if (m == null)
                continue;
            if (string.Equals(m.name, savedName, StringComparison.OrdinalIgnoreCase))
            {
                if (_paletteDefaultLitTemplate != null && ReferenceEquals(m, _paletteDefaultLitTemplate))
                    return new Material(_paletteDefaultLitTemplate);
                return m;
            }
        }

        Material loaded = Resources.Load<Material>($"{resourcesPath}/{savedName}");
        if (loaded != null)
            return loaded;

        Debug.LogWarning($"[RuntimeMaterialPalette] Override material not found: \"{savedName}\" under Resources/{resourcesPath}");
        return null;
    }

    public void ForEachPaletteMaterialTemplate(Action<Material> visit)
    {
        if (visit == null)
            return;
        if (_materials.Count == 0)
            LoadMaterials();
        EnsurePaletteDefaultLitTemplate();
        for (int i = 0; i < _materials.Count; i++)
            visit(_materials[i]);
        if (_paletteDefaultLitTemplate != null)
            visit(_paletteDefaultLitTemplate);
    }

    public Material InstantiateMaterialForRenderer(string savedName, float tile)
    {
        Material template = ResolveMaterialBySavedName(savedName);
        if (template == null)
            return null;
        Material inst = CloneMaterialTemplate(template, savedName);
        UnisisMaterialOverrideStore.ApplyTileToMaterial(inst, tile);
        return inst;
    }

    Material CloneMaterialTemplate(Material template, string savedName)
    {
        if (_paletteDefaultLitTemplate != null
            && (ReferenceEquals(template, _paletteDefaultLitTemplate)
                || string.Equals(savedName, "Default (Lit)", StringComparison.Ordinal)))
            return new Material(_paletteDefaultLitTemplate);
        return new Material(template);
    }

    System.Collections.IEnumerator ApplyMaterialOverridesWhenReady()
    {
        if (!UnisisMaterialOverrideStore.HasOverrideFile(this))
            yield break;

        float deadline = Time.realtimeSinceStartup + 60f;
        while (Time.realtimeSinceStartup < deadline)
        {
            if (UnisisMaterialOverrideStore.TryApplyAll(this) > 0)
                yield break;
            yield return new WaitForSeconds(0.5f);
        }
    }

    private static int TriangleIndexToSubmesh(Mesh mesh, int triangleIndex)
    {
        int tri = triangleIndex;
        for (int sm = 0; sm < mesh.subMeshCount; sm++)
        {
            int[] tris = mesh.GetTriangles(sm);
            int triCount = (tris != null ? tris.Length : 0) / 3;
            if (tri < triCount) return sm;
            tri -= triCount;
        }
        return -1;
    }

    private static Text CreateTextChild(Transform parent, string name, string text)
    {
        var go = new GameObject(name);
        go.transform.SetParent(parent, false);
        var rt = go.AddComponent<RectTransform>();
        rt.anchorMin = Vector2.zero;
        rt.anchorMax = Vector2.one;
        rt.offsetMin = Vector2.zero;
        rt.offsetMax = Vector2.zero;
        var t = go.AddComponent<Text>();
        t.font = GetBuiltinFont();
        t.text = text;
        t.alignment = TextAnchor.MiddleLeft;
        return t;
    }

    internal static Font GetBuiltinFont()
    {
        if (_builtinFont != null) return _builtinFont;
        try { _builtinFont = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf"); }
        catch { _builtinFont = null; }
        return _builtinFont;
    }

    private static void EnsureEventSystem()
    {
        if (FindObjectOfType<EventSystem>() != null) return;
        var go = new GameObject("EventSystem");
        go.AddComponent<EventSystem>();
        go.AddComponent<StandaloneInputModule>();
    }

    private static Canvas CreateOverlayCanvas()
    {
        var go = new GameObject("RuntimeMaterialPaletteCanvas");
        var c = go.AddComponent<Canvas>();
        c.renderMode = RenderMode.ScreenSpaceOverlay;
        c.sortingOrder = 32000;
        var scaler = go.AddComponent<CanvasScaler>();
        scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
        scaler.referenceResolution = new Vector2(1920, 1080);
        scaler.screenMatchMode = CanvasScaler.ScreenMatchMode.MatchWidthOrHeight;
        scaler.matchWidthOrHeight = 0.5f;
        go.AddComponent<GraphicRaycaster>();
        return c;
    }

    /// <summary>
    /// Offscreen material preview baker: renders a sphere with the real material and reads back to a Texture2D.
    /// This makes the UI preview match the actual material appearance much better than \"mainTexture\" heuristics.
    /// </summary>
    private class SpherePreviewBaker
    {
        private readonly int _res;
        private readonly RenderTexture _rt;
        private readonly Texture2D _readback;
        private readonly GameObject _root;
        private readonly Camera _cam;
        private readonly Light _light;
        private readonly MeshRenderer _mr;
        private static readonly Vector3 kFarAway = new Vector3(100000f, 100000f, 100000f);
        private const int PreviewLayer = 31; // Use a high, usually-unused layer index.

        public SpherePreviewBaker(int resolution)
        {
            _res = Mathf.Clamp(resolution, 64, 512);
            _rt = new RenderTexture(_res, _res, 16, RenderTextureFormat.ARGB32);
            _rt.Create();
            _readback = new Texture2D(_res, _res, TextureFormat.RGBA32, mipChain: false, linear: false);

            _root = new GameObject("RuntimeMaterialPreviewBaker");
            _root.hideFlags = HideFlags.HideAndDontSave;
            _root.transform.position = kFarAway;
            SetLayerRecursively(_root, PreviewLayer);

            GameObject camGo = new GameObject("Camera");
            camGo.hideFlags = HideFlags.HideAndDontSave;
            camGo.transform.SetParent(_root.transform, false);
            _cam = camGo.AddComponent<Camera>();
            EnsureUrpCameraData(_cam);
            _cam.enabled = false;
            _cam.clearFlags = CameraClearFlags.SolidColor;
            _cam.backgroundColor = new Color(0.08f, 0.08f, 0.08f, 1f);
            _cam.orthographic = false;
            _cam.fieldOfView = 28f;
            _cam.nearClipPlane = 0.01f;
            _cam.farClipPlane = 5f;
            _cam.targetTexture = _rt;
            _cam.cullingMask = (1 << PreviewLayer);
            // Prevent this hidden camera from adding audio listeners (some Unity templates auto-add one).
            var al = camGo.GetComponent<AudioListener>();
            if (al != null)
            {
                UnityEngine.Object.Destroy(al);
            }

            GameObject lightGo = new GameObject("Light");
            lightGo.hideFlags = HideFlags.HideAndDontSave;
            lightGo.transform.SetParent(_root.transform, false);
            _light = lightGo.AddComponent<Light>();
            _light.type = LightType.Directional;
            _light.color = Color.white;
            _light.intensity = 1.2f;
            _light.transform.rotation = Quaternion.Euler(50f, -35f, 0f);
            _light.cullingMask = (1 << PreviewLayer);

            GameObject sphere = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            sphere.name = "Sphere";
            sphere.hideFlags = HideFlags.HideAndDontSave;
            sphere.transform.SetParent(_root.transform, false);
            sphere.transform.localPosition = Vector3.zero;
            sphere.transform.localScale = Vector3.one * 1.0f;
            UnityEngine.Object.Destroy(sphere.GetComponent<Collider>());
            _mr = sphere.GetComponent<MeshRenderer>();
            SetLayerRecursively(sphere, PreviewLayer);
            // Hard guarantee: never show up in the user's scene.
            _mr.enabled = false;

            // Put the preview rig far away so even if main cameras render all layers, it stays out of view.
            _cam.transform.position = kFarAway + new Vector3(0f, 0f, -2.3f);
            _cam.transform.LookAt(kFarAway);
            sphere.transform.position = kFarAway;
            _light.transform.position = kFarAway;

            // Hard guarantee: exclude preview layer from all other cameras.
            ExcludeLayerFromAllCameras(PreviewLayer, except: _cam);
        }

        public Texture2D Bake(Material mat)
        {
            if (mat == null) return null;
            // Temporarily enable renderer only for the offscreen render.
            _mr.sharedMaterial = mat;
            _mr.enabled = true;

            // Clear RT to avoid any stale readback artifacts.
            RenderTexture prevActive = RenderTexture.active;
            RenderTexture.active = _rt;
            GL.Clear(true, true, _cam.backgroundColor);
            RenderTexture.active = prevActive;

            _cam.Render();
            _mr.enabled = false;

            RenderTexture prev = RenderTexture.active;
            RenderTexture.active = _rt;
            _readback.ReadPixels(new Rect(0, 0, _res, _res), 0, 0, false);
            _readback.Apply(false, false);
            RenderTexture.active = prev;

            // Copy into a per-material Texture2D so tiles don't overwrite each other.
            Texture2D copy = new Texture2D(_res, _res, TextureFormat.RGBA32, false);
            copy.SetPixels32(_readback.GetPixels32());
            copy.Apply(false, false);
            return copy;
        }

        private static void ExcludeLayerFromAllCameras(int layer, Camera except)
        {
            int mask = ~(1 << layer);
            Camera[] cams = Camera.allCameras;
            for (int i = 0; i < cams.Length; i++)
            {
                Camera c = cams[i];
                if (c == null || c == except) continue;
                c.cullingMask &= mask;
            }
        }

        private static void SetLayerRecursively(GameObject go, int layer)
        {
            if (go == null) return;
            go.layer = layer;
            foreach (Transform t in go.transform)
            {
                if (t != null) SetLayerRecursively(t.gameObject, layer);
            }
        }
    }
}

/// <summary>
/// One grid tile: drag to scene; ghost follows cursor in canvas space.
/// </summary>
public class RuntimeMaterialPaletteEntry : MonoBehaviour, IBeginDragHandler, IDragHandler, IEndDragHandler
{
    public RuntimeMaterialPalette owner;
    public Canvas canvasRoot;
    public Material material;
    /// <summary>Keep the default Lit reset tile visible even when search filters other materials.</summary>
    public bool bypassSearchFilterAlwaysShow;
    public Text label;
    public RawImage previewRaw;

    public static Material CurrentDraggingMaterial { get; private set; }
    public static bool IsMaterialDragActive => CurrentDraggingMaterial != null;

    private RectTransform _ghostRt;
    private RawImage _ghostPreview;
    private Text _ghostLabel;

    public void OnBeginDrag(PointerEventData eventData)
    {
        if (material == null || canvasRoot == null) return;
        CurrentDraggingMaterial = material;
        MouseSpringDrag springDrag = FindObjectOfType<MouseSpringDrag>();
        if (springDrag != null)
            springDrag.Cancel();
        CreateGhost(eventData);
    }

    public void OnDrag(PointerEventData eventData)
    {
        RepositionGhost(eventData);
        RuntimeMaterialPalette.UpdateDragHoverFromScreen(eventData.position);
    }

    public void OnEndDrag(PointerEventData eventData)
    {
        try
        {
            RuntimeMaterialPalette.ClearDragHover();

            DestroyGhost();

            bool gotRay = RuntimeMaterialPalette.TryScreenPointToWorldRay(eventData.position, out Ray ray);
            RaycastHit hit = default;
            bool hitOk = gotRay && Physics.Raycast(ray, out hit, 100000f, Physics.DefaultRaycastLayers, QueryTriggerInteraction.Ignore);

            if (hitOk && hit.collider != null && hit.collider.GetComponentInParent<Canvas>() == null)
                owner?.ApplyMaterialToHit(hit.collider.gameObject, hit.triangleIndex);

            string objName = hitOk && hit.collider != null ? hit.collider.name : "-";
            bool canvasBlock = hitOk && hit.collider != null && hit.collider.GetComponentInParent<Canvas>() != null;
            Debug.Log($"[RuntimeMaterialPalette] Drop pick={UnisisScreenPick.DescribePick(eventData.position)} gotRay={gotRay} hit={hitOk} obj={objName} canvasBlocked={canvasBlock}");
        }
        finally
        {
            CurrentDraggingMaterial = null;
        }
    }

    private void CreateGhost(PointerEventData eventData)
    {
        var go = new GameObject("MaterialDragGhost");
        go.transform.SetParent(canvasRoot.transform, false);
        _ghostRt = go.AddComponent<RectTransform>();
        // Same coordinate system as ScreenPointToLocalPointInRectangle on root canvas: center anchors.
        _ghostRt.anchorMin = _ghostRt.anchorMax = new Vector2(0.5f, 0.5f);
        _ghostRt.pivot = new Vector2(0f, 0.5f);
        _ghostRt.sizeDelta = new Vector2(140, 56);
        var cg = go.AddComponent<CanvasGroup>();
        cg.blocksRaycasts = false;
        cg.ignoreParentGroups = true;
        go.AddComponent<Image>().color = new Color(0, 0, 0, 0.75f);

        var pv = new GameObject("Preview");
        pv.transform.SetParent(go.transform, false);
        var prt = pv.AddComponent<RectTransform>();
        prt.anchorMin = new Vector2(0, 0);
        prt.anchorMax = new Vector2(0, 1);
        prt.pivot = new Vector2(0, 0.5f);
        prt.sizeDelta = new Vector2(48, 48);
        prt.anchoredPosition = new Vector2(6, 0);
        _ghostPreview = pv.AddComponent<RawImage>();
        RuntimeMaterialPalette.ApplyMaterialPreviewToRawImage(material, _ghostPreview);

        var tg = new GameObject("Name");
        tg.transform.SetParent(go.transform, false);
        var trt = tg.AddComponent<RectTransform>();
        trt.anchorMin = new Vector2(0, 0);
        trt.anchorMax = new Vector2(1, 1);
        trt.offsetMin = new Vector2(58, 4);
        trt.offsetMax = new Vector2(-6, -4);
        _ghostLabel = tg.AddComponent<Text>();
        _ghostLabel.font = RuntimeMaterialPalette.GetBuiltinFont();
        _ghostLabel.fontSize = 12;
        _ghostLabel.alignment = TextAnchor.MiddleLeft;
        _ghostLabel.color = Color.white;
        _ghostLabel.text = material.name;

        RepositionGhost(eventData);
    }

    private void RepositionGhost(PointerEventData eventData)
    {
        if (_ghostRt == null || canvasRoot == null) return;
        RectTransform canvasRt = canvasRoot.transform as RectTransform;
        // Screen Space Overlay: camera argument MUST be null or conversion is wrong.
        if (!RectTransformUtility.ScreenPointToLocalPointInRectangle(
                canvasRt, eventData.position, null, out Vector2 local))
            return;
        _ghostRt.anchorMin = _ghostRt.anchorMax = new Vector2(0.5f, 0.5f);
        _ghostRt.pivot = new Vector2(0f, 0.5f);
        _ghostRt.localScale = Vector3.one;
        // Cursor near left edge of chip (pivot 0,0.5), slight offset so thumb is readable.
        _ghostRt.anchoredPosition = local + new Vector2(12f, 0f);
    }

    private void DestroyGhost()
    {
        if (_ghostRt != null)
        {
            Destroy(_ghostRt.gameObject);
            _ghostRt = null;
            _ghostPreview = null;
            _ghostLabel = null;
        }
    }
}
