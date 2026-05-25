using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.UI;

/// <summary>
/// Multi-row scrolling robot telemetry timeline (newest samples on the right).
/// Bind on a Canvas RectTransform. Python sends ui_robot_telemetry_schema / ui_robot_telemetry.
/// </summary>
[DisallowMultipleComponent]
[RequireComponent(typeof(RectTransform))]
public sealed class UnisisRobotTimelineUi : MonoBehaviour
{
    public static UnisisRobotTimelineUi Instance { get; private set; }

    struct PendingSchema
    {
        public string robot;
        public string endEffector;
        public string[] dimensions;
    }

    struct PendingSample
    {
        public string robot;
        public float[] values;
        public float time;
    }

    static readonly ConcurrentQueue<PendingSchema> s_pendingSchemas = new ConcurrentQueue<PendingSchema>();
    static readonly ConcurrentQueue<PendingSample> s_pendingSamples = new ConcurrentQueue<PendingSample>();

    static readonly Color[] s_rowColors =
    {
        new Color(0.35f, 0.78f, 1.00f, 1f),
        new Color(0.28f, 0.95f, 0.55f, 1f),
        new Color(0.58f, 0.48f, 1.00f, 1f),
        new Color(0.95f, 0.58f, 0.28f, 1f),
        new Color(0.95f, 0.38f, 0.68f, 1f),
        new Color(0.42f, 0.92f, 0.95f, 1f),
        new Color(0.82f, 0.95f, 0.38f, 1f),
        new Color(0.62f, 0.72f, 1.00f, 1f),
    };

    [Header("Layout")]
    [Tooltip("Leave empty: auto-creates a child that fills this panel.")]
    public RectTransform rowContainer;
    public float labelWidth = 192f;
    public float checkboxSize = 28f;
    public float valueColumnWidth = 120f;
    public float timeRulerHeight = 40f;
    public int timeRulerLabelEverySeconds = 5;
    public int timeRulerLabelFontSize = 16;
    [Tooltip("When enabled, each row height = panel height / dimension count.")]
    public bool autoRowHeight = true;
    [Tooltip("Used when Auto Row Height is off.")]
    public float rowHeight = 32f;
    public float minRowHeight = 18f;
    public float rowSpacing = 2f;
    [Tooltip("Left dimension label font size.")]
    public int labelFontSize = 32;
    [Tooltip("Right-aligned live value font size.")]
    public int valueFontSize = 32;

    [Header("Timeline")]
    public float historySeconds = 20f;
    [Tooltip("Empty = first robot in schema. Dual-arm: set e.g. r5a_0")]
    public string robotId = "";
    public Color plotBackgroundColor = new Color(0.04f, 0.06f, 0.09f, 0.92f);

    [Header("Behavior")]
    public bool showDebugLog;

    readonly List<UnisisRobotTimelineRow> _rows = new List<UnisisRobotTimelineRow>();
    string[] _dimensionOrder = Array.Empty<string>();
    string _activeRobot = "";
    GameObject _timeRulerRow;
    UnisisRobotTimelineTimeRuler _timeRuler;
    LayoutElement _rulerCheckboxSpacer;
    LayoutElement _rulerLabelSpacer;
    LayoutElement _rulerValueSpacer;
    static Font s_defaultFont;

    /// <summary>Vector-drawn row checkbox: white box + blue check. No Image/Sprite.</summary>
    [RequireComponent(typeof(CanvasRenderer))]
    public sealed class TimelineCheckboxGraphic : MaskableGraphic, IPointerClickHandler
    {
        static readonly Color BoxColor = Color.white;
        static readonly Color CheckColor = new Color(0.35f, 0.78f, 1f, 1f);
        const float BoxLineThickness = 2f;
        const float CheckLineThickness = 3f;

        bool _checked = true;

        public bool IsChecked
        {
            get => _checked;
            set
            {
                if (_checked == value)
                    return;
                _checked = value;
                SetVerticesDirty();
            }
        }

        public event Action<bool> CheckedChanged;

        protected override void Awake()
        {
            if (GetComponent<CanvasRenderer>() == null)
                gameObject.AddComponent<CanvasRenderer>();
            base.Awake();
            color = Color.white;
            raycastTarget = true;
        }

        protected override void OnEnable()
        {
            base.OnEnable();
            SetVerticesDirty();
        }

        protected override void OnRectTransformDimensionsChange()
        {
            base.OnRectTransformDimensionsChange();
            SetVerticesDirty();
        }

        public void OnPointerClick(PointerEventData eventData)
        {
            IsChecked = !IsChecked;
            CheckedChanged?.Invoke(IsChecked);
        }

        protected override void OnPopulateMesh(VertexHelper vh)
        {
            vh.Clear();
            Rect r = rectTransform.rect;
            if (r.width <= 1f || r.height <= 1f)
                return;

            float hw = r.width * 0.5f;
            float hh = r.height * 0.5f;
            float pad = 3f;
            float x0 = -hw + pad;
            float x1 = hw - pad;
            float y0 = -hh + pad;
            float y1 = hh - pad;

            AddLine(vh, new Vector2(x0, y0), new Vector2(x1, y0), BoxLineThickness, BoxColor);
            AddLine(vh, new Vector2(x1, y0), new Vector2(x1, y1), BoxLineThickness, BoxColor);
            AddLine(vh, new Vector2(x1, y1), new Vector2(x0, y1), BoxLineThickness, BoxColor);
            AddLine(vh, new Vector2(x0, y1), new Vector2(x0, y0), BoxLineThickness, BoxColor);

            if (!_checked)
                return;

            float w = r.width;
            float h = r.height;
            AddLine(vh, new Vector2(-w * 0.22f, -h * 0.04f), new Vector2(-w * 0.04f, -h * 0.30f), CheckLineThickness, CheckColor);
            AddLine(vh, new Vector2(-w * 0.04f, -h * 0.30f), new Vector2(w * 0.30f, h * 0.28f), CheckLineThickness, CheckColor);
        }

        static void AddLine(VertexHelper vh, Vector2 a, Vector2 b, float thickness, Color lineColor)
        {
            Vector2 dir = b - a;
            if (dir.sqrMagnitude < 0.0001f)
                return;
            Vector2 n = new Vector2(-dir.y, dir.x).normalized * (thickness * 0.5f);

            int idx = vh.currentVertCount;
            UIVertex v = UIVertex.simpleVert;
            v.color = lineColor;
            v.position = a - n;
            vh.AddVert(v);
            v.position = a + n;
            vh.AddVert(v);
            v.position = b + n;
            vh.AddVert(v);
            v.position = b - n;
            vh.AddVert(v);
            vh.AddTriangle(idx, idx + 1, idx + 2);
            vh.AddTriangle(idx, idx + 2, idx + 3);
        }
    }

    void Awake()
    {
        RegisterInstance(this);
        ApplyBackground();
        EnsureRowContainer();
        EnsureLayoutGroup();
        EnsureTimeRulerRow();
    }

    void OnEnable()
    {
        RegisterInstance(this);
    }

    void OnDestroy()
    {
        if (Instance == this)
            Instance = null;
    }

    void OnRectTransformDimensionsChange()
    {
        ApplyRowHeights();
        ApplyTimeRulerLayout();
    }

    void Update()
    {
        DrainNetworkQueue();
        float now = Time.unscaledTime;
        if (_timeRuler != null)
            _timeRuler.Refresh(now);
        for (int i = 0; i < _rows.Count; i++)
            _rows[i].RefreshScroll(now);
    }

    static void RegisterInstance(UnisisRobotTimelineUi candidate)
    {
        if (candidate == null || candidate.rowContainer == null)
            return;
        Instance = candidate;
    }

    static UnisisRobotTimelineUi ResolveInstance()
    {
        if (Instance != null && Instance.rowContainer != null)
            return Instance;
#if UNITY_2020_1_OR_NEWER
        UnisisRobotTimelineUi[] all = UnityEngine.Object.FindObjectsOfType<UnisisRobotTimelineUi>(true);
#else
        UnisisRobotTimelineUi[] all = new UnisisRobotTimelineUi[] { UnityEngine.Object.FindObjectOfType<UnisisRobotTimelineUi>() };
#endif
        if (all == null)
            return null;
        for (int i = 0; i < all.Length; i++)
        {
            if (all[i] != null && all[i].rowContainer != null)
            {
                Instance = all[i];
                return all[i];
            }
        }
        return Instance;
    }

    public static void EnqueueSchemaFromBackground(string robot, string endEffector, string[] dimensions)
    {
        if (dimensions == null || dimensions.Length == 0)
            return;
        var copy = new string[dimensions.Length];
        Array.Copy(dimensions, copy, dimensions.Length);
        s_pendingSchemas.Enqueue(new PendingSchema
        {
            robot = robot ?? string.Empty,
            endEffector = endEffector ?? string.Empty,
            dimensions = copy
        });
    }

    public static void EnqueueSampleFromBackground(string robot, float[] values, float time)
    {
        if (values == null || values.Length == 0)
            return;
        var copy = new float[values.Length];
        Array.Copy(values, copy, values.Length);
        s_pendingSamples.Enqueue(new PendingSample
        {
            robot = robot ?? string.Empty,
            values = copy,
            time = time
        });
    }

    void DrainNetworkQueue()
    {
        if (!s_pendingSchemas.TryPeek(out _) && !s_pendingSamples.TryPeek(out _))
            return;

        UnisisRobotTimelineUi ui = ResolveInstance();
        if (ui == null)
        {
            if (showDebugLog)
                Debug.LogWarning("[UnisisRobotTimelineUi] Pending data but no UI instance in scene.");
            return;
        }

        while (s_pendingSchemas.TryDequeue(out PendingSchema schema))
            ui.ApplySchema(schema.robot, schema.endEffector, schema.dimensions);

        while (s_pendingSamples.TryDequeue(out PendingSample sample))
            ui.ApplySample(sample.robot, sample.values, sample.time);
    }

    void ApplySchema(string robot, string endEffector, string[] dimensions)
    {
        if (string.IsNullOrEmpty(robot) || dimensions == null || dimensions.Length == 0)
            return;

        if (!string.IsNullOrWhiteSpace(robotId))
        {
            if (!string.Equals(robot, robotId.Trim(), StringComparison.Ordinal))
                return;
        }
        else if (!string.IsNullOrEmpty(_activeRobot) && !string.Equals(robot, _activeRobot, StringComparison.Ordinal))
        {
            return;
        }

        if (_rows.Count > 0 && DimensionsMatch(_dimensionOrder, dimensions))
            return;

        _activeRobot = robot;
        _dimensionOrder = dimensions;
        RebuildRows();

        Debug.Log($"[UnisisRobotTimelineUi] schema robot={robot} rows={_rows.Count}");
    }

    static bool DimensionsMatch(string[] a, string[] b)
    {
        if (a == null || b == null || a.Length != b.Length)
            return false;
        for (int i = 0; i < a.Length; i++)
        {
            if (!string.Equals(a[i], b[i], StringComparison.Ordinal))
                return false;
        }
        return true;
    }

    void ApplySample(string robot, float[] values, float time)
    {
        if (_rows.Count == 0 || values == null || values.Length == 0)
            return;
        if (!string.IsNullOrWhiteSpace(robotId) && !string.Equals(robot, robotId.Trim(), StringComparison.Ordinal))
            return;
        if (!string.IsNullOrEmpty(_activeRobot) && !string.Equals(robot, _activeRobot, StringComparison.Ordinal))
            return;

        float t = time > 0f ? time : Time.unscaledTime;
        int n = Mathf.Min(values.Length, _rows.Count);
        for (int i = 0; i < n; i++)
            _rows[i].AppendSample(t, values[i]);
    }

    void RebuildRows()
    {
        ClearRows();
        if (_dimensionOrder == null || _dimensionOrder.Length == 0)
            return;

        EnsureRowContainer();
        EnsureTimeRulerRow();
        for (int i = 0; i < _dimensionOrder.Length; i++)
        {
            UnisisRobotTimelineRow row = CreateRow(_dimensionOrder[i], s_rowColors[i % s_rowColors.Length]);
            _rows.Add(row);
        }

        Canvas.ForceUpdateCanvases();
        ApplyRowHeights();
        ApplyTimeRulerLayout();
        LayoutRebuilder.ForceRebuildLayoutImmediate(rowContainer);
    }

    void ClearRows()
    {
        for (int i = _rows.Count - 1; i >= 0; i--)
        {
            if (_rows[i] != null)
                Destroy(_rows[i].gameObject);
        }
        _rows.Clear();
    }

    float ComputeRowHeight(int rowCount)
    {
        if (rowCount <= 0)
            return rowHeight;
        if (!autoRowHeight)
            return rowHeight;

        RectTransform panel = rowContainer != null ? rowContainer : (RectTransform)transform;
        float totalHeight = panel.rect.height;
        if (totalHeight <= 1f)
            totalHeight = ((RectTransform)transform).rect.height;

        var vlg = rowContainer != null ? rowContainer.GetComponent<VerticalLayoutGroup>() : null;
        float paddingY = vlg != null ? vlg.padding.top + vlg.padding.bottom : 8f;
        float spacing = vlg != null ? vlg.spacing : rowSpacing;
        float rulerH = Mathf.Max(0f, timeRulerHeight);
        int gapCount = rowCount > 0 ? rowCount : 0;
        float available = totalHeight - paddingY - rulerH - spacing * gapCount;
        return Mathf.Max(minRowHeight, available / Mathf.Max(1, rowCount));
    }

    void ApplyTimeRulerLayout()
    {
        if (_timeRulerRow == null)
            return;

        var rulerLe = _timeRulerRow.GetComponent<LayoutElement>();
        if (rulerLe == null)
            rulerLe = _timeRulerRow.AddComponent<LayoutElement>();
        rulerLe.minHeight = timeRulerHeight;
        rulerLe.preferredHeight = timeRulerHeight;
        rulerLe.flexibleHeight = 0f;

        SetSpacerWidth(_rulerCheckboxSpacer, checkboxSize);
        SetSpacerWidth(_rulerLabelSpacer, labelWidth);
        SetSpacerWidth(_rulerValueSpacer, valueColumnWidth);

        if (_timeRuler != null)
        {
            _timeRuler.Configure(historySeconds, GetDefaultFont(), timeRulerLabelFontSize, timeRulerLabelEverySeconds);
            _timeRuler.Refresh(Time.unscaledTime);
        }
    }

    static void SetSpacerWidth(LayoutElement spacer, float width)
    {
        if (spacer == null)
            return;
        spacer.minWidth = width;
        spacer.preferredWidth = width;
    }

    void ApplyRowHeights()
    {
        if (_rows.Count == 0)
        {
            ApplyTimeRulerLayout();
            return;
        }
        float h = ComputeRowHeight(_rows.Count);
        for (int i = 0; i < _rows.Count; i++)
        {
            if (_rows[i].Label != null)
            {
                _rows[i].Label.fontSize = labelFontSize;
                _rows[i].SetLabelWidth(labelWidth);
            }
            if (_rows[i].ValueText != null)
            {
                _rows[i].ValueText.fontSize = valueFontSize;
                _rows[i].SetValueColumnWidth(valueColumnWidth);
            }
            _rows[i].SetCheckboxSize(checkboxSize);
            _rows[i].SetRowHeight(h);
        }
        ApplyTimeRulerLayout();
    }

    UnisisRobotTimelineRow CreateRow(string dimensionName, Color waveColor)
    {
        float rowH = ComputeRowHeight(Mathf.Max(1, _dimensionOrder != null ? _dimensionOrder.Length : 1));

        var rowGo = new GameObject("Row_" + dimensionName, typeof(RectTransform));
        rowGo.transform.SetParent(rowContainer, false);

        var rowLe = rowGo.AddComponent<LayoutElement>();
        rowLe.minHeight = rowH;
        rowLe.preferredHeight = rowH;
        rowLe.flexibleHeight = 0f;

        var rowLayout = rowGo.AddComponent<HorizontalLayoutGroup>();
        rowLayout.spacing = 6f;
        rowLayout.childAlignment = TextAnchor.MiddleLeft;
        rowLayout.childControlWidth = true;
        rowLayout.childControlHeight = true;
        rowLayout.childForceExpandWidth = false;
        rowLayout.childForceExpandHeight = false;
        rowLayout.padding = new RectOffset(4, 4, 0, 0);

        TimelineCheckboxGraphic checkbox = CreateCheckbox(rowGo.transform, checkboxSize);

        var labelGo = new GameObject("Label", typeof(RectTransform));
        labelGo.transform.SetParent(rowGo.transform, false);
        var label = labelGo.AddComponent<Text>();
        label.font = GetDefaultFont();
        label.fontSize = labelFontSize;
        label.color = Color.white;
        label.supportRichText = false;
        label.alignment = TextAnchor.MiddleLeft;
        label.horizontalOverflow = HorizontalWrapMode.Overflow;
        label.verticalOverflow = VerticalWrapMode.Truncate;
        label.raycastTarget = false;
        var labelLe = labelGo.AddComponent<LayoutElement>();
        labelLe.minWidth = labelWidth;
        labelLe.preferredWidth = labelWidth;
        labelLe.flexibleWidth = 0f;

        var valueGo = new GameObject("Value", typeof(RectTransform));
        valueGo.transform.SetParent(rowGo.transform, false);
        var valueLabel = valueGo.AddComponent<Text>();
        valueLabel.font = GetDefaultFont();
        valueLabel.fontSize = valueFontSize;
        valueLabel.color = Color.white;
        valueLabel.supportRichText = false;
        valueLabel.alignment = TextAnchor.MiddleRight;
        valueLabel.horizontalOverflow = HorizontalWrapMode.Overflow;
        valueLabel.verticalOverflow = VerticalWrapMode.Truncate;
        valueLabel.raycastTarget = false;
        var valueLe = valueGo.AddComponent<LayoutElement>();
        valueLe.minWidth = valueColumnWidth;
        valueLe.preferredWidth = valueColumnWidth;
        valueLe.flexibleWidth = 0f;

        var plotGo = new GameObject("Plot", typeof(RectTransform));
        plotGo.transform.SetParent(rowGo.transform, false);
        var plotRt = plotGo.GetComponent<RectTransform>();
        plotRt.anchorMin = Vector2.zero;
        plotRt.anchorMax = Vector2.one;
        plotRt.offsetMin = Vector2.zero;
        plotRt.offsetMax = Vector2.zero;
        var plotLe = plotGo.AddComponent<LayoutElement>();
        plotLe.flexibleWidth = 1f;
        plotLe.flexibleHeight = 1f;
        plotLe.minWidth = 120f;
        plotLe.minHeight = Mathf.Max(4f, rowH - 2f);

        var waveform = plotGo.AddComponent<UnisisRobotTimelineWaveform>();
        waveform.raycastTarget = false;

        var row = rowGo.AddComponent<UnisisRobotTimelineRow>();
        row.Bind(checkbox, label, valueLabel, plotGo, waveform);
        row.Configure(dimensionName, waveColor, historySeconds, labelFontSize, valueFontSize);
        row.SetRowHeight(rowH);

        return row;
    }

    TimelineCheckboxGraphic CreateCheckbox(Transform parent, float size)
    {
        size = Mathf.Max(16f, size);
        var go = new GameObject("Checkbox", typeof(RectTransform), typeof(CanvasRenderer));
        go.transform.SetParent(parent, false);

        var le = go.AddComponent<LayoutElement>();
        le.minWidth = size;
        le.preferredWidth = size;
        le.minHeight = size;
        le.preferredHeight = size;
        le.flexibleWidth = 0f;
        le.flexibleHeight = 0f;

        var gfx = go.AddComponent<TimelineCheckboxGraphic>();
        gfx.IsChecked = true;
        gfx.SetAllDirty();
        return gfx;
    }

    void EnsureTimeRulerRow()
    {
        EnsureRowContainer();
        if (_timeRulerRow != null && _timeRuler != null)
            return;

        Transform existing = rowContainer.Find("TimeRuler");
        if (existing != null)
        {
            _timeRulerRow = existing.gameObject;
            _timeRuler = _timeRulerRow.GetComponentInChildren<UnisisRobotTimelineTimeRuler>();
            CacheRulerSpacers(_timeRulerRow.transform);
            _timeRulerRow.transform.SetAsFirstSibling();
            ApplyTimeRulerLayout();
            return;
        }

        _timeRulerRow = new GameObject("TimeRuler", typeof(RectTransform));
        _timeRulerRow.transform.SetParent(rowContainer, false);
        _timeRulerRow.transform.SetAsFirstSibling();

        var rulerRowLe = _timeRulerRow.AddComponent<LayoutElement>();
        rulerRowLe.minHeight = timeRulerHeight;
        rulerRowLe.preferredHeight = timeRulerHeight;
        rulerRowLe.flexibleHeight = 0f;

        var rulerLayout = _timeRulerRow.AddComponent<HorizontalLayoutGroup>();
        rulerLayout.spacing = 6f;
        rulerLayout.childAlignment = TextAnchor.MiddleLeft;
        rulerLayout.childControlWidth = true;
        rulerLayout.childControlHeight = true;
        rulerLayout.childForceExpandWidth = false;
        rulerLayout.childForceExpandHeight = false;
        rulerLayout.padding = new RectOffset(4, 4, 0, 0);

        _rulerCheckboxSpacer = CreateChromeSpacer(_timeRulerRow.transform, "Spacer_Checkbox", checkboxSize);
        _rulerLabelSpacer = CreateChromeSpacer(_timeRulerRow.transform, "Spacer_Label", labelWidth);
        _rulerValueSpacer = CreateChromeSpacer(_timeRulerRow.transform, "Spacer_Value", valueColumnWidth);

        var plotGo = new GameObject("RulerPlot", typeof(RectTransform));
        plotGo.transform.SetParent(_timeRulerRow.transform, false);
        var plotLe = plotGo.AddComponent<LayoutElement>();
        plotLe.flexibleWidth = 1f;
        plotLe.flexibleHeight = 1f;
        plotLe.minWidth = 120f;
        plotLe.minHeight = timeRulerHeight - 4f;

        _timeRuler = plotGo.AddComponent<UnisisRobotTimelineTimeRuler>();
        _timeRuler.raycastTarget = false;
        ApplyTimeRulerLayout();
    }

    void CacheRulerSpacers(Transform rulerRoot)
    {
        _rulerCheckboxSpacer = FindSpacer(rulerRoot, "Spacer_Checkbox");
        _rulerLabelSpacer = FindSpacer(rulerRoot, "Spacer_Label");
        _rulerValueSpacer = FindSpacer(rulerRoot, "Spacer_Value");
    }

    static LayoutElement FindSpacer(Transform root, string name)
    {
        Transform t = root.Find(name);
        return t != null ? t.GetComponent<LayoutElement>() : null;
    }

    static LayoutElement CreateChromeSpacer(Transform parent, string name, float width)
    {
        var go = new GameObject(name, typeof(RectTransform));
        go.transform.SetParent(parent, false);
        var le = go.AddComponent<LayoutElement>();
        le.minWidth = width;
        le.preferredWidth = width;
        le.flexibleWidth = 0f;
        le.minHeight = 1f;
        le.preferredHeight = 1f;
        return le;
    }

    void EnsureRowContainer()
    {
        if (rowContainer != null && rowContainer != (transform as RectTransform))
            return;

        Transform existing = transform.Find("TimelineRows");
        if (existing != null)
        {
            rowContainer = existing as RectTransform;
            return;
        }

        var go = new GameObject("TimelineRows", typeof(RectTransform));
        go.transform.SetParent(transform, false);
        rowContainer = go.GetComponent<RectTransform>();
        rowContainer.anchorMin = Vector2.zero;
        rowContainer.anchorMax = Vector2.one;
        rowContainer.offsetMin = Vector2.zero;
        rowContainer.offsetMax = Vector2.zero;
    }

    void EnsureLayoutGroup()
    {
        if (rowContainer == null)
            return;

        var oldFitter = rowContainer.GetComponent<ContentSizeFitter>();
        if (oldFitter != null)
            Destroy(oldFitter);

        var v = rowContainer.GetComponent<VerticalLayoutGroup>();
        if (v == null)
            v = rowContainer.gameObject.AddComponent<VerticalLayoutGroup>();
        v.spacing = rowSpacing;
        v.childAlignment = TextAnchor.UpperLeft;
        v.childControlWidth = true;
        v.childControlHeight = true;
        v.childForceExpandWidth = true;
        v.childForceExpandHeight = false;
        v.padding = new RectOffset(4, 4, 4, 4);
    }

    void ApplyBackground()
    {
        var image = GetComponent<Image>();
        if (image == null)
            image = gameObject.AddComponent<Image>();
        image.color = plotBackgroundColor;
        image.raycastTarget = false;
    }

    static Font GetDefaultFont()
    {
        if (s_defaultFont != null)
            return s_defaultFont;
        s_defaultFont = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        if (s_defaultFont == null)
            s_defaultFont = Resources.GetBuiltinResource<Font>("Arial.ttf");
        if (s_defaultFont == null)
            s_defaultFont = Font.CreateDynamicFontFromOSFont("Arial", 12);
        return s_defaultFont;
    }
}
