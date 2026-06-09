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
        public Sync source;
        public string robot;
        public string endEffector;
        public string[] dimensions;
    }

    struct PendingSample
    {
        public Sync source;
        public string robot;
        public float[] values;
        public float time;
    }

    static readonly Dictionary<Sync, PendingSchema> s_schemaBySync = new Dictionary<Sync, PendingSchema>();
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
    public float checkboxLabelGap = 8f;
    public float plotGapBeforeDivider = 12f;
    public float plotDividerWidth = 1f;
    public float timeRulerHeight = 40f;
    [Tooltip("0 = auto from label/value font size.")]
    public float columnHeaderHeight = 0f;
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
    LayoutElement _rulerCheckboxGapSpacer;
    Text _headerActionText;
    Text _headerValueText;
    LayoutElement _rulerPlotGapSpacer;
    TimelineVerticalDividerGraphic _rulerPlotDivider;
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

    [RequireComponent(typeof(CanvasRenderer))]
    public sealed class TimelineVerticalDividerGraphic : MaskableGraphic
    {
        static readonly Color DividerColor = new Color(0.55f, 0.58f, 0.62f, 0.75f);

        protected override void Awake()
        {
            if (GetComponent<CanvasRenderer>() == null)
                gameObject.AddComponent<CanvasRenderer>();
            base.Awake();
            color = Color.white;
            raycastTarget = false;
        }

        protected override void OnPopulateMesh(VertexHelper vh)
        {
            vh.Clear();
            Rect r = rectTransform.rect;
            if (r.width <= 0.01f || r.height <= 1f)
                return;

            float hw = r.width * 0.5f;
            float hh = r.height * 0.5f;
            AddQuad(vh, new Vector2(-hw, -hh), new Vector2(hw, hh), DividerColor);
        }

        static void AddQuad(VertexHelper vh, Vector2 min, Vector2 max, Color c)
        {
            int idx = vh.currentVertCount;
            UIVertex v = UIVertex.simpleVert;
            v.color = c;
            v.position = new Vector2(min.x, min.y);
            vh.AddVert(v);
            v.position = new Vector2(min.x, max.y);
            vh.AddVert(v);
            v.position = new Vector2(max.x, max.y);
            vh.AddVert(v);
            v.position = new Vector2(max.x, min.y);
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
        Sync.DefaultSyncChanged += OnDefaultSyncChanged;
        ReapplySchemaForDefaultSync();
    }

    void OnDisable()
    {
        Sync.DefaultSyncChanged -= OnDefaultSyncChanged;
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

    public static void ReceiveTelemetrySchema(Sync source, string robot, string endEffector, string[] dimensions)
    {
        if (source == null || dimensions == null || dimensions.Length == 0)
            return;

        var copy = new string[dimensions.Length];
        Array.Copy(dimensions, copy, dimensions.Length);
        var pending = new PendingSchema
        {
            source = source,
            robot = robot ?? string.Empty,
            endEffector = endEffector ?? string.Empty,
            dimensions = copy
        };
        s_schemaBySync[source] = pending;

        // Always queue for the main-thread UI; also bind immediately when this Sync is selected.
        if (source == Sync.DefaultSync || Sync.DefaultSync == null)
            s_pendingSchemas.Enqueue(pending);
    }

    public static void ReceiveTelemetrySample(Sync source, string robot, float[] values, float time)
    {
        if (source == null || values == null || values.Length == 0)
            return;
        if (Sync.DefaultSync != null && source != Sync.DefaultSync)
            return;

        var copy = new float[values.Length];
        Array.Copy(values, copy, values.Length);
        s_pendingSamples.Enqueue(new PendingSample
        {
            source = source,
            robot = robot ?? string.Empty,
            values = copy,
            time = time
        });
    }

    /// <summary>Legacy queue entry point (no Sync routing).</summary>
    public static void EnqueueSchemaFromBackground(string robot, string endEffector, string[] dimensions)
    {
        ReceiveTelemetrySchema(Sync.DefaultSync, robot, endEffector, dimensions);
    }

    /// <summary>Legacy queue entry point (no Sync routing).</summary>
    public static void EnqueueSampleFromBackground(string robot, float[] values, float time)
    {
        ReceiveTelemetrySample(Sync.DefaultSync, robot, values, time);
    }

    void OnDefaultSyncChanged(Sync newDefault)
    {
        ReapplySchemaForDefaultSync();
    }

    void ReapplySchemaForDefaultSync()
    {
        UnisisRobotTimelineUi ui = ResolveInstance();
        if (ui == null)
            return;

        Sync active = Sync.DefaultSync;
        if (active == null)
        {
            ui.ResetForSyncSwitch();
            return;
        }

        if (s_schemaBySync.TryGetValue(active, out PendingSchema schema))
            ui.ApplySchema(schema.robot, schema.endEffector, schema.dimensions, force: true);
        else
            active.RefreshRobotTelemetry();
    }

    void ResetForSyncSwitch()
    {
        _activeRobot = string.Empty;
        _dimensionOrder = Array.Empty<string>();
        ClearRows();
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
        {
            if (schema.source != null && schema.source != Sync.DefaultSync)
                continue;
            ui.ApplySchema(schema.robot, schema.endEffector, schema.dimensions, force: false);
        }

        while (s_pendingSamples.TryDequeue(out PendingSample sample))
        {
            if (sample.source != null && sample.source != Sync.DefaultSync)
                continue;
            if (ui.RowCount == 0)
            {
                // Schema not applied yet — keep sample for a later frame.
                s_pendingSamples.Enqueue(sample);
                break;
            }
            ui.ApplySample(sample.robot, sample.values, sample.time);
        }
    }

    internal int RowCount => _rows.Count;

    void ApplySchema(string robot, string endEffector, string[] dimensions, bool force)
    {
        if (string.IsNullOrEmpty(robot) || dimensions == null || dimensions.Length == 0)
            return;

        if (!force)
        {
            if (!string.IsNullOrWhiteSpace(robotId))
            {
                if (!string.Equals(robot, robotId.Trim(), StringComparison.Ordinal))
                    return;
            }
            else if (!string.IsNullOrEmpty(_activeRobot) && !string.Equals(robot, _activeRobot, StringComparison.Ordinal))
            {
                return;
            }
        }

        if (!force && _rows.Count > 0 && DimensionsMatch(_dimensionOrder, dimensions))
            return;

        _activeRobot = robot;
        _dimensionOrder = dimensions;
        RebuildRows();

        if (showDebugLog)
            Debug.Log($"[UnisisRobotTimelineUi] schema robot={robot} rows={_rows.Count} (TimelineRows under {RowContainerPath()})");
    }

    string RowContainerPath()
    {
        if (rowContainer == null)
            return "(no rowContainer)";
        return rowContainer.name;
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
        float topRowH = GetTopChromeRowHeight();
        int gapCount = rowCount > 0 ? rowCount : 0;
        float available = totalHeight - paddingY - topRowH - spacing * gapCount;
        return Mathf.Max(minRowHeight, available / Mathf.Max(1, rowCount));
    }

    float GetTopChromeRowHeight()
    {
        return Mathf.Max(timeRulerHeight, GetColumnHeaderHeight());
    }

    float GetColumnHeaderHeight()
    {
        if (columnHeaderHeight > 0f)
            return columnHeaderHeight;
        return Mathf.Max(labelFontSize, valueFontSize) + 10f;
    }

    void ApplyTimeRulerLayout()
    {
        if (_timeRulerRow == null)
            return;

        float h = GetTopChromeRowHeight();
        var rulerLe = _timeRulerRow.GetComponent<LayoutElement>();
        if (rulerLe == null)
            rulerLe = _timeRulerRow.AddComponent<LayoutElement>();
        rulerLe.minHeight = h;
        rulerLe.preferredHeight = h;
        rulerLe.flexibleHeight = 0f;

        SetSpacerWidth(_rulerCheckboxSpacer, checkboxSize);
        SetSpacerWidth(_rulerCheckboxGapSpacer, checkboxLabelGap);
        ApplyColumnHeader(_headerActionText, "Action", labelWidth, labelFontSize, TextAnchor.MiddleLeft, h);
        ApplyColumnHeader(_headerValueText, "Value", valueColumnWidth, valueFontSize, TextAnchor.MiddleRight, h);
        SetSpacerWidth(_rulerPlotGapSpacer, plotGapBeforeDivider);
        SetSpacerHeight(_rulerCheckboxSpacer, h);
        SetSpacerHeight(_rulerCheckboxGapSpacer, h);
        SetSpacerHeight(_rulerPlotGapSpacer, h);
        SetDividerHeight(_rulerPlotDivider, h);

        if (_timeRuler != null)
        {
            _timeRuler.Configure(historySeconds, GetDefaultFont(), timeRulerLabelFontSize, timeRulerLabelEverySeconds);
            _timeRuler.Refresh(Time.unscaledTime);
        }
    }

    void DestroyLegacyColumnHeaderRow()
    {
        if (rowContainer == null)
            return;
        Transform legacy = rowContainer.Find("ColumnHeader");
        if (legacy != null)
            Destroy(legacy.gameObject);
    }

    static void ApplyColumnHeader(Text header, string title, float width, int fontSize, TextAnchor alignment, float rowHeight)
    {
        if (header == null)
            return;
        header.text = title;
        header.font = GetDefaultFont();
        header.fontStyle = FontStyle.Bold;
        header.fontSize = fontSize;
        header.color = Color.white;
        header.alignment = alignment;
        var le = header.GetComponent<LayoutElement>();
        if (le != null)
        {
            le.minWidth = width;
            le.preferredWidth = width;
            le.minHeight = rowHeight;
            le.preferredHeight = rowHeight;
        }
    }

    static void SetSpacerWidth(LayoutElement spacer, float width)
    {
        if (spacer == null)
            return;
        spacer.minWidth = width;
        spacer.preferredWidth = width;
    }

    static void SetSpacerHeight(LayoutElement spacer, float height)
    {
        if (spacer == null)
            return;
        spacer.minHeight = height;
        spacer.preferredHeight = height;
    }

    static void SetDividerHeight(TimelineVerticalDividerGraphic divider, float height)
    {
        if (divider == null)
            return;
        var le = divider.GetComponent<LayoutElement>();
        if (le != null)
        {
            le.minHeight = height;
            le.preferredHeight = height;
        }
        divider.SetAllDirty();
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
            _rows[i].SetRowHeight(h, checkboxLabelGap, plotGapBeforeDivider);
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
        CreateChromeSpacer(rowGo.transform, "Spacer_CheckboxGap", checkboxLabelGap, rowH);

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

        CreateChromeSpacer(rowGo.transform, "Spacer_PlotGap", plotGapBeforeDivider, rowH);
        CreatePlotDivider(rowGo.transform, rowH);

        UnisisRobotTimelineWaveform waveform = CreateWaveformPlot(rowGo.transform, Mathf.Max(4f, rowH - 2f), out GameObject plotGo);

        var row = rowGo.AddComponent<UnisisRobotTimelineRow>();
        row.Bind(checkbox, label, valueLabel, plotGo, waveform);
        row.Configure(dimensionName, waveColor, historySeconds, labelFontSize, valueFontSize);
        row.SetRowHeight(rowH, checkboxLabelGap, plotGapBeforeDivider);

        return row;
    }

    TimelineVerticalDividerGraphic CreatePlotDivider(Transform parent, float rowHeight)
    {
        var go = new GameObject("PlotDivider", typeof(RectTransform), typeof(CanvasRenderer));
        go.transform.SetParent(parent, false);
        var le = go.AddComponent<LayoutElement>();
        le.minWidth = plotDividerWidth;
        le.preferredWidth = plotDividerWidth;
        le.flexibleWidth = 0f;
        le.minHeight = rowHeight;
        le.preferredHeight = rowHeight;
        le.flexibleHeight = 1f;
        var divider = go.AddComponent<TimelineVerticalDividerGraphic>();
        divider.SetAllDirty();
        return divider;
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
        DestroyLegacyColumnHeaderRow();

        float h = GetTopChromeRowHeight();

        if (_timeRulerRow != null && _timeRuler != null)
        {
            UpgradeTopChromeRow(_timeRulerRow.transform, h);
            CacheTopRowChrome(_timeRulerRow.transform);
            _timeRulerRow.transform.SetAsFirstSibling();
            ApplyTimeRulerLayout();
            return;
        }

        Transform existing = rowContainer.Find("TimeRuler");
        if (existing != null)
        {
            _timeRulerRow = existing.gameObject;
            _timeRuler = _timeRulerRow.GetComponentInChildren<UnisisRobotTimelineTimeRuler>();
            UpgradeTopChromeRow(_timeRulerRow.transform, h);
            CacheTopRowChrome(_timeRulerRow.transform);
            _timeRulerRow.transform.SetAsFirstSibling();
            ApplyTimeRulerLayout();
            return;
        }

        _timeRulerRow = new GameObject("TimeRuler", typeof(RectTransform));
        _timeRulerRow.transform.SetParent(rowContainer, false);
        _timeRulerRow.transform.SetAsFirstSibling();
        BuildTopChromeRow(_timeRulerRow, h);
        ApplyTimeRulerLayout();
    }

    void BuildTopChromeRow(GameObject rowGo, float h)
    {
        var rowLe = rowGo.AddComponent<LayoutElement>();
        rowLe.minHeight = h;
        rowLe.preferredHeight = h;
        rowLe.flexibleHeight = 0f;

        var layout = rowGo.AddComponent<HorizontalLayoutGroup>();
        layout.spacing = 6f;
        layout.childAlignment = TextAnchor.MiddleLeft;
        layout.childControlWidth = true;
        layout.childControlHeight = true;
        layout.childForceExpandWidth = false;
        layout.childForceExpandHeight = true;
        layout.padding = new RectOffset(4, 4, 0, 0);

        _rulerCheckboxSpacer = CreateChromeSpacer(rowGo.transform, "Spacer_Checkbox", checkboxSize, h);
        _rulerCheckboxGapSpacer = CreateChromeSpacer(rowGo.transform, "Spacer_CheckboxGap", checkboxLabelGap, h);
        _headerActionText = CreateColumnHeader(rowGo.transform, "Header_Action", "Action", TextAnchor.MiddleLeft, labelWidth, labelFontSize, h);
        _headerValueText = CreateColumnHeader(rowGo.transform, "Header_Value", "Value", TextAnchor.MiddleRight, valueColumnWidth, valueFontSize, h);
        _rulerPlotGapSpacer = CreateChromeSpacer(rowGo.transform, "Spacer_PlotGap", plotGapBeforeDivider, h);
        _rulerPlotDivider = CreatePlotDivider(rowGo.transform, h);

        GameObject rulerPlotRoot = CreatePlotContainer(rowGo.transform, "RulerPlot", h - 4f, out LayoutElement _);
        _timeRuler = CreateRulerGraphic(rulerPlotRoot.transform);
    }

    static void StretchToParent(RectTransform rt)
    {
        rt.anchorMin = Vector2.zero;
        rt.anchorMax = Vector2.one;
        rt.offsetMin = Vector2.zero;
        rt.offsetMax = Vector2.zero;
    }

    GameObject CreatePlotContainer(Transform parent, string name, float minHeight, out LayoutElement plotLe)
    {
        var plotGo = new GameObject(name, typeof(RectTransform));
        plotGo.transform.SetParent(parent, false);
        plotLe = plotGo.AddComponent<LayoutElement>();
        plotLe.flexibleWidth = 1f;
        plotLe.flexibleHeight = 1f;
        plotLe.minWidth = 120f;
        plotLe.minHeight = minHeight;
        if (plotGo.GetComponent<RectMask2D>() == null)
            plotGo.AddComponent<RectMask2D>();
        return plotGo;
    }

    UnisisRobotTimelineWaveform CreateWaveformPlot(Transform parent, float minHeight, out GameObject plotRoot)
    {
        plotRoot = CreatePlotContainer(parent, "Plot", minHeight, out _);
        var waveGo = new GameObject("Waveform", typeof(RectTransform));
        waveGo.transform.SetParent(plotRoot.transform, false);
        StretchToParent(waveGo.GetComponent<RectTransform>());
        var waveform = waveGo.AddComponent<UnisisRobotTimelineWaveform>();
        waveform.raycastTarget = false;
        return waveform;
    }

    UnisisRobotTimelineTimeRuler CreateRulerGraphic(Transform plotRoot)
    {
        var rulerGo = new GameObject("RulerGraphic", typeof(RectTransform));
        rulerGo.transform.SetParent(plotRoot, false);
        StretchToParent(rulerGo.GetComponent<RectTransform>());
        var ruler = rulerGo.AddComponent<UnisisRobotTimelineTimeRuler>();
        ruler.raycastTarget = false;
        return ruler;
    }

    void UpgradeTopChromeRow(Transform root, float h)
    {
        DestroyLegacyColumnHeaderRow();
        RemoveChildIfExists(root, "Spacer_Label");
        RemoveChildIfExists(root, "Spacer_Value");
        RemoveChildIfExists(root, "Spacer_Plot");

        EnsureChromeSpacer(root, "Spacer_Checkbox", checkboxSize, h, 0);
        EnsureChromeSpacer(root, "Spacer_CheckboxGap", checkboxLabelGap, h, 1);
        EnsureColumnHeaderChild(root, "Header_Action", "Action", TextAnchor.MiddleLeft, labelWidth, labelFontSize, h, 2);
        EnsureColumnHeaderChild(root, "Header_Value", "Value", TextAnchor.MiddleRight, valueColumnWidth, valueFontSize, h, 3);
        EnsureChromeSpacer(root, "Spacer_PlotGap", plotGapBeforeDivider, h, 4);
        EnsurePlotDividerChild(root, h, 5);

        Transform plot = root.Find("RulerPlot");
        if (plot != null)
            plot.SetSiblingIndex(6);
    }

    void CacheTopRowChrome(Transform root)
    {
        _rulerCheckboxSpacer = FindSpacer(root, "Spacer_Checkbox");
        _rulerCheckboxGapSpacer = FindSpacer(root, "Spacer_CheckboxGap");
        _headerActionText = FindHeader(root, "Header_Action");
        _headerValueText = FindHeader(root, "Header_Value");
        _rulerPlotGapSpacer = FindSpacer(root, "Spacer_PlotGap");
        Transform divider = root.Find("PlotDivider");
        _rulerPlotDivider = divider != null ? divider.GetComponent<TimelineVerticalDividerGraphic>() : null;
        if (_timeRuler == null)
        {
            Transform plot = root.Find("RulerPlot");
            if (plot != null)
                _timeRuler = plot.GetComponent<UnisisRobotTimelineTimeRuler>();
        }
    }

    static void RemoveChildIfExists(Transform root, string name)
    {
        Transform t = root.Find(name);
        if (t != null)
            Destroy(t.gameObject);
    }

    void EnsureChromeSpacer(Transform root, string name, float width, float height, int siblingIndex)
    {
        LayoutElement le = FindSpacer(root, name);
        if (le == null)
            le = CreateChromeSpacer(root, name, width, height);
        le.transform.SetSiblingIndex(siblingIndex);
        SetSpacerWidth(le, width);
        SetSpacerHeight(le, height);
    }

    void EnsureColumnHeaderChild(Transform root, string name, string title, TextAnchor alignment, float width, int fontSize, float rowHeight, int siblingIndex)
    {
        Text header = FindHeader(root, name);
        if (header == null)
            header = CreateColumnHeader(root, name, title, alignment, width, fontSize, rowHeight);
        header.transform.SetSiblingIndex(siblingIndex);
        ApplyColumnHeader(header, title, width, fontSize, alignment, rowHeight);
    }

    void EnsurePlotDividerChild(Transform root, float rowHeight, int siblingIndex)
    {
        Transform divider = root.Find("PlotDivider");
        TimelineVerticalDividerGraphic graphic;
        if (divider == null)
            graphic = CreatePlotDivider(root, rowHeight);
        else
            graphic = divider.GetComponent<TimelineVerticalDividerGraphic>() ?? divider.gameObject.AddComponent<TimelineVerticalDividerGraphic>();
        graphic.transform.SetSiblingIndex(siblingIndex);
        SetDividerHeight(graphic, rowHeight);
        var le = graphic.GetComponent<LayoutElement>();
        if (le != null)
        {
            le.minWidth = plotDividerWidth;
            le.preferredWidth = plotDividerWidth;
        }
    }

    static Text FindHeader(Transform root, string name)
    {
        Transform t = root.Find(name);
        return t != null ? t.GetComponent<Text>() : null;
    }

    Text CreateColumnHeader(Transform parent, string name, string title, TextAnchor alignment, float width, int fontSize, float rowHeight)
    {
        var go = new GameObject(name, typeof(RectTransform));
        go.transform.SetParent(parent, false);
        var text = go.AddComponent<Text>();
        text.raycastTarget = false;
        text.supportRichText = false;
        text.horizontalOverflow = HorizontalWrapMode.Overflow;
        text.verticalOverflow = VerticalWrapMode.Truncate;
        ApplyColumnHeader(text, title, width, fontSize, alignment, rowHeight);
        var le = go.AddComponent<LayoutElement>();
        le.minWidth = width;
        le.preferredWidth = width;
        le.flexibleWidth = 0f;
        le.minHeight = rowHeight;
        le.preferredHeight = rowHeight;
        return text;
    }

    static LayoutElement FindSpacer(Transform root, string name)
    {
        Transform t = root.Find(name);
        return t != null ? t.GetComponent<LayoutElement>() : null;
    }

    static LayoutElement CreateChromeSpacer(Transform parent, string name, float width, float rowHeight)
    {
        var go = new GameObject(name, typeof(RectTransform));
        go.transform.SetParent(parent, false);
        var le = go.AddComponent<LayoutElement>();
        le.minWidth = width;
        le.preferredWidth = width;
        le.flexibleWidth = 0f;
        le.minHeight = rowHeight;
        le.preferredHeight = rowHeight;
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
