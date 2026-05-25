using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Reflection;
using UnityEngine;

/// <summary>
/// Updates one or more third-party <c>LineChart</c> components by chart id.
/// Assign each chart in <see cref="charts"/> (chart id + LineChart MonoBehaviour).
/// Future Python/Sync: {"type":"ui_line_chart","chart_id":"...","points":[{"label":"0s","value":10},...]}
/// </summary>
[DisallowMultipleComponent]
public sealed class UnisisLineChartUi : MonoBehaviour
{
    public static UnisisLineChartUi Instance { get; private set; }

    [Serializable]
    public struct ChartPoint
    {
        public string label;
        public float value;
    }

    [Serializable]
    public class ChartBinding
    {
        [Tooltip("Stable id used by callers and Sync messages (e.g. load_time, force_z).")]
        public string chartId;

        [Tooltip("The Line Chart (Script) component on a UI object.")]
        public MonoBehaviour lineChart;

        [Header("Play-mode test only")]
        [Tooltip("Shifts the test series along time/X (seconds). Labels and wave phase use (i * step + this), e.g. 0, 0.5, 1.0.")]
        public float testTimeOffsetSeconds;
    }

    struct PendingSeries
    {
        public string chartId;
        public ChartPoint[] points;
    }

    static readonly ConcurrentQueue<PendingSeries> s_pendingFromNetwork = new ConcurrentQueue<PendingSeries>();

    [Header("Charts")]
    public ChartBinding[] charts;

    [Header("Behavior")]
    public bool showDebugLog;

    [Header("Optional play-mode smoke test")]
    [Tooltip("When enabled, pushes a sine wave to every bound chart on Start and every testInterval seconds.")]
    public bool runPlayModeTest;
    [Tooltip("How often to refresh test data while in play mode.")]
    public float testInterval = 0.1f;
    [Tooltip("X-axis label step for each test point (e.g. 0.1 -> 0s, 0.1s, 0.2s, ...).")]
    public float testPointStepSeconds = 0.1f;
    [Tooltip("Number of points in the play-mode test series.")]
    public int testPointCount = 12;

    Dictionary<string, MonoBehaviour> _chartById;
    float _nextTestTime;

    void Awake()
    {
        RegisterInstance(this);
        RebuildLookup();
    }

    void OnEnable()
    {
        RegisterInstance(this);
        RebuildLookup();
    }

    void OnDestroy()
    {
        if (Instance == this)
            Instance = null;
    }

    void Start()
    {
        if (runPlayModeTest)
            PushPlayModeTestData();
        _nextTestTime = Time.unscaledTime + Mathf.Max(0.01f, testInterval);
    }

    void Update()
    {
        DrainPendingQueue();

        if (runPlayModeTest && Time.unscaledTime >= _nextTestTime)
        {
            _nextTestTime = Time.unscaledTime + Mathf.Max(0.01f, testInterval);
            PushPlayModeTestData();
        }
    }

    static void RegisterInstance(UnisisLineChartUi candidate)
    {
        if (candidate == null || !candidate.HasAnyBinding())
            return;
        Instance = candidate;
    }

    bool HasAnyBinding()
    {
        return charts != null && charts.Length > 0;
    }

    static UnisisLineChartUi ResolveInstance()
    {
        if (Instance != null && Instance.HasAnyBinding())
            return Instance;
#if UNITY_2020_1_OR_NEWER
        UnisisLineChartUi[] all = UnityEngine.Object.FindObjectsOfType<UnisisLineChartUi>(true);
#else
        UnisisLineChartUi[] all = new UnisisLineChartUi[] { UnityEngine.Object.FindObjectOfType<UnisisLineChartUi>() };
#endif
        if (all == null)
            return null;
        for (int i = 0; i < all.Length; i++)
        {
            if (all[i] != null && all[i].HasAnyBinding())
            {
                Instance = all[i];
                return all[i];
            }
        }
        return Instance;
    }

    public void RebuildLookup()
    {
        if (_chartById == null)
            _chartById = new Dictionary<string, MonoBehaviour>(StringComparer.Ordinal);
        else
            _chartById.Clear();

        if (charts == null)
            return;

        for (int i = 0; i < charts.Length; i++)
        {
            ChartBinding slot = charts[i];
            if (slot == null || string.IsNullOrWhiteSpace(slot.chartId) || slot.lineChart == null)
                continue;

            string id = slot.chartId.Trim();
            if (_chartById.ContainsKey(id))
            {
                Debug.LogWarning($"[UnisisLineChartUi] Duplicate chart id '{id}'; using the last binding.");
            }
            _chartById[id] = slot.lineChart;
        }
    }

    /// <summary>Thread-safe: call from Sync TCP receive thread.</summary>
    public static void EnqueueFromBackground(string chartId, ChartPoint[] points)
    {
        if (string.IsNullOrWhiteSpace(chartId) || points == null || points.Length == 0)
            return;
        s_pendingFromNetwork.Enqueue(new PendingSeries
        {
            chartId = chartId.Trim(),
            points = points
        });
    }

    /// <summary>Thread-safe: replace series for a chart from the network thread.</summary>
    public static void EnqueueFromBackground(string chartId, IList<ChartPoint> points)
    {
        if (string.IsNullOrWhiteSpace(chartId) || points == null || points.Count == 0)
            return;
        var copy = new ChartPoint[points.Count];
        for (int i = 0; i < points.Count; i++)
            copy[i] = points[i];
        EnqueueFromBackground(chartId, copy);
    }

    void DrainPendingQueue()
    {
        if (!s_pendingFromNetwork.TryPeek(out _))
            return;

        UnisisLineChartUi ui = ResolveInstance();
        if (ui == null)
        {
            if (showDebugLog)
                Debug.LogWarning("[UnisisLineChartUi] Pending chart updates but no configured instance.");
            return;
        }

        while (s_pendingFromNetwork.TryDequeue(out PendingSeries pending))
            ui.SetSeries(pending.chartId, pending.points);
    }

    /// <summary>Replace all data points on the chart with the given id.</summary>
    public bool SetSeries(string chartId, IList<ChartPoint> points)
    {
        if (string.IsNullOrWhiteSpace(chartId) || points == null || points.Count == 0)
            return false;

        if (_chartById == null || _chartById.Count == 0)
            RebuildLookup();

        if (!_chartById.TryGetValue(chartId.Trim(), out MonoBehaviour chart) || chart == null)
        {
            Debug.LogWarning($"[UnisisLineChartUi] Unknown chart id '{chartId}'.");
            return false;
        }

        bool ok = LineChartDriver.ApplySeries(chart, points, showDebugLog, out string error);
        if (!ok)
            Debug.LogWarning($"[UnisisLineChartUi] Failed to update '{chartId}': {error}");
        else if (showDebugLog)
            Debug.Log($"[UnisisLineChartUi] Updated '{chartId}' with {points.Count} point(s).");

        return ok;
    }

    public bool SetSeries(string chartId, ChartPoint[] points)
    {
        return points != null && SetSeries(chartId, (IList<ChartPoint>)points);
    }

    [ContextMenu("Push play-mode test data to all charts")]
    public void PushPlayModeTestData()
    {
        if (charts == null || charts.Length == 0)
            RebuildLookup();

        int n = Mathf.Max(1, testPointCount);
        float step = Mathf.Max(0.001f, testPointStepSeconds);
        float t = Time.unscaledTime;

        if (charts == null)
            return;

        for (int c = 0; c < charts.Length; c++)
        {
            ChartBinding binding = charts[c];
            if (binding == null || string.IsNullOrWhiteSpace(binding.chartId) || binding.lineChart == null)
                continue;

            string chartId = binding.chartId.Trim();
            float xShift = binding.testTimeOffsetSeconds;
            float phase = chartId.GetHashCode() * 0.001f;

            var pts = new ChartPoint[n];
            for (int i = 0; i < n; i++)
            {
                float xSec = i * step + xShift;
                pts[i] = new ChartPoint
                {
                    label = FormatSecondsLabel(xSec),
                    value = 10f + 25f * Mathf.Sin(xSec * 5.5f + t + phase)
                };
            }
            SetSeries(chartId, pts);
        }
    }

    static string FormatSecondsLabel(float seconds)
    {
        if (Mathf.Approximately(seconds, 0f))
            return "0s";
        if (seconds % 1f < 0.0001f)
            return ((int)seconds).ToString() + "s";
        return seconds.ToString("0.#") + "s";
    }

    /// <summary>
    /// Reflection bridge for third-party LineChart (Label + Value list in Inspector).
    /// </summary>
    static class LineChartDriver
    {
        const string ChartTypeName = "LineChart";

        static readonly string[] DataListFieldNames = { "dataPoints", "DataPoints", "m_DataPoints", "points", "Points" };
        static readonly string[] LabelMemberNames = { "label", "Label", "m_Label" };
        static readonly string[] ValueMemberNames = { "value", "Value", "m_Value" };
        static readonly string[] RefreshMethodNames = { "DrawChart", "Refresh", "Redraw", "UpdateChart", "Draw", "Rebuild", "Render" };

        public static bool ApplySeries(MonoBehaviour chart, IList<ChartPoint> points, bool showDebugLog, out string error)
        {
            error = null;
            if (chart == null)
            {
                error = "chart reference is null";
                return false;
            }

            Type chartType = chart.GetType();
            if (!string.Equals(chartType.Name, ChartTypeName, StringComparison.Ordinal))
            {
                error = $"expected component type {ChartTypeName}, got {chartType.Name}";
                return false;
            }

            // Evo.UI.LineChart: ClearData + AddDataPoint + DrawChart (DataPoint has no parameterless ctor).
            if (TryApplyViaChartApi(chart, chartType, points, out error))
                return true;

            if (!TryResolveDataList(chart, chartType, out object listInstance, out Type elementType, out string resolveError))
            {
                error = resolveError;
                return false;
            }

            if (!TryClearList(listInstance))
            {
                error = "could not clear existing data point list";
                return false;
            }

            FieldInfo labelField = null;
            FieldInfo valueField = null;
            PropertyInfo labelProp = null;
            PropertyInfo valueProp = null;

            for (int i = 0; i < points.Count; i++)
            {
                if (!TryCreateDataPoint(elementType, points[i], out object element, out string createError))
                {
                    error = createError;
                    return false;
                }

                if (!TryWriteLabelValue(element, elementType, points[i], ref labelField, ref valueField, ref labelProp, ref valueProp))
                {
                    error = "data point type has no label/value fields";
                    return false;
                }

                if (!TryAddToList(listInstance, element))
                {
                    error = "could not add item to data point list";
                    return false;
                }
            }

            if (!TryInvokeRefresh(chart, chartType) && showDebugLog)
                Debug.LogWarning("[UnisisLineChartUi] Data set but no DrawChart/Refresh-style method found on LineChart.");

            return true;
        }

        /// <summary>Evo.UI and similar assets expose ClearData / AddDataPoint / DrawChart.</summary>
        static bool TryApplyViaChartApi(MonoBehaviour chart, Type chartType, IList<ChartPoint> points, out string error)
        {
            error = null;
            const BindingFlags flags = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;

            MethodInfo clearData = chartType.GetMethod("ClearData", flags, null, Type.EmptyTypes, null);
            MethodInfo addPoint = chartType.GetMethod(
                "AddDataPoint",
                flags,
                null,
                new[] { typeof(string), typeof(float) },
                null);

            if (clearData == null || addPoint == null)
                return false;

            try
            {
                clearData.Invoke(chart, null);
                for (int i = 0; i < points.Count; i++)
                {
                    string label = points[i].label ?? string.Empty;
                    addPoint.Invoke(chart, new object[] { label, points[i].value });
                }

                TryInvokeRefresh(chart, chartType);
                return true;
            }
            catch (Exception ex)
            {
                error = $"Chart API failed: {ex.Message}";
                return false;
            }
        }

        static bool TryCreateDataPoint(Type elementType, ChartPoint point, out object instance, out string error)
        {
            instance = null;
            error = null;
            string label = point.label ?? string.Empty;

            ConstructorInfo ctor = elementType.GetConstructor(
                BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic,
                null,
                new[] { typeof(string), typeof(float) },
                null);
            if (ctor != null)
            {
                instance = ctor.Invoke(new object[] { label, point.value });
                return true;
            }

            ctor = elementType.GetConstructor(
                BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic,
                null,
                new[] { typeof(string), typeof(double) },
                null);
            if (ctor != null)
            {
                instance = ctor.Invoke(new object[] { label, (double)point.value });
                return true;
            }

            try
            {
                instance = Activator.CreateInstance(elementType, true);
                if (instance != null)
                    return true;
            }
            catch
            {
                // fall through
            }

            if (elementType.IsValueType)
            {
                instance = Activator.CreateInstance(elementType);
                return true;
            }

            error = $"no usable constructor for {elementType.FullName} (try Evo ClearData/AddDataPoint path)";
            return false;
        }

        static bool TryResolveDataList(MonoBehaviour chart, Type chartType, out object listInstance, out Type elementType, out string error)
        {
            listInstance = null;
            elementType = null;
            error = null;

            for (int i = 0; i < DataListFieldNames.Length; i++)
            {
                FieldInfo field = chartType.GetField(DataListFieldNames[i], BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
                if (field == null)
                    continue;

                object raw = field.GetValue(chart);
                if (raw == null)
                {
                    if (field.FieldType.IsArray)
                    {
                        error = $"field {field.Name} is null; assign default points in Inspector or initialize in LineChart";
                        return false;
                    }

                    if (typeof(System.Collections.IList).IsAssignableFrom(field.FieldType))
                    {
                        try
                        {
                            raw = Activator.CreateInstance(field.FieldType);
                            field.SetValue(chart, raw);
                        }
                        catch
                        {
                            error = $"field {field.Name} is null and could not be instantiated";
                            return false;
                        }
                    }
                }

                if (raw == null)
                    continue;

                if (raw is System.Collections.IList list)
                {
                    listInstance = list;
                    Type listType = field.FieldType;
                    if (listType.IsArray)
                        elementType = listType.GetElementType();
                    else if (listType.IsGenericType)
                        elementType = listType.GetGenericArguments()[0];
                    else if (list.Count > 0 && list[0] != null)
                        elementType = list[0].GetType();
                    else
                    {
                        error = $"cannot infer element type for {field.Name}; add one point in Inspector first";
                        return false;
                    }

                    return elementType != null;
                }
            }

            error = "no dataPoints-style list field found on LineChart";
            return false;
        }

        static bool TryClearList(object listInstance)
        {
            if (listInstance is System.Collections.IList list)
            {
                list.Clear();
                return true;
            }
            return false;
        }

        static bool TryAddToList(object listInstance, object element)
        {
            if (listInstance is System.Collections.IList list)
            {
                list.Add(element);
                return true;
            }
            return false;
        }

        static bool TryWriteLabelValue(
            object element,
            Type elementType,
            ChartPoint point,
            ref FieldInfo labelField,
            ref FieldInfo valueField,
            ref PropertyInfo labelProp,
            ref PropertyInfo valueProp)
        {
            if (labelField == null)
                labelField = FindField(elementType, LabelMemberNames);
            if (valueField == null)
                valueField = FindField(elementType, ValueMemberNames);
            if (labelProp == null)
                labelProp = FindProperty(elementType, LabelMemberNames);
            if (valueProp == null)
                valueProp = FindProperty(elementType, ValueMemberNames);

            bool wroteLabel = false;
            bool wroteValue = false;

            if (labelField != null)
            {
                labelField.SetValue(element, point.label ?? string.Empty);
                wroteLabel = true;
            }
            else if (labelProp != null && labelProp.CanWrite)
            {
                labelProp.SetValue(element, point.label ?? string.Empty, null);
                wroteLabel = true;
            }

            if (valueField != null)
            {
                valueField.SetValue(element, point.value);
                wroteValue = true;
            }
            else if (valueProp != null && valueProp.CanWrite)
            {
                valueProp.SetValue(element, point.value, null);
                wroteValue = true;
            }

            return wroteLabel && wroteValue;
        }

        static FieldInfo FindField(Type type, string[] names)
        {
            for (int i = 0; i < names.Length; i++)
            {
                FieldInfo f = type.GetField(names[i], BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
                if (f != null)
                    return f;
            }
            return null;
        }

        static PropertyInfo FindProperty(Type type, string[] names)
        {
            for (int i = 0; i < names.Length; i++)
            {
                PropertyInfo p = type.GetProperty(names[i], BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
                if (p != null)
                    return p;
            }
            return null;
        }

        static bool TryInvokeRefresh(MonoBehaviour chart, Type chartType)
        {
            for (int i = 0; i < RefreshMethodNames.Length; i++)
            {
                MethodInfo method = chartType.GetMethod(RefreshMethodNames[i], BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic, null, Type.EmptyTypes, null);
                if (method == null)
                    continue;
                method.Invoke(chart, null);
                return true;
            }
            return false;
        }
    }
}
