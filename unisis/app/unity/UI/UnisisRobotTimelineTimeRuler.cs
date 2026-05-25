using System;
using System.Collections.Generic;
using System.Globalization;
using UnityEngine;
using UnityEngine.UI;

/// <summary>
/// Scrolling time ruler aligned with waveform rows (newest time on the right).
/// </summary>
[RequireComponent(typeof(CanvasRenderer))]
public sealed class UnisisRobotTimelineTimeRuler : MaskableGraphic
{
    [SerializeField] float historySeconds = 20f;
    [SerializeField] float majorTickInterval = 1f;
    [SerializeField] float minorTickInterval = 0.2f;
    [SerializeField] int labelEverySeconds = 5;
    [SerializeField] float lineThickness = 1f;
    [SerializeField] int labelFontSize = 16;

    readonly List<Text> _labels = new List<Text>();
    RectTransform _labelRoot;
    Font _font;
    float _lastRefreshTime = -1f;
    int _lastLabelTextSecond = int.MinValue;

    public float HistorySeconds
    {
        get => historySeconds;
        set => historySeconds = Mathf.Max(0.5f, value);
    }

    public void Configure(float history, Font font, int fontSize, int labelIntervalSeconds)
    {
        HistorySeconds = history;
        _font = font;
        labelFontSize = Mathf.Max(8, fontSize);
        labelEverySeconds = Mathf.Max(1, labelIntervalSeconds);
        EnsureLabelRoot();
        SetVerticesDirty();
    }

    public void Refresh(float now)
    {
        _lastRefreshTime = now;
        SetVerticesDirty();
        UpdateLabelPositions(now);
        int sec = Mathf.FloorToInt(now);
        if (sec != _lastLabelTextSecond)
        {
            _lastLabelTextSecond = sec;
            UpdateLabelTexts(now);
        }
    }

    protected override void OnRectTransformDimensionsChange()
    {
        base.OnRectTransformDimensionsChange();
        if (_lastRefreshTime >= 0f)
        {
            UpdateLabelPositions(_lastRefreshTime);
            UpdateLabelTexts(_lastRefreshTime);
        }
        SetVerticesDirty();
    }

    void EnsureLabelRoot()
    {
        if (_labelRoot != null)
            return;
        var go = new GameObject("Labels", typeof(RectTransform));
        go.transform.SetParent(rectTransform, false);
        _labelRoot = go.GetComponent<RectTransform>();
        _labelRoot.anchorMin = Vector2.zero;
        _labelRoot.anchorMax = Vector2.one;
        _labelRoot.offsetMin = Vector2.zero;
        _labelRoot.offsetMax = Vector2.zero;
    }

    void UpdateLabelPositions(float now)
    {
        EnsureLabelRoot();
        Rect r = rectTransform.rect;
        if (r.width <= 1f || r.height <= 1f)
            return;

        float start = now - historySeconds;
        float firstMajor = Mathf.Ceil(start / majorTickInterval) * majorTickInterval;
        int labelIndex = 0;

        for (float t = firstMajor; t <= now + 0.001f; t += majorTickInterval)
        {
            float age = now - t;
            if (age < 0f || age > historySeconds)
                continue;

            int wholeSecond = Mathf.RoundToInt(t);
            if (wholeSecond % labelEverySeconds != 0)
                continue;

            float xNorm = 1f - (age / historySeconds);
            float x = (xNorm - 0.5f) * r.width;

            Text label = GetOrCreateLabel(labelIndex++);
            label.gameObject.SetActive(true);
            var rt = label.rectTransform;
            rt.anchorMin = new Vector2(0.5f, 1f);
            rt.anchorMax = new Vector2(0.5f, 1f);
            rt.pivot = new Vector2(0.5f, 1f);
            rt.sizeDelta = new Vector2(72f, labelFontSize + 6f);
            rt.anchoredPosition = new Vector2(x, -2f);
        }

        for (int i = labelIndex; i < _labels.Count; i++)
            _labels[i].gameObject.SetActive(false);
    }

    void UpdateLabelTexts(float now)
    {
        EnsureLabelRoot();
        Rect r = rectTransform.rect;
        if (r.width <= 1f || r.height <= 1f)
            return;

        float start = now - historySeconds;
        float firstMajor = Mathf.Ceil(start / majorTickInterval) * majorTickInterval;
        int labelIndex = 0;

        for (float t = firstMajor; t <= now + 0.001f; t += majorTickInterval)
        {
            float age = now - t;
            if (age < 0f || age > historySeconds)
                continue;

            int wholeSecond = Mathf.RoundToInt(t);
            if (wholeSecond % labelEverySeconds != 0)
                continue;

            Text label = GetOrCreateLabel(labelIndex++);
            label.font = _font != null ? _font : Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
            label.fontSize = labelFontSize;
            label.color = Color.white;
            label.alignment = TextAnchor.LowerCenter;
            label.text = FormatTickTime(t, now);
        }
    }

    Text GetOrCreateLabel(int index)
    {
        while (_labels.Count <= index)
        {
            var go = new GameObject("TickLabel", typeof(RectTransform));
            go.transform.SetParent(_labelRoot, false);
            var text = go.AddComponent<Text>();
            text.raycastTarget = false;
            text.horizontalOverflow = HorizontalWrapMode.Overflow;
            text.verticalOverflow = VerticalWrapMode.Truncate;
            text.supportRichText = false;
            text.font = _font != null ? _font : Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
            text.fontSize = labelFontSize;
            text.color = Color.white;
            text.alignment = TextAnchor.LowerCenter;
            _labels.Add(text);
        }
        return _labels[index];
    }

    static string FormatTickTime(float tickUnityTime, float nowUnityTime)
    {
        DateTime tickLocal = DateTime.Now.AddSeconds(tickUnityTime - nowUnityTime);
        return tickLocal.ToString("HH:mm:ss", CultureInfo.InvariantCulture);
    }

    protected override void OnPopulateMesh(VertexHelper vh)
    {
        vh.Clear();
        Rect r = rectTransform.rect;
        if (r.width <= 1f || r.height <= 1f)
            return;

        float now = _lastRefreshTime >= 0f ? _lastRefreshTime : Time.unscaledTime;
        Color tickColor = Color.white;
        float bottom = -r.height * 0.5f;

        float start = now - historySeconds;
        float firstMinor = Mathf.Ceil(start / minorTickInterval) * minorTickInterval;
        for (float t = firstMinor; t <= now + 0.001f; t += minorTickInterval)
        {
            float age = now - t;
            if (age < 0f || age > historySeconds)
                continue;

            float xNorm = 1f - (age / historySeconds);
            float x = (xNorm - 0.5f) * r.width;

            bool isMajor = IsMultipleOf(t, majorTickInterval);
            bool hasLabel = isMajor && (Mathf.RoundToInt(t) % labelEverySeconds == 0);
            float tickHeight = hasLabel ? r.height * 0.55f : (isMajor ? r.height * 0.42f : r.height * 0.22f);
            AddVerticalTick(vh, new Vector2(x, bottom), tickHeight, lineThickness, tickColor);
        }
    }

    static bool IsMultipleOf(float value, float step)
    {
        if (step <= 0f)
            return false;
        float n = value / step;
        return Mathf.Abs(n - Mathf.Round(n)) < 0.02f;
    }

    static void AddVerticalTick(VertexHelper vh, Vector2 bottomCenter, float height, float thickness, Color color)
    {
        float half = thickness * 0.5f;
        Vector2 bl = bottomCenter + new Vector2(-half, 0f);
        Vector2 br = bottomCenter + new Vector2(half, 0f);
        Vector2 tl = bottomCenter + new Vector2(-half, height);
        Vector2 tr = bottomCenter + new Vector2(half, height);

        int idx = vh.currentVertCount;
        UIVertex v = UIVertex.simpleVert;
        v.color = color;
        v.position = bl;
        vh.AddVert(v);
        v.position = tl;
        vh.AddVert(v);
        v.position = tr;
        vh.AddVert(v);
        v.position = br;
        vh.AddVert(v);
        vh.AddTriangle(idx, idx + 1, idx + 2);
        vh.AddTriangle(idx, idx + 2, idx + 3);
    }
}
