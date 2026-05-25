using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;

/// <summary>
/// One scrolling waveform row. X: time (newest on the right). Y: auto-scaled sample value.
/// </summary>
[RequireComponent(typeof(CanvasRenderer))]
public sealed class UnisisRobotTimelineWaveform : MaskableGraphic
{
    public struct Sample
    {
        public float time;
        public float value;
    }

    [SerializeField] float lineThickness = 2f;
    [SerializeField] float historySeconds = 20f;
    [SerializeField] float edgeBleedFraction = 0.035f;

    readonly List<Sample> _samples = new List<Sample>(256);
    readonly List<Vector2> _drawPoints = new List<Vector2>(256);
    Color _waveColor = new Color(0.35f, 0.85f, 1f, 1f);
    float _drawNow = -1f;

    public float HistorySeconds
    {
        get => historySeconds;
        set => historySeconds = Mathf.Max(0.5f, value);
    }

    public void SetWaveColor(Color color)
    {
        _waveColor = color;
        SetVerticesDirty();
    }

    public void ClearSamples()
    {
        _samples.Clear();
        SetVerticesDirty();
    }

    public void AppendSample(float unscaledTime, float value)
    {
        _drawNow = unscaledTime;
        _samples.Add(new Sample { time = unscaledTime, value = value });
        TrimOld(unscaledTime);
        SetVerticesDirty();
    }

    public void TrimOld(float now)
    {
        float cutoff = now - historySeconds - EdgeBleedSeconds();
        int remove = 0;
        while (remove < _samples.Count && _samples[remove].time < cutoff)
            remove++;
        if (remove > 0)
            _samples.RemoveRange(0, remove);
    }

    public void RefreshScroll(float now)
    {
        _drawNow = now;
        TrimOld(now);
        SetVerticesDirty();
    }

    float EdgeBleedSeconds()
    {
        return Mathf.Max(0.05f, historySeconds * edgeBleedFraction);
    }

    protected override void OnRectTransformDimensionsChange()
    {
        base.OnRectTransformDimensionsChange();
        SetVerticesDirty();
    }

    protected override void OnPopulateMesh(VertexHelper vh)
    {
        vh.Clear();
        Rect r = rectTransform.rect;
        if (r.width <= 1f || r.height <= 1f || _samples.Count == 0)
            return;

        float now = _drawNow >= 0f ? _drawNow : Time.unscaledTime;
        TrimOld(now);

        float minV = float.PositiveInfinity;
        float maxV = float.NegativeInfinity;
        float maxAge = historySeconds + EdgeBleedSeconds();
        for (int i = 0; i < _samples.Count; i++)
        {
            float age = now - _samples[i].time;
            if (age < 0f || age > maxAge)
                continue;
            float v = _samples[i].value;
            if (v < minV) minV = v;
            if (v > maxV) maxV = v;
        }
        if (float.IsInfinity(minV) || float.IsInfinity(maxV))
            return;

        float range = maxV - minV;
        if (range < 1e-6f)
            range = 1f;
        minV -= range * 0.08f;
        maxV += range * 0.08f;
        range = maxV - minV;

        float halfW = r.width * 0.5f;
        float halfH = r.height * 0.5f;
        float bleed = Mathf.Max(lineThickness * 2f, r.width * edgeBleedFraction);
        float xLeft = -halfW - bleed;
        float xRight = halfW + bleed;
        float y0 = -halfH;

        _drawPoints.Clear();
        for (int i = 0; i < _samples.Count; i++)
        {
            Sample s = _samples[i];
            float age = now - s.time;
            if (age < 0f || age > maxAge)
                continue;

            float xNorm = 1f - (age / historySeconds);
            float x = xLeft + xNorm * (xRight - xLeft);
            float yNorm = (s.value - minV) / range;
            float y = y0 + yNorm * r.height;
            _drawPoints.Add(new Vector2(x, y));
        }

        if (_drawPoints.Count == 0)
            return;

        ExtendDrawPointsToEdges(_drawPoints, xLeft, xRight);

        Vector2 prev = _drawPoints[0];
        for (int i = 1; i < _drawPoints.Count; i++)
        {
            Vector2 p = _drawPoints[i];
            AddLineSegment(vh, prev, p, lineThickness, _waveColor);
            prev = p;
        }
        if (_drawPoints.Count == 1)
            AddDot(vh, prev, lineThickness * 1.5f, _waveColor);
    }

    static void ExtendDrawPointsToEdges(List<Vector2> points, float xLeft, float xRight)
    {
        if (points.Count == 0)
            return;

        if (points.Count == 1)
        {
            float y = points[0].y;
            points[0] = new Vector2(xLeft, y);
            points.Add(new Vector2(xRight, y));
            return;
        }

        Vector2 first = points[0];
        Vector2 second = points[1];
        points[0] = ExtrapolateToX(first, second, xLeft);

        int last = points.Count - 1;
        Vector2 end = points[last];
        Vector2 beforeEnd = points[last - 1];
        points[last] = ExtrapolateToX(end, beforeEnd, xRight);
    }

    static Vector2 ExtrapolateToX(Vector2 from, Vector2 toward, float x)
    {
        float dx = toward.x - from.x;
        if (Mathf.Abs(dx) < 0.0001f)
            return new Vector2(x, from.y);
        float t = (x - from.x) / dx;
        return from + (toward - from) * t;
    }

    static void AddDot(VertexHelper vh, Vector2 center, float radius, Color color)
    {
        int idx = vh.currentVertCount;
        UIVertex v = UIVertex.simpleVert;
        v.color = color;
        v.position = center + new Vector2(-radius, -radius);
        vh.AddVert(v);
        v.position = center + new Vector2(-radius, radius);
        vh.AddVert(v);
        v.position = center + new Vector2(radius, radius);
        vh.AddVert(v);
        v.position = center + new Vector2(radius, -radius);
        vh.AddVert(v);
        vh.AddTriangle(idx, idx + 1, idx + 2);
        vh.AddTriangle(idx, idx + 2, idx + 3);
    }

    static void AddLineSegment(VertexHelper vh, Vector2 a, Vector2 b, float thickness, Color color)
    {
        Vector2 dir = b - a;
        float len = dir.magnitude;
        if (len < 0.001f)
            return;
        Vector2 n = new Vector2(-dir.y, dir.x).normalized * (thickness * 0.5f);

        int idx = vh.currentVertCount;
        UIVertex v = UIVertex.simpleVert;
        v.color = color;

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
