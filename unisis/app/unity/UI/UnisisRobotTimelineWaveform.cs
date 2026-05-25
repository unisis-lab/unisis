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

    readonly List<Sample> _samples = new List<Sample>(256);
    Color _waveColor = new Color(0.35f, 0.85f, 1f, 1f);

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
        _samples.Add(new Sample { time = unscaledTime, value = value });
        TrimOld(unscaledTime);
        SetVerticesDirty();
    }

    public void TrimOld(float now)
    {
        float cutoff = now - historySeconds;
        int remove = 0;
        while (remove < _samples.Count && _samples[remove].time < cutoff)
            remove++;
        if (remove > 0)
            _samples.RemoveRange(0, remove);
    }

    public void RefreshScroll(float now)
    {
        TrimOld(now);
        SetVerticesDirty();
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

        float now = Time.unscaledTime;
        TrimOld(now);

        float minV = float.PositiveInfinity;
        float maxV = float.NegativeInfinity;
        for (int i = 0; i < _samples.Count; i++)
        {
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

        float halfH = r.height * 0.5f;
        float y0 = -halfH;

        Vector2 prev = default;
        bool hasPrev = false;

        for (int i = 0; i < _samples.Count; i++)
        {
            Sample s = _samples[i];
            float age = now - s.time;
            if (age < 0f || age > historySeconds)
                continue;

            float xNorm = 1f - (age / historySeconds);
            float x = (xNorm - 0.5f) * r.width;
            float yNorm = (s.value - minV) / range;
            float y = y0 + yNorm * r.height;

            Vector2 p = new Vector2(x, y);
            if (hasPrev)
                AddLineSegment(vh, prev, p, lineThickness, _waveColor);
            else
                AddDot(vh, p, lineThickness * 1.5f, _waveColor);
            prev = p;
            hasPrev = true;
        }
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
