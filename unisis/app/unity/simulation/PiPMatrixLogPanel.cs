using System.Collections.Generic;
using System.Text;
using UnityEngine;
using UnityEngine.UI;

/// <summary>
/// Minimal full-screen-adjacent overlay: dark glass + streaming neon-green English lines (mock telemetry).
/// Intended for a subdued Matrix / console readout; wire to real logs later.
/// </summary>
[DisallowMultipleComponent]
public sealed class PiPMatrixLogPanel : MonoBehaviour
{
    const int MaxVisibleLines = 48;
    static readonly Color kNeon = new Color(0.15f, 1f, 0.38f, 0.92f);

    readonly List<string> _lines = new List<string>(MaxVisibleLines + 4);
    readonly StringBuilder _sb = new StringBuilder(4096);
    Text _text;
    RectTransform _panelRt;
    float _nextLineTime;

    /// <summary>Cryptic English tokens; swapped / combined for variety.</summary>
    static readonly string[] kVerb = { "SYNC", "PING", "ROUTE", "MESH", "BIND", "HASH", "MUX", "LOCK", "NODE", "CRC" };
    static readonly string[] kNoun = { "uplink", "frame", "shard", "sector", "relay", "cipher", "payload", "socket", "vault", "lane" };
    static readonly string[] kState = { "ok", "idle", "hold", "arm", "purge", "defer", "prime", "mute" };
    static readonly string[] kHex = { "0x4a2f", "0x9c01", "0x7e44", "0x1b83", "0xf20a", "0x55d0" };

    public RectTransform PanelRect => _panelRt;
    public bool IsVisible => _panelRt != null && _panelRt.gameObject.activeSelf;

    public static PiPMatrixLogPanel Create(Canvas parent, Vector2 panelPixelSize)
    {
        Font font = BuiltinUiFont();
        float pad = 10f;

        var root = new GameObject("PiP_MatrixLogRoot", typeof(RectTransform));
        root.transform.SetParent(parent.transform, false);
        var p = root.AddComponent<PiPMatrixLogPanel>();
        p._panelRt = root.GetComponent<RectTransform>();
        p._panelRt.anchorMin = new Vector2(0f, 0f);
        p._panelRt.anchorMax = new Vector2(0f, 0f);
        p._panelRt.pivot = new Vector2(1f, 1f);
        p._panelRt.sizeDelta = panelPixelSize;

        var frame = root.AddComponent<Image>();
        frame.color = new Color(0.02f, 0.03f, 0.02f, 0.88f);
        frame.raycastTarget = false;

        var border = new GameObject("Border", typeof(RectTransform));
        border.transform.SetParent(root.transform, false);
        var borderRt = border.GetComponent<RectTransform>();
        borderRt.anchorMin = Vector2.zero;
        borderRt.anchorMax = Vector2.one;
        borderRt.offsetMin = new Vector2(1f, 1f);
        borderRt.offsetMax = new Vector2(-1f, -1f);
        var borderImg = border.AddComponent<Image>();
        borderImg.color = new Color(0.15f, 1f, 0.35f, 0.28f);
        borderImg.raycastTarget = false;

        var inner = new GameObject("Inner", typeof(RectTransform));
        inner.transform.SetParent(root.transform, false);
        var innerRt = inner.GetComponent<RectTransform>();
        innerRt.anchorMin = Vector2.zero;
        innerRt.anchorMax = Vector2.one;
        innerRt.offsetMin = new Vector2(pad, pad);
        innerRt.offsetMax = new Vector2(-pad, -pad);

        var textGo = new GameObject("Stream", typeof(RectTransform));
        textGo.transform.SetParent(inner.transform, false);
        var textRt = textGo.GetComponent<RectTransform>();
        textRt.anchorMin = new Vector2(0f, 0f);
        textRt.anchorMax = new Vector2(1f, 1f);
        textRt.offsetMin = Vector2.zero;
        textRt.offsetMax = Vector2.zero;

        var t = textGo.AddComponent<Text>();
        if (font != null)
            t.font = font;
        else
            Debug.LogError("[PiPMatrixLogPanel] No built-in UI font — assign LegacyRuntime.ttf or Arial in Resources.");
        t.fontSize = 11;
        t.fontStyle = FontStyle.Normal;
        t.color = kNeon;
        t.alignment = TextAnchor.UpperLeft;
        t.horizontalOverflow = HorizontalWrapMode.Wrap;
        t.verticalOverflow = VerticalWrapMode.Overflow;
        t.raycastTarget = false;
        t.lineSpacing = 0.85f;
        t.supportRichText = false;
        p._text = t;

        var outline = textGo.AddComponent<Outline>();
        outline.effectColor = new Color(0f, 0.45f, 0.12f, 0.35f);
        outline.effectDistance = new Vector2(0.6f, -0.6f);

        root.SetActive(false);
        return p;
    }

    void OnEnable()
    {
        ResolveStreamTextIfNeeded(force: false);
    }

    bool ResolveStreamTextIfNeeded(bool force)
    {
        if (!force && _text != null)
            return true;
        if (_panelRt == null)
            return false;
        _text = _panelRt.GetComponentInChildren<Text>(true);
        return _text != null;
    }

    static Font BuiltinUiFont()
    {
        Font f = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        return f != null ? f : Resources.GetBuiltinResource<Font>("Arial.ttf");
    }

    public void SetVisible(bool visible)
    {
        if (_panelRt != null)
            _panelRt.gameObject.SetActive(visible);
        if (!visible)
            return;
        if (!ResolveStreamTextIfNeeded(force: false))
            return;
        SeedIfEmpty();
        _nextLineTime = Time.unscaledTime;
    }

    void Update()
    {
        if (!IsVisible)
            return;
        if (!ResolveStreamTextIfNeeded(force: false))
            return;
        float now = Time.unscaledTime;
        if (now < _nextLineTime)
            return;
        _nextLineTime = now + Random.Range(0.04f, 0.14f);
        AppendLine(MakeLine());
    }

    void SeedIfEmpty()
    {
        if (!ResolveStreamTextIfNeeded(force: false))
            return;
        if (_lines.Count > 0)
            return;
        for (int i = 0; i < 14; i++)
            AppendLine(MakeLine());
    }

    string MakeLine()
    {
        return string.Format(
            "[{0}.{1:D3}] {2} {3} :: {4}/{5} [{6}]",
            System.DateTime.UtcNow.ToString("HHmmss"),
            (int)(Time.unscaledTime * 1000f) % 1000,
            kVerb[Random.Range(0, kVerb.Length)],
            kNoun[Random.Range(0, kNoun.Length)],
            kState[Random.Range(0, kState.Length)],
            kHex[Random.Range(0, kHex.Length)],
            Random.Range(8, 999).ToString("D3"));
    }

    void AppendLine(string line)
    {
        if (!ResolveStreamTextIfNeeded(force: false))
            return;
        if (line == null)
            line = string.Empty;

        _lines.Add(line);
        while (_lines.Count > MaxVisibleLines)
            _lines.RemoveAt(0);
        _sb.Clear();
        for (int i = 0; i < _lines.Count; i++)
        {
            _sb.AppendLine(_lines[i]);
        }
        _text.text = _sb.ToString();
    }
}
