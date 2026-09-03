using System.Collections.Concurrent;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;

/// <summary>
/// Appends log rows to a ScrollView Content from a LogItem prefab.
/// Wire on the ScrollView: Content, Log Item Prefab, optional Scroll Rect.
/// Python sends: {"type":"ui_log_line","time":"HH:mm:ss","text":"...","color":"green"} (color optional, default white)
/// </summary>
[DisallowMultipleComponent]
public sealed class UnisisLogScrollUi : MonoBehaviour
{
    public static UnisisLogScrollUi Instance { get; private set; }

    struct LogLine
    {
        public string time;
        public string text;
        public string color;
    }

    static readonly ConcurrentQueue<LogLine> s_pendingFromNetwork = new ConcurrentQueue<LogLine>();

    [Header("References")]
    public RectTransform contentRoot;
    public UnisisLogItemView logItemPrefab;
    public ScrollRect scrollRect;

    [Header("Layout")]
    [Tooltip("Row height when Content uses Vertical/Grid Layout Group.")]
    public float rowHeight = 40f;

    [Header("Behavior")]
    public int maxVisibleItems = 200;
    public bool scrollToBottomOnAppend = true;
    public bool showDebugLog;

    readonly Queue<GameObject> _spawnedItems = new Queue<GameObject>();

    /// <summary>Thread-safe: call from Sync TCP receive thread.</summary>
    public static void EnqueueFromBackground(string time, string text, string color = null)
    {
        if (string.IsNullOrEmpty(text))
            return;
        s_pendingFromNetwork.Enqueue(new LogLine
        {
            time = time ?? string.Empty,
            text = text,
            color = color
        });
    }

    /// <summary>Local Unity-side log row (e.g. connection timeout). Uses wall-clock HH:mm:ss.</summary>
    public static void AppendLocal(string text, string color = null)
    {
        if (string.IsNullOrEmpty(text))
            return;
        EnqueueFromBackground(System.DateTime.Now.ToString("HH:mm:ss"), text, color);
    }

    void Awake()
    {
        RegisterInstance(this);
        if (scrollRect == null)
            scrollRect = GetComponentInParent<ScrollRect>();
        if (contentRoot == null && scrollRect != null)
            contentRoot = scrollRect.content;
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

    static void RegisterInstance(UnisisLogScrollUi candidate)
    {
        if (candidate == null || !candidate.IsConfigured())
            return;
        Instance = candidate;
    }

    bool IsConfigured()
    {
        return contentRoot != null && logItemPrefab != null;
    }

    static UnisisLogScrollUi ResolveInstance()
    {
        if (Instance != null && Instance.IsConfigured())
            return Instance;
#if UNITY_2020_1_OR_NEWER
        UnisisLogScrollUi[] all = Object.FindObjectsOfType<UnisisLogScrollUi>(true);
#else
        UnisisLogScrollUi[] all = new UnisisLogScrollUi[] { Object.FindObjectOfType<UnisisLogScrollUi>() };
#endif
        if (all == null)
            return null;
        for (int i = 0; i < all.Length; i++)
        {
            if (all[i] != null && all[i].IsConfigured())
            {
                Instance = all[i];
                return all[i];
            }
        }
        return Instance;
    }

    void Update()
    {
        if (!s_pendingFromNetwork.TryPeek(out _))
            return;

        UnisisLogScrollUi ui = ResolveInstance();
        if (ui == null)
        {
            if (showDebugLog)
                Debug.LogWarning("[UnisisLogScrollUi] Pending logs but no configured instance (Content + Prefab).");
            return;
        }

        // Drain a bounded number per frame and rebuild the layout ONCE for the whole batch.
        // Rebuilding inside AppendEntry per row is O(rows) each, so an unbounded burst becomes
        // O(burst x rows) of ForceRebuildLayoutImmediate and freezes the main thread.
        int appended = 0;
        while (appended < MaxAppendsPerFrame && s_pendingFromNetwork.TryDequeue(out LogLine line))
        {
            ui.AppendEntry(line.time, line.text, line.color);
            appended++;
        }

        if (appended > 0)
            ui.RebuildAndScrollToBottom();
    }

    const int MaxAppendsPerFrame = 100;

    void RebuildAndScrollToBottom()
    {
        if (contentRoot != null)
            LayoutRebuilder.ForceRebuildLayoutImmediate(contentRoot);

        if (scrollToBottomOnAppend && scrollRect != null)
        {
            Canvas.ForceUpdateCanvases();
            scrollRect.verticalNormalizedPosition = 0f;
        }
    }

    /// <summary>Called from Sync main thread batch (legacy ui_log).</summary>
    public static void ReceiveLogBatch(Sync.UiLogMessage message)
    {
        if (message?.entries == null)
            return;
        for (int i = 0; i < message.entries.Length; i++)
        {
            Sync.UiLogEntry e = message.entries[i];
            if (e == null || string.IsNullOrEmpty(e.text))
                continue;
            EnqueueFromBackground(e.time, e.text, e.color);
        }
    }

    public void AppendEntry(string time, string text, string colorSpec = null)
    {
        if (!IsConfigured())
        {
            Debug.LogWarning("[UnisisLogScrollUi] contentRoot or logItemPrefab is not assigned.");
            return;
        }

        UnisisLogItemView row = Instantiate(logItemPrefab, contentRoot, false);
        row.gameObject.SetActive(true);
        Transform rowTransform = row.transform;
        rowTransform.localScale = Vector3.one;
        rowTransform.localRotation = Quaternion.identity;

        RectTransform rowRt = rowTransform as RectTransform;
        if (rowRt != null)
        {
            rowRt.anchorMin = new Vector2(0f, 1f);
            rowRt.anchorMax = new Vector2(1f, 1f);
            rowRt.pivot = new Vector2(0.5f, 1f);
            float w = contentRoot.rect.width > 1f ? contentRoot.rect.width : 800f;
            rowRt.sizeDelta = new Vector2(w, rowHeight);
        }

        LayoutElement le = row.GetComponent<LayoutElement>();
        if (le == null)
            le = row.gameObject.AddComponent<LayoutElement>();
        le.minHeight = rowHeight;
        le.preferredHeight = rowHeight;

        row.SetContent(time, text, ParseLogColor(colorSpec));
        rowTransform.SetAsLastSibling();
        _spawnedItems.Enqueue(row.gameObject);

        while (_spawnedItems.Count > maxVisibleItems && maxVisibleItems > 0)
        {
            GameObject old = _spawnedItems.Dequeue();
            if (old != null)
                Destroy(old);
        }

        // Layout rebuild + scroll-to-bottom run once per frame batch in Update
        // (RebuildAndScrollToBottom), not per row — a log burst would otherwise be O(burst x rows).
        if (showDebugLog)
            Debug.Log($"[UnisisLogScrollUi] + [{time}] {text}");
    }

    public void ClearAll()
    {
        while (_spawnedItems.Count > 0)
        {
            GameObject go = _spawnedItems.Dequeue();
            if (go != null)
                Destroy(go);
        }
        if (contentRoot != null)
        {
            for (int i = contentRoot.childCount - 1; i >= 0; i--)
                Destroy(contentRoot.GetChild(i).gameObject);
        }
        while (s_pendingFromNetwork.TryDequeue(out _)) { }
    }

    static Color ParseLogColor(string spec)
    {
        if (string.IsNullOrWhiteSpace(spec))
            return Color.white;

        string key = spec.Trim().ToLowerInvariant();
        switch (key)
        {
            case "white":
                return Color.white;
            case "black":
                return Color.black;
            case "green":
                return new Color(0.25f, 0.95f, 0.4f, 1f);
            case "red":
                return new Color(0.95f, 0.3f, 0.3f, 1f);
            case "yellow":
                return new Color(1f, 0.92f, 0.3f, 1f);
            case "orange":
                return new Color(1f, 0.6f, 0.2f, 1f);
            case "cyan":
                return new Color(0.35f, 0.9f, 1f, 1f);
            case "gray":
            case "grey":
                return new Color(0.7f, 0.7f, 0.7f, 1f);
        }

        string html = key.StartsWith("#") ? key : "#" + key;
        if (ColorUtility.TryParseHtmlString(html, out Color htmlColor))
            return htmlColor;

        return Color.white;
    }
}
