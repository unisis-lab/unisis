using System.Collections.Generic;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.InputSystem;
using UnityEngine.UI;

/// <summary>
/// Air-mouse / keyboard nav for map overview + Z/X/C/V/B workstation focus row.
/// Right-click: ESC when focused, focus C when in overview.
/// </summary>
[DisallowMultipleComponent]
[DefaultExecutionOrder(-150)]
public sealed class UnisisAirMouseNav : MonoBehaviour
{
    /// <summary>Keyboard-row order (left → right) for horizontal cycling while focused.</summary>
    static readonly string[] FocusRowHotkeys = { "z", "x", "c", "v", "b" };

    /// <summary>Region keys toggled by left/right while in god-view overview.</summary>
    static readonly int[] OverviewRegionKeys = { 1, 2 };

    public static UnisisAirMouseNav Instance { get; private set; }

    /// <summary>Always false — hold-drag camera look must never be blocked.</summary>
    public static bool SuppressRightLook => false;

    /// <summary>Deprecated alias; always false.</summary>
    public static bool RightClickConsumedThisFrame => false;

    const float ClickMaxMovePixels = 10f;
    const float ClickMaxSeconds = 0.4f;

    bool _rmbTracking;
    Vector2 _rmbDownPos;
    float _rmbDownTime;

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void EnsureHost()
    {
        if (FindObjectOfType<UnisisAirMouseNav>(true) != null)
            return;
        var go = new GameObject("UnisisAirMouseNav");
        go.AddComponent<UnisisAirMouseNav>();
    }

    void Awake()
    {
        if (Instance != null && Instance != this)
        {
            Destroy(gameObject);
            return;
        }

        Instance = this;
        DontDestroyOnLoad(gameObject);
    }

    void OnDestroy()
    {
        if (Instance == this)
            Instance = null;
    }

    void Update()
    {
        // Typing in InputField (camera calib editor, etc.): never steal Left/Right for
        // region / workstation cycling — that was blanking the whole view.
        if (IsUiTextInputFocused())
        {
            _rmbTracking = false;
            return;
        }

        // Short click (press+release, little move) → focus/ESC.
        // Hold + move → CameraController rotates; we never suppress that.
        if (WasRightClickPressedThisFrame())
        {
            _rmbTracking = true;
            _rmbDownPos = ReadPointerScreen();
            _rmbDownTime = Time.unscaledTime;
        }
        else if (_rmbTracking && WasRightClickReleasedThisFrame())
        {
            _rmbTracking = false;
            float moved = Vector2.Distance(ReadPointerScreen(), _rmbDownPos);
            float held = Time.unscaledTime - _rmbDownTime;
            if (moved <= ClickMaxMovePixels && held <= ClickMaxSeconds)
                HandleRightClick();
        }

        int arrow = ReadHorizontalArrowThisFrame();
        if (arrow == 0)
            return;

        if (UnisisFocusModeInput.IsGodView)
            CycleOverviewRegions(arrow);
        else
            CycleFocusRow(arrow);
    }

    static Vector2 ReadPointerScreen()
    {
        if (Mouse.current != null)
            return Mouse.current.position.ReadValue();
        return Input.mousePosition;
    }

    static bool WasRightClickReleasedThisFrame()
    {
        if (Mouse.current != null && Mouse.current.rightButton.wasReleasedThisFrame)
            return true;
        if (Input.GetMouseButtonUp(1))
            return true;
        return false;
    }

    void HandleRightClick()
    {
        if (UnisisFocusModeInput.IsGodView)
        {
            // Overview: right-click focuses the C workstation.
            if (!TryFocusByHotkey("c"))
                Debug.LogWarning("[UnisisAirMouseNav] Right-click overview: no connection with focus_hotkey=c");
            return;
        }

        // Focused: right-click = ESC back to overview.
        UnisisFocusModeInput.RequestEscToOverview();
    }

    void CycleOverviewRegions(int direction)
    {
        UnisisMapViewController map = UnisisMapViewController.Instance;
        if (map == null || !map.HasConfiguredViews)
            return;

        int current = map.ActiveRegionKey;
        int index = IndexOfRegion(current);
        if (index < 0)
            index = direction > 0 ? 0 : OverviewRegionKeys.Length - 1;
        else
            index = (index + direction + OverviewRegionKeys.Length) % OverviewRegionKeys.Length;

        map.RequestRegionView(OverviewRegionKeys[index], forceFly: true);
    }

    void CycleFocusRow(int direction)
    {
        UnisisConnectionManager mgr = UnisisConnectionManager.Instance;
        if (mgr == null)
            return;

        List<UnisisConnectionEntry> row = CollectFocusRowEntries(mgr);
        if (row.Count == 0)
            return;

        int index = FindFocusedRowIndex(row);
        if (index < 0)
            index = IndexOfHotkey(row, "c");
        if (index < 0)
            index = 0;

        index = (index + direction + row.Count) % row.Count;
        UnisisConnectionEntry next = row[index];
        Sync sync = mgr.FindSpawnedSyncByPortPublic(next.port);
        if (sync == null)
            sync = FindSyncByPortFallback(next.port);
        if (sync != null)
            RobotScenePreviewUi.TryFocusWorkstationMain(sync, $"airmouse-row:{next.focusHotkey}");
    }

    static List<UnisisConnectionEntry> CollectFocusRowEntries(UnisisConnectionManager mgr)
    {
        var list = new List<UnisisConnectionEntry>(FocusRowHotkeys.Length);
        for (int h = 0; h < FocusRowHotkeys.Length; h++)
        {
            string hotkey = FocusRowHotkeys[h];
            UnisisConnectionEntry entry = FindEntryByHotkey(mgr, hotkey);
            if (entry != null)
                list.Add(entry);
        }
        return list;
    }

    static UnisisConnectionEntry FindEntryByHotkey(UnisisConnectionManager mgr, string hotkey)
    {
        IReadOnlyList<UnisisConnectionEntry> connections = mgr.Connections;
        if (connections == null)
            return null;

        for (int i = 0; i < connections.Count; i++)
        {
            UnisisConnectionEntry entry = connections[i];
            if (entry == null || string.IsNullOrWhiteSpace(entry.focusHotkey))
                continue;
            if (UnisisConnectionSceneLabels.IsBackgroundConnection(entry))
                continue;
            if (string.Equals(entry.focusHotkey.Trim(), hotkey, System.StringComparison.OrdinalIgnoreCase))
                return entry;
        }
        return null;
    }

    static int FindFocusedRowIndex(List<UnisisConnectionEntry> row)
    {
        Sync focused = Sync.DefaultSync;
        if (focused == null)
            return -1;
        for (int i = 0; i < row.Count; i++)
        {
            if (row[i] != null && row[i].port == focused.localPort)
                return i;
        }
        return -1;
    }

    static int IndexOfHotkey(List<UnisisConnectionEntry> row, string hotkey)
    {
        for (int i = 0; i < row.Count; i++)
        {
            if (row[i] != null &&
                string.Equals(row[i].focusHotkey.Trim(), hotkey, System.StringComparison.OrdinalIgnoreCase))
                return i;
        }
        return -1;
    }

    static int IndexOfRegion(int regionKey)
    {
        for (int i = 0; i < OverviewRegionKeys.Length; i++)
        {
            if (OverviewRegionKeys[i] == regionKey)
                return i;
        }
        return -1;
    }

    bool TryFocusByHotkey(string hotkey)
    {
        UnisisConnectionManager mgr = UnisisConnectionManager.Instance;
        if (mgr == null)
            return false;

        UnisisConnectionEntry entry = FindEntryByHotkey(mgr, hotkey);
        if (entry == null)
            return false;

        Sync sync = mgr.FindSpawnedSyncByPortPublic(entry.port);
        if (sync == null)
            sync = FindSyncByPortFallback(entry.port);
        if (sync == null)
            return false;

        return RobotScenePreviewUi.TryFocusWorkstationMain(sync, $"airmouse:{hotkey}");
    }

    static Sync FindSyncByPortFallback(int port)
    {
        Sync[] all = Object.FindObjectsOfType<Sync>(true);
        for (int i = 0; i < all.Length; i++)
        {
            if (all[i] != null && all[i].localPort == port)
                return all[i];
        }
        return null;
    }

    static int ReadHorizontalArrowThisFrame()
    {
        // Remote PAD pulses (pan_left / pan_right) share the same path as real arrows.
        if (UnisisRemoteHotkeyBus.WasLeftArrowThisFrame())
            return -1;
        if (UnisisRemoteHotkeyBus.WasRightArrowThisFrame())
            return 1;

        if (Keyboard.current != null)
        {
            if (Keyboard.current.leftArrowKey.wasPressedThisFrame)
                return -1;
            if (Keyboard.current.rightArrowKey.wasPressedThisFrame)
                return 1;
        }

        if (Input.GetKeyDown(KeyCode.LeftArrow))
            return -1;
        if (Input.GetKeyDown(KeyCode.RightArrow))
            return 1;
        return 0;
    }

    static bool WasRightClickPressedThisFrame()
    {
        if (Mouse.current != null && Mouse.current.rightButton.wasPressedThisFrame)
            return true;
        if (Input.GetMouseButtonDown(1))
            return true;
        return false;
    }

    static bool IsUiTextInputFocused()
    {
        EventSystem es = EventSystem.current;
        if (es == null || es.currentSelectedGameObject == null)
            return false;
        GameObject go = es.currentSelectedGameObject;
        if (go.GetComponent<InputField>() != null || go.GetComponentInParent<InputField>() != null)
            return true;
        // TMPro if present in project.
        var tmpType = System.Type.GetType("TMPro.TMP_InputField, Unity.TextMeshPro");
        if (tmpType != null && (go.GetComponent(tmpType) != null || go.GetComponentInParent(tmpType) != null))
            return true;
        return false;
    }
}
