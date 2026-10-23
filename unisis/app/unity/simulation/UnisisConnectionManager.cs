using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.InputSystem;
using UnityEngine.UI;

/// <summary>
/// Mount once at the scene root. Spawns one prefab per <see cref="UnisisConnectionEntry"/>,
/// strips any prefab <see cref="Sync"/>, adds a fresh <see cref="Sync"/>, then connects.
/// </summary>
[DefaultExecutionOrder(-200)]
[DisallowMultipleComponent]
public class UnisisConnectionManager : MonoBehaviour
{
    public static UnisisConnectionManager Instance { get; private set; }

    [Header("Prefab")]
    [Tooltip("Template with cameras/UI helpers. Any Sync on the prefab is discarded at spawn.")]
    public GameObject syncInstancePrefab;

    [Tooltip("Parent for spawned instances. Empty = this transform.")]
    public Transform instancesRoot;

    [Header("Connections")]
    [Tooltip("Fallback when connections.yaml is missing. Overridden at startup when the YAML file is found.")]
    public List<UnisisConnectionEntry> connections = new List<UnisisConnectionEntry>();

    [Header("Runtime YAML")]
    [Tooltip("Load connections from this file beside the player (same paths as config.yaml).")]
    public string connectionsConfigFileName = UnisisConnectionConfig.DefaultFileName;

    [Tooltip("When true, connections.yaml overrides the Inspector list when the file exists and has entries.")]
    public bool loadConnectionsFromYaml = true;

    [Header("Layout")]
    [Tooltip("When true, split the screen into a grid (legacy multi-tile). Leave off for full-screen viewports.")]
    public bool autoLayoutViewports = false;

    [Tooltip("When auto-layout is off, set every instance camera to full screen (0,0,1,1).")]
    public bool useFullScreenViewport = true;

    [Header("Debug")]
    public bool showDebugLog = true;

    readonly List<GameObject> _spawned = new List<GameObject>();
    readonly List<int> _spawnedConnectionIndices = new List<int>();
    readonly HashSet<Sync> _loadQueueSucceeded = new HashSet<Sync>();
    Coroutine _loadQueueRoutine;
    SyncPresentationSnapshot _presentationSnapshot;
    bool _prefabPresentationCached;
    UnisisMapViewSettings _loadedMapViews;

    void Awake()
    {
        if (Instance != null && Instance != this)
        {
            Debug.LogWarning("[UnisisConnectionManager] Duplicate manager — destroying this one.");
            Destroy(this);
            return;
        }

        Instance = this;
        TryLoadConnectionsFromYaml();
    }

    void Start()
    {
        if (Instance != this)
            return;
        EnsureSharedViewCameraController();
        StartCoroutine(DeferredRebuildInstances());
    }

    IEnumerator DeferredRebuildInstances()
    {
        // Let Unity finish first paint + audio init before spawning many Sync instances.
        yield return null;
        yield return null;
        EnsureSharedViewCameraController();
        RebuildInstances();
    }

    void TryLoadConnectionsFromYaml()
    {
        if (!loadConnectionsFromYaml)
            return;

        if (!UnisisConnectionConfig.TryLoad(
                connectionsConfigFileName,
                out List<UnisisConnectionEntry> loaded,
                out UnisisConnectionConfig.LayoutSettings layout,
                out string path))
        {
            if (showDebugLog)
            {
                Debug.Log(
                    $"[UnisisConnectionManager] No {connectionsConfigFileName} with connections — using Inspector list.");
            }
            return;
        }

        connections = loaded;

        if (layout.HasAutoLayoutViewports)
            autoLayoutViewports = layout.AutoLayoutViewports;
        if (layout.HasUseFullScreenViewport)
            useFullScreenViewport = layout.UseFullScreenViewport;

        UnisisConnectionSceneLabels.ApplyLayoutFromYaml(layout);

        if (layout.MapViews != null && layout.MapViews.shuffleConnections)
            ShuffleConnectionPlacements();

        ApplyMapViewSettings(layout.MapViews);

        if (showDebugLog)
        {
            Debug.Log(
                $"[UnisisConnectionManager] Loaded {connections.Count} connection(s) from {path}");
        }
    }

    void OnDestroy()
    {
        if (Instance != this)
            return;
        Instance = null;
        ClearSpawned();
    }

    void Update()
    {
        if (Input.GetKeyDown(KeyCode.N) || UnisisRemoteHotkeyBus.WasPressedThisFrame("n"))
            UnisisConnectionSceneLabels.ToggleLabelsVisible();

        if (WasPoseResyncHotkeyPressedThisFrame())
            ResyncAllPoseStreams();

        TryHandleFocusHotkeys();
    }

    Coroutine _poseResyncRoutine;

    /// <summary>
    /// Soft-recover all Sync TCP links (keep meshes). Hotkey: R. Also via remote press_key key=r.
    /// Disconnects first, waits briefly, then reconnects without wiping mesh delivery state.
    /// </summary>
    public void ResyncAllPoseStreams()
    {
        if (_poseResyncRoutine != null)
            StopCoroutine(_poseResyncRoutine);
        _poseResyncRoutine = StartCoroutine(ResyncAllPoseStreamsRoutine());
    }

    IEnumerator ResyncAllPoseStreamsRoutine()
    {
        var targets = new List<Sync>();
        for (int i = 0; i < _spawned.Count; i++)
        {
            GameObject go = _spawned[i];
            if (go == null)
                continue;
            Sync sync = go.GetComponent<Sync>();
            if (sync != null)
                targets.Add(sync);
        }

        Debug.Log($"[UnisisConnectionManager] Pose stream resync: drop {targets.Count} TCP link(s)");
        for (int i = 0; i < targets.Count; i++)
            targets[i].DropPoseStreamForResync("hotkey-r");

        // Let Python observe closed sockets before Unity dials again.
        yield return new WaitForSecondsRealtime(0.25f);

        Debug.Log($"[UnisisConnectionManager] Pose stream resync: reconnect {targets.Count} (keep meshes)");
        for (int i = 0; i < targets.Count; i++)
        {
            if (targets[i] != null)
                targets[i].ReconnectPoseStreamKeepMeshes();
        }

        _poseResyncRoutine = null;
    }

    static bool WasPoseResyncHotkeyPressedThisFrame()
    {
        if (IsUiTextInputFocused())
            return false;
        if (UnisisRemoteHotkeyBus.WasPressedThisFrame("r"))
            return true;
        if (Keyboard.current != null && Keyboard.current.rKey.wasPressedThisFrame)
            return true;
        return Input.GetKeyDown(KeyCode.R);
    }

    void TryHandleFocusHotkeys()
    {
        if (connections == null || connections.Count == 0)
            return;
        if (IsUiTextInputFocused())
            return;

        for (int i = 0; i < connections.Count; i++)
        {
            UnisisConnectionEntry entry = connections[i];
            if (entry == null || string.IsNullOrWhiteSpace(entry.focusHotkey))
                continue;
            if (UnisisConnectionSceneLabels.IsBackgroundConnection(entry))
                continue;
            if (!WasFocusHotkeyPressedThisFrame(entry.focusHotkey))
                continue;

            Sync sync = FindSpawnedSyncByPort(entry.port);
            if (sync == null)
                return;

            RobotScenePreviewUi.TryFocusWorkstationMain(sync, $"hotkey:{entry.focusHotkey.Trim()}");
            return;
        }
    }

    public IReadOnlyList<UnisisConnectionEntry> Connections => connections;

    public Sync FindSpawnedSyncByPortPublic(int port) => FindSpawnedSyncByPort(port);

    Sync FindSpawnedSyncByPort(int port)
    {
        for (int i = 0; i < _spawned.Count; i++)
        {
            GameObject go = _spawned[i];
            if (go == null)
                continue;
            Sync sync = go.GetComponent<Sync>();
            if (sync != null && sync.localPort == port)
                return sync;
        }
        return null;
    }

    static bool IsUiTextInputFocused()
    {
        EventSystem es = EventSystem.current;
        if (es == null || es.currentSelectedGameObject == null)
            return false;
        return es.currentSelectedGameObject.GetComponent<InputField>() != null;
    }

    static bool WasFocusHotkeyPressedThisFrame(string hotkey)
    {
        if (string.IsNullOrWhiteSpace(hotkey))
            return false;

        string token = hotkey.Trim();
        if (UnisisRemoteHotkeyBus.WasPressedThisFrame(token))
            return true;

        if (Keyboard.current != null && TryMatchInputSystemKey(token, out bool pressed) && pressed)
            return true;

        if (TryParseLegacyKeyCode(token, out KeyCode keyCode) && Input.GetKeyDown(keyCode))
            return true;

        return false;
    }

    static bool TryMatchInputSystemKey(string token, out bool pressed)
    {
        pressed = false;
        Keyboard kb = Keyboard.current;
        if (kb == null)
            return false;

        string t = token.Trim().ToLowerInvariant();
        if (t.Length == 1)
        {
            char c = t[0];
            if (c >= 'a' && c <= 'z')
            {
                pressed = kb[(Key)((int)Key.A + (c - 'a'))].wasPressedThisFrame;
                return true;
            }
            if (c >= '0' && c <= '9')
            {
                pressed = kb[(Key)((int)Key.Digit0 + (c - '0'))].wasPressedThisFrame;
                return true;
            }
        }

        if (t.Length >= 2 && t[0] == 'f' && int.TryParse(t.Substring(1), out int fn) && fn >= 1 && fn <= 12)
        {
            pressed = kb[(Key)((int)Key.F1 + (fn - 1))].wasPressedThisFrame;
            return true;
        }

        // Named keys: space, tab, enter, escape, etc.
        if (System.Enum.TryParse(typeof(Key), token, true, out object keyObj) && keyObj is Key key)
        {
            try
            {
                pressed = kb[key].wasPressedThisFrame;
                return true;
            }
            catch
            {
                return false;
            }
        }

        return false;
    }

    static bool TryParseLegacyKeyCode(string token, out KeyCode keyCode)
    {
        keyCode = KeyCode.None;
        if (string.IsNullOrWhiteSpace(token))
            return false;
        return System.Enum.TryParse(token.Trim(), true, out keyCode) && keyCode != KeyCode.None;
    }

    public void RebuildInstances()
    {
        if (_loadQueueRoutine != null)
        {
            StopCoroutine(_loadQueueRoutine);
            _loadQueueRoutine = null;
        }
        ClearSpawned();

        if (syncInstancePrefab == null)
        {
            Debug.LogError("[UnisisConnectionManager] syncInstancePrefab is not assigned.");
            return;
        }

        if (connections == null || connections.Count == 0)
        {
            if (showDebugLog)
                Debug.LogWarning("[UnisisConnectionManager] connections is empty — nothing spawned.");
            return;
        }

        CachePresentationFromPrefab();
        _loadQueueRoutine = StartCoroutine(SpawnAndLoadConnections());
    }

    IEnumerator SpawnAndLoadConnections()
    {
        Transform root = instancesRoot != null ? instancesRoot : transform;
        int count = connections.Count;

        for (int i = 0; i < count; i++)
        {
            UnisisConnectionEntry entry = connections[i];
            if (entry == null)
                continue;

            GameObject instance = Instantiate(syncInstancePrefab, root);
            instance.SetActive(false);

            string name = string.IsNullOrWhiteSpace(entry.label)
                ? $"UnisisSync_{entry.port}"
                : entry.label.Trim();
            instance.name = name;

            RemoveAllSyncComponents(instance);
            RemoveAllConnectionManagers(instance);
            Sync sync = instance.AddComponent<Sync>();
            if (_presentationSnapshot != null)
                _presentationSnapshot.ApplyTo(sync);

            // Per-instance Sync logs (mesh/camera receive) flood Editor I/O during multi-scene load.
            sync.showDebugLog = false;

            sync.ConfigureFromConnectionEntry(entry, managedInstance: true);
            sync.EnsureRuntimeInteractionStack();
            sync.BindLocalHelperSyncReferences();
            bool isBackground = UnisisConnectionSceneLabels.IsBackgroundConnection(entry);
            if (!isBackground)
                sync.SetDeferManagerStartupConnect(true);

            if (autoLayoutViewports || entry.overrideViewport)
            {
                Rect rect = entry.overrideViewport
                    ? entry.viewportRect
                    : ComputeGridViewport(i, count);
                ApplyViewportRect(instance, rect);
            }
            else if (useFullScreenViewport)
            {
                ApplyViewportRect(instance, new Rect(0f, 0f, 1f, 1f));
            }

            DisableRedundantViewCamerasOnInstance(instance);
            StripEventSystemsOnInstance(instance);
            SetManagedHeavyUiEnabled(instance, false);
            SetManagedPiPTogglesEnabled(instance, false);
            SetInstanceSimulationOnlyMode(instance, true);
            SetPrefabPresentationChildrenActive(instance, false);
            sync.SetDeferManagerStartupConnect(true);
            sync.enabled = false;
            instance.SetActive(true);
            _spawned.Add(instance);
            _spawnedConnectionIndices.Add(i);

            if (showDebugLog)
            {
                string loadPhase = isBackground ? "loads before workstations" : "queued";
                Debug.Log(
                    $"[UnisisConnectionManager] Spawned {name} → {entry.host}:{entry.port} " +
                    $"offset={entry.sceneOffset} mirrors={entry.mirrors?.Count ?? 0} background={isBackground} ({loadPhase})");
            }

            yield return null;
        }

        EnsureSingleSceneEventSystem();
        yield return LoadConnectionsSequentially();
        _loadQueueRoutine = null;
    }

    IEnumerator LoadConnectionsSequentially()
    {
        UnisisConnectionLoadGate.BeginInitialQueue();
        UnisisLoadQueueLog.Phase("Manager", "initial queue begin");

        int backgroundCount = CountSpawnedConnections(isBackground: true);
        if (backgroundCount > 0)
        {
            if (showDebugLog)
            {
                Debug.Log(
                    $"[UnisisConnectionManager] Background load start: {backgroundCount} instance(s) " +
                    "(must finish all meshes before workstation queue)");
            }
            yield return LoadConnectionGroupSequentially(isBackground: true);
            for (int pause = 0; pause < 3; pause++)
                yield return null;
            yield return new WaitForEndOfFrame();
        }

        UnisisConnectionLoadGate.MarkBackgroundLoadComplete();

        int workstationCount = CountSpawnedConnections(isBackground: false);
        if (workstationCount > 0)
        {
            if (showDebugLog)
                Debug.Log($"[UnisisConnectionManager] Workstation load queue start: {workstationCount} instance(s)");
            yield return LoadConnectionGroupSequentially(isBackground: false);
        }

        UnisisConnectionLoadGate.MarkInitialQueueComplete();
        UnisisLoadQueueLog.BeginWakePhase();
        yield return WakeAllSpawnedInstances();
        yield return FinalizeLoadQueuePresentation();
        UnisisLoadQueueLog.EndWakePhase();
        if (showDebugLog)
            Debug.Log("[UnisisConnectionManager] All connection loads complete");
    }

    IEnumerator FinalizeLoadQueuePresentation()
    {
        ReflectiveSurface.RefreshAllInScene();
        yield return null;

        for (int i = 0; i < _spawned.Count; i++)
        {
            GameObject go = _spawned[i];
            if (go == null)
                continue;

            Sync sync = go.GetComponent<Sync>();
            if (sync == null || !_loadQueueSucceeded.Contains(sync))
                continue;

            sync.FlushDeferredPresentationSideEffects();
            sync.RefreshMaterialOverridesFromDisk();
            sync.ExportClientSceneCacheIfReady();
            yield return null;
        }
    }

    IEnumerator WakeAllSpawnedInstances()
    {
        EnsureSingleSceneEventSystem();
        const float WakeGeometryTimeoutSeconds = 60f;

        var waking = new List<Sync>();
        for (int i = 0; i < _spawned.Count; i++)
        {
            GameObject go = _spawned[i];
            if (go == null)
                continue;

            Sync sync = go.GetComponent<Sync>();
            if (sync == null || !_loadQueueSucceeded.Contains(sync))
                continue;

            sync.enabled = true;
            if (!sync.TryBeginWakeFromQueuedMeshCache())
            {
                UnisisLoadQueueLog.Phase(go.name, "wake cache miss → full TCP mesh reload");
                sync.ResetMeshDeliveryStateForWake();
            }
            else
            {
                UnisisLoadQueueLog.Phase(go.name, "wake from queue cache");
            }

            sync.ResumeAfterLoadQueueComplete();
            waking.Add(sync);
        }

        float start = Time.realtimeSinceStartup;
        while (Time.realtimeSinceStartup - start < WakeGeometryTimeoutSeconds)
        {
            bool anyPending = false;
            for (int i = 0; i < waking.Count; i++)
            {
                Sync sync = waking[i];
                if (sync != null && sync.HasPendingMeshOrAssetWork)
                {
                    anyPending = true;
                    break;
                }
            }

            if (!anyPending)
                break;
            yield return null;
        }

        // Geometry settle: force pose snap before UI (fixes identity robots when SceneState
        // arrived while HasPendingMeshOrAssetWork blocked MayApplyPoseUpdates).
        for (int i = 0; i < waking.Count; i++)
        {
            Sync sync = waking[i];
            if (sync != null)
                sync.EnsurePosesAppliedAfterGeometryReady();
        }

        yield return null;

        // PHASE 2 — geometry is built; now turn on prefab UI / heavy behaviours / presentation.
        UnisisConnectionLoadGate.AllowPresentation();
        for (int i = 0; i < _spawned.Count; i++)
        {
            GameObject go = _spawned[i];
            if (go == null)
                continue;

            Sync sync = go.GetComponent<Sync>();
            if (sync == null || !_loadQueueSucceeded.Contains(sync))
                continue;

            StripEventSystemsOnInstance(go);
            SetInstanceSimulationOnlyMode(go, false);
            SetPrefabPresentationChildrenActive(go, true);
            SetManagedHeavyUiEnabled(go, true);
            SetManagedPiPTogglesEnabled(go, true);
            UnisisLoadQueueLog.Phase(go.name, $"Wake present [{i + 1}/{_spawned.Count}] → enable UI");
            sync.FlushDeferredPresentationSideEffects();
            yield return null;
        }

        EnsureSingleSceneEventSystem();
        PiPFullscreenManager.RefreshButtonsVisibility();
    }

    static void ParkInstanceForLoadQueue(GameObject go, Sync sync)
    {
        if (go == null || sync == null)
            return;

        sync.SuspendForLoadQueuePark();
        sync.enabled = false;
        UnisisLoadQueueLog.Phase(go.name, "parked (sync disabled, TCP disconnected)");
        StripEventSystemsOnInstance(go);
    }

    static void SetManagedHeavyUiEnabled(GameObject instance, bool enabled)
    {
        if (instance == null)
            return;

        InteractionUI[] interactionUis = instance.GetComponentsInChildren<InteractionUI>(true);
        for (int i = 0; i < interactionUis.Length; i++)
        {
            if (interactionUis[i] != null)
                interactionUis[i].enabled = enabled;
        }

        RobotScenePreviewUi[] previewUis = instance.GetComponentsInChildren<RobotScenePreviewUi>(true);
        for (int i = 0; i < previewUis.Length; i++)
        {
            if (previewUis[i] != null)
                previewUis[i].enabled = enabled;
        }
    }

    /// <summary>PiP Start() scans every toggle in the scene; keep off until the load queue finishes.</summary>
    static void SetManagedPiPTogglesEnabled(GameObject instance, bool enabled)
    {
        if (instance == null)
            return;

        PiPFullscreenToggle[] toggles = instance.GetComponentsInChildren<PiPFullscreenToggle>(true);
        for (int i = 0; i < toggles.Length; i++)
        {
            if (toggles[i] != null)
                toggles[i].enabled = enabled;
        }
    }

    const string UnisisSceneChildName = "UnisisScene";

    /// <summary>Prefab UI/cameras stay off during sequential load; only the Sync root + runtime UnisisScene run.</summary>
    static void SetPrefabPresentationChildrenActive(GameObject instance, bool active)
    {
        if (instance == null)
            return;

        Transform root = instance.transform;
        for (int i = 0; i < root.childCount; i++)
        {
            Transform child = root.GetChild(i);
            if (child == null)
                continue;
            if (string.Equals(child.name, UnisisSceneChildName, System.StringComparison.Ordinal))
                continue;
            child.gameObject.SetActive(active);
        }
    }

    /// <summary>During load queue only Sync runs; re-enable full prefab behaviours on wake.</summary>
    static void SetInstanceSimulationOnlyMode(GameObject instance, bool simulationOnly)
    {
        if (instance == null)
            return;

        Behaviour[] behaviours = instance.GetComponentsInChildren<Behaviour>(true);
        for (int i = 0; i < behaviours.Length; i++)
        {
            Behaviour b = behaviours[i];
            if (b == null || b is Sync)
                continue;
            b.enabled = !simulationOnly;
        }
    }

    /// <summary>Another Sync on the same host:port (avoids FindObjectsOfType during connect).</summary>
    public Sync FindConnectedSyncOnEndpoint(Sync skip, string host, int port)
    {
        for (int i = 0; i < _spawned.Count; i++)
        {
            GameObject go = _spawned[i];
            if (go == null)
                continue;
            Sync sync = go.GetComponent<Sync>();
            if (sync == null || sync == skip)
                continue;
            if (!sync.IsConnected())
                continue;
            if (sync.GetActiveHost() == host && sync.GetActivePort() == port)
                return sync;
        }
        return null;
    }

    /// <summary>First connected Sync for DefaultSync handoff (avoids FindObjectsOfType on disconnect).</summary>
    public Sync FindFirstConnectedSync(Sync skip)
    {
        for (int i = 0; i < _spawned.Count; i++)
        {
            GameObject go = _spawned[i];
            if (go == null)
                continue;
            Sync sync = go.GetComponent<Sync>();
            if (sync == null || sync == skip || !sync.IsConnected())
                continue;
            return sync;
        }
        return null;
    }

    int CountSpawnedConnections(bool isBackground)
    {
        int count = 0;
        for (int i = 0; i < _spawned.Count; i++)
        {
            if (UnisisConnectionSceneLabels.IsBackgroundConnection(GetConnectionEntryForSpawnedIndex(i)) == isBackground)
                count++;
        }
        return count;
    }

    IEnumerator LoadConnectionGroupSequentially(bool isBackground)
    {
        const float ConnectTimeoutSeconds = 8f;
        const float SettledQuietSeconds = 0.15f;
        const float SettledTrafficMbPerSecond = 0.05f;
        const float SettleStatusLogIntervalSeconds = 1f;

        int groupCount = CountSpawnedConnections(isBackground);
        int groupIndex = 0;

        for (int i = 0; i < _spawned.Count; i++)
        {
            GameObject go = _spawned[i];
            if (go == null)
                continue;

            UnisisConnectionEntry entry = GetConnectionEntryForSpawnedIndex(i);
            if (UnisisConnectionSceneLabels.IsBackgroundConnection(entry) != isBackground)
                continue;

            Sync sync = go.GetComponent<Sync>();
            if (sync == null)
            {
                Debug.LogWarning($"[UnisisConnectionManager] Missing Sync on {go.name}, skipping");
                continue;
            }

            groupIndex++;
            float start = Time.realtimeSinceStartup;
            float settledSince = -1f;
            float lastSettleStatusLog = start;

            string queueTag = isBackground
                ? $"Background[{groupIndex}/{groupCount}]"
                : $"Queue[{groupIndex}/{groupCount}]";

            if (showDebugLog)
                Debug.Log($"[UnisisConnectionManager] {queueTag} START {go.name}");
            UnisisLoadQueueLog.Phase(go.name, $"{queueTag} START → enable Sync + TCP connect");

            UnisisConnectionLoadGate.SetHeavyLoadOwner(sync);
            sync.enabled = true;
            SetManagedPiPTogglesEnabled(go, false);

            if (sync.TryFastCompleteQueueFromClientCache())
            {
                UnisisLoadQueueLog.Phase(go.name, $"{queueTag} FAST client cache (skip TCP)");
                _loadQueueSucceeded.Add(sync);
                yield return null;
                ParkInstanceForLoadQueue(go, sync);
                UnisisConnectionLoadGate.ClearHeavyLoadOwner(sync);
                yield return null;
                continue;
            }

            UnisisLoadQueueLog.Connect(go.name, "BeginManagedLoadConnect");
            sync.BeginManagedLoadConnect();

            float lastConnectLog = Time.realtimeSinceStartup;
            while (Time.realtimeSinceStartup - start < ConnectTimeoutSeconds)
            {
                if (sync.IsOfflineSceneActive)
                {
                    UnisisLoadQueueLog.Connect(go.name, "offline scene active (skip TCP wait)");
                    break;
                }
                if (sync.IsConnected())
                {
                    UnisisLoadQueueLog.Connect(go.name, "TCP connected");
                    break;
                }
                if (Time.realtimeSinceStartup - lastConnectLog >= 0.5f)
                {
                    lastConnectLog = Time.realtimeSinceStartup;
                    UnisisLoadQueueLog.Connect(go.name,
                        $"waiting connect… connecting={sync.IsConnecting()} offline={sync.IsOfflineSceneActive}");
                }
                if (!sync.IsConnected() && !sync.IsOfflineSceneActive)
                {
                    // Async connect finished and failed; give reconnect loop a frame before timeout.
                }
                yield return null;
            }

            if (!sync.IsOfflineSceneActive && !sync.IsConnected())
            {
                // Unity-first / Python-later: do NOT permanently kill Sync.
                // Park + mark succeeded so Wake → ResumeAfterLoadQueueComplete keeps auto-reconnect.
                string deferMsg =
                    $"[UnisisConnectionManager] {queueTag} DEFER {go.name} " +
                    $"(no backend in {ConnectTimeoutSeconds:F1}s) — will auto-reconnect when Python starts";
                Debug.LogWarning(deferMsg);
                UnisisLogScrollUi.AppendLocal(deferMsg, "yellow");
                UnisisLoadQueueLog.Connect(go.name, $"DEFER connect timeout {ConnectTimeoutSeconds:F1}s → retry after wake");
                _loadQueueSucceeded.Add(sync);
                yield return null;
                ParkInstanceForLoadQueue(go, sync);
                UnisisConnectionLoadGate.ClearHeavyLoadOwner(sync);
                yield return null;
                continue;
            }

            while (true)
            {
                bool settledNow = sync.IsQueueLoadSettled(SettledTrafficMbPerSecond);

                if (settledNow)
                {
                    if (settledSince < 0f)
                        settledSince = Time.realtimeSinceStartup;
                    if (Time.realtimeSinceStartup - settledSince >= SettledQuietSeconds)
                        break;
                }
                else
                {
                    settledSince = -1f;
                }

                if (showDebugLog &&
                    Time.realtimeSinceStartup - lastSettleStatusLog >= SettleStatusLogIntervalSeconds)
                {
                    lastSettleStatusLog = Time.realtimeSinceStartup;
                    Debug.Log(
                        $"[UnisisConnectionManager] {queueTag} WAIT {go.name}: " +
                        $"{sync.DescribeQueueLoadBlockReason(SettledTrafficMbPerSecond)}");
                    UnisisLoadQueueLog.Heartbeat(
                        go.name,
                        $"{queueTag} WAIT block={sync.DescribeQueueLoadBlockReason(SettledTrafficMbPerSecond)} " +
                        $"meshQ={sync.PendingMeshFileQueueCount} jsonReads={sync.PendingMeshJsonReadCount}",
                        force: true);
                }

                sync.LogLoadQueueFrameHeartbeat();

                if (!sync.IsOfflineSceneActive && !sync.IsConnected())
                {
                    // Common when Python is still starting / reconnecting — not an Error-spam event.
                    Debug.Log(
                        $"[UnisisConnectionManager] {queueTag} SKIP {go.name} (disconnected during load)");
                    UnisisLoadQueueLog.Connect(go.name, "SKIP disconnected during load");
                    break;
                }

                yield return null;
            }

            if (showDebugLog)
            {
                Debug.Log(
                    $"[UnisisConnectionManager] {queueTag} READY {go.name} " +
                    $"traffic={sync.CurrentTrafficMbPerSecond:F2}MB/s pendingWork={sync.HasPendingMeshOrAssetWork} " +
                    $"block={sync.DescribeQueueLoadBlockReason(SettledTrafficMbPerSecond)} offline={sync.IsOfflineSceneActive}");
            }

            UnisisLoadQueueLog.Phase(go.name, $"{queueTag} READY → park");
            _loadQueueSucceeded.Add(sync);
            yield return null;
            ParkInstanceForLoadQueue(go, sync);
            UnisisConnectionLoadGate.ClearHeavyLoadOwner(sync);
            yield return null;
        }
    }

    UnisisConnectionEntry GetConnectionEntryForSpawnedIndex(int spawnedIndex)
    {
        if (spawnedIndex < 0 || spawnedIndex >= _spawnedConnectionIndices.Count || connections == null)
            return null;
        int entryIndex = _spawnedConnectionIndices[spawnedIndex];
        if (entryIndex < 0 || entryIndex >= connections.Count)
            return null;
        return connections[entryIndex];
    }

    /// <summary>
    /// Randomly permute the spatial slots (scene_offset, region, focus pose, viewport, mirrors) across the
    /// foreground connections. The connection identity (label, task, host, port, cache_profile) stays put and
    /// travels with its scene to the new slot, so a workstation may render where another one used to sit.
    /// Background connections (e.g. LabEnvironment) never move.
    /// </summary>
    void ShuffleConnectionPlacements()
    {
        if (connections == null || connections.Count < 2)
            return;

        var eligible = new List<int>();
        for (int i = 0; i < connections.Count; i++)
        {
            UnisisConnectionEntry entry = connections[i];
            if (entry == null || UnisisConnectionSceneLabels.IsBackgroundConnection(entry))
                continue;
            eligible.Add(i);
        }

        int n = eligible.Count;
        if (n < 2)
            return;

        var placements = new ConnectionPlacement[n];
        for (int i = 0; i < n; i++)
            placements[i] = ConnectionPlacement.Capture(connections[eligible[i]]);

        // Fisher–Yates permutation of slot indices.
        var perm = new int[n];
        for (int i = 0; i < n; i++)
            perm[i] = i;
        for (int i = n - 1; i > 0; i--)
        {
            int j = Random.Range(0, i + 1);
            int tmp = perm[i];
            perm[i] = perm[j];
            perm[j] = tmp;
        }

        for (int i = 0; i < n; i++)
            placements[perm[i]].ApplyTo(connections[eligible[i]]);

        if (showDebugLog)
            Debug.Log($"[UnisisConnectionManager] shuffle_connections: permuted {n} connection placement slot(s).");
    }

    void ApplyMapViewSettings(UnisisMapViewSettings mapViews)
    {
        _loadedMapViews = mapViews;
        if (mapViews == null || !mapViews.HasAnyPose)
            return;

        UnisisMapViewController controller = FindObjectOfType<UnisisMapViewController>(true);
        if (controller == null)
        {
            var go = new GameObject("UnisisMapViewController");
            controller = go.AddComponent<UnisisMapViewController>();
        }

        controller.ApplySettings(mapViews);
    }

    void CachePresentationFromPrefab()
    {
        if (_prefabPresentationCached)
            return;
        _prefabPresentationCached = true;

        if (syncInstancePrefab == null)
            return;

        Sync templateSync = syncInstancePrefab.GetComponent<Sync>();
        _presentationSnapshot = templateSync != null
            ? SyncPresentationSnapshot.Capture(templateSync)
            : SyncPresentationSnapshot.CreateEmpty();
    }

    static void RemoveAllSyncComponents(GameObject instance)
    {
        Sync[] syncs = instance.GetComponents<Sync>();
        for (int i = 0; i < syncs.Length; i++)
        {
            if (syncs[i] == null)
                continue;
            DestroyImmediate(syncs[i]);
        }
    }

    static void RemoveAllConnectionManagers(GameObject instance)
    {
        UnisisConnectionManager[] managers = instance.GetComponents<UnisisConnectionManager>();
        for (int i = 0; i < managers.Length; i++)
        {
            if (managers[i] == null)
                continue;
            DestroyImmediate(managers[i]);
        }
    }

    public IReadOnlyList<GameObject> SpawnedInstances => _spawned;

    public Sync FindSyncByPort(int port)
    {
        for (int i = 0; i < _spawned.Count; i++)
        {
            GameObject go = _spawned[i];
            if (go == null)
                continue;
            Sync sync = go.GetComponent<Sync>();
            if (sync != null && sync.localPort == port)
                return sync;
        }
        return null;
    }

    public UnisisConnectionEntry FindEntryByPort(int port)
    {
        if (connections == null)
            return null;
        for (int i = 0; i < connections.Count; i++)
        {
            UnisisConnectionEntry entry = connections[i];
            if (entry != null && entry.port == port)
                return entry;
        }
        return null;
    }

    void OnValidate()
    {
        if (!Application.isPlaying || connections == null)
            return;

        for (int i = 0; i < _spawned.Count; i++)
        {
            GameObject go = _spawned[i];
            if (go == null)
                continue;
            Sync sync = go.GetComponent<Sync>();
            if (sync == null)
                continue;
            UnisisConnectionEntry entry = FindEntryByPort(sync.localPort);
            if (entry != null)
                sync.ApplyFocusSettingsFromConnectionEntry(entry);
        }
    }

    void ClearSpawned()
    {
        _loadQueueSucceeded.Clear();
        for (int i = 0; i < _spawned.Count; i++)
        {
            if (_spawned[i] != null)
                Destroy(_spawned[i]);
        }
        _spawned.Clear();
        _spawnedConnectionIndices.Clear();
    }

    static Rect ComputeGridViewport(int index, int count)
    {
        if (count <= 1)
            return new Rect(0f, 0f, 1f, 1f);

        int cols = Mathf.CeilToInt(Mathf.Sqrt(count));
        int rows = Mathf.CeilToInt(count / (float)cols);
        int col = index % cols;
        int row = index / cols;

        float w = 1f / cols;
        float h = 1f / rows;
        float x = col * w;
        float y = 1f - (row + 1) * h;
        return new Rect(x, y, w, h);
    }

    static void ApplyViewportRect(GameObject instance, Rect normalizedRect)
    {
        Camera[] cameras = instance.GetComponentsInChildren<Camera>(true);
        for (int i = 0; i < cameras.Length; i++)
        {
            Camera cam = cameras[i];
            if (cam == null)
                continue;
            cam.rect = normalizedRect;
        }
    }

    /// <summary>
    /// Attach Unisis view-camera scripts to an active scene camera.
    /// If the demo robot MainCamera is disabled, spawn a dedicated UnisisViewCamera.
    /// </summary>
    void EnsureSharedViewCameraController()
    {
        CameraController existing = FindSharedSceneCameraController();
        if (existing != null)
        {
            Camera existingCam = existing.GetComponent<Camera>() ?? existing.GetComponentInChildren<Camera>(true);
            if (existingCam != null)
            {
                if (!existingCam.gameObject.activeInHierarchy)
                    existingCam.gameObject.SetActive(true);
                existingCam.enabled = true;
                EnsurePipelineCameraData(existingCam);
                if (existing.GetComponent<UnisisObservationCameraFly>() == null)
                {
                    UnisisObservationCameraFly fly = existing.gameObject.AddComponent<UnisisObservationCameraFly>();
                    fly.rigCamera = existingCam;
                }
            }
            return;
        }

        Camera cam = ResolveSharedViewCamera();
        if (cam == null)
            cam = CreateDedicatedViewCamera();
        if (cam == null)
        {
            if (showDebugLog)
                Debug.LogWarning("[UnisisConnectionManager] Failed to create UnisisViewCamera.");
            return;
        }

        EnsurePipelineCameraData(cam);

        CameraController controller = cam.GetComponent<CameraController>();
        if (controller == null)
            controller = cam.gameObject.AddComponent<CameraController>();

        UnisisObservationCameraFly flyRig = controller.GetComponent<UnisisObservationCameraFly>();
        if (flyRig == null)
            flyRig = controller.gameObject.AddComponent<UnisisObservationCameraFly>();
        flyRig.rigCamera = cam;

        if (showDebugLog)
            Debug.Log($"[UnisisConnectionManager] Auto-attached CameraController + ObservationCameraFly on '{cam.name}'.");
    }

    Camera CreateDedicatedViewCamera()
    {
        const string cameraName = "UnisisViewCamera";
        GameObject existingGo = GameObject.Find(cameraName);
        if (existingGo != null)
        {
            Camera reused = existingGo.GetComponent<Camera>();
            if (reused != null)
            {
                existingGo.SetActive(true);
                reused.enabled = true;
                return reused;
            }
        }

        ResolveInitialViewPose(out Vector3 pos, out Quaternion rot);

        var go = new GameObject(cameraName);
        go.tag = "MainCamera";
        go.transform.SetPositionAndRotation(pos, rot);

        Camera cam = go.AddComponent<Camera>();
        cam.enabled = true;
        cam.nearClipPlane = 0.05f;
        cam.farClipPlane = 2000f;
        cam.fieldOfView = 60f;
        cam.depth = 0f;

        AudioListener listener = go.GetComponent<AudioListener>();
        if (listener == null)
            go.AddComponent<AudioListener>();

        if (showDebugLog)
            Debug.Log($"[UnisisConnectionManager] Created {cameraName} at {pos} (demo MainCamera was off).");

        return cam;
    }

    void ResolveInitialViewPose(out Vector3 position, out Quaternion rotation)
    {
        position = new Vector3(0f, 8f, -6f);
        rotation = Quaternion.Euler(45f, 0f, 0f);

        if (_loadedMapViews != null && _loadedMapViews.TryGetPose(1, out position, out rotation))
            return;

        if (connections == null || connections.Count == 0)
            return;

        for (int i = 0; i < connections.Count; i++)
        {
            UnisisConnectionEntry entry = connections[i];
            if (entry == null || UnisisConnectionSceneLabels.IsBackgroundConnection(entry))
                continue;
            Vector3 lookAt = entry.sceneOffset;
            position = lookAt + new Vector3(0f, 8f, -6f);
            Vector3 forward = lookAt - position;
            if (forward.sqrMagnitude < 1e-6f)
                rotation = Quaternion.Euler(45f, 0f, 0f);
            else
                rotation = Quaternion.LookRotation(forward.normalized, Vector3.up);
            return;
        }
    }

    static Camera ResolveSharedViewCamera()
    {
        Camera main = Camera.main;
        if (main != null
            && main.enabled
            && main.gameObject.activeInHierarchy
            && main.GetComponentInParent<Sync>() == null
            && !IsUtilityCamera(main))
            return main;

        Camera[] all = Object.FindObjectsOfType<Camera>(true);
        Camera best = null;
        float bestDepth = float.NegativeInfinity;
        for (int i = 0; i < all.Length; i++)
        {
            Camera cam = all[i];
            if (cam == null || !cam.enabled || !cam.gameObject.activeInHierarchy)
                continue;
            if (cam.GetComponentInParent<Sync>() == null)
            {
                // ok
            }
            else
                continue;
            if (IsUtilityCamera(cam))
                continue;
            if (cam.depth >= bestDepth)
            {
                bestDepth = cam.depth;
                best = cam;
            }
        }

        return best;
    }

    /// <summary>Add URP/HDRP additional camera data when the active pipeline needs it.</summary>
    static void EnsurePipelineCameraData(Camera camera)
    {
        if (camera == null || UnityEngine.Rendering.GraphicsSettings.currentRenderPipeline == null)
            return;

        string rpName = UnityEngine.Rendering.GraphicsSettings.currentRenderPipeline.GetType().Name;
        if (rpName.IndexOf("HighDefinition", System.StringComparison.Ordinal) >= 0
            || rpName.IndexOf("HDRenderPipeline", System.StringComparison.Ordinal) >= 0)
        {
            System.Type hdType = System.Type.GetType(
                "UnityEngine.Rendering.HighDefinition.HDAdditionalCameraData, Unity.RenderPipelines.HighDefinition.Runtime");
            if (hdType != null && camera.GetComponent(hdType) == null)
                camera.gameObject.AddComponent(hdType);
            return;
        }

        if (rpName.IndexOf("Universal", System.StringComparison.Ordinal) < 0)
            return;
        System.Type urpType = System.Type.GetType(
            "UnityEngine.Rendering.Universal.UniversalAdditionalCameraData, Unity.RenderPipelines.Universal.Runtime");
        if (urpType == null || camera.GetComponent(urpType) != null)
            return;
        camera.gameObject.AddComponent(urpType);
    }

    /// <summary>
    /// When the scene has a shared <see cref="CameraController"/> outside any <see cref="Sync"/>,
    /// disable extra display cameras on spawned instances (keep RT / preview utility cams).
    /// </summary>
    static void DisableRedundantViewCamerasOnInstance(GameObject instance)
    {
        if (FindSharedSceneCameraController() == null)
            return;

        Camera[] cameras = instance.GetComponentsInChildren<Camera>(true);
        for (int i = 0; i < cameras.Length; i++)
        {
            Camera cam = cameras[i];
            if (cam == null || IsUtilityCamera(cam))
                continue;
            if (cam.GetComponent<CameraController>() != null)
                continue;
            cam.enabled = false;
        }
    }

    static CameraController FindSharedSceneCameraController()
    {
        CameraController[] all = Object.FindObjectsOfType<CameraController>(true);
        for (int i = 0; i < all.Length; i++)
        {
            CameraController cc = all[i];
            if (cc == null || !cc.isActiveAndEnabled)
                continue;
            if (cc.GetComponentInParent<Sync>() != null)
                continue;
            return cc;
        }
        return null;
    }

    static bool IsUtilityCamera(Camera cam)
    {
        if (cam.targetTexture != null)
            return true;

        string n = cam.name;
        if (n.IndexOf("RobotPreview", System.StringComparison.OrdinalIgnoreCase) >= 0)
            return true;
        if (n.IndexOf("PlanarReflection", System.StringComparison.OrdinalIgnoreCase) >= 0)
            return true;
        if (n.IndexOf("Preview", System.StringComparison.OrdinalIgnoreCase) >= 0)
            return true;
        return false;
    }

    /// <summary>Spawned prefabs must never keep their own EventSystem — one global instance only.</summary>
    static void StripEventSystemsOnInstance(GameObject instance)
    {
        if (instance == null)
            return;

        EventSystem[] local = instance.GetComponentsInChildren<EventSystem>(true);
        for (int i = 0; i < local.Length; i++)
        {
            EventSystem es = local[i];
            if (es == null)
                continue;
            Object.Destroy(es.gameObject);
        }
    }

    static void EnsureSingleSceneEventSystem()
    {
        EventSystem[] all = Object.FindObjectsOfType<EventSystem>(true);
        EventSystem keep = null;

        for (int i = 0; i < all.Length; i++)
        {
            EventSystem es = all[i];
            if (es == null)
                continue;
            if (es.GetComponentInParent<Sync>(true) != null)
                continue;
            keep = es;
            break;
        }

        if (keep == null)
        {
            for (int i = 0; i < all.Length; i++)
            {
                if (all[i] != null)
                {
                    keep = all[i];
                    break;
                }
            }
        }

        if (keep == null)
        {
            var go = new GameObject("UnisisEventSystem");
            keep = go.AddComponent<EventSystem>();
        }

        UnisisUiEventSystem.Ensure();

        for (int i = 0; i < all.Length; i++)
        {
            EventSystem es = all[i];
            if (es == null || es == keep || es == EventSystem.current)
                continue;
            Object.Destroy(es.gameObject);
        }
    }
}

/// <summary>
/// Spatial slot of a connection (everything that defines "where/how it shows"), captured so it can be
/// swapped to another connection when shuffle_connections is on. Identity fields (label/task/host/port/
/// cache_profile) are intentionally excluded so they stay with the original connection.
/// </summary>
sealed class ConnectionPlacement
{
    Vector3 _sceneOffset;
    bool _sceneOffsetConfigured;
    Vector3 _sceneRotationEuler;
    bool _sceneRotationConfigured;
    int _region;
    Vector3 _focusCameraWorldOffset;
    Vector3 _focusLookAtWorldOffset;
    Vector3 _focusCameraLocalPosition;
    Vector3 _focusCameraLocalEuler;
    bool _hasFocusCameraOffset;
    bool _overrideViewport;
    Rect _viewportRect;
    List<UnisisSceneMirrorEntry> _mirrors;

    public static ConnectionPlacement Capture(UnisisConnectionEntry e)
    {
        return new ConnectionPlacement
        {
            _sceneOffset = e.sceneOffset,
            _sceneOffsetConfigured = e.sceneOffsetConfigured,
            _sceneRotationEuler = e.sceneRotationEuler,
            _sceneRotationConfigured = e.sceneRotationConfigured,
            _region = e.region,
            _focusCameraWorldOffset = e.focusCameraWorldOffset,
            _focusLookAtWorldOffset = e.focusLookAtWorldOffset,
            _focusCameraLocalPosition = e.focusCameraLocalPosition,
            _focusCameraLocalEuler = e.focusCameraLocalEuler,
            _hasFocusCameraOffset = e.HasFocusCameraOffset,
            _overrideViewport = e.overrideViewport,
            _viewportRect = e.viewportRect,
            _mirrors = e.mirrors,
        };
    }

    public void ApplyTo(UnisisConnectionEntry e)
    {
        e.sceneOffset = _sceneOffset;
        e.sceneOffsetConfigured = _sceneOffsetConfigured;
        e.sceneRotationEuler = _sceneRotationEuler;
        e.sceneRotationConfigured = _sceneRotationConfigured;
        e.region = _region;
        e.focusCameraWorldOffset = _focusCameraWorldOffset;
        e.focusLookAtWorldOffset = _focusLookAtWorldOffset;
        e.focusCameraLocalPosition = _focusCameraLocalPosition;
        e.focusCameraLocalEuler = _focusCameraLocalEuler;
        e.HasFocusCameraOffset = _hasFocusCameraOffset;
        e.overrideViewport = _overrideViewport;
        e.viewportRect = _viewportRect;
        e.mirrors = _mirrors;
    }
}

/// <summary>Material/interaction fields copied from prefab Sync before it is stripped at spawn.</summary>
class SyncPresentationSnapshot
{
    public bool disableExtraAudioListeners = true;
    public bool enableMeshColliders;
    public bool showDebugLog = true;
    public bool showFPS = true;
    public InteractionControlMode interactionControlMode = InteractionControlMode.Interaction;
    public bool enableHorizontalMirror = true;
    public bool applyMeshTransformFromBackend = true;
    public Material defaultMeshMaterial;
    public Material defaultLineMaterial;
    public Material defaultRobotMaterial;
    public Material boxMaterial;
    public Material sphereMaterial;
    public Material cylinderMaterial;
    public List<TagMaterialEntry> tagMaterialOverrides = new List<TagMaterialEntry>();
    public bool clickOpensGodView;
    public int maxGeomsPerFrame = 5;
    public bool flipMeshUvV = true;
    public bool autoReconnect = true;
    public float reconnectInitialDelaySeconds = 0.5f;
    public float reconnectMaxDelaySeconds = 5.0f;
    public bool keepSceneOnDisconnect = true;

    public static SyncPresentationSnapshot CreateEmpty() => new SyncPresentationSnapshot();

    public static SyncPresentationSnapshot Capture(Sync sync)
    {
        var snap = CreateEmpty();
        if (sync == null)
            return snap;

        snap.disableExtraAudioListeners = sync.disableExtraAudioListeners;
        snap.enableMeshColliders = sync.enableMeshColliders;
        snap.showDebugLog = sync.showDebugLog;
        snap.showFPS = sync.showFPS;
        snap.interactionControlMode = sync.interactionControlMode;
        snap.enableHorizontalMirror = sync.enableHorizontalMirror;
        snap.applyMeshTransformFromBackend = sync.applyMeshTransformFromBackend;
        snap.defaultMeshMaterial = sync.defaultMeshMaterial;
        snap.defaultLineMaterial = sync.defaultLineMaterial;
        snap.defaultRobotMaterial = sync.defaultRobotMaterial;
        snap.boxMaterial = sync.boxMaterial;
        snap.sphereMaterial = sync.sphereMaterial;
        snap.cylinderMaterial = sync.cylinderMaterial;
        snap.tagMaterialOverrides = CloneTagOverrides(sync.tagMaterialOverrides);
        snap.clickOpensGodView = sync.clickOpensGodView;
        snap.maxGeomsPerFrame = sync.maxGeomsPerFrame;
        snap.flipMeshUvV = sync.flipMeshUvV;
        snap.autoReconnect = sync.autoReconnect;
        snap.reconnectInitialDelaySeconds = sync.reconnectInitialDelaySeconds;
        snap.reconnectMaxDelaySeconds = sync.reconnectMaxDelaySeconds;
        snap.keepSceneOnDisconnect = sync.keepSceneOnDisconnect;
        return snap;
    }

    public void ApplyTo(Sync sync)
    {
        if (sync == null)
            return;

        sync.disableExtraAudioListeners = disableExtraAudioListeners;
        sync.enableMeshColliders = enableMeshColliders;
        sync.showDebugLog = showDebugLog;
        sync.showFPS = showFPS;
        sync.interactionControlMode = interactionControlMode;
        sync.enableHorizontalMirror = enableHorizontalMirror;
        sync.applyMeshTransformFromBackend = applyMeshTransformFromBackend;
        sync.defaultMeshMaterial = defaultMeshMaterial;
        sync.defaultLineMaterial = defaultLineMaterial;
        sync.defaultRobotMaterial = defaultRobotMaterial;
        sync.boxMaterial = boxMaterial;
        sync.sphereMaterial = sphereMaterial;
        sync.cylinderMaterial = cylinderMaterial;
        sync.tagMaterialOverrides = CloneTagOverrides(tagMaterialOverrides);
        sync.clickOpensGodView = clickOpensGodView;
        sync.maxGeomsPerFrame = maxGeomsPerFrame;
        sync.flipMeshUvV = flipMeshUvV;
        sync.autoReconnect = autoReconnect;
        sync.reconnectInitialDelaySeconds = reconnectInitialDelaySeconds;
        sync.reconnectMaxDelaySeconds = reconnectMaxDelaySeconds;
        sync.keepSceneOnDisconnect = keepSceneOnDisconnect;
    }

    static List<TagMaterialEntry> CloneTagOverrides(List<TagMaterialEntry> source)
    {
        var list = new List<TagMaterialEntry>();
        if (source == null)
            return list;
        for (int i = 0; i < source.Count; i++)
        {
            TagMaterialEntry e = source[i];
            if (e == null)
                continue;
            list.Add(new TagMaterialEntry { tag = e.tag, material = e.material });
        }
        return list;
    }
}
