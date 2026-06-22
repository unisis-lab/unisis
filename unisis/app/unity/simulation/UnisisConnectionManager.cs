using System.Collections.Generic;
using UnityEngine;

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
    SyncPresentationSnapshot _presentationSnapshot;
    bool _prefabPresentationCached;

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

        ApplyMapViewSettings(layout.MapViews);

        if (showDebugLog)
        {
            Debug.Log(
                $"[UnisisConnectionManager] Loaded {connections.Count} connection(s) from {path}");
        }
    }

    void OnDestroy()
    {
        if (Instance == this)
            Instance = null;
        ClearSpawned();
    }

    void Update()
    {
        if (Input.GetKeyDown(KeyCode.N))
            UnisisConnectionSceneLabels.ToggleLabelsVisible();
    }

    public void RebuildInstances()
    {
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
            Sync sync = instance.AddComponent<Sync>();
            if (_presentationSnapshot != null)
                _presentationSnapshot.ApplyTo(sync);

            sync.ConfigureFromConnectionEntry(entry, managedInstance: true);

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

            instance.SetActive(true);
            _spawned.Add(instance);

            if (showDebugLog)
            {
                Debug.Log(
                    $"[UnisisConnectionManager] Spawned {name} → {entry.host}:{entry.port} " +
                    $"offset={entry.sceneOffset} mirrors={entry.mirrors?.Count ?? 0}");
            }
        }
    }

    void ApplyMapViewSettings(UnisisMapViewSettings mapViews)
    {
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
        for (int i = 0; i < _spawned.Count; i++)
        {
            if (_spawned[i] != null)
                Destroy(_spawned[i]);
        }
        _spawned.Clear();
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
