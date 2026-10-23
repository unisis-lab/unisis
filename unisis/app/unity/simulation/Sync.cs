using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.UI;

/// <summary>
/// Tag-to-Material mapping entry for configuring "which tag uses which material" in the Inspector.
/// </summary>
[Serializable]
public class TagMaterialEntry
{
    [Tooltip("Tag name; must match the tag registered via Python register_entity_tags")]
    public string tag;
    [Tooltip("Material to use for this tag")]
    public Material material;
}

/// <summary>
/// Connection mode: use Local or Remote host/port when connecting.
/// </summary>
public enum ConnectionMode
{
    Local,
    Remote
}

/// <summary>
/// High-level interaction mode: controls which helper scripts are active (mutually exclusive).
/// </summary>
/// <summary>
/// Primary interaction mode (mutually exclusive). Apply-force is NOT primary —
/// it is a secondary button under <see cref="Interaction"/> (InteractionUI.ApplyForce).
/// </summary>
public enum InteractionControlMode
{
    /// <summary>Mouse scene tools: move / apply force / remove (+ IK toggles). Default.</summary>
    Interaction = 0,
    /// <summary>Joint-axis pick / rotate (JointVisualizer only).</summary>
    Joint = 1,
}

/// <summary>
/// Sync script - Receive entity states from Python Genesis and update Unity GameObjects
/// </summary>
public partial class Sync : MonoBehaviour
{
    /// <summary>First connected / first scene-bearing instance when no explicit default is set.</summary>
    private static Sync s_defaultSync;

    public static Sync DefaultSync => s_defaultSync;
    public static event System.Action<Sync> DefaultSyncChanged;
    public bool IsDefaultSync => s_defaultSync == this;

    [Header("Log / Physics Noise Control")]
    public bool disableExtraAudioListeners = true;
    public bool enableMeshColliders = false;

    [Header("Connection Settings")]
    [Tooltip("Optional key for config.yaml syncs.<key>. Empty = match GameObject name, then Inspector local_port.")]
    public string runtimeConfigKey = "";

    [Tooltip("When true, config.yaml will not override connection fields set by UnisisConnectionManager.")]
    public bool managedByConnectionManager;

    [Tooltip("Use Local or Remote host/port below when connecting at startup.")]
    public ConnectionMode connectionMode = ConnectionMode.Local;

    [Header("Local Connection")]
    [Tooltip("Host for local connection (e.g. Python/Genesis on same machine).")]
    public string localHost = "127.0.0.1";
    [Tooltip("Port for local connection.")]
    public int localPort = 8888;

    [Header("Remote Connection")]
    [Tooltip("Host for remote connection (e.g. IP of machine running Python/Genesis).")]
    public string remoteHost = "";
    [Tooltip("Port for remote connection.")]
    public int remotePort = 8888;

    [Header("Debug")]
    public bool showDebugLog = true;

    [Header("Display")]
    [Tooltip("Show FPS in top-right corner. Default on.")]
    public bool showFPS = true;

    [Header("Interaction Mode")]
    [Tooltip("Primary mode: Interaction (Physics Dragging / Apply Force) or Joint (Hand Guiding).")]
    public InteractionControlMode interactionControlMode = InteractionControlMode.Interaction;

    /// <summary>Current interaction mode (read-only for UI helpers).</summary>
    public InteractionControlMode CurrentInteractionControlMode => interactionControlMode;

    [Header("Rendering Settings")]
    [Tooltip("Whether to enable horizontal mirroring to fix mesh Z-axis mirroring issues")]
    public bool enableHorizontalMirror = true;
    [Tooltip("If true, each mesh geom uses init_pos/init_quat from backend; if false, use identity (zero position, no rotation) to see default model state")]
    public bool applyMeshTransformFromBackend = true;

    [Header("Material Settings")]
    [Tooltip("Optional: assign a material from your scene's pipeline (URP/HDRP/custom). Synced meshes (robots, imported mesh) will clone this so they match your scene style. Leave empty to auto-detect pipeline and use built-in shader fallbacks.")]
    public Material defaultMeshMaterial;

    [Header("HDRP planar reflection (HDRP app only)")]
    [Tooltip("PlanarReflectionProbe multiplier. Used by Sync.HdrpPlanar.cs in UnisisHDRPApp.")]
    [Range(0.1f, 8f)]
    public float planarReflectMultiplier = 5f;
    [Tooltip("Tabletop smoothness after planar fit (HDRP Lit). Higher = sharper mirror and tighter light highlights.")]
    [Range(0.05f, 0.98f)]
    public float planarReflectSmoothness = 0.88f;
    bool _hdrpPlanarFitSucceeded;

    /// <summary>Implemented in Sync.HdrpPlanar.cs (HDRP only). No-op in URP UnisisApp.</summary>
    partial void FitHdrpPlanarReflectionImpl(GameObject probeGo, GameObject entityRoot);

    /// <summary>Spawn/fit HDRP PlanarReflectionProbe on entities tagged planar_reflect.</summary>
    partial void TryEnsureHdrpPlanarReflections();
    [Tooltip("Optional: material for grid lines and debug lines. Leave empty to use pipeline auto-detect for Unlit shader.")]
    public Material defaultLineMaterial;
    [Tooltip("Optional: use this material (cloned) for robot meshes to get metallic look. Leave empty to use default mesh material for robots too.")]
    public Material defaultRobotMaterial;
    public Material boxMaterial;  // Material for box entities
    public Material sphereMaterial;  // Material for sphere entities
    public Material cylinderMaterial;  // Material for cylinder entities

    [Header("Tag → Material (overrides shape materials above)")]
    [Tooltip("Match entity tags to materials: if an entity has a tag that matches a key in this list, the corresponding material is used. Can be edited at runtime.")]
    public List<TagMaterialEntry> tagMaterialOverrides = new List<TagMaterialEntry>();

    [Header("Scene")]
    [Tooltip("Unused at runtime — scene.offset from YAML sets UnisisScene local Position once when the root is created.")]
    public Vector3 unisisScenePosition = Vector3.zero;

    [Header("Observation View (main camera on scene select)")]
    [Tooltip("When this Sync becomes the selected scene, fly the clicked viewport camera to the pose below.")]
    public bool enableObservationViewOnSelect = true;

    [Tooltip("World offset: camera world position = focus root world position + this.")]
    public Vector3 focusCameraWorldOffset = new Vector3(0f, 2f, -2f);

    [Tooltip("World offset: look-at point = focus root renderer bounds center + this.")]
    public Vector3 focusLookAtWorldOffset = Vector3.zero;

    [Tooltip("Legacy local pose on Sync root when YAML still uses focus_camera_local_*.")]
    public Vector3 observationViewLocalPosition = new Vector3(2f, 1.4f, -2f);

    public Quaternion observationViewLocalRotation = default;

    bool _useLegacyObservationPose;

    [Header("Scene selection")]
    [Tooltip("Inspector override: click this Sync → god view (no focus dim). YAML scene.unity.click_mode: god_view sets this from Python.")]
    public bool clickOpensGodView;

    [Header("Mesh Loading (smoothness)")]
    [Tooltip("Max mesh geoms to create per frame. Lower = smoother frame rate during load; higher = faster total load. Set to 0 to load all geoms in one frame (old behavior).")]
    [Min(0)]
    public int maxGeomsPerFrame = 5;

    [Header("Texture Mapping")]
    [Tooltip("Flip V (v -> 1-v) for UVs from Python mesh sync. Helps with GLB/GLTF texture orientation mismatches.")]
    public bool flipMeshUvV = true;

    // FPS / status display (top-right)
    private float fpsAccum = 60f;
    // Traffic: bytes received in current 1s window (receive thread), display value (main thread)
    private long bytesReceivedThisSecond;
    private float displayMbPerSecond;
    private float lastTrafficUpdateTime = -1f;
    // Queue-load support: track whether we've ever received a scene-bearing state.
    // Used by UnisisConnectionManager to serialize initial loads and avoid concurrent heavy transfers.
    volatile bool _hasReceivedAnySceneState;
    // Interaction mode display and script switching
    private InteractionControlMode lastAppliedInteractionControlMode;
    private ForceSender cachedForceSender;
    private JointVisualizer cachedJointVisualizer;
    private InteractionUI cachedInteractionUI;
    // If a helper script is disabled in the scene at startup, respect that and never auto-enable it.
    private bool? forceSenderInitiallyEnabled = null;
    private bool? jointVisualizerInitiallyEnabled = null;
    private bool? interactionUiInitiallyEnabled = null;

    private TcpClient tcpClient;
    private NetworkStream stream;
    private Thread receiveThread;
    private bool isConnected = false;
    private bool shouldStop = false;
    private string connectedHost = null;
    private int connectedPort = -1;
    private object streamLock = new object();  // Lock to protect stream access

    [Header("Reconnect")]
    [Tooltip("If true, Sync will keep trying to connect on startup, and will auto-reconnect after backend restarts/disconnects.")]
    public bool autoReconnect = true;
    [Tooltip("Seconds before the first reconnect retry after a failure/disconnect.")]
    public float reconnectInitialDelaySeconds = 0.5f;
    [Tooltip("Maximum backoff delay (seconds) between reconnect attempts.")]
    public float reconnectMaxDelaySeconds = 5.0f;
    [Tooltip("If true, keep existing Unity objects/meshes on disconnect. If false, destroy the local UnisisScene on disconnect.")]
    public bool keepSceneOnDisconnect = true;

    private float nextReconnectAttemptTime = 0f;
    private float currentReconnectDelaySeconds = 0f;
    private bool isConnecting = false;
    private bool networkCleanupRequested = false;
    private string lastDisconnectReason = null;
    bool _deferManagerStartupConnect;
    volatile bool _asyncConnectDone;
    volatile bool _asyncConnectPending;
    volatile bool _asyncConnectSucceeded;
    int _asyncConnectGeneration;
    TcpClient _asyncConnectClient;
    Exception _asyncConnectError;
    string _asyncConnectHost;
    int _asyncConnectPort;

    // ---- Public read-only status helpers (for serialized connection queue / overlay HUD) ----
    public float CurrentDisplayFps => fpsAccum;
    public float CurrentTrafficMbPerSecond => displayMbPerSecond;
    public bool HasReceivedAnySceneState => _hasReceivedAnySceneState || offlineSceneActive;
    public bool HasPendingMeshOrAssetWork
    {
        get
        {
            if (pendingMeshFileQueue.Count > 0 || pendingMeshDataToApply.Count > 0 || currentMeshBuildMessage != null)
                return true;

            if (HasActiveMeshHttpDownloads || _meshBuildPendingEntities.Count > 0)
                return true;

            if (HasUnresolvedMeshEntities())
                return true;

            if (HasPendingMeshRetryWork())
                return true;

            if (HasLoadQueueMeshStagingWork())
                return true;

            if (HasPendingMeshJsonReads())
                return true;

            return false;
        }
    }
    private static int s_mainThreadId = -1;
    static bool s_globalSyncStartupInitialized;
    static AudioListener s_globalKeptAudioListener;
    const int MaxMeshFileMessagesPerFrame = 16;
    string _logTagCache = "[Sync]";

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
    static void CaptureMainThreadIdEarly()
    {
        s_mainThreadId = System.Threading.Thread.CurrentThread.ManagedThreadId;
    }

    private string LogTag()
    {
        string h = string.IsNullOrEmpty(connectedHost) ? GetActiveHost() : connectedHost;
        int p = connectedPort > 0 ? connectedPort : GetActivePort();
        return $"[Sync:{gameObject.name}#{GetInstanceID()}@{h}:{p}]";
    }

    /// <summary>Safe for TCP receive thread — never touches UnityEngine objects off the main thread.</summary>
    private string LogTagSafe()
    {
        int tid = System.Threading.Thread.CurrentThread.ManagedThreadId;
        // s_mainThreadId == -1: treat as off-main (receive can start before Start()).
        if (s_mainThreadId < 0 || tid != s_mainThreadId)
            return _logTagCache;
        try
        {
            _logTagCache = LogTag();
            return _logTagCache;
        }
        catch
        {
            return _logTagCache;
        }
    }

    static bool TryParseUiLogLineMessage(string json, out string time, out string text, out string color)
    {
        time = string.Empty;
        text = string.Empty;
        color = null;
        if (string.IsNullOrEmpty(json))
            return false;
        if (!json.Contains("ui_log_line"))
            return false;

        UiLogLineMessage parsed = JsonUtility.FromJson<UiLogLineMessage>(json);
        if (parsed != null && !string.IsNullOrEmpty(parsed.text))
        {
            time = parsed.time ?? string.Empty;
            text = parsed.text;
            color = parsed.color;
            return true;
        }

        time = ExtractJsonStringField(json, "time");
        text = ExtractJsonStringField(json, "text");
        if (string.IsNullOrEmpty(text))
            text = ExtractJsonStringField(json, "message");
        color = ExtractJsonStringField(json, "color");
        if (string.IsNullOrEmpty(color))
            color = null;
        return !string.IsNullOrEmpty(text);
    }

    static bool TryParseRobotTelemetrySchema(string json, out string robot, out string endEffector, out string[] dimensions)
    {
        robot = string.Empty;
        endEffector = string.Empty;
        dimensions = null;
        if (string.IsNullOrEmpty(json) || !json.Contains("ui_robot_telemetry_schema"))
            return false;

        RobotTelemetrySchemaMessage parsed = JsonUtility.FromJson<RobotTelemetrySchemaMessage>(json);
        robot = parsed != null ? (parsed.robot ?? string.Empty) : string.Empty;
        endEffector = parsed != null ? (parsed.end_effector ?? string.Empty) : string.Empty;
        dimensions = parsed != null ? parsed.dimensions : null;

        if (string.IsNullOrEmpty(robot))
            robot = ExtractJsonStringField(json, "robot");
        if (string.IsNullOrEmpty(endEffector))
            endEffector = ExtractJsonStringField(json, "end_effector");
        if (dimensions == null || dimensions.Length == 0)
            dimensions = ExtractJsonStringArrayField(json, "dimensions");

        return dimensions != null && dimensions.Length > 0 && !string.IsNullOrEmpty(robot);
    }

    static bool TryParseRobotTelemetrySample(
        string json,
        out string robot,
        out float[] values,
        out string[] dimensions)
    {
        robot = string.Empty;
        values = null;
        dimensions = null;
        if (string.IsNullOrEmpty(json))
            return false;
        if (!json.Contains("ui_robot_telemetry"))
            return false;
        if (json.Contains("ui_robot_telemetry_schema"))
            return false;

        RobotTelemetrySampleMessage parsed = JsonUtility.FromJson<RobotTelemetrySampleMessage>(json);
        robot = parsed != null ? (parsed.robot ?? string.Empty) : string.Empty;
        values = parsed != null ? parsed.values : null;
        dimensions = parsed != null ? parsed.dimensions : null;

        if (string.IsNullOrEmpty(robot))
            robot = ExtractJsonStringField(json, "robot");
        if (values == null || values.Length == 0)
            values = ExtractJsonFloatArrayField(json, "values");
        if (dimensions == null || dimensions.Length == 0)
            dimensions = ExtractJsonStringArrayField(json, "dimensions");

        return values != null && values.Length > 0 && !string.IsNullOrEmpty(robot);
    }

    static string[] ExtractJsonStringArrayField(string json, string key)
    {
        if (!TryExtractJsonArraySlice(json, key, out string slice))
            return null;
        var items = new List<string>();
        int i = 0;
        while (i < slice.Length)
        {
            while (i < slice.Length && char.IsWhiteSpace(slice[i]))
                i++;
            if (i >= slice.Length)
                break;
            if (slice[i] != '"')
                break;
            i++;
            var sb = new System.Text.StringBuilder();
            while (i < slice.Length)
            {
                char c = slice[i];
                if (c == '\\' && i + 1 < slice.Length)
                {
                    sb.Append(slice[i + 1]);
                    i += 2;
                    continue;
                }
                if (c == '"')
                {
                    i++;
                    break;
                }
                sb.Append(c);
                i++;
            }
            items.Add(sb.ToString());
            while (i < slice.Length && (char.IsWhiteSpace(slice[i]) || slice[i] == ','))
                i++;
        }
        return items.Count > 0 ? items.ToArray() : null;
    }

    static float[] ExtractJsonFloatArrayField(string json, string key)
    {
        if (!TryExtractJsonArraySlice(json, key, out string slice))
            return null;
        var items = new List<float>();
        int i = 0;
        while (i < slice.Length)
        {
            while (i < slice.Length && (char.IsWhiteSpace(slice[i]) || slice[i] == ','))
                i++;
            if (i >= slice.Length)
                break;
            int start = i;
            while (i < slice.Length && slice[i] != ',')
                i++;
            string token = slice.Substring(start, i - start).Trim();
            if (token.Length == 0)
                continue;
            if (float.TryParse(token, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float v))
                items.Add(v);
        }
        return items.Count > 0 ? items.ToArray() : null;
    }

    static bool TryExtractJsonArraySlice(string json, string key, out string slice)
    {
        slice = string.Empty;
        if (string.IsNullOrEmpty(json) || string.IsNullOrEmpty(key))
            return false;
        string needle = "\"" + key + "\"";
        int keyIdx = json.IndexOf(needle, System.StringComparison.Ordinal);
        if (keyIdx < 0)
            return false;
        int bracket = json.IndexOf('[', keyIdx + needle.Length);
        if (bracket < 0)
            return false;
        int depth = 0;
        for (int i = bracket; i < json.Length; i++)
        {
            char c = json[i];
            if (c == '[')
                depth++;
            else if (c == ']')
            {
                depth--;
                if (depth == 0)
                {
                    slice = json.Substring(bracket + 1, i - bracket - 1);
                    return true;
                }
            }
        }
        return false;
    }

    static string ExtractJsonStringField(string json, string key)
    {
        if (string.IsNullOrEmpty(json) || string.IsNullOrEmpty(key))
            return string.Empty;
        string needle = "\"" + key + "\"";
        int keyIdx = json.IndexOf(needle, System.StringComparison.Ordinal);
        if (keyIdx < 0)
            return string.Empty;
        int colon = json.IndexOf(':', keyIdx + needle.Length);
        if (colon < 0)
            return string.Empty;
        int i = colon + 1;
        while (i < json.Length && char.IsWhiteSpace(json[i]))
            i++;
        if (i >= json.Length || json[i] != '"')
            return string.Empty;
        i++;
        var sb = new System.Text.StringBuilder();
        while (i < json.Length)
        {
            char c = json[i];
            if (c == '\\' && i + 1 < json.Length)
            {
                char n = json[i + 1];
                if (n == '"' || n == '\\' || n == '/')
                    sb.Append(n);
                else if (n == 'n')
                    sb.Append('\n');
                else if (n == 'r')
                    sb.Append('\r');
                else if (n == 't')
                    sb.Append('\t');
                else
                    sb.Append(n);
                i += 2;
                continue;
            }
            if (c == '"')
                break;
            sb.Append(c);
            i++;
        }
        return sb.ToString();
    }

    private void ScheduleReconnect(string reason)
    {
        if (!autoReconnect || shouldStop) return;
        lastDisconnectReason = reason;
        if (currentReconnectDelaySeconds <= 0f)
        {
            currentReconnectDelaySeconds = Mathf.Max(0.05f, reconnectInitialDelaySeconds);
        }
        nextReconnectAttemptTime = Time.realtimeSinceStartup + currentReconnectDelaySeconds;
        // Exponential backoff for subsequent failures.
        currentReconnectDelaySeconds = Mathf.Min(
            Mathf.Max(currentReconnectDelaySeconds * 1.6f, reconnectInitialDelaySeconds),
            Mathf.Max(reconnectMaxDelaySeconds, reconnectInitialDelaySeconds)
        );
    }

    private void CleanupNetworkResources()
    {
        ClearDefaultSyncIf(this);
        // Don't set shouldStop here; this is used for disconnect/reconnect cycles.
        lock (streamLock)
        {
            isConnected = false;
        }

        // Thread is background; if it is still alive, it will exit when isConnected/shouldStop changes.
        if (receiveThread != null && receiveThread.IsAlive)
        {
            try { receiveThread.Join(50); } catch { }
        }

        lock (streamLock)
        {
            if (stream != null)
            {
                try { stream.Close(); } catch { }
                stream = null;
            }
            if (tcpClient != null)
            {
                try { tcpClient.Close(); } catch { }
                tcpClient = null;
            }
        }
    }

    static void RemoveDefaultPrimitiveCollider(GameObject primitive)
    {
        if (primitive == null)
            return;
        Collider builtIn = primitive.GetComponent<Collider>();
        if (builtIn != null)
            Destroy(builtIn);
    }

    private void SetLayerRecursively(GameObject go, int layer)
    {
        if (go == null) return;
        go.layer = layer;
        Transform t = go.transform;
        for (int i = 0; i < t.childCount; i++)
        {
            Transform c = t.GetChild(i);
            if (c != null) SetLayerRecursively(c.gameObject, layer);
        }
    }
    
    // Expose stream for use by other scripts (for bidirectional communication)
    public NetworkStream GetStream() 
    { 
        lock (streamLock)
        {
            return stream; 
        }
    }
    
    public bool IsConnected() 
    { 
        lock (streamLock)
        {
            // Check connection status: not only check flag, but also check if stream is really available
            if (!isConnected || stream == null)
                return false;
            
            // Keep this conservative. Remote disconnect detection is handled in ReceiveData()
            // via stream.Read()==0 / exceptions. tcpClient.Connected alone is not reliable,
            // but it is sufficient here to gate "connected" UI states.
            try
            {
                return stream != null && tcpClient != null && tcpClient.Connected;
            }
            catch
            {
                // If exception is thrown during check, connection has been lost
                isConnected = false;
                return false;
            }
        }
    }

    public bool IsConnecting() => isConnecting;

    /// <summary>
    /// Python accepts one TCP client per port. With multiple Sync panels, send commands on whichever
    /// instance is actually connected (not necessarily the clicked panel's Sync).
    /// </summary>
    public static Sync ResolveCommandSync(Sync preferred = null)
    {
        if (preferred != null && preferred.IsConnected())
            return preferred;
        if (s_defaultSync != null && s_defaultSync.IsConnected())
            return s_defaultSync;
        Sync[] all = FindObjectsOfType<Sync>(true);
        for (int i = 0; i < all.Length; i++)
        {
            if (all[i] != null && all[i].IsConnected())
                return all[i];
        }
        return preferred != null ? preferred : s_defaultSync;
    }

    /// <summary>Send one newline-terminated JSON command to Python (Unity → Genesis).</summary>
    public static bool TrySendJsonCommand(string json, out string error, Sync preferred = null)
    {
        error = null;
        if (string.IsNullOrEmpty(json))
        {
            error = "Empty JSON command";
            return false;
        }

        Sync target = ResolveCommandSync(preferred);
        if (target == null)
        {
            error = "No Sync instance in scene";
            return false;
        }

        return target.SendJsonCommandInternal(json, out error);
    }

    bool SendJsonCommandInternal(string json, out string error)
    {
        error = null;
        if (!IsConnected())
        {
            error = $"{LogTag()} not connected to Python (port {GetActivePort()})";
            return false;
        }

        NetworkStream activeStream;
        lock (streamLock)
        {
            activeStream = stream;
        }

        if (activeStream == null)
        {
            error = $"{LogTag()} NetworkStream is null";
            return false;
        }

        try
        {
            byte[] data = Encoding.UTF8.GetBytes(json + "\n");
            activeStream.Write(data, 0, data.Length);
            activeStream.Flush();
            return true;
        }
        catch (Exception e)
        {
            error = $"{LogTag()} send failed: {e.Message}";
            return false;
        }
    }
    
    // Check if GameObject is a plane entity
    public bool IsPlaneEntity(GameObject go)
    {
        // Method 1: Check if it's Unity's Plane object (name is "Plane")
        if (go.name == "Plane")
        {
            return true;
        }
        
        // Method 2: Check if parent object is a plane entity (judged by name)
        Transform parent = go.transform.parent;
        while (parent != null)
        {
            string parentName = parent.gameObject.name;
            // Entity name format: "Entity_{idx}_{name}", if name contains "plane" it might be a plane
            if (parentName.Contains("plane") || parentName.Contains("Plane"))
            {
                return true;
            }
            parent = parent.parent;
        }
        
        // Method 3: Check if it's an entity root object and name contains plane
        string name = go.name;
        if (name.StartsWith("Entity_"))
        {
            // Check if name contains plane (case insensitive)
            if (name.ToLower().Contains("plane"))
            {
                return true;
            }
        }
        
        return false;
    }

    /// <summary>
    /// Detect current render pipeline and return a Lit shader suitable for meshes.
    /// Used when defaultMeshMaterial is not set. Supports Built-in, URP, HDRP.
    /// </summary>
    static Shader GetLitShaderForCurrentPipeline()
    {
        var rp = GraphicsSettings.currentRenderPipeline;
        if (rp != null)
        {
            string name = rp.GetType().Name;
            if (name.Contains("HighDefinition") || name.Contains("HDRenderPipeline"))
            {
                Shader s = Shader.Find("HDRP/Lit");
                if (s != null) return s;
                s = Shader.Find("HDRP/Simple Lit");
                if (s != null) return s;
            }
            if (name.Contains("Universal"))
            {
                Shader s = Shader.Find("Universal Render Pipeline/Lit");
                if (s != null) return s;
                s = Shader.Find("Universal Render Pipeline/Simple Lit");
                if (s != null) return s;
            }
        }
        Shader fallback = Shader.Find("Standard");
        return fallback != null ? fallback : Shader.Find("Legacy Shaders/Diffuse");
    }

    /// <summary>
    /// Return an Unlit shader for lines/debug. Used when defaultLineMaterial is not set.
    /// </summary>
    static Shader GetUnlitShaderForCurrentPipeline()
    {
        var rp = GraphicsSettings.currentRenderPipeline;
        if (rp != null)
        {
            string name = rp.GetType().Name;
            if (name.Contains("HighDefinition") || name.Contains("HDRenderPipeline"))
            {
                Shader s = Shader.Find("HDRP/Unlit");
                if (s != null) return s;
            }
            if (name.Contains("Universal"))
            {
                Shader s = Shader.Find("Universal Render Pipeline/Unlit");
                if (s != null) return s;
            }
        }
        Shader s2 = Shader.Find("Sprites/Default");
        if (s2 != null) return s2;
        return Shader.Find("Unlit/Color");
    }

    /// <summary>
    /// Create or clone a material for synced mesh/primitive. Uses defaultRobotMaterial for robots (if set), else defaultMeshMaterial, else pipeline-aware Lit shader.
    /// </summary>
    /// <param name="entityIdx">Entity index; when shape_type is "robot" and defaultRobotMaterial is set, use that.</param>
    Material CreateOrCloneMeshMaterial(int entityIdx = -1)
    {
        bool isRobot = entityIdx >= 0 && entityShapeTypeMap.TryGetValue(entityIdx, out string st) && st == "robot";
        if (isRobot && defaultRobotMaterial != null && defaultRobotMaterial.shader != null)
        {
            Material m = new Material(defaultRobotMaterial);
            ApplyDoubleSidedToMaterial(m);
            return m;
        }
        if (defaultMeshMaterial != null && defaultMeshMaterial.shader != null)
        {
            Material m = new Material(defaultMeshMaterial);
            ApplyDoubleSidedToMaterial(m);
            return m;
        }
        Shader litShader = GetLitShaderForCurrentPipeline();
        if (litShader == null)
        {
            Debug.LogWarning("[Sync] No Lit shader found for current pipeline. Assign defaultMeshMaterial in Sync to match your scene.");
            Material m = new Material(Shader.Find("Standard"));
            ApplyDoubleSidedToMaterial(m);
            return m;
        }
        Material mat = new Material(litShader);
        ApplyDoubleSidedToMaterial(mat);
        return mat;
    }

    [Header("Robot material")]
    [Tooltip("Apply metallic/smoothness to synced robot meshes (when defaultRobotMaterial is not set).")]
    public bool autoMetallicForRobots = true;

    [Range(0f, 1f)]
    public float robotMetallic = 0.65f;

    [Range(0f, 1f)]
    public float robotSmoothness = 0.75f;

    /// <summary>
    /// Apply metallic/smoothness to a material (URP/Built-in).
    /// </summary>
    void ApplyMetallicToMaterial(Material mat, float metallic, float smoothness)
    {
        if (mat == null) return;
        if (mat.HasProperty("_Metallic"))
            mat.SetFloat("_Metallic", metallic);
        if (mat.HasProperty("_Smoothness"))
            mat.SetFloat("_Smoothness", smoothness);
        else if (mat.HasProperty("_Glossiness"))
            mat.SetFloat("_Glossiness", smoothness);
    }

    void ApplyRobotMetallicGloss(int entityIdx, Material mat)
    {
        if (!autoMetallicForRobots || mat == null) return;
        if (!IsRobotEntity(entityIdx)) return;
        if (defaultRobotMaterial != null && defaultRobotMaterial.shader != null)
            return;
        ApplyMetallicToMaterial(mat, robotMetallic, robotSmoothness);
    }

    /// <summary>
    /// URP Lit multiplies Base Map by an albedo tint. Cloned <see cref="defaultMeshMaterial"/> often keeps mid-grey (128)
    /// on that tint; some shaders only read <c>_Color</c> while the inspector still labels it "Base Map".
    /// Set every common tint property so the texture is not darkened.
    /// </summary>
    static void ApplyLitAlbedoTint(Material mat, Color tint)
    {
        if (mat == null) return;
        // Set main color first (Unity maps this for many Lit shaders), then explicit props.
        mat.color = tint;
        if (mat.HasProperty("_BaseColor"))
            mat.SetColor("_BaseColor", tint);
        if (mat.HasProperty("_Color"))
            mat.SetColor("_Color", tint);
    }

    /// <summary>
    /// MuJoCo / robosuite often uses ~0.5 neutral grey in geom_rgba for untextured metal links.
    /// Native renderers look fine; URP Lit shows it as 128 albedo and reads "dirty". Skip true tint colors (channel spread).
    /// </summary>
    static bool IsNeutralGreyAlbedoRgb(float r, float g, float b)
    {
        const float lo = 0.38f;
        const float hi = 0.72f;
        if (r < lo || r > hi || g < lo || g > hi || b < lo || b > hi)
            return false;
        float mx = Mathf.Max(r, Mathf.Max(g, b));
        float mn = Mathf.Min(r, Mathf.Min(g, b));
        if (mx - mn > 0.12f)
            return false;
        return true;
    }

    static void ApplyDoubleSidedToMaterial(Material mat)
    {
        if (mat == null) return;
        // Built-in / URP
        if (mat.HasProperty("_Cull"))
            mat.SetInt("_Cull", (int)UnityEngine.Rendering.CullMode.Off);
        // HDRP
        if (mat.HasProperty("_CullMode"))
            mat.SetInt("_CullMode", 0);
        if (mat.HasProperty("_DoubleSidedEnable"))
            mat.SetFloat("_DoubleSidedEnable", 1f);
        if (mat.HasProperty("_DoubleSidedNormalMode"))
            mat.SetFloat("_DoubleSidedNormalMode", 0f);
    }

    /// <summary>
    /// Create or clone a material for LineRenderer. Uses defaultLineMaterial if set, else pipeline-aware Unlit shader.
    /// </summary>
    Material CreateOrCloneLineMaterial()
    {
        if (defaultLineMaterial != null && defaultLineMaterial.shader != null)
            return new Material(defaultLineMaterial);
        Shader unlitShader = GetUnlitShaderForCurrentPipeline();
        if (unlitShader == null)
            return new Material(Shader.Find("Sprites/Default"));
        return new Material(unlitShader);
    }

    // Entity mapping: Genesis entity ID -> Unity GameObject
    private Dictionary<int, GameObject> entityMap = new Dictionary<int, GameObject>();

    // Link mapping: entity_idx -> link_idx_local -> GameObject (for robots)
    private Dictionary<int, Dictionary<int, GameObject>> linkMap = new Dictionary<int, Dictionary<int, GameObject>>();

    // Mesh data cache: entity_idx -> whether mesh data has been received
    private Dictionary<int, bool> meshDataReceived = new Dictionary<int, bool>();

    // Entity shape type from last SceneState (used to apply robot material when building mesh)
    private Dictionary<int, string> entityShapeTypeMap = new Dictionary<int, string>();

    // Root GameObject for all Genesis-synced content; move this in Unity to move the whole synced scene
    private GameObject unisisSceneRoot;
    // Optional [x,y,z] from Python state JSON (validation scene.offset); visual only, same frame as physics poses
    private Vector3 _pythonVisualSceneOffset = Vector3.zero;
    private bool _pythonVisualSceneOffsetKnown;
    private Vector3 _configuredConnectionSceneOffset = Vector3.zero;
    private bool _configuredConnectionSceneOffsetKnown;
    private bool _connectionSceneOffsetOverridesPython;
    private bool _unisisSceneRootYamlPositionApplied;
    private Vector3 _appliedYamlSceneOffset;
    private Vector3 _configuredConnectionSceneRotation = Vector3.zero;
    private bool _configuredConnectionSceneRotationConfigured;
    private bool _unisisSceneRootYamlRotationApplied;
    private Vector3 _appliedYamlSceneRotation;
    private bool _pythonClickOpensGodView;

    /// <summary>Clicking this scene should behave like ESC (god view), not workstation focus.</summary>
    public bool ShouldClickOpenGodView => clickOpensGodView || _pythonClickOpensGodView;

    // Latest IK gizmos command (processed in main thread)
    private string latestIKGizmosCommand = null;

    // Removed: Camera related code - no longer create automatic cameras

    // Scene state data (must be marked as Serializable to use JsonUtility)
    [System.Serializable]
    public class ShapeParams
    {
        // Box
        public float[] size;  // [x, y, z] for Box
        
        // Sphere
        public float radius;
        
        // Cylinder
        public float height;
        
        // Plane
        // (uses size for plane)
        
        // Mesh
        public string file;
        public float scale;
        public float[] scale_vec;  // [x, y, z] scale vector
    }
    
    [System.Serializable]
    public class EntityState
    {
        public int idx;
        public string uid;
        public string name;
        public float[] position;  // [x, y, z]
        public float[] rotation; // [w, x, y, z] quaternion
        public string shape_type;  // "box", "sphere", "cylinder", "plane", "mesh", "robot", "unknown"
        public ShapeParams shape_params;
        public LinkState[] links;  // Robot link states
        public string[] tags;      // Optional tags from unisis (register_entity_tags)
        public float[] color;      // Optional RGBA color from backend visual
    }

    [System.Serializable]
    public class LinkState
    {
        public int idx;
        public int idx_local;
        public string name;
        public float[] position;
        public float[] rotation;
    }
    
    [System.Serializable]
    public class GeomMeshData
    {
        public int geom_idx;
        public float[] vertices;
        public int[] faces;
        public float[] normals;
        public float[] uvs;
        public float[] init_pos;
        public float[] init_quat;
        public float[] color;  // RGBA color [r, g, b, a], range [0, 1]
        public string texture_path;  // Texture image path (relative path, relative to project root)
    }
    
    [System.Serializable]
    public class LinkMeshData
    {
        public int link_idx;
        public int link_idx_local;
        public string link_name;
        public GeomMeshData[] geoms;
    }
    
    [System.Serializable]
    public class MeshDataMessage
    {
        public string type;
        public int entity_idx;
        public string entity_uid;
        public string entity_name;
        public LinkMeshData[] links;
    }
    
    [System.Serializable]
    public class MeshDataStartMessage
    {
        public string type; // "mesh_data_start"
        public int entity_idx;
        public string entity_uid;
        public string entity_name;
        public int total_links;
    }
    
    [System.Serializable]
    public class LinkMeshDataMessage
    {
        public string type; // "link_mesh_data"
        public int entity_idx;
        public int link_idx;
        public int link_idx_local;
        public string link_name;
        public GeomMeshData[] geoms;
        public bool is_last;
    }
    
    [System.Serializable]
    public class MeshDataEndMessage
    {
        public string type; // "mesh_data_end"
        public int entity_idx;
        public int total_links;
        public int total_geoms;
    }
    
    [System.Serializable]
    public class MeshDataFileMessage
    {
        public string type; // "mesh_data_file"
        public int entity_idx;
        public string entity_uid;
        public string entity_name;
        public string file_path;  // Absolute path (backup, local only)
        public string file_path_relative;  // Relative path
        public string project_root;  // Project root directory
        public string mesh_url;  // URL to download mesh JSON (server/client mode)
        public string content_hash;  // SHA-256 of exported links/geoms; invalidates Unity disk cache when changed
        public int total_links;
        public int total_geoms;
    }
    
    [System.Serializable]
    public class IKGizmosCommand
    {
        public string command_type; // "ik_gizmos"
        public bool enable;
        public InteractionUI.IKGizmoInfo[] end_effectors;
    }
    
    // Temporary cache for assembling batched mesh data
    private Dictionary<int, MeshDataMessage> pendingMeshData = new Dictionary<int, MeshDataMessage>();

    [System.Serializable]
    public class SceneState
    {
        public float timestamp;
        public int frame_id;
        public string presentation_stage;
        public string qc_result;
        public float presentation_progress;
        public EntityState[] entities; // JsonUtility requires array instead of List
        // Flat: from Python scene.offset (JsonUtility cannot parse nested visual_scene_origin reliably)
        public int scene_origin_active;
        public float scene_origin_x;
        public float scene_origin_y;
        public float scene_origin_z;
    }

    [System.Serializable]
    public class SceneOriginMessage
    {
        public string type;
        public int seq;
        public int active;
        public float x;
        public float y;
        public float z;
        public int click_god_view;
        public string cache_profile;
        public int sync_port;
    }

    private SceneState latestState = null;
    /// <summary>Raw JSON line for type scene_origin; applied on main thread (JsonUtility is not safe on the TCP thread).</summary>
    private string latestSceneOriginJson = null;
    private MeshDataMessage latestMeshData = null;
    private MeshDataFileMessage latestMeshFileData = null;
    // Queue for multiple mesh file messages (multi-robot: G1 + Go2 each send one)
    private System.Collections.Generic.Queue<MeshDataFileMessage> pendingMeshFileQueue = new System.Collections.Generic.Queue<MeshDataFileMessage>();
    // Queue of mesh data to apply; consumed over multiple frames to avoid main-thread stall
    private System.Collections.Generic.Queue<MeshDataMessage> pendingMeshDataToApply = new System.Collections.Generic.Queue<MeshDataMessage>();
    // Current spread job: we build one entity's meshes over several frames
    private MeshDataMessage currentMeshBuildMessage = null;
    private List<(int linkIdxLocal, LinkMeshData linkData, GeomMeshData geom)> currentMeshBuildTasks = null;
    private int currentMeshBuildTaskIndex = 0;
    private object stateLock = new object();

    /// <summary>HTTP origin for mesh + texture assets (e.g. http://127.0.0.1:8080).</summary>
    string _meshHttpBaseUrl;
    string _meshProjectRoot;
    /// <summary>In-memory texture cache keyed by backend relative path (see UnisisAssetDiskCache).</summary>
    readonly System.Collections.Generic.Dictionary<string, Texture2D> _httpTextureCache =
        new System.Collections.Generic.Dictionary<string, Texture2D>();
    
    // Joint information response (needs to be processed in main thread)
    private string latestJointInfoResponse = null;
    
    // Entity creation related messages
    [System.Serializable]
    public class EntityCreatedMessage
    {
        public string type;  // "entity_created"
        public int entity_idx;
        public string entity_type;  // "sphere", "box", "cylinder"
        public float size;
        public float[] position;  // [x, y, z]
    }
    
    [System.Serializable]
    public class CreateEntityLimitMessage
    {
        public string type;  // "create_entity_limit_reached"
        public string message;
    }
    
    [System.Serializable]
    public class CameraSensorEntry
    {
        public string kind;           // "entity_sensor" or "scene_camera"
        public string handle_id;
        public int entity_idx;        // -1 for scene_camera
        public string link_name;
        public int link_idx_local;    // -1 if N/A
        public float[] pos;
        public float[] lookat;
        /// <summary>Optional camera up in the same frame as pos/lookat (Genesis/link-local).</summary>
        public float[] up;
        /// <summary>
        /// Unity localEulerAngles (degrees) at save time. Preferred for Unity rebuild —
        /// LookRotation(pos/lookat/up) alone can lose roll when up is missing on the wire.
        /// </summary>
        public float[] unity_euler;
        public int[] res;
        public float fov;
        /// <summary>
        /// Optional PiP feeds: "rgb", "depth", "segment", "tactile".
        /// Null/empty → legacy default rgb+depth+segment (remote backends unchanged).
        /// </summary>
        public string[] outputs;
    }
    
    [System.Serializable]
    public class CameraSensorsMessage
    {
        public string type;   // "camera_sensors"
        public CameraSensorEntry[] sensors;
    }

    [System.Serializable]
    public class CameraFrameRequestMessage
    {
        public string type;       // "camera_frame_request"
        public string handle_id;  // sensor handle_id from Unisis
        public string request_id; // UUID from Python
        public string format;     // "rgb24"
    }

    [System.Serializable]
    public class CameraFrameResponseMessage
    {
        public string type;       // "camera_frame"
        public string handle_id;
        public string request_id;
        public int width;
        public int height;
        public int channels;
        public string format;     // "rgb24"
        public string data_b64;   // base64 of raw rgb bytes
        public string error;      // optional
    }

    // ---------- Tactile (kept for compatibility with JointVisualizer) ----------

    [System.Serializable]
    public class TactileSensorEntry
    {
        public string handle_id;
        public int entity_idx;
        public string link_name;
        public int link_idx_local;
        public float[] probe_positions; // flat [x,y,z,...] in Genesis/Unisis local frame
        public float[] normal;          // [x,y,z]
        public float max_magnitude;
        public float probe_radius;
        public float[] debug_sphere_color;  // [r,g,b,a] Genesis defaults
        public float[] debug_contact_color;
    }

    [System.Serializable]
    public class TactileSensorsMessage
    {
        public string type; // "tactile_sensors"
        public TactileSensorEntry[] sensors;
    }

    [System.Serializable]
    public class UiLogEntry
    {
        public string time;
        public string text;
        public string color;
    }

    [System.Serializable]
    public class UiLogMessage
    {
        public string type; // "ui_log"
        public UiLogEntry[] entries;
    }

    [System.Serializable]
    public class UiLogLineMessage
    {
        public string type; // "ui_log_line"
        public string time;
        public string text;
        public string color;
    }

    [System.Serializable]
    public class RobotTelemetrySchemaMessage
    {
        public string type; // "ui_robot_telemetry_schema"
        public string robot;
        public string end_effector;
        public string[] dimensions;
    }

    [System.Serializable]
    public class RobotTelemetrySampleMessage
    {
        public string type; // "ui_robot_telemetry"
        public string robot;
        public string[] dimensions;
        public float[] values;
    }

    [System.Serializable]
    public class TactileDataEntry
    {
        public string handle_id;
        public float[] displacement; // flat [dx,dy,dz,...]
    }

    [System.Serializable]
    class SceneStateTactilePayload
    {
        public TactileDataEntry[] tactile;
    }
    
    private EntityCreatedMessage latestEntityCreated = null;
    private CreateEntityLimitMessage latestCreateLimit = null;
    private CameraSensorsMessage latestCameraSensors = null;
    private CameraFrameRequestMessage latestCameraFrameRequest = null;
    // Keep last camera_sensors so we can re-apply after mesh load (links may not exist when message first arrives)
    private CameraSensorsMessage storedCameraSensorsForReapply = null;
    private TactileSensorsMessage latestTactileSensors = null;
    private TactileSensorsMessage storedTactileSensorsForReapply = null;
    private TactileDataEntry[] latestTactileData = null;
    private string storedTelemetryRobotForReapply = null;
    private string storedTelemetryEndEffectorForReapply = null;
    private string[] storedTelemetryDimensionsForReapply = null;

    /// <summary>
    /// Cache references to helper scripts that are controlled by InteractionControlMode.
    /// </summary>
    private void CacheInteractionHelpers()
    {
        // IMPORTANT: In multi-UnisisObject setups, avoid global FindObjectOfType which can bind
        // one Sync instance to helper components on a different prefab instance.
        if (cachedForceSender == null)
            cachedForceSender = GetComponentInChildren<ForceSender>(includeInactive: true);
        if (cachedJointVisualizer == null)
            cachedJointVisualizer = GetComponentInChildren<JointVisualizer>(includeInactive: true);
        if (cachedInteractionUI == null)
            cachedInteractionUI = GetComponentInChildren<InteractionUI>(includeInactive: true);

        // Capture initial enabled state once (so manual Inspector toggles are respected).
        if (forceSenderInitiallyEnabled == null && cachedForceSender != null)
            forceSenderInitiallyEnabled = cachedForceSender.enabled;
        if (jointVisualizerInitiallyEnabled == null && cachedJointVisualizer != null)
            jointVisualizerInitiallyEnabled = cachedJointVisualizer.enabled;
        if (interactionUiInitiallyEnabled == null && cachedInteractionUI != null)
            interactionUiInitiallyEnabled = cachedInteractionUI.enabled;
    }

    /// <summary>
    /// Empty SyncInstance / HDRP: auto-add ForceSender, InteractionUI, spring drag, JointVisualizer.
    /// </summary>
    public void EnsureRuntimeInteractionStack()
    {
        if (cachedInteractionUI == null)
            cachedInteractionUI = GetComponent<InteractionUI>();
        if (cachedInteractionUI == null)
            cachedInteractionUI = gameObject.AddComponent<InteractionUI>();
        cachedInteractionUI.genesisSync = this;
        interactionUiInitiallyEnabled = true;

        if (cachedForceSender == null)
            cachedForceSender = GetComponent<ForceSender>();
        if (cachedForceSender == null)
            cachedForceSender = gameObject.AddComponent<ForceSender>();
        cachedForceSender.BindSync(this);
        forceSenderInitiallyEnabled = true;

        MouseSpringDrag springDrag = GetComponent<MouseSpringDrag>();
        if (springDrag == null)
            springDrag = gameObject.AddComponent<MouseSpringDrag>();
        springDrag.genesisSync = this;
        springDrag.interactionUI = cachedInteractionUI;
        cachedInteractionUI.mouseSpringDrag = springDrag;

        if (cachedJointVisualizer == null)
            cachedJointVisualizer = GetComponent<JointVisualizer>();
        if (cachedJointVisualizer == null)
            cachedJointVisualizer = gameObject.AddComponent<JointVisualizer>();
        cachedJointVisualizer.genesisSync = this;
        jointVisualizerInitiallyEnabled = true;

        BindLocalHelperSyncReferences();
        ApplyInteractionControlMode(force: true);
    }

    public void SetInteractionControlMode(InteractionControlMode mode)
    {
        interactionControlMode = mode;
        ApplyInteractionControlMode(force: true);
    }

    public void SetInteractionSecondaryMode(InteractionUI.InteractionMode mode)
    {
        EnsureRuntimeInteractionStack();
        if (cachedInteractionUI != null)
            cachedInteractionUI.SetSecondaryMode(mode);
    }

    CameraSensorViewUi ResolveCameraSensorViewUi()
    {
        return CameraSensorViewUi.ResolveDisplayHost();
    }

    void ReapplyStoredCameraSensors(string logContext)
    {
        if (storedCameraSensorsForReapply == null)
            return;
        CameraSensorMarker.RebuildAll(this, storedCameraSensorsForReapply);
        CameraSensorViewUi.ReceiveCameraSensors(storedCameraSensorsForReapply, this);
        if (showDebugLog && (string.IsNullOrEmpty(logContext) || logContext.IndexOf("after mesh load", StringComparison.OrdinalIgnoreCase) < 0))
            Debug.Log($"[Sync] Re-applied camera sensors {logContext}");
    }

    void ReapplyStoredTactileSensors(string logContext)
    {
        if (storedTactileSensorsForReapply == null)
            return;
        TactileSensorViewUi.ReceiveTactileSensors(storedTactileSensorsForReapply, this);
        if (showDebugLog && (string.IsNullOrEmpty(logContext) || logContext.IndexOf("after mesh load", StringComparison.OrdinalIgnoreCase) < 0))
            Debug.Log($"[Sync] Re-applied tactile sensors {logContext}");
    }

    void StoreTelemetrySchema(string robot, string endEffector, string[] dimensions)
    {
        if (string.IsNullOrEmpty(robot) || dimensions == null || dimensions.Length == 0)
            return;
        storedTelemetryRobotForReapply = robot;
        storedTelemetryEndEffectorForReapply = endEffector ?? string.Empty;
        storedTelemetryDimensionsForReapply = new string[dimensions.Length];
        Array.Copy(dimensions, storedTelemetryDimensionsForReapply, dimensions.Length);
    }

    /// <summary>Re-push robot telemetry schema to the shared timeline UI (e.g. after scene click).</summary>
    public void RefreshRobotTelemetry()
    {
        if (storedTelemetryDimensionsForReapply == null || storedTelemetryDimensionsForReapply.Length == 0)
            return;
        UnisisRobotTimelineUi.ReceiveTelemetrySchema(
            this,
            storedTelemetryRobotForReapply,
            storedTelemetryEndEffectorForReapply,
            storedTelemetryDimensionsForReapply);
        if (showDebugLog)
            Debug.Log($"[Sync] Re-applied robot telemetry schema (scene selected) robot={storedTelemetryRobotForReapply}");
    }

    static void TryStoreTactileDataFromStateJson(string msg, ref TactileDataEntry[] target)
    {
        if (string.IsNullOrEmpty(msg) || !msg.Contains("\"tactile\""))
            return;
        SceneStateTactilePayload payload = JsonUtility.FromJson<SceneStateTactilePayload>(msg);
        if (payload != null && payload.tactile != null && payload.tactile.Length > 0)
            target = payload.tactile;
    }

    /// <summary>
    /// Enable helpers for the primary mode. ForceSender stays with Interaction
    /// (secondary ApplyForce gates clicks inside ForceSender).
    /// </summary>
    private void ApplyInteractionControlMode(bool force)
    {
        CacheInteractionHelpers();

        if (!force && interactionControlMode == lastAppliedInteractionControlMode)
        {
            return;
        }

        bool enableJoint = interactionControlMode == InteractionControlMode.Joint;
        bool enableInteraction = interactionControlMode == InteractionControlMode.Interaction;

        if (cachedForceSender != null)
        {
            if (forceSenderInitiallyEnabled != false)
                cachedForceSender.enabled = enableInteraction;
        }
        if (cachedJointVisualizer != null)
        {
            if (jointVisualizerInitiallyEnabled != false)
                cachedJointVisualizer.enabled = enableJoint;
        }
        if (cachedInteractionUI != null)
        {
            if (interactionUiInitiallyEnabled != false)
                cachedInteractionUI.enabled = enableInteraction;
        }

        MouseSpringDrag springDrag = GetComponent<MouseSpringDrag>();
        if (springDrag != null)
            springDrag.enabled = enableInteraction;

        lastAppliedInteractionControlMode = interactionControlMode;
    }

    void Start()
    {
        if (s_mainThreadId < 0)
            s_mainThreadId = System.Threading.Thread.CurrentThread.ManagedThreadId;
        try { _logTagCache = LogTag(); } catch { /* keep default */ }

        if (!managedByConnectionManager)
            SyncRuntimeConfig.TryApplyTo(this);

        if (!s_globalSyncStartupInitialized)
        {
            s_globalSyncStartupInitialized = true;
            EnsureElectronEventManager();
            if (disableExtraAudioListeners)
                DisableExtraAudioListenersGlobalOnce();
            Application.logMessageReceived += HandleUnityLog;
        }
        else if (disableExtraAudioListeners)
        {
            DisableExtraAudioListenersOnThisInstance();
        }

        if (managedByConnectionManager && UnisisConnectionLoadGate.IsInitialQueueActive)
            return;

        // Cache / auto-wire interaction helpers and apply initial interaction mode
        EnsureRuntimeInteractionStack();

        // Try Python first; offline manifest only if still disconnected after a short wait.
        offlineFallbackAttempted = false;
        offlineFallbackAfterTime = Time.realtimeSinceStartup + 2f;

        currentReconnectDelaySeconds = 0f;
        nextReconnectAttemptTime = Time.realtimeSinceStartup;
        if (!_deferManagerStartupConnect)
            ConnectToGenesis();
    }

    /// <summary>Held inactive by <see cref="UnisisConnectionManager"/> until this connection's queue turn.</summary>
    public void SetDeferManagerStartupConnect(bool defer)
    {
        _deferManagerStartupConnect = defer;
    }

    /// <summary>Manager activates this instance and starts TCP / offline fallback on the main thread without blocking render.</summary>
    public void BeginManagedLoadConnect()
    {
        if (!_deferManagerStartupConnect)
            return;

        _deferManagerStartupConnect = false;
        offlineFallbackAttempted = false;
        offlineFallbackAfterTime = Time.realtimeSinceStartup + 2f;
        currentReconnectDelaySeconds = 0f;
        nextReconnectAttemptTime = Time.realtimeSinceStartup;
        UnisisLoadQueueLog.Connect(gameObject.name, "BeginManagedLoadConnect → ConnectToGenesis");
        ConnectToGenesis();
    }

    /// <summary>Park after sequential load: disconnect and stay inactive until the full queue finishes.</summary>
    public void SuspendForLoadQueuePark()
    {
        autoReconnect = false;
        ReleaseParkedSceneVisuals();
        UnisisLoadQueueLog.Phase(gameObject.name,
            $"SuspendForLoadQueuePark disconnect meshQ={PendingMeshFileQueueCount}");
        Disconnect(waitForReceiveThread: false);
        ClearDefaultSyncOnPark(this);
        _deferManagerStartupConnect = true;
        offlineFallbackAttempted = false;
    }

    /// <summary>Re-enable TCP after <see cref="UnisisConnectionManager"/> finishes the initial load queue.</summary>
    public void ResumeAfterLoadQueueComplete()
    {
        autoReconnect = true;
        BeginManagedLoadConnect();
    }

    static void DisableExtraAudioListenersGlobalOnce()
    {
        try
        {
            AudioListener[] listeners = UnityEngine.Object.FindObjectsOfType<AudioListener>(true);
            if (listeners == null || listeners.Length == 0)
                return;
            s_globalKeptAudioListener = listeners[0];
            for (int i = 1; i < listeners.Length; i++)
                listeners[i].enabled = false;
        }
        catch { }
    }

    void DisableExtraAudioListenersOnThisInstance()
    {
        try
        {
            AudioListener[] listeners = GetComponentsInChildren<AudioListener>(true);
            for (int i = 0; i < listeners.Length; i++)
            {
                AudioListener l = listeners[i];
                if (l == null)
                    continue;
                if (s_globalKeptAudioListener == null)
                {
                    s_globalKeptAudioListener = l;
                    continue;
                }
                if (l != s_globalKeptAudioListener)
                    l.enabled = false;
            }
        }
        catch { }
    }

    /// <summary>
    /// Ensure ElectronEventManager exists in the scene. If not found, create a GameObject and attach the script.
    /// </summary>
    private void EnsureElectronEventManager()
    {
        // Check if ElectronEventManager already exists
        ElectronEventManager existingManager = FindObjectOfType<ElectronEventManager>();
        if (existingManager != null)
        {
            if (showDebugLog)
            {
                Debug.Log("[Sync] ElectronEventManager already exists in scene");
            }
            return;
        }

        // Create a new GameObject and attach ElectronEventManager
        GameObject eventManagerGO = new GameObject("ElectronEventManager");
        eventManagerGO.AddComponent<ElectronEventManager>();
        
        if (showDebugLog)
        {
            Debug.Log("[Sync] Created and attached ElectronEventManager to scene");
        }
    }

    void HandleUnityLog(string logString, string stackTrace, LogType type)
    {
        // logMessageReceived fires on the thread that logged; for background-thread logs Unity
        // replays them on the MAIN thread. Echoing every log over TCP here (blocking stream.Write,
        // once per Sync instance) can freeze the main thread for tens of seconds while loading,
        // since the log volume spikes. Never echo logs during the initial load queue.
        if (UnisisConnectionLoadGate.IsInitialQueueActive)
            return;

        // Send Unity logs to Electron main process via TCP
        if (IsConnected() && stream != null)
        {
            try
            {
                string level = "log";
                if (type == LogType.Error || type == LogType.Exception)
                    level = "error";
                else if (type == LogType.Warning)
                    level = "warn";
                else if (type == LogType.Log)
                    level = "info";

                // Format: LOG|level|timestamp|message
                string timestamp = System.DateTime.Now.ToString("HH:mm:ss");
                string logMessage = $"LOG|{level}|{timestamp}|{logString}";
                if (!string.IsNullOrEmpty(stackTrace) && type != LogType.Log)
                {
                    logMessage += $"\nStackTrace: {stackTrace}";
                }

                byte[] data = System.Text.Encoding.UTF8.GetBytes(logMessage + "\n");
                lock (streamLock)
                {
                    stream.Write(data, 0, data.Length);
                }
            }
            catch (System.Exception)
            {
                // Swallow: re-logging here would re-enter HandleUnityLog and amplify the stall.
            }
        }
    }

    /// <summary>Ack scene_origin so Python can stop resending; same newline-delimited JSON as other Unity→Python commands.</summary>
    void SendSceneOriginAck(int seq)
    {
        if (!IsConnected() || stream == null)
            return;
        try
        {
            string line = "{\"type\":\"scene_origin_ack\",\"seq\":" + seq.ToString() + "}\n";
            byte[] data = System.Text.Encoding.UTF8.GetBytes(line);
            lock (streamLock)
            {
                stream.Write(data, 0, data.Length);
            }
        }
        catch (System.Exception e)
        {
            if (showDebugLog)
                Debug.LogWarning($"{LogTag()} scene_origin_ack send failed: {e.Message}");
        }
    }

    void Update()
    {
        // FPS/traffic must sample every frame — including load-gate early returns.
        if (showFPS)
        {
            float dt = Time.unscaledDeltaTime;
            float instantFps = dt > 0.0001f ? (1f / dt) : 0f;
            fpsAccum = Mathf.Lerp(fpsAccum, instantFps, 0.15f);
            float tFps = Time.realtimeSinceStartup;
            if (lastTrafficUpdateTime < 0) lastTrafficUpdateTime = tFps;
            if (tFps - lastTrafficUpdateTime >= 1f)
            {
                long b = System.Threading.Interlocked.Exchange(ref bytesReceivedThisSecond, 0);
                displayMbPerSecond = (float)(b / (1024.0 * 1024.0));
                lastTrafficUpdateTime = tFps;
            }
        }

        if (managedByConnectionManager && UnisisConnectionLoadGate.IsInitialQueueActive)
        {
            if (!UnisisConnectionLoadGate.MayRunHeavyAssetWork(this))
                return;
            RunManagedLoadQueueUpdate(Time.realtimeSinceStartup);
            return;
        }

        TickDeferredSceneSync();
        TickAsyncConnect();

        // Detect interaction mode changes from Inspector / runtime and apply script enabling
        if (interactionControlMode != lastAppliedInteractionControlMode)
        {
            ApplyInteractionControlMode(force: false);
        }

        // Auto-reconnect loop (Unity can stay open; backend can be restarted independently).
        if (autoReconnect && !shouldStop)
        {
            bool connectedNow = IsConnected();
            if (!connectedNow)
            {
                if (networkCleanupRequested)
                {
                    networkCleanupRequested = false;
                    CleanupNetworkResources();
                    if (!keepSceneOnDisconnect)
                    {
                        try
                        {
                            GameObject root = GetOrCreateUnisisSceneRoot();
                            if (root != null) Destroy(root);
                            unisisSceneRoot = null;
                            _unisisSceneRootYamlPositionApplied = false;
                            _unisisSceneRootYamlRotationApplied = false;
                            _pythonVisualSceneOffsetKnown = false;
                            _appliedYamlSceneOffset = Vector3.zero;
                            _appliedYamlSceneRotation = Vector3.zero;
                        }
                        catch { }
                    }
                    if (!string.IsNullOrEmpty(lastDisconnectReason))
                    {
                        // Expected when Python exits / remote closes — do not Error-spam Console.
                        if (showDebugLog)
                            Debug.Log($"{LogTag()} Disconnected: {lastDisconnectReason}");
                    }
                    TryExportClientSceneCacheIfReady();
                    ScheduleReconnect(lastDisconnectReason ?? "disconnected");
                }

                if (!offlineSceneActive &&
                    !isConnecting &&
                    Time.realtimeSinceStartup >= nextReconnectAttemptTime)
                {
                    ConnectToGenesis();
                }
            }
            else
            {
                // Reset backoff once connected.
                currentReconnectDelaySeconds = 0f;
                lastDisconnectReason = null;
            }
        }

        if (!offlineSceneActive && !offlineFallbackAttempted && !IsConnected() &&
            Time.realtimeSinceStartup >= offlineFallbackAfterTime)
        {
            offlineFallbackAttempted = true;
            if (IsBackgroundSceneConnection())
                TryLoadOfflineSceneCache();
        }

        // Apply scene.offset once Python YAML is known (connections.yaml is fallback only).
        if (NeedsYamlTransformApply())
        {
            GetOrCreateUnisisSceneRoot();
            ApplyYamlSceneTransformOnRoot();
        }

        TickMeshLoadRetries();
        TickPendingMeshJsonReads();
        if (!UnisisConnectionLoadGate.IsInitialQueueActive)
        {
            FlushQueuedRobotPreviewUiRefresh();
            if (this == DefaultSync || DefaultSync == null)
                UnisisScreenPick.EnsureMeshCollidersForPicking();
        }

        bool allowHeavyAssetWork = UnisisConnectionLoadGate.MayRunHeavyAssetWork(this);

        MeshDataFileMessage meshFileMsg = null;
        MeshDataMessage meshDataToEnqueue = null;
        SceneState sceneStateToApply = null;
        CreateEntityLimitMessage createLimitMsg = null;
        EntityCreatedMessage entityCreatedMsg = null;

        // Hold stateLock only to dequeue — never parse mesh JSON / build meshes while locked.
        lock (stateLock)
        {
            ProcessPendingSceneOriginLocked();

            if (allowHeavyAssetWork)
                TryTakeNextMeshFileMessage(out meshFileMsg);

            if (allowHeavyAssetWork && latestMeshData != null)
            {
                meshDataToEnqueue = latestMeshData;
                latestMeshData = null;
            }

            if (latestCreateLimit != null)
            {
                createLimitMsg = latestCreateLimit;
                latestCreateLimit = null;
            }

            if (latestEntityCreated != null)
            {
                entityCreatedMsg = latestEntityCreated;
                latestEntityCreated = null;
            }

            if (latestState != null)
            {
                if (UnisisConnectionLoadGate.MayProcessSceneState(this))
                    sceneStateToApply = latestState;
                else
                    _sceneStateDeferred = true;
                latestState = null;
            }
        }

        if (meshFileMsg != null)
            ProcessMeshDataFromFile(meshFileMsg);

        if (meshDataToEnqueue != null)
        {
            lock (stateLock)
                pendingMeshDataToApply.Enqueue(meshDataToEnqueue);
        }

        if (allowHeavyAssetWork)
            ProcessMeshBuildQueueWithLoadBudget();

        if (offlineSceneActive)
            return;

        if (createLimitMsg != null)
            Debug.LogWarning($"[Sync] {createLimitMsg.message}");

        if (entityCreatedMsg != null && showDebugLog)
        {
            Debug.Log(
                $"[Sync] Entity created: entity_idx={entityCreatedMsg.entity_idx}, " +
                $"type={entityCreatedMsg.entity_type}, size={entityCreatedMsg.size}");
        }

        if (sceneStateToApply != null)
            UpdateGameObjects(sceneStateToApply);

        if (allowHeavyAssetWork)
            TickClientSceneCacheExport();

        // Process joint information response (in main thread)
        string jointInfoResponse = null;
        lock (stateLock)
        {
            if (latestJointInfoResponse != null)
            {
                jointInfoResponse = latestJointInfoResponse;
                latestJointInfoResponse = null;
            }
        }
            
        if (jointInfoResponse != null)
        {
            // Process joint information response in main thread
            JointVisualizer jointVisualizer = cachedJointVisualizer != null
                ? cachedJointVisualizer
                : GetComponentInChildren<JointVisualizer>(includeInactive: true);
            if (jointVisualizer != null)
            {
                jointVisualizer.OnJointInfoReceived(jointInfoResponse);
            }
            else
            {
                if (showDebugLog)
                {
                    Debug.LogWarning("[Sync] JointVisualizer component not found, unable to process joint information response");
                }
            }
        }

        // Process IK gizmos command
        string ikGizmosCommand = null;
        lock (stateLock)
        {
            if (latestIKGizmosCommand != null)
            {
                ikGizmosCommand = latestIKGizmosCommand;
                latestIKGizmosCommand = null;
            }
        }

        if (ikGizmosCommand != null)
        {
            // Process IK gizmos command in main thread
            ProcessIKGizmosCommand(ikGizmosCommand);
        }
        
        // Process camera sensors (built-in cameras from Unisis → left-side views)
        CameraSensorsMessage cameraSensorsMsg = null;
        lock (stateLock)
        {
            if (allowHeavyAssetWork && latestCameraSensors != null)
            {
                cameraSensorsMsg = latestCameraSensors;
                latestCameraSensors = null;
            }
        }
        if (cameraSensorsMsg != null)
        {
            storedCameraSensorsForReapply = cameraSensorsMsg; // re-apply after mesh load so link GameObjects exist
            CameraSensorMarker.RebuildAll(this, cameraSensorsMsg);
            CameraSensorViewUi.ReceiveCameraSensors(cameraSensorsMsg, this);
            if (CameraSensorViewUi.ResolveDisplayHost() == null && showDebugLog)
                Debug.LogWarning("[Sync] No CameraSensorViewUi with View Slots bound on Canvas");
        }

        // Process tactile sensors (probe layout metadata → bindable UI slots)
        TactileSensorsMessage tactileSensorsMsg = null;
        lock (stateLock)
        {
            if (UnisisConnectionLoadGate.MayProcessSceneState(this) && latestTactileSensors != null)
            {
                tactileSensorsMsg = latestTactileSensors;
                latestTactileSensors = null;
            }
        }
        if (tactileSensorsMsg != null)
        {
            storedTactileSensorsForReapply = tactileSensorsMsg;
            TactileSensorViewUi.ReceiveTactileSensors(tactileSensorsMsg, this);
            if (TactileSensorViewUi.ResolveDisplayHost() == null && showDebugLog)
                Debug.LogWarning("[Sync] No TactileSensorViewUi with View Slots bound on Canvas");
        }

        TactileDataEntry[] tactileDataMsg = null;
        lock (stateLock)
        {
            if (UnisisConnectionLoadGate.MayProcessSceneState(this) && latestTactileData != null)
            {
                tactileDataMsg = latestTactileData;
                latestTactileData = null;
            }
        }
        if (tactileDataMsg != null)
        {
            TactileSensorViewUi.ReceiveTactileData(tactileDataMsg, this);
        }

        // Process on-demand camera frame requests (Python asks for Unity-rendered frame)
        CameraFrameRequestMessage frameReq = null;
        lock (stateLock)
        {
            if (latestCameraFrameRequest != null)
            {
                frameReq = latestCameraFrameRequest;
                latestCameraFrameRequest = null;
            }
        }
        if (frameReq != null)
        {
            CaptureAndSendCameraFrame(frameReq);
        }

        if (!UnisisConnectionLoadGate.IsInitialQueueActive)
            PiPFullscreenManager.EnforceRuntimeState();
    }

    void RunManagedLoadQueueUpdate(float loadQueueFrameStart)
    {
        TickAsyncConnect();

        if (!offlineSceneActive && !offlineFallbackAttempted && !IsConnected() &&
            Time.realtimeSinceStartup >= offlineFallbackAfterTime)
        {
            offlineFallbackAttempted = true;
            UnisisLoadQueueLog.Connect(name, "TCP timeout → TryLoadOfflineSceneCache");
            if (IsBackgroundSceneConnection())
                TryLoadOfflineSceneCache();
        }

        if (NeedsYamlTransformApply())
        {
            GetOrCreateUnisisSceneRoot();
            ApplyYamlSceneTransformOnRoot();
        }

        TickMeshLoadRetries();
        TickPendingMeshJsonReads();

        bool allowHeavyAssetWork = UnisisConnectionLoadGate.MayRunHeavyAssetWork(this);

        MeshDataMessage meshDataToEnqueue = null;
        SceneState sceneStateToApply = null;
        List<MeshDataFileMessage> meshFilesThisFrame = null;

        lock (stateLock)
        {
            ProcessPendingSceneOriginLocked();

            if (allowHeavyAssetWork)
            {
                int meshBudget = UnisisConnectionLoadGate.IsInitialQueueActive ? 128 : 1;
                for (int m = 0; m < meshBudget && TryTakeNextMeshFileMessage(out MeshDataFileMessage meshFileMsg); m++)
                {
                    meshFilesThisFrame ??= new List<MeshDataFileMessage>();
                    meshFilesThisFrame.Add(meshFileMsg);
                }
            }

            if (allowHeavyAssetWork && latestMeshData != null)
            {
                meshDataToEnqueue = latestMeshData;
                latestMeshData = null;
            }

            if (latestState != null)
            {
                if (UnisisConnectionLoadGate.MayProcessSceneState(this))
                    sceneStateToApply = latestState;
                else
                    _sceneStateDeferred = true;
                latestState = null;
            }
        }

        if (meshFilesThisFrame != null)
        {
            for (int m = 0; m < meshFilesThisFrame.Count; m++)
            {
                MeshDataFileMessage meshFileMsg = meshFilesThisFrame[m];
                UnisisLoadQueueLog.Mesh(name,
                    $"dequeue ProcessMesh entity={meshFileMsg.entity_idx} queueLeft={PendingMeshFileQueueCount}");
                ProcessMeshDataFromFile(meshFileMsg);
            }
        }

        if (meshDataToEnqueue != null)
        {
            lock (stateLock)
                pendingMeshDataToApply.Enqueue(meshDataToEnqueue);
        }

        if (allowHeavyAssetWork)
            ProcessMeshBuildQueueWithLoadBudget();

        if (!offlineSceneActive && sceneStateToApply != null)
            UpdateGameObjects(sceneStateToApply);

        float frameMs = (Time.realtimeSinceStartup - loadQueueFrameStart) * 1000f;
        if (frameMs >= 80f)
        {
            Debug.LogWarning(
                $"[LoadQueue] heavy frame {frameMs:F0}ms sync={name} " +
                $"meshFiles={pendingMeshFileQueue.Count} meshPending={pendingMeshDataToApply.Count} " +
                $"jsonReads={_asyncMeshJsonReadsInFlight} " +
                $"buildJob={(currentMeshBuildMessage != null ? currentMeshBuildMessage.entity_idx.ToString() : "none")}");
        }
    }

    public string GetActiveHost()
    {
        return connectionMode == ConnectionMode.Local ? localHost : remoteHost;
    }

    /// <summary>TCP peer used for mesh URL fallback when Python sends 0.0.0.0.</summary>
    string GetSyncSignalHost()
    {
        if (!string.IsNullOrWhiteSpace(connectedHost))
            return connectedHost;
        return GetActiveHost();
    }

    /// <summary>
    /// Apply a connection profile before <see cref="Start"/> connects (called by <see cref="UnisisConnectionManager"/>).
    /// Only connection / presentation fields from the entry are written — prefab Inspector host/port are ignored when
    /// the manager spawns a fresh <see cref="Sync"/> via <c>AddComponent</c>.
    /// </summary>
    public void ConfigureFromConnectionEntry(UnisisConnectionEntry entry, bool managedInstance)
    {
        if (entry == null)
            return;

        managedByConnectionManager = managedInstance;
        ConnectionRegion = entry.region;
        connectionMode = ConnectionMode.Local;
        localHost = string.IsNullOrWhiteSpace(entry.host) ? "127.0.0.1" : entry.host.Trim();
        localPort = entry.port;
        remoteHost = localHost;
        remotePort = entry.port;
        runtimeConfigKey = string.IsNullOrWhiteSpace(entry.label) ? "" : entry.label.Trim();

        enableObservationViewOnSelect = !UnisisConnectionSceneLabels.IsBackgroundConnection(entry);

        SetConfiguredVisualSceneOffset(entry.sceneOffset, entry.sceneOffsetConfigured);
        SetConfiguredVisualSceneRotation(entry.sceneRotationEuler, entry.sceneRotationConfigured);
        SetClientCacheProfile(entry.cacheProfile);
        ApplyFocusSettingsFromConnectionEntry(entry);
        ConfigureMirageRenderer(entry.mirrors);
        ConfigureSceneLabels(entry);
        BindLocalHelperSyncReferences();

        if (entry.sceneOffsetConfigured || entry.sceneRotationConfigured)
        {
            GetOrCreateUnisisSceneRoot();
            ApplyYamlSceneTransformOnRoot();
        }
    }

    /// <summary>Re-read focus camera fields from a connection entry (runtime Inspector tuning).</summary>
    public void ApplyFocusSettingsFromConnectionEntry(UnisisConnectionEntry entry)
    {
        if (entry == null)
            return;

        observationViewLocalPosition = entry.focusCameraLocalPosition;
        observationViewLocalRotation = Quaternion.Euler(entry.focusCameraLocalEuler);
        if (entry.HasFocusCameraOffset)
        {
            focusCameraWorldOffset = entry.focusCameraWorldOffset;
            focusLookAtWorldOffset = entry.focusLookAtWorldOffset;
            _useLegacyObservationPose = false;
        }
        else
        {
            _useLegacyObservationPose = true;
        }
    }

    void RefreshFocusSettingsFromConnectionManager()
    {
        if (!managedByConnectionManager)
            return;

        UnisisConnectionManager mgr = UnisisConnectionManager.Instance;
        if (mgr == null)
            return;

        UnisisConnectionEntry entry = mgr.FindEntryByPort(localPort);
        if (entry != null)
            ApplyFocusSettingsFromConnectionEntry(entry);
    }

    SyncMirageRenderer _mirageRenderer;
    UnisisConnectionSceneLabels _connectionSceneLabels;

    /// <summary>Parent map region key for this connection (connections.yaml region field). 0 = global.</summary>
    public int ConnectionRegion { get; private set; }

    /// <summary>
    /// Region key to return to on ESC for a focused root: a mirage mount uses its own mirror region
    /// (falling back to the connection region), the main scene uses the connection region.
    /// </summary>
    public int ResolveFocusRegion(Transform focusRoot)
    {
        if (focusRoot != null && _mirageRenderer != null &&
            _mirageRenderer.TryGetMountRegion(focusRoot, out int mirrorRegion) && mirrorRegion != 0)
            return mirrorRegion;
        return ConnectionRegion;
    }

    void ConfigureSceneLabels(UnisisConnectionEntry entry)
    {
        if (_connectionSceneLabels == null)
            _connectionSceneLabels = GetComponent<UnisisConnectionSceneLabels>();
        if (_connectionSceneLabels == null)
            _connectionSceneLabels = gameObject.AddComponent<UnisisConnectionSceneLabels>();
        _connectionSceneLabels.Configure(this, entry);
    }

    void ConfigureMirageRenderer(IReadOnlyList<UnisisSceneMirrorEntry> mirrors)
    {
        if (mirrors == null || mirrors.Count == 0)
        {
            if (_mirageRenderer != null)
                _mirageRenderer.Configure(null);
            return;
        }

        if (_mirageRenderer == null)
        {
            _mirageRenderer = GetComponent<SyncMirageRenderer>();
            if (_mirageRenderer == null)
                _mirageRenderer = gameObject.AddComponent<SyncMirageRenderer>();
            _mirageRenderer.Bind(this, showDebugLog);
        }

        _mirageRenderer.Configure(mirrors);
    }

    void MarkMirageDirty()
    {
        if (_mirageRenderer != null)
            _mirageRenderer.MarkDirty();
    }

    public void SetConfiguredVisualSceneRotation(Vector3 euler, bool configured = true)
    {
        _configuredConnectionSceneRotation = euler;
        _configuredConnectionSceneRotationConfigured = configured;
        if (configured
            && _unisisSceneRootYamlRotationApplied
            && _appliedYamlSceneRotation != euler)
        {
            _unisisSceneRootYamlRotationApplied = false;
        }
    }

    bool NeedsYamlTransformApply() => NeedsYamlOffsetApply() || NeedsYamlRotationApply();

    bool NeedsYamlRotationApply()
    {
        if (!_configuredConnectionSceneRotationConfigured)
            return false;
        return !_unisisSceneRootYamlRotationApplied || _appliedYamlSceneRotation != _configuredConnectionSceneRotation;
    }

    /// <summary>
    /// connections.yaml scene_offset — when <paramref name="overridesPythonYaml"/> is true,
    /// wins over Python scene.offset for this Sync instance.
    /// </summary>
    public void SetConfiguredVisualSceneOffset(Vector3 offset, bool overridesPythonYaml = false)
    {
        _configuredConnectionSceneOffset = offset;
        _configuredConnectionSceneOffsetKnown = true;
        _connectionSceneOffsetOverridesPython = overridesPythonYaml;
        if (overridesPythonYaml
            && _unisisSceneRootYamlPositionApplied
            && _appliedYamlSceneOffset != offset)
        {
            _unisisSceneRootYamlPositionApplied = false;
        }
    }

    bool HasEffectiveSceneOffset() =>
        (_configuredConnectionSceneOffsetKnown && _connectionSceneOffsetOverridesPython)
        || _pythonVisualSceneOffsetKnown;

    Vector3 ResolveEffectiveSceneOffset() =>
        (_configuredConnectionSceneOffsetKnown && _connectionSceneOffsetOverridesPython)
            ? _configuredConnectionSceneOffset
            : _pythonVisualSceneOffset;

    bool NeedsYamlOffsetApply()
    {
        if (!HasEffectiveSceneOffset())
            return false;
        Vector3 want = ResolveEffectiveSceneOffset();
        return !_unisisSceneRootYamlPositionApplied || _appliedYamlSceneOffset != want;
    }

    void NotePythonVisualSceneOffset(Vector3 offset)
    {
        _pythonVisualSceneOffset = offset;
        _pythonVisualSceneOffsetKnown = true;
        if (_connectionSceneOffsetOverridesPython)
            return;
        if (_unisisSceneRootYamlPositionApplied && _appliedYamlSceneOffset != offset)
            _unisisSceneRootYamlPositionApplied = false;
    }

    /// <summary>Wire helper scripts on this prefab instance to this Sync (avoid FindObjectOfType cross-talk).</summary>
    public void BindLocalHelperSyncReferences()
    {
        CacheInteractionHelpers();

        if (cachedInteractionUI != null)
            cachedInteractionUI.genesisSync = this;
        if (cachedJointVisualizer != null)
            cachedJointVisualizer.genesisSync = this;

        EntityCreator creator = GetComponentInChildren<EntityCreator>(true);
        if (creator != null)
            creator.genesisSync = this;

        if (cachedForceSender != null)
            cachedForceSender.BindSync(this);

        TransformGizmo gizmo = GetComponentInChildren<TransformGizmo>(true);
        if (gizmo != null)
            gizmo.BindSync(this);

        RobotScenePreviewUi preview = GetComponentInChildren<RobotScenePreviewUi>(true);
        if (preview != null)
        {
            preview.sync = this;
            preview.bindToDefaultSync = false;
        }

        MouseSpringDrag springDrag = GetComponentInChildren<MouseSpringDrag>(true);
        if (springDrag != null)
            springDrag.genesisSync = this;
    }

    public int GetActivePort()
    {
        return connectionMode == ConnectionMode.Local ? localPort : remotePort;
    }

    /// <summary>Another Sync already connected to the same host:port (one TCP client per Python port).</summary>
    Sync FindOtherConnectedSyncOnEndpoint(string host, int port)
    {
        UnisisConnectionManager manager = UnisisConnectionManager.Instance;
        if (manager != null)
        {
            Sync peer = manager.FindConnectedSyncOnEndpoint(this, host, port);
            if (peer != null)
                return peer;
        }

        Sync[] all = FindObjectsOfType<Sync>(true);
        for (int i = 0; i < all.Length; i++)
        {
            Sync s = all[i];
            if (s == null || s == this || !s.IsConnected())
                continue;
            if (s.GetActiveHost() == host && s.GetActivePort() == port)
                return s;
        }
        return null;
    }

    public void ConnectToGenesis(bool resetMeshDeliveryForResync = true)
    {
        if (_asyncConnectPending)
            return;

        string host = GetActiveHost();
        int port = GetActivePort();
        Sync peerOnSamePort = FindOtherConnectedSyncOnEndpoint(host, port);
        if (peerOnSamePort != null)
        {
            UnisisLoadQueueLog.Connect(gameObject.name,
                $"skip connect — peer {peerOnSamePort.gameObject.name} already on {host}:{port}");
            if (showDebugLog)
            {
                Debug.Log(
                    $"{LogTag()} Skipping TCP connect: {peerOnSamePort.gameObject.name} already connected to {host}:{port}.");
            }
            return;
        }

        lock (streamLock)
        {
            if (isConnected)
            {
                Debug.LogWarning($"{LogTag()} Already connected, disconnect first then reconnect");
                Disconnect();
            }
        }

        connectedHost = host;
        connectedPort = port;
        // Soft pose resync keeps meshDataReceived; full reconnect clears so Python mesh paths are accepted again.
        if (resetMeshDeliveryForResync)
        {
            ResetClientSceneCacheTracking();
            ResetMeshDeliveryStateForResync();
        }

        _asyncConnectHost = host;
        _asyncConnectPort = port;
        _asyncConnectClient = null;
        _asyncConnectError = null;
        _asyncConnectSucceeded = false;
        _asyncConnectDone = false;
        int generation = ++_asyncConnectGeneration;
        _asyncConnectPending = true;
        isConnecting = true;
        shouldStop = false;
        UnisisLoadQueueLog.Connect(gameObject.name,
            $"TCP connect start {host}:{port} resetMesh={resetMeshDeliveryForResync}");

        Thread connectThread = new Thread(() =>
        {
            TcpClient client = null;
            Exception error = null;
            bool succeeded = false;
            try
            {
                client = new TcpClient();
                client.Connect(host, port);
                succeeded = true;
            }
            catch (Exception ex)
            {
                error = ex;
            }

            if (generation != _asyncConnectGeneration)
            {
                try { client?.Close(); } catch { }
                return;
            }

            _asyncConnectClient = client;
            _asyncConnectError = error;
            _asyncConnectSucceeded = succeeded;
            _asyncConnectDone = true;
        })
        {
            IsBackground = true,
            Name = $"SyncConnect:{gameObject.name}:{port}",
        };
        connectThread.Start();
    }

    void TickAsyncConnect()
    {
        if (!_asyncConnectPending || !_asyncConnectDone)
            return;

        _asyncConnectPending = false;
        _asyncConnectDone = false;
        isConnecting = false;

        TcpClient newClient = _asyncConnectClient;
        Exception connectError = _asyncConnectError;
        bool succeeded = _asyncConnectSucceeded;
        _asyncConnectClient = null;
        _asyncConnectError = null;
        _asyncConnectSucceeded = false;

        if (!succeeded || newClient == null)
        {
            try { newClient?.Close(); } catch { }
            string message = connectError != null ? connectError.Message : "connect failed";
            string failMsg = $"{LogTag()} Connection failed: {message}";
            Debug.LogError(failMsg);
            // During sequential load, ConnectionManager emits the definitive red SKIP; avoid reconnect spam.
            if (!UnisisConnectionLoadGate.IsInitialQueueActive)
                UnisisLogScrollUi.AppendLocal(failMsg, "red");
            UnisisLoadQueueLog.Connect(gameObject.name, $"connect FAILED {connectedHost}:{connectedPort} — {message}");
            lock (streamLock)
            {
                isConnected = false;
            }
            CleanupNetworkResources();
            ScheduleReconnect($"connect failed: {message}");
            return;
        }

        try
        {
            // Bound any blocking Send so HandleUnityLog / command writes can never stall the
            // main thread indefinitely if Python stops draining a channel.
            try { newClient.SendTimeout = 1000; } catch { }
            NetworkStream newStream = newClient.GetStream();
            lock (streamLock)
            {
                tcpClient = newClient;
                stream = newStream;
                isConnected = true;
            }

            shouldStop = false;
            if (showDebugLog)
                Debug.Log($"{LogTag()} Connected (this instance owns Python TCP for port {_asyncConnectPort})");
            UnisisLoadQueueLog.Connect(gameObject.name,
                $"connect OK {connectedHost}:{connectedPort} → receive thread");
            RegisterAsDefaultSyncIfUnset();

            receiveThread = new Thread(ReceiveData);
            receiveThread.IsBackground = true;
            receiveThread.Start();
            currentReconnectDelaySeconds = 0f;
            nextReconnectAttemptTime = 0f;
        }
        catch (Exception e)
        {
            string finalizeMsg = $"{LogTag()} Connection finalize failed: {e.Message}";
            Debug.LogError(finalizeMsg);
            if (!UnisisConnectionLoadGate.IsInitialQueueActive)
                UnisisLogScrollUi.AppendLocal(finalizeMsg, "red");
            try { newClient.Close(); } catch { }
            lock (streamLock)
            {
                isConnected = false;
            }
            CleanupNetworkResources();
            ScheduleReconnect($"connect finalize failed: {e.Message}");
        }
    }

    public void Disconnect() => Disconnect(waitForReceiveThread: true);

    /// <summary>
    /// Soft recovery: drop TCP only (keep meshes). Prefer
    /// <see cref="UnisisConnectionManager.ResyncAllPoseStreams"/> which delays reconnect
    /// so the Python TCP server can observe the old socket death.
    /// </summary>
    public void DropPoseStreamForResync(string reason = "manual")
    {
        keepSceneOnDisconnect = true;
        autoReconnect = false;
        string msg = $"{LogTag()} Pose stream drop ({reason}) — keep meshes, wait for reconnect";
        Debug.Log(msg);
        UnisisLogScrollUi.AppendLocal(msg, "yellow");

        Disconnect(waitForReceiveThread: false);
        _deferManagerStartupConnect = false;
        shouldStop = false;
        isConnecting = false;
        currentReconnectDelaySeconds = 0f;
        nextReconnectAttemptTime = 0f;
        lastDisconnectReason = null;
        networkCleanupRequested = false;
    }

    /// <summary>Reconnect TCP without clearing mesh delivery state (after <see cref="DropPoseStreamForResync"/>).</summary>
    public void ReconnectPoseStreamKeepMeshes()
    {
        autoReconnect = true;
        shouldStop = false;
        isConnecting = false;
        currentReconnectDelaySeconds = 0f;
        nextReconnectAttemptTime = 0f;
        ConnectToGenesis(resetMeshDeliveryForResync: false);
    }

    /// <summary>Disconnect + reconnect in one call (prefer manager coroutine for soft R).</summary>
    public void RequestPoseStreamResync(string reason = "manual")
    {
        DropPoseStreamForResync(reason);
        ReconnectPoseStreamKeepMeshes();
    }

    public void Disconnect(bool waitForReceiveThread)
    {
        shouldStop = true;
        _asyncConnectGeneration++;
        _asyncConnectPending = false;
        _asyncConnectDone = false;
        isConnecting = false;
        if (_asyncConnectClient != null)
        {
            try { _asyncConnectClient.Close(); } catch { }
            _asyncConnectClient = null;
        }

        lock (streamLock)
        {
            isConnected = false;
            if (stream != null)
            {
                try { stream.Close(); } catch { }
                stream = null;
            }

            if (tcpClient != null)
            {
                try { tcpClient.Close(); } catch { }
                tcpClient = null;
            }
        }

        if (waitForReceiveThread && receiveThread != null && receiveThread.IsAlive)
        {
            try { receiveThread.Join(50); } catch { }
        }

        receiveThread = null;

        if (showDebugLog)
            Debug.Log($"{LogTag()} Disconnected");
    }

    void ReceiveData()
    {
        byte[] buffer = new byte[8 * 1024 * 1024]; // 8MB buffer, supports larger mesh data (link0 may exceed 3MB)
        StringBuilder messageBuilder = new StringBuilder();

        while (!shouldStop && isConnected)
        {
            try
            {
                NetworkStream s;
                lock (streamLock)
                {
                    s = stream;
                }
                if (s == null)
                {
                    Thread.Sleep(10);
                    continue;
                }

                // Use a read timeout so we can both:
                // - detect remote disconnect (Read returns 0)
                // - keep loop responsive (timeout throws, we continue)
                s.ReadTimeout = 500;

                int bytesRead = 0;
                try
                {
                    bytesRead = s.Read(buffer, 0, buffer.Length);
                }
                catch (IOException ioEx)
                {
                    if (IsTransientReadTimeout(ioEx))
                    {
                        Thread.Sleep(1);
                        continue;
                    }
                    throw;
                }
                catch (SocketException sockEx)
                {
                    if (IsTransientSocketRead(sockEx))
                    {
                        Thread.Sleep(1);
                        continue;
                    }
                    throw;
                }

                if (bytesRead <= 0)
                {
                    // EOF: remote closed
                    lock (streamLock)
                    {
                        isConnected = false;
                    }
                    networkCleanupRequested = true;
                    lastDisconnectReason = "remote closed";
                    break;
                }

                System.Threading.Interlocked.Add(ref bytesReceivedThisSecond, bytesRead);
                string data = Encoding.UTF8.GetString(buffer, 0, bytesRead);
                messageBuilder.Append(data);
                        
                        // Check if link0 data is included (for debugging large data reception issues)
                        if (data.Contains("\"link_idx_local\":0") || data.Contains("\"link_idx_local\": 0"))
                        {
                            Debug.LogWarning($"[Sync] ⚠⚠⚠ Link0 data found in receive buffer, current read={bytesRead} bytes, messageBuilder total length={messageBuilder.Length}");
                        }

                        // Process complete JSON messages (separated by newlines)
                        string allData = messageBuilder.ToString();
                        int lastNewlineIndex = allData.LastIndexOf('\n');

                        if (lastNewlineIndex >= 0)
                        {
                            // Process all complete messages (up to last newline)
                            string completeMessages = allData.Substring(0, lastNewlineIndex + 1);
                            string remaining = allData.Substring(lastNewlineIndex + 1);

                            // Check if link0 data exists but message is incomplete (for debugging)
                            if (completeMessages.Contains("\"link_idx_local\":0") || completeMessages.Contains("\"link_idx_local\": 0"))
                            {
                                // Check if JSON is complete (simple check: matching braces)
                                int openBraces = completeMessages.Split('{').Length - 1;
                                int closeBraces = completeMessages.Split('}').Length - 1;
                                if (openBraces != closeBraces)
                                {
                                    Debug.LogWarning($"[Sync] ⚠⚠⚠ Link0 message may be incomplete! openBraces={openBraces}, closeBraces={closeBraces}, message length={completeMessages.Length}");
                                }
                            }

                            // Clear and keep incomplete part
                            messageBuilder.Clear();
                            messageBuilder.Append(remaining);
                            
                            // Process all complete messages
                            string[] messages = completeMessages.Split(new char[] { '\n' }, StringSplitOptions.RemoveEmptyEntries);
                            
                            foreach (string msg in messages)
                            {
                                if (string.IsNullOrWhiteSpace(msg))
                                    continue;

                                try
                                {
                                    // Dedicated scene offset (YAML scene.offset): apply even if SceneState parsing misses fields.
                                    if (msg.Contains("\"type\":\"scene_origin\"") || msg.Contains("\"type\": \"scene_origin\""))
                                    {
                                        lock (stateLock)
                                        {
                                            latestSceneOriginJson = msg;
                                            if (TryParseSceneOriginMessage(msg, out Vector3 off))
                                            {
                                                NotePythonVisualSceneOffset(off);
                                            }
                                        }
                                        continue;
                                    }

                                    // Scene state must run before mesh heuristics: JSON may contain .../unity_mesh_data/... in paths.
                                    if (msg.Contains("\"frame_id\"") && msg.Contains("\"entities\""))
                                    {
                                        SceneState sceneStateEarly = JsonUtility.FromJson<SceneState>(msg);
                                        if (sceneStateEarly != null)
                                        {
                                            bool hasEnt = sceneStateEarly.entities != null && sceneStateEarly.entities.Length > 0;
                                            bool hasOrigin = sceneStateEarly.scene_origin_active != 0;
                                            if (hasEnt || hasOrigin)
                                            {
                                                TactileDataEntry[] tactileDataEarly = null;
                                                TryStoreTactileDataFromStateJson(msg, ref tactileDataEarly);
                                                _hasReceivedAnySceneState = true;
                                                CaptureSceneStateSnapshot(sceneStateEarly);
                                                lock (stateLock)
                                                {
                                                    latestState = sceneStateEarly;
                                                    if (tactileDataEarly != null)
                                                        latestTactileData = tactileDataEarly;
                                                }
                                                // Pose stream hits this every frame — LogTagSafe must not
                                                // touch Unity objects; Scene() itself is rate-limited.
                                                UnisisLoadQueueLog.Scene(
                                                    _logTagCache,
                                                    $"TCP SceneState frame={sceneStateEarly.frame_id} " +
                                                    $"entities={sceneStateEarly.entities?.Length ?? 0}");
                                            }
                                            else if (showDebugLog)
                                            {
                                                Debug.LogWarning($"[Sync] Frame {sceneStateEarly.frame_id} has no entity data (entities is null or length is 0)");
                                            }
                                        }
                                        continue;
                                    }

                                    bool isMeshDataRelated = msg.Contains("\"type\"") && msg.Contains("mesh_data");

                                    if (isMeshDataRelated)
                                    {
                                        // Check message type (optimization: reduce string operations)
                                        bool isStart = msg.Contains("mesh_data_start");
                                        bool isLink = msg.Contains("link_mesh_data");
                                        bool isEnd = msg.Contains("mesh_data_end");
                                        bool isFile = msg.Contains("mesh_data_file");
                                        
                                        if (isStart)
                                        {
                                            MeshDataStartMessage startMsg = JsonUtility.FromJson<MeshDataStartMessage>(msg);
                                            if (startMsg != null)
                                            {
                                                if (showDebugLog)
                                                {
                                                    Debug.Log($"[Sync] entity_idx={startMsg.entity_idx}, total_links={startMsg.total_links}");
                                                }
                                                // Initialize temporary mesh data
                                                pendingMeshData[startMsg.entity_idx] = new MeshDataMessage
                                                {
                                                    type = "mesh_data",
                                                    entity_idx = startMsg.entity_idx,
                                                    entity_uid = startMsg.entity_uid,
                                                    entity_name = startMsg.entity_name,
                                                    links = new LinkMeshData[startMsg.total_links]
                                                };
                                            }
                                        }
                                        else if (isLink)
                                        {
                                            // Check if it's link0 (check before deserialization to avoid large data deserialization failure)
                                            bool isLink0 = msg.Contains("\"link_idx_local\":0") || msg.Contains("\"link_idx_local\": 0");
                                            if (isLink0)
                                            {
                                                Debug.LogWarning($"[Sync] ⚠⚠⚠ Detected link0 message, message length={msg.Length} characters");
                                                
                                                // Check if JSON is complete (simple check: braces match)
                                                int openBraces = msg.Split('{').Length - 1;
                                                int closeBraces = msg.Split('}').Length - 1;
                                                if (openBraces != closeBraces)
                                                {
                                                    Debug.LogError($"[Sync] ⚠⚠⚠ Critical warning: link0 message JSON incomplete! openBraces={openBraces}, closeBraces={closeBraces}, message length={msg.Length}");
                                                    continue; // Skip incomplete JSON
                                                }
                                            }
                                            
                                            // For link_mesh_data, don't print detailed logs (data too large, severely affects performance)
                                            // Only print progress every 10 links or key nodes
                                            LinkMeshDataMessage linkMsg = null;
                                            try
                                            {
                                                linkMsg = JsonUtility.FromJson<LinkMeshDataMessage>(msg);
                                            }
                                            catch (Exception ex)
                                            {
                                                Debug.LogError($"[Sync] JSON deserialization failed: {ex.Message}");
                                                // Special check if it's link0
                                                if (isLink0)
                                                {
                                                    Debug.LogError($"[Sync] ⚠⚠⚠ Critical warning: link0 JSON deserialization failed! Message length={msg.Length}, error={ex.Message}");
                                                }
                                                continue;
                                            }
                                            
                                            if (linkMsg == null)
                                            {
                                                Debug.LogError($"[Sync] linkMsg is null, JSON deserialization failed");
                                                if (isLink0)
                                                {
                                                    Debug.LogError($"[Sync] ⚠⚠⚠ Critical warning: link0 linkMsg is null!");
                                                }
                                                continue;
                                            }
                                            if (linkMsg != null)
                                            {
                                                // If the corresponding entity is not in pendingMeshData, it might be a message order issue
                                                // Automatically create a temporary mesh data container (defensive programming)
                                                if (!pendingMeshData.ContainsKey(linkMsg.entity_idx))
                                                {
                                                    // If mesh_data_start has not been received yet, create a temporary container first
                                                    // Use a reasonable default number of links (will be updated later by mesh_data_start)
                                                    // Special note: if link0 arrives first, ensure the array is large enough
                                                    int estimatedLinks = Math.Max(linkMsg.link_idx_local + 1, 11); // At least 11 links (0-10)
                                                    pendingMeshData[linkMsg.entity_idx] = new MeshDataMessage
                                                    {
                                                        type = "mesh_data",
                                                        entity_idx = linkMsg.entity_idx,
                                                        entity_uid = "",
                                                        entity_name = $"Entity_{linkMsg.entity_idx}",
                                                        links = new LinkMeshData[estimatedLinks]
                                                    };
                                                    if (showDebugLog)
                                                    {
                                                        Debug.LogWarning($"[Sync] Received link_mesh_data but not mesh_data_start, automatically creating temporary container (entity_idx={linkMsg.entity_idx}, estimated links={estimatedLinks})");
                                                    }

                                                    // Special attention to link0
                                                    if (linkMsg.link_idx_local == 0)
                                                    {
                                                        Debug.LogWarning($"[Sync] ⚠⚠⚠ link0 arrived first, temporary container created, array size={estimatedLinks}");
                                                    }
                                                }
                                                
                                                var meshData = pendingMeshData[linkMsg.entity_idx];
                                                
                                                // If the link array size is insufficient, expand dynamically
                                                if (meshData.links == null || linkMsg.link_idx_local >= meshData.links.Length)
                                                {
                                                    // Ensure new size can accommodate current link_idx_local
                                                    int newSize = Math.Max(meshData.links != null ? meshData.links.Length * 2 : 11, linkMsg.link_idx_local + 1);
                                                    // Special attention to link0, ensure array is large enough
                                                    if (linkMsg.link_idx_local == 0)
                                                    {
                                                        newSize = Math.Max(newSize, 11); // At least 11 links
                                                        Debug.LogWarning($"[Sync] ⚠⚠⚠ link0 requires array expansion, new size={newSize}");
                                                    }
                                                    LinkMeshData[] newLinks = new LinkMeshData[newSize];
                                                    if (meshData.links != null)
                                                    {
                                                        Array.Copy(meshData.links, newLinks, meshData.links.Length);
                                                    }
                                                    meshData.links = newLinks;
                                                    if (showDebugLog)
                                                    {
                                                        Debug.LogWarning($"[Sync] Expanding link array size to {newSize}");
                                                    }
                                                }
                                                
                                                if (linkMsg.link_idx_local >= 0 && linkMsg.link_idx_local < meshData.links.Length)
                                                {
                                                    // Special attention to link0
                                                    if (linkMsg.link_idx_local == 0)
                                                    {
                                                        Debug.LogWarning($"[Sync] ⚠⚠⚠ Receiving link0 data: geoms==null={linkMsg.geoms == null}, geoms.Length={linkMsg.geoms?.Length ?? -1}, link_name={linkMsg.link_name}");
                                                    }
                                                    
                                                    if (linkMsg.geoms != null && linkMsg.geoms.Length > 0)
                                                    {
                                                        meshData.links[linkMsg.link_idx_local] = new LinkMeshData
                                                        {
                                                            link_idx = linkMsg.link_idx,
                                                            link_idx_local = linkMsg.link_idx_local,
                                                            link_name = linkMsg.link_name,
                                                            geoms = linkMsg.geoms
                                                        };
                                                        
                                                        // Special attention to link0
                                                        if (linkMsg.link_idx_local == 0)
                                                        {
                                                            Debug.LogWarning($"[Sync] ⚠⚠⚠ link0 data has been set to meshData.links[0], geoms count={linkMsg.geoms.Length}");
                                                        }
                                                        
                                                        // Only print progress every 5 links or the last link
                                                        if (linkMsg.is_last || linkMsg.link_idx_local % 5 == 0)
                                                        {
                                                            if (showDebugLog)
                                                            {
                                                                Debug.Log($"[Sync] Receive progress: link {linkMsg.link_idx_local + 1}/{meshData.links.Length} ({(linkMsg.link_idx_local + 1) * 100 / meshData.links.Length}%)");
                                                            }
                                                        }
                                                    }
                                                    else
                                                    {
                                                        // Special attention to link0
                                                        if (linkMsg.link_idx_local == 0)
                                                        {
                                                            Debug.LogError($"[Sync] ⚠⚠⚠ Critical warning: link0 geoms is empty! geoms==null={linkMsg.geoms == null}, geoms.Length={linkMsg.geoms?.Length ?? -1}");
                                                        }
                                                        else if (showDebugLog)
                                                        {
                                                            Debug.LogWarning($"[Sync] Link {linkMsg.link_idx_local} geoms is empty, skipping");
                                                        }
                                                    }
                                                }
                                                else if (showDebugLog)
                                                {
                                                    Debug.LogError($"[Sync] link_idx_local {linkMsg.link_idx_local} out of range (0-{meshData.links.Length - 1})");
                                                }
                                            }
                                        }
                                        else if (isEnd)
                                        {
                                            // Print summary information at the end
                                            MeshDataEndMessage endMsg = JsonUtility.FromJson<MeshDataEndMessage>(msg);
                                            if (endMsg != null && pendingMeshData.ContainsKey(endMsg.entity_idx))
                                            {
                                                var meshData = pendingMeshData[endMsg.entity_idx];
                                                
                                                // Verify data integrity (silent verification, only print when there are issues)
                                                int linksWithGeoms = 0;
                                                int nullLinks = 0;
                                                int totalVertices = 0;
                                                int totalFaces = 0;
                                                for (int i = 0; i < meshData.links.Length; i++)
                                                {
                                                    var link = meshData.links[i];
                                                    if (link == null)
                                                    {
                                                        nullLinks++;
                                                    }
                                                    else if (link.geoms != null && link.geoms.Length > 0)
                                                    {
                                                        linksWithGeoms++;
                                                        foreach (var geom in link.geoms)
                                                        {
                                                            if (geom != null)
                                                            {
                                                                if (geom.vertices != null) totalVertices += geom.vertices.Length / 3;
                                                                if (geom.faces != null) totalFaces += geom.faces.Length / 3;
                                                            }
                                                        }
                                                    }
                                                }
                                                
                                                if (showDebugLog)
                                                {
                                                    Debug.Log($"[Sync] ✓ Mesh data reception completed: {linksWithGeoms} links, {totalVertices} vertices, {totalFaces} faces");
                                                }
                                                
                                                // If there are null links, give warning
                                                if (nullLinks > 0 && showDebugLog)
                                                {
                                                    Debug.LogWarning($"[Sync] ⚠ {nullLinks} links are null");
                                                }
                                                
                                                // Set to latestMeshData
                                                lock (stateLock)
                                                {
                                                    latestMeshData = meshData;
                                                }
                                                
                                                // Clean up temporary data
                                                pendingMeshData.Remove(endMsg.entity_idx);
                                            }
                                        }
                                        else if (isFile)
                                        {
                                            // mesh_data_file: load mesh data from file
                                            MeshDataFileMessage fileMsg = JsonUtility.FromJson<MeshDataFileMessage>(msg);
                                            if (fileMsg != null)
                                            {
                                                if (showDebugLog)
                                                {
                                                    string src = !string.IsNullOrEmpty(fileMsg.mesh_url) ? fileMsg.mesh_url : fileMsg.file_path_relative;
                                                    Debug.Log($"[Sync] Received mesh_data_file message: entity_idx={fileMsg.entity_idx}, source={src}");
                                                }
                                                
                                                // Queue for main thread (multi-robot: do not overwrite)
                                                RegisterMeshAnnouncedEntity(fileMsg.entity_idx);
                                                lock (stateLock)
                                                {
                                                    EnqueueMeshFileMessage(fileMsg);
                                                    int depth = pendingMeshFileQueue.Count;
                                                    UnisisLoadQueueLog.Mesh(LogTagSafe(),
                                                        $"TCP mesh_file entity={fileMsg.entity_idx} queueDepth={depth} " +
                                                        $"src={(!string.IsNullOrEmpty(fileMsg.mesh_url) ? fileMsg.mesh_url : fileMsg.file_path_relative)}");
                                                }
                                            }
                                        }
                                        else
                                        {
                                            // Compatible with old format (send all data at once)
                                            Debug.Log($"{LogTagSafe()} Detected old format mesh data message! Length={msg.Length}");
                                            MeshDataMessage meshData = JsonUtility.FromJson<MeshDataMessage>(msg);
                                            if (meshData != null && meshData.links != null && meshData.links.Length > 0)
                                            {
                                                lock (stateLock)
                                                {
                                                    latestMeshData = meshData;
                                                }
                                                Debug.Log($"{LogTagSafe()} Mesh data set (old format)");
                                            }
                                        }
                                    }
                                    else if (msg.Contains("\"command_type\":\"joint_info_response\"") || msg.Contains("\"command_type\": \"joint_info_response\""))
                                    {
                                        // Handle joint info response (needs to be processed in main thread to avoid thread safety issues)
                                        if (showDebugLog)
                                        {
                                            Debug.Log($"{LogTagSafe()} Received joint info response");
                                        }
                                        
                                        // Store to latestJointInfoResponse, process in main thread's Update
                                        lock (stateLock)
                                        {
                                            latestJointInfoResponse = msg;
                                        }
                                    }
                                    else if (msg.Contains("\"command_type\":\"ik_gizmos\"") || msg.Contains("\"command_type\": \"ik_gizmos\""))
                                    {
                                        // Handle IK gizmos command (needs to be processed in main thread)
                                        if (showDebugLog)
                                        {
                                            Debug.Log($"[Sync] Received IK gizmos command");
                                        }

                                        // Store to latestIKGizmosCommand, process in main thread's Update
                                        lock (stateLock)
                                        {
                                            latestIKGizmosCommand = msg;
                                        }
                                    }
                                    else if (msg.Contains("\"type\":\"camera_sensors\"") || msg.Contains("\"type\": \"camera_sensors\""))
                                    {
                                        CameraSensorsMessage camMsg = JsonUtility.FromJson<CameraSensorsMessage>(msg);
                                        if (camMsg != null && camMsg.sensors != null)
                                        {
                                            lock (stateLock)
                                            {
                                                latestCameraSensors = camMsg;
                                            }
                                            if (showDebugLog)
                                                Debug.Log($"{LogTagSafe()} Received camera_sensors: {camMsg.sensors.Length} sensor(s)");
                                        }
                                    }
                                    else if (msg.Contains("\"type\":\"tactile_sensors\"") || msg.Contains("\"type\": \"tactile_sensors\""))
                                    {
                                        TactileSensorsMessage tactileMsg = JsonUtility.FromJson<TactileSensorsMessage>(msg);
                                        if (tactileMsg != null && tactileMsg.sensors != null)
                                        {
                                            lock (stateLock)
                                            {
                                                latestTactileSensors = tactileMsg;
                                            }
                                            if (showDebugLog)
                                                Debug.Log($"{LogTagSafe()} Received tactile_sensors: {tactileMsg.sensors.Length} sensor(s)");
                                        }
                                    }
                                    else if (msg.Contains("\"type\":\"camera_frame_request\"") || msg.Contains("\"type\": \"camera_frame_request\""))
                                    {
                                        CameraFrameRequestMessage req = JsonUtility.FromJson<CameraFrameRequestMessage>(msg);
                                        if (req != null && !string.IsNullOrEmpty(req.handle_id) && !string.IsNullOrEmpty(req.request_id))
                                        {
                                            lock (stateLock)
                                            {
                                                latestCameraFrameRequest = req;
                                            }
                                            if (showDebugLog)
                                                Debug.Log($"{LogTagSafe()} Received camera_frame_request: handle_id={req.handle_id}");
                                        }
                                    }
                                    else if (TryParseUiLogLineMessage(msg, out string logTime, out string logText, out string logColor))
                                    {
                                        UnisisLogScrollUi.EnqueueFromBackground(logTime, logText, logColor);
                                    }
                                    else if (TryParseRobotTelemetrySchema(msg, out string schemaRobot, out string schemaEe, out string[] schemaDims))
                                    {
                                        StoreTelemetrySchema(schemaRobot, schemaEe, schemaDims);
                                        UnisisRobotTimelineUi.ReceiveTelemetrySchema(this, schemaRobot, schemaEe, schemaDims);
                                        if (showDebugLog)
                                            Debug.Log($"[Sync] Received ui_robot_telemetry_schema robot={schemaRobot} dims={schemaDims.Length}");
                                    }
                                    else if (TryParseRobotTelemetrySample(msg, out string sampleRobot, out float[] sampleValues, out string[] sampleDims))
                                    {
                                        if (sampleDims != null && sampleDims.Length > 0)
                                        {
                                            StoreTelemetrySchema(sampleRobot, string.Empty, sampleDims);
                                            UnisisRobotTimelineUi.ReceiveTelemetrySchema(this, sampleRobot, string.Empty, sampleDims);
                                        }
                                        UnisisRobotTimelineUi.ReceiveTelemetrySample(this, sampleRobot, sampleValues, 0f);
                                    }
                                    else if (msg.Contains("\"type\":\"ui_log\"") || msg.Contains("\"type\": \"ui_log\""))
                                    {
                                        UiLogMessage logMsg = JsonUtility.FromJson<UiLogMessage>(msg);
                                        if (logMsg != null && logMsg.entries != null && logMsg.entries.Length > 0)
                                        {
                                            for (int li = 0; li < logMsg.entries.Length; li++)
                                            {
                                                UiLogEntry entry = logMsg.entries[li];
                                                if (entry != null && !string.IsNullOrEmpty(entry.text))
                                                    UnisisLogScrollUi.EnqueueFromBackground(entry.time, entry.text, entry.color);
                                            }
                                            if (showDebugLog)
                                                Debug.Log($"[Sync] Received ui_log: {logMsg.entries.Length} entry(ies)");
                                        }
                                    }
                                    else
                                    {
                                        // Check if it's entity creation related message
                                        bool isEntityCreated = msg.Contains("\"type\":\"entity_created\"") || msg.Contains("\"type\": \"entity_created\"");
                                        bool isCreateLimit = msg.Contains("\"type\":\"create_entity_limit_reached\"") || msg.Contains("\"type\": \"create_entity_limit_reached\"");
                                        
                                        if (isEntityCreated)
                                        {
                                            EntityCreatedMessage createdMsg = JsonUtility.FromJson<EntityCreatedMessage>(msg);
                                            if (createdMsg != null)
                                            {
                                                lock (stateLock)
                                                {
                                                    latestEntityCreated = createdMsg;
                                                }
                                                if (showDebugLog)
                                                {
                                                    Debug.Log($"[Sync] Received entity creation message: entity_idx={createdMsg.entity_idx}, type={createdMsg.entity_type}");
                                                }
                                            }
                                        }
                                        else if (isCreateLimit)
                                        {
                                            CreateEntityLimitMessage limitMsg = JsonUtility.FromJson<CreateEntityLimitMessage>(msg);
                                            if (limitMsg != null)
                                            {
                                                lock (stateLock)
                                                {
                                                    latestCreateLimit = limitMsg;
                                                }
                                            }
                                        }
                                        else
                                        {
                                            // Use Unity's built-in JsonUtility (no additional packages needed)
                                            SceneState state = JsonUtility.FromJson<SceneState>(msg);
                                            if (state != null)
                                            {
                                                bool hasEntities = state.entities != null && state.entities.Length > 0;
                                                bool hasVisualOffset = state.scene_origin_active != 0;
                                                if (hasEntities || hasVisualOffset)
                                                {
                                                    lock (stateLock)
                                                    {
                                                        latestState = state;
                                                    }

                                                }
                                                else
                                                {
                                                    if (showDebugLog)
                                                    {
                                                        Debug.LogWarning($"[Sync] Frame {state.frame_id} has no entity data (entities is null or length is 0)");
                                                    }
                                                }
                                            }
                                            else
                                            {
                                                if (showDebugLog)
                                                {
                                                    Debug.LogWarning("[Sync] JSON parsing returned null");
                                                }
                                            }
                                        }
                                    }
                                }
                                catch (Exception e)
                                {
                                    Debug.LogError($"[Sync] JSON parsing exception: {e.GetType().Name}: {e.Message}");
                                    Debug.LogError($"[Sync] Stack trace: {e.StackTrace}");
                                    
                                    if (msg.Contains("\"type\":\"mesh_data\""))
                                    {
                                        Debug.LogError("[Sync] ✗✗✗ Mesh data parsing failed!");
                                        Debug.LogError($"[Sync] Message length: {msg.Length} characters");
                                        Debug.LogError($"[Sync] Possibly data too large, Unity JsonUtility cannot handle it");
                                        
                                        int previewLen = Mathf.Min(500, msg.Length);
                                        Debug.LogError($"[Sync] Message start: {msg.Substring(0, previewLen)}");
                                        if (msg.Length > 1000)
                                        {
                                            Debug.LogError($"[Sync] Message end: {msg.Substring(msg.Length - previewLen)}");
                                        }
                                    }
                                    else
                                    {
                                        if (showDebugLog)
                                        {
                                            Debug.LogWarning($"[Sync] JSON parsing failed (skip): {e.Message}");
                                            if (msg.Length < 200)
                                            {
                                                Debug.LogWarning($"[Sync] Problem JSON: {msg}");
                                            }
                                        }
                                    }
                                }
                            }
                        }
            }
            catch (Exception e)
            {
                if (!shouldStop)
                {
                    Debug.LogError($"{LogTagSafe()} Receive data error: {DescribeException(e)}");
                    lock (streamLock)
                    {
                        isConnected = false;
                    }
                    networkCleanupRequested = true;
                    lastDisconnectReason = $"receive error: {DescribeException(e)}";
                }
                break;
            }
        }
    }

    static bool IsTransientReadTimeout(IOException ioEx)
    {
        if (ioEx == null)
            return false;
        if (ioEx.InnerException is SocketException se)
            return IsTransientSocketRead(se);
        string msg = ioEx.Message ?? string.Empty;
        return msg.IndexOf("timed out", StringComparison.OrdinalIgnoreCase) >= 0;
    }

    static bool IsTransientSocketRead(SocketException se)
    {
        if (se == null)
            return false;
        return se.SocketErrorCode == SocketError.TimedOut ||
               se.SocketErrorCode == SocketError.WouldBlock;
    }

    static string DescribeException(Exception e)
    {
        if (e == null)
            return "(null)";

        var sb = new StringBuilder(256);
        sb.Append(e.GetType().Name).Append(": ").Append(e.Message);
        if (e is SocketException se)
            sb.Append(" [SocketError=").Append(se.SocketErrorCode).Append(']');
        if (e.InnerException != null)
            sb.Append(" | inner ").Append(e.InnerException.GetType().Name).Append(": ").Append(e.InnerException.Message);
        sb.Append('\n').Append(e.StackTrace);
        return sb.ToString();
    }

    public string PresentationStage { get; private set; }
    public float PresentationProgress { get; private set; }
    public string PresentationQualityResult { get; private set; }
    void UpdateGameObjects(SceneState state)
    {
        PresentationStage=state.presentation_stage;
        PresentationQualityResult=state.qc_result;
        PresentationProgress=state.presentation_progress;
        CaptureSceneStateSnapshot(state);
        // YAML scene.offset: read once before/at root creation; never overwrite Position every frame.
        if (!_unisisSceneRootYamlPositionApplied && state.scene_origin_active != 0)
        {
            NotePythonVisualSceneOffset(new Vector3(
                state.scene_origin_x,
                state.scene_origin_y,
                state.scene_origin_z));
        }
        if (NeedsYamlTransformApply())
        {
            GetOrCreateUnisisSceneRoot();
            ApplyYamlSceneTransformOnRoot();
        }

        if (state.entities == null)
        {
            if (showDebugLog)
            {
                Debug.LogWarning("[Sync] UpdateGameObjects: entities is null");
            }
            GetOrCreateUnisisSceneRoot();
            return;
        }

        // Remember shape_type per entity so ProcessMeshData can use robot material when building mesh
        bool syncHasMaterialOverrides = UnisisMaterialOverrideStore.SessionHasEntries(this);
        RebuildMeshDependentEntitiesFromState(state);
        TryPrimeQueuedMeshesFromClientSceneCache();

        foreach (EntityState entityState in state.entities)
        {
            entityShapeTypeMap[entityState.idx] = entityState.shape_type ?? "unknown";
        }

        if (UnisisConnectionLoadGate.IsInitialQueueActive)
        {
            // Snapshot kept; poses applied after wake/mesh settle.
            _poseSyncDeferred = true;
            return;
        }
        
        foreach (EntityState entityState in state.entities)
        {
            GameObject go = GetOrCreateEntity(
                entityState.idx, 
                entityState.name,
                entityState.shape_type ?? "unknown",
                entityState.shape_params
            );

            if (go != null)
            {
                UnisisObject unisisObj = go.GetComponent<UnisisObject>();
                if (unisisObj == null) unisisObj = go.AddComponent<UnisisObject>();
                unisisObj.tags = entityState.tags != null && entityState.tags.Length > 0
                    ? entityState.tags
                    : new string[0];
                // When tags contain "hidden", hide the object (inactive via SetActive but still in scene)
                bool hasHidden = false;
                if (unisisObj.tags != null)
                {
                    for (int t = 0; t < unisisObj.tags.Length; t++)
                    {
                        if (string.Equals(unisisObj.tags[t], "hidden", System.StringComparison.OrdinalIgnoreCase))
                        {
                            hasHidden = true;
                            break;
                        }
                    }
                }
                go.SetActive(!hasHidden);
                // mesh_data builds per-geom materials (textures, tints). tagMaterialOverrides apply to ALL
                // child Renderers — if we run that after mesh sync, every tick of SceneState overwrites arm
                // meshes with one grey template (URP Base Map tint 128, etc.).
                // A streamed mesh already owns per-geom materials while its build is in progress.
                // Waiting for EndMeshBuildJob lets intervening SceneState messages repaint
                // completed geoms with the entity-wide color (e.g. all-white Franka).
                bool hasMeshHierarchy =
                    (meshDataReceived.ContainsKey(entityState.idx) && meshDataReceived[entityState.idx]) ||
                    (currentMeshBuildMessage != null && currentMeshBuildMessage.entity_idx == entityState.idx);
                bool hasMaterialOverride = syncHasMaterialOverrides &&
                    UnisisMaterialOverrideStore.EntityHasMaterialOverride(go, this);
                if (!hasMeshHierarchy && !hasMaterialOverride)
                    ApplyMaterialByTags(go, entityState.tags);
                // Apply synced primitive color when this entity is not already replaced by mesh_data hierarchy.
                if (!hasMeshHierarchy && !hasMaterialOverride && entityState.color != null && entityState.color.Length >= 3)
                {
                    ApplyEntityColor(go, entityState.color);
                }
            }

            if (go != null &&
                (entityState.position == null || entityState.position.Length < 3) &&
                showDebugLog)
            {
                Debug.LogWarning($"[Sync] Entity {entityState.idx} data invalid: go={go != null}, position={entityState.position?.Length}");
            }
        }

        if (UnisisConnectionLoadGate.MayApplyPoseUpdates(this))
            ApplyPosesFromSceneState(state);
        else
            // Mesh still building / gate closed — must resnap when ready or robots stay at identity.
            _poseSyncDeferred = true;

        if (!_hdrpPlanarFitSucceeded)
            TryEnsureHdrpPlanarReflections();
    }
    
    void ProcessMeshDataFromFile(MeshDataFileMessage fileMsg, bool isRetry = false)
    {
        if (!isRetry && showDebugLog)
            Debug.Log("[Sync] ========== ProcessMeshDataFromFile start ==========");

        if (fileMsg == null)
        {
            Debug.LogError("[Sync] Mesh file message is null!");
            return;
        }

        UnisisLoadQueueLog.Mesh(name,
            $"ProcessMesh START entity={fileMsg.entity_idx} retry={isRetry} " +
            $"src={(!string.IsNullOrEmpty(fileMsg.mesh_url) ? fileMsg.mesh_url : fileMsg.file_path_relative)}");

        if (!UnisisConnectionLoadGate.MayRunHeavyAssetWork(this))
        {
            lock (stateLock)
                EnqueueMeshFileMessage(fileMsg);
            return;
        }

        if (IsMeshBuildPending(fileMsg.entity_idx))
        {
            if (showDebugLog)
                Debug.Log($"{LogTag()} Mesh build pending for entity {fileMsg.entity_idx}, skip duplicate load");
            return;
        }

        TrackMeshFileMessage(fileMsg);

        if (!isRetry && IsMeshLoadInFlight(fileMsg.entity_idx))
        {
            if (showDebugLog)
                Debug.Log($"{LogTag()} Mesh load already in flight for entity {fileMsg.entity_idx}, skip duplicate");
            return;
        }

        if (!string.IsNullOrEmpty(fileMsg.project_root))
            _meshProjectRoot = fileMsg.project_root.Replace('\\', '/');

        if (meshDataReceived.TryGetValue(fileMsg.entity_idx, out bool alreadyLoaded) && alreadyLoaded)
        {
            string meshCacheKeyEarly = UnisisAssetDiskCache.NormalizeMeshCacheKey(
                fileMsg.file_path_relative, fileMsg.mesh_url);
            _entityMeshCacheKeys.TryGetValue(fileMsg.entity_idx, out string prevMeshCacheKey);
            _entityMeshContentHashes.TryGetValue(fileMsg.entity_idx, out string prevContentHash);
            bool cacheKeyUnchanged = !string.IsNullOrEmpty(prevMeshCacheKey) &&
                string.Equals(prevMeshCacheKey, meshCacheKeyEarly, StringComparison.Ordinal);
            bool contentHashUnchanged = !string.IsNullOrEmpty(fileMsg.content_hash) &&
                !string.IsNullOrEmpty(prevContentHash) &&
                string.Equals(prevContentHash, fileMsg.content_hash, StringComparison.Ordinal);
            if (cacheKeyUnchanged && contentHashUnchanged)
            {
                ReleasePendingMeshFileEntity(fileMsg.entity_idx);
                if (showDebugLog)
                    Debug.Log($"{LogTag()} Mesh already loaded for entity {fileMsg.entity_idx} (cache key + content hash unchanged), skip file");
                return;
            }
            if (showDebugLog)
                Debug.Log($"{LogTag()} Mesh changed for entity {fileMsg.entity_idx}, reloading (key={cacheKeyUnchanged}, hash={contentHashUnchanged})");
            PrepareEntityForMeshReload(fileMsg.entity_idx);
            ClearMeshBuildPending(fileMsg.entity_idx);
            meshDataReceived[fileMsg.entity_idx] = false;
            ClearHttpTextureCache();
            if (!string.IsNullOrEmpty(meshCacheKeyEarly))
                UnisisAssetDiskCache.TryDeleteMeshJson(meshCacheKeyEarly);
        }

        string meshCacheKey = UnisisAssetDiskCache.NormalizeMeshCacheKey(
            fileMsg.file_path_relative, fileMsg.mesh_url);
        RememberEntityMeshCacheKey(fileMsg.entity_idx, meshCacheKey);
        RememberEntityMeshContentHash(fileMsg.entity_idx, fileMsg.content_hash);

        EnsureMeshHttpBaseUrl(fileMsg.mesh_url);

        if (TryLoadMeshFromDiskOrLocal(fileMsg, meshCacheKey, isRetry ? "retry-local" : "local"))
            return;

        // HTTP download when local/cache is unavailable (typical for remote Unity).
        if (!string.IsNullOrEmpty(fileMsg.mesh_url))
        {
            if (!isRetry)
                Debug.Log($"[Sync] Loading mesh from URL: {fileMsg.mesh_url}");
            UnisisLoadQueueLog.Mesh(name,
                $"HTTP download START entity={fileMsg.entity_idx} url={fileMsg.mesh_url}");
            MarkMeshLoadInFlight(fileMsg.entity_idx, true);
            BeginMeshHttpDownload();
            MeshDataLoader.LoadFromUrl(this, fileMsg.mesh_url,
                onDone: meshData =>
                {
                    EndMeshHttpDownload();
                    MarkMeshLoadInFlight(fileMsg.entity_idx, false);
                    EnqueueLoadedMeshFile(meshData, fileMsg);
                },
                onError: err =>
                {
                    EndMeshHttpDownload();
                    MarkMeshLoadInFlight(fileMsg.entity_idx, false);
                    Debug.LogError($"[Sync] Mesh load from URL failed: {err}");
                    if (TryLoadMeshFromDiskOrLocal(fileMsg, meshCacheKey, "url-fallback-local"))
                        return;
                    ScheduleMeshLoadRetry(fileMsg.entity_idx, err);
                },
                fallbackHost: GetSyncSignalHost(),
                meshCacheKey: meshCacheKey,
                expectedContentHash: fileMsg.content_hash);
            return;
        }

        string errMsg = $"no mesh_url and no local mesh file (relative={fileMsg.file_path_relative})";
        if (UnisisConnectionLoadGate.IsInitialQueueActive && string.IsNullOrEmpty(fileMsg.mesh_url))
        {
            ReleasePendingMeshFileEntity(fileMsg.entity_idx);
            if (showDebugLog)
                Debug.Log($"{LogTag()} Mesh not cached locally yet entity={fileMsg.entity_idx}, waiting for TCP");
            return;
        }

        Debug.LogError($"[Sync] {errMsg}");
        ScheduleMeshLoadRetry(fileMsg.entity_idx, errMsg);
    }

    static void ApplyMeshFileEntityIdentity(MeshDataMessage meshData, MeshDataFileMessage fileMsg)
    {
        if (meshData == null || fileMsg == null)
            return;
        meshData.entity_idx = fileMsg.entity_idx;
        if (!string.IsNullOrEmpty(fileMsg.entity_uid))
            meshData.entity_uid = fileMsg.entity_uid;
        if (!string.IsNullOrEmpty(fileMsg.entity_name))
            meshData.entity_name = fileMsg.entity_name;
    }

    /// <summary>
    /// Process the mesh build queue: either continue the current job (up to maxGeomsPerFrame geoms per frame)
    /// or start the next queued MeshDataMessage. Keeps main thread responsive when loading many meshes.
    /// </summary>
    void ProcessMeshBuildQueue()
    {
        if (UnisisConnectionLoadGate.IsInitialQueueActive)
            return;

        if (AdvanceMeshBuildStaging())
            return;

        int budget = ResolveMeshGeomBudgetPerFrame();
        if (currentMeshBuildMessage != null && currentMeshBuildTasks != null)
        {
            GameObject entityRoot = null;
            int entityIdx = currentMeshBuildMessage.entity_idx;
            if (entityMap.ContainsKey(entityIdx))
                entityRoot = entityMap[entityIdx];
            while (currentMeshBuildTaskIndex < currentMeshBuildTasks.Count && budget > 0)
            {
                var (linkIdxLocal, linkData, geomData) = currentMeshBuildTasks[currentMeshBuildTaskIndex];
                if (!linkMap.TryGetValue(entityIdx, out var linkDict) || !linkDict.TryGetValue(linkIdxLocal, out GameObject linkGo))
                {
                    currentMeshBuildTaskIndex++;
                    budget--;
                    continue;
                }
                if (entityRoot == null)
                    entityRoot = linkGo.transform.parent != null ? linkGo.transform.parent.gameObject : null;
                bool ok = CreateOneGeomFromData(entityIdx, entityRoot, linkGo, linkData, geomData);
                if (ok) budget--;
                currentMeshBuildTaskIndex++;
            }
            if (currentMeshBuildTaskIndex >= currentMeshBuildTasks.Count)
            {
                EndMeshBuildJob(currentMeshBuildMessage);
                currentMeshBuildMessage = null;
                currentMeshBuildTasks = null;
                currentMeshBuildTaskIndex = 0;
            }
            return;
        }
        if (pendingMeshDataToApply.Count == 0)
            return;
        MeshDataMessage next = pendingMeshDataToApply.Dequeue();
        if (UnisisConnectionLoadGate.IsInitialQueueActive)
        {
            StartMeshBuildStaging(next);
            return;
        }

        BeginMeshBuildJob(next);
        currentMeshBuildMessage = next;
        currentMeshBuildTaskIndex = 0;
        if (currentMeshBuildTasks == null || currentMeshBuildTasks.Count == 0)
        {
            EndMeshBuildJob(currentMeshBuildMessage);
            currentMeshBuildMessage = null;
            currentMeshBuildTasks = null;
            currentMeshBuildTaskIndex = 0;
            return;
        }
        ProcessMeshBuildQueue();
    }

    /// <summary>
    /// Start a mesh build job: create entity root, clear children, create link GameObjects, build task list.
    /// </summary>
    void BeginMeshBuildJob(MeshDataMessage meshData)
    {
        if (meshData == null || meshData.links == null || meshData.links.Length == 0)
        {
            currentMeshBuildTasks = new List<(int, LinkMeshData, GeomMeshData)>();
            return;
        }
        int entityIdx = meshData.entity_idx;
        GameObject entityRoot = GetOrCreateEntityRoot(entityIdx, meshData.entity_name);
        if (linkMap.ContainsKey(entityIdx))
            linkMap[entityIdx].Clear();
        else
            linkMap[entityIdx] = new Dictionary<int, GameObject>();
        for (int i = entityRoot.transform.childCount - 1; i >= 0; i--)
            Destroy(entityRoot.transform.GetChild(i).gameObject);
        currentMeshBuildTasks = new List<(int, LinkMeshData, GeomMeshData)>();
        for (int linkIdx = 0; linkIdx < meshData.links.Length; linkIdx++)
        {
            LinkMeshData linkData = meshData.links[linkIdx];
            if (linkData == null) continue;
            bool hasNoGeoms = linkData.geoms == null || linkData.geoms.Length == 0;
            GameObject linkGo = new GameObject($"Link_{linkData.link_idx_local}_{linkData.link_name}");
            SetLayerRecursively(linkGo, gameObject.layer);
            linkGo.transform.SetParent(entityRoot.transform, false);
            linkGo.transform.localPosition = Vector3.zero;
            linkGo.transform.localRotation = Quaternion.identity;
            linkGo.SetActive(true);
            linkMap[entityIdx][linkData.link_idx_local] = linkGo;
            if (hasNoGeoms) continue;
            foreach (GeomMeshData geomData in linkData.geoms)
            {
                if (geomData.vertices == null || geomData.faces == null) continue;
                currentMeshBuildTasks.Add((linkData.link_idx_local, linkData, geomData));
            }
        }
        entityRoot.SetActive(false);
    }

    /// <summary>
    /// Finish a mesh build job: activate entity root, mark received, re-apply camera sensors.
    /// </summary>
    void EndMeshBuildJob(MeshDataMessage meshData)
    {
        if (meshData == null) return;
        int entityIdx = meshData.entity_idx;
        if (entityMap.TryGetValue(entityIdx, out GameObject entityRoot))
            entityRoot.SetActive(true);
        meshDataReceived[entityIdx] = true;
        NotifyMeshLoadSucceeded(entityIdx);
        if (ShouldDeferPresentationSideEffects())
            QueueEndMeshBuildPresentationSideEffects();
        else
            RunEndMeshBuildPresentationSideEffects(entityIdx);
    }

    void TryApplyStoredMaterialOverrides()
    {
        if (_cachedMaterialPalette == null)
            _cachedMaterialPalette = UnisisMaterialOverrideStore.GetApplyPalette();
        if (_cachedMaterialPalette != null)
            UnisisMaterialOverrideStore.TryApply(_cachedMaterialPalette, this);
    }

    void ResetMeshBuildPipeline()
    {
        lock (stateLock)
        {
            pendingMeshDataToApply.Clear();
        }
        currentMeshBuildMessage = null;
        currentMeshBuildTasks = null;
        currentMeshBuildTaskIndex = 0;
    }

    void ClearHttpTextureCache()
    {
        // Only drop dictionary refs — textures live in UnisisSharedAssetPool and are
        // Destroy'd when that pool is cleared (Play Mode exit). Destroying here would
        // double-free shared instances still referenced by live MeshRenderers.
        _httpTextureCache.Clear();
    }

    Mesh ResolveSharedGeomMesh(int entityIdx, LinkMeshData linkData, GeomMeshData geomData)
    {
        _entityMeshCacheKeys.TryGetValue(entityIdx, out string meshCacheKey);
        _entityMeshContentHashes.TryGetValue(entityIdx, out string contentHash);
        int linkIdxLocal = linkData != null ? linkData.link_idx_local : 0;
        string geomKey = UnisisSharedAssetPool.BuildGeomKey(meshCacheKey, contentHash, linkIdxLocal, geomData.geom_idx);
        return UnisisSharedAssetPool.GetOrCreateGeomMesh(geomKey, () => CreateMeshFromData(geomData));
    }

    void PrepareEntityForMeshReload(int entityIdx)
    {
        if (!meshDataReceived.TryGetValue(entityIdx, out bool loaded) || !loaded)
            return;
        if (entityMap.TryGetValue(entityIdx, out GameObject root) && root != null)
            root.SetActive(false);
    }

    /// <summary>
    /// Create one geom GameObject under the given link: mesh, MeshFilter, MeshRenderer, Material, MeshCollider.
    /// Used by both ProcessMeshData (sync) and ProcessMeshBuildQueue (spread). Returns true if created.
    /// </summary>
    bool CreateOneGeomFromData(int entityIdx, GameObject entityRoot, GameObject linkGo, LinkMeshData linkData, GeomMeshData geomData)
    {
        if (geomData.vertices == null || geomData.faces == null)
            return false;
        Mesh mesh = ResolveSharedGeomMesh(entityIdx, linkData, geomData);
        if (mesh == null)
            return false;
        GameObject geomGo = new GameObject($"Geom_{geomData.geom_idx}");
        SetLayerRecursively(geomGo, gameObject.layer);
        geomGo.transform.SetParent(linkGo.transform, false);
        Vector3 localPos = Vector3.zero;
        Quaternion localRot = Quaternion.identity;
        if (applyMeshTransformFromBackend)
        {
            if (geomData.init_pos != null && geomData.init_pos.Length >= 3)
                localPos = new Vector3(geomData.init_pos[0], geomData.init_pos[2], -geomData.init_pos[1]);
            if (geomData.init_quat != null && geomData.init_quat.Length >= 4)
                localRot = new Quaternion(geomData.init_quat[1], geomData.init_quat[3], -geomData.init_quat[2], geomData.init_quat[0]);
        }
        geomGo.transform.localPosition = localPos;
        geomGo.transform.localRotation = localRot;
        MeshFilter meshFilter = geomGo.AddComponent<MeshFilter>();
        meshFilter.sharedMesh = mesh;
        if (WantsScreenPickColliders())
            UnisisScreenPick.RegisterMeshForPicking(meshFilter);
        MeshRenderer meshRenderer = geomGo.AddComponent<MeshRenderer>();
        Material mat = CreateOrCloneMeshMaterial(entityIdx);
        ApplyDoubleSidedToMaterial(mat);
        bool hasExplicitColor = geomData.color != null && geomData.color.Length >= 3;
        bool isRobotGeom = entityShapeTypeMap.TryGetValue(entityIdx, out string shapePre) && shapePre == "robot";
        // Only fall back to white robot mat when backend sent no per-geom color.
        // Do not treat mid-grey / dark servo RGBA as "missing" (SO101 black STS3215).
        if (isRobotGeom && defaultRobotMaterial != null && !hasExplicitColor)
            ApplyLitAlbedoTint(mat, Color.white);
        bool textureLoaded = false;
        if (!string.IsNullOrEmpty(geomData.texture_path))
        {
            Texture2D texture = LoadTextureForGeom(geomData.texture_path);
            if (texture != null)
            {
                if (mat.HasProperty("_BaseMap"))
                    mat.SetTexture("_BaseMap", texture);
                else
                    mat.mainTexture = texture;
                textureLoaded = true;
            }
        }
        GameObject rootForPlane = entityRoot != null ? entityRoot : (linkGo.transform.parent != null ? linkGo.transform.parent.gameObject : null);
        bool isPlane = rootForPlane != null && (IsPlaneEntity(geomGo) || IsPlaneEntity(linkGo) || IsPlaneEntity(rootForPlane));
        if (geomData.color != null && geomData.color.Length >= 3)
        {
            float r = geomData.color[0], g = geomData.color[1], b = geomData.color[2];
            float a = isPlane ? 0.1f : (geomData.color.Length >= 4 ? geomData.color[3] : 1.0f);
            // When a texture is present, URP Lit multiplies it by BaseColor (BaseMap tint).
            // MuJoCo geom_rgba is often non-white (e.g. dark wood), which makes textured meshes look too dark in Unity.
            // So we default to white tint when texture loaded; keep alpha behavior (plane translucency etc.).
            // Robots: never promote backend colors (black servos / milky shells) to white.
            Color colorValue;
            if (textureLoaded)
                colorValue = new Color(1f, 1f, 1f, a);
            else if (!isPlane && !isRobotGeom && IsNeutralGreyAlbedoRgb(r, g, b))
                colorValue = new Color(1f, 1f, 1f, a);
            else
                colorValue = new Color(r, g, b, a);
            ApplyLitAlbedoTint(mat, colorValue);
        }
        else
        {
            Color defaultColor = isPlane ? new Color(0.3f, 0.3f, 0.3f, 0.1f) : new Color(0.8f, 0.8f, 0.8f, 1.0f);
            ApplyLitAlbedoTint(mat, defaultColor);
        }
        if (isPlane)
        {
            if (mat.HasProperty("_Surface")) mat.SetFloat("_Surface", 1);
            if (mat.HasProperty("_Blend")) mat.SetFloat("_Blend", 0);
            if (mat.HasProperty("_SrcBlend")) mat.SetFloat("_SrcBlend", 5);
            if (mat.HasProperty("_DstBlend")) mat.SetFloat("_DstBlend", 10);
            if (mat.HasProperty("_ZWrite")) mat.SetFloat("_ZWrite", 0);
            mat.renderQueue = 3000;
        }
        if (textureLoaded)
        {
            float a = 1f;
            if (geomData.color != null && geomData.color.Length >= 4)
                a = Mathf.Clamp01(geomData.color[3]);
            else if (isPlane)
                a = 0.1f;
            ApplyLitAlbedoTint(mat, new Color(1f, 1f, 1f, a));
        }
        ApplyRobotMetallicGloss(entityIdx, mat);
        if (!TryAssignSyncedMeshMaterial(meshRenderer, mat))
            meshRenderer.material = mat;
        meshRenderer.enabled = true;
        geomGo.SetActive(true);
        if (WantsEntityPhysicsColliders())
        {
            MeshCollider meshCollider = geomGo.AddComponent<MeshCollider>();
            meshCollider.sharedMesh = mesh;
            meshCollider.convex = false;
        }
        return true;
    }

    static bool TryAssignSyncedMeshMaterial(MeshRenderer meshRenderer, Material mat)
    {
        if (meshRenderer == null || mat == null)
            return false;

        ReflectiveSurface reflective = meshRenderer.GetComponent<ReflectiveSurface>();
        if (reflective == null)
            reflective = meshRenderer.GetComponentInParent<ReflectiveSurface>();
        if (reflective == null)
            return false;

        // Keep synced albedo/texture as the template before converting to reflective shader.
        meshRenderer.sharedMaterial = mat;
        reflective.ApplyMaterials();
        return true;
    }

    /// <summary>Optional HDRP material touch-up after planar fit. Safe no-op when unused.</summary>
    void ValidateHdrpMaterialIfNeeded(Material mat)
    {
        if (mat == null)
            return;
    }

    /// <summary>
    /// Build entity mesh hierarchy from full mesh data. Called after loading one JSON file (ProcessMeshDataFromFile)
    /// or after assembling streamed link_mesh_data messages. All links and geoms are handled the same;
    /// there is no different logic for "first" or "last" mesh/link (only link0 gets extra logging).
    /// </summary>
    void ProcessMeshData(MeshDataMessage meshData)
    {
        Debug.Log($"[Sync] ========== ProcessMeshData start ==========");
        
        if (meshData == null)
        {
            Debug.LogError("[Sync] Mesh data is null!");
            return;
        }
        
        if (meshData.links == null)
        {
            Debug.LogError("[Sync] Mesh data links is null!");
            return;
        }
        
        int entityIdx = meshData.entity_idx;
        
        Debug.Log($"[Sync] Processing mesh data: entity_idx={entityIdx}, links count={meshData.links.Length}");
        
        if (meshData.links.Length == 0)
        {
            Debug.LogError("[Sync] links array is empty!");
            return;
        }
        
        // Create entity root GameObject
        GameObject entityRoot = GetOrCreateEntityRoot(entityIdx, meshData.entity_name);
        
        // Clear existing mesh hierarchy for this entity to avoid duplicates (e.g. head+body appearing twice at different angles)
        if (linkMap.ContainsKey(entityIdx))
        {
            linkMap[entityIdx].Clear();
        }
        else
        {
            linkMap[entityIdx] = new Dictionary<int, GameObject>();
        }
        for (int i = entityRoot.transform.childCount - 1; i >= 0; i--)
        {
            Destroy(entityRoot.transform.GetChild(i).gameObject);
        }
        
        int totalGeoms = 0;
        for (int linkIdx = 0; linkIdx < meshData.links.Length; linkIdx++)
        {
            LinkMeshData linkData = meshData.links[linkIdx];
            
            if (linkData == null)
            {
                continue;
            }
            
            // Always create link node (even with no geoms) so sensors can attach to any link (e.g. right_finger)
            bool hasNoGeoms = (linkData.geoms == null || linkData.geoms.Length == 0);
            if (hasNoGeoms && showDebugLog)
                Debug.LogWarning($"[Sync] Link {linkData.link_idx_local} ({linkData.link_name}) has no geoms, creating empty link node");
            
            if (linkData.link_idx_local == 0)
            {
                Debug.LogWarning($"[Sync] ⚠⚠⚠ Special attention: This is link0 (base), geoms count={linkData.geoms?.Length ?? 0}, link_name={linkData.link_name}");
            }
            
            GameObject linkGo = new GameObject($"Link_{linkData.link_idx_local}_{linkData.link_name}");
            SetLayerRecursively(linkGo, gameObject.layer);
            linkGo.transform.SetParent(entityRoot.transform, false);
            linkGo.transform.localPosition = Vector3.zero;
            linkGo.transform.localRotation = Quaternion.identity;
            linkGo.SetActive(true);
            
            if (hasNoGeoms)
            {
                linkMap[entityIdx][linkData.link_idx_local] = linkGo;
                continue;
            }
            
            foreach (GeomMeshData geomData in linkData.geoms)
            {
                if (geomData.vertices == null || geomData.faces == null)
                {
                    Debug.LogWarning($"[Sync] Geom {geomData.geom_idx} data is invalid");
                    continue;
                }
                
                Mesh mesh = ResolveSharedGeomMesh(entityIdx, linkData, geomData);
                if (mesh != null)
                {
                    GameObject geomGo = new GameObject($"Geom_{geomData.geom_idx}");
                    SetLayerRecursively(geomGo, gameObject.layer);
                    geomGo.transform.SetParent(linkGo.transform, false);
                    
                    // Geom local transform: one path for all geoms. Use backend when toggle on and data valid; else identity.
                    // init_pos.Length >= 3: need 3 floats for [x,y,z]; init_quat.Length >= 4: need 4 for [w,x,y,z]. Avoids null/empty and index OOR.
                    Vector3 localPos = Vector3.zero;
                    Quaternion localRot = Quaternion.identity;
                    if (applyMeshTransformFromBackend)
                    {
                        if (geomData.init_pos != null && geomData.init_pos.Length >= 3)
                            localPos = new Vector3(geomData.init_pos[0], geomData.init_pos[2], -geomData.init_pos[1]);
                        if (geomData.init_quat != null && geomData.init_quat.Length >= 4)
                            localRot = new Quaternion(geomData.init_quat[1], geomData.init_quat[3], -geomData.init_quat[2], geomData.init_quat[0]);
                    }
                    geomGo.transform.localPosition = localPos;
                    geomGo.transform.localRotation = localRot;
                    
                    // Optional: log geom transform for debugging wrong mesh position/rotation (e.g. G1 partial mesh wrong)
                    if (showDebugLog && totalGeoms < 30)
                    {
                        string posStr = geomData.init_pos != null && geomData.init_pos.Length >= 3
                            ? $"Genesis pos=({geomData.init_pos[0]:F4},{geomData.init_pos[1]:F4},{geomData.init_pos[2]:F4})"
                            : "pos=null";
                        string quatStr = geomData.init_quat != null && geomData.init_quat.Length >= 4
                            ? $"Genesis quat wxyz=({geomData.init_quat[0]:F4},{geomData.init_quat[1]:F4},{geomData.init_quat[2]:F4},{geomData.init_quat[3]:F4})"
                            : "quat=identity";
                        Debug.Log($"[Sync] Geom transform: link=\"{linkData.link_name}\" linkIdx={linkData.link_idx_local} geom_idx={geomData.geom_idx} {posStr} {quatStr} -> Unity localPos={geomGo.transform.localPosition} localRot={geomGo.transform.localRotation.eulerAngles}");
                    }
                    
                    MeshFilter meshFilter = geomGo.AddComponent<MeshFilter>();
                    meshFilter.sharedMesh = mesh;
                    if (WantsScreenPickColliders())
                        UnisisScreenPick.RegisterMeshForPicking(meshFilter);
                    
                    MeshRenderer meshRenderer = geomGo.AddComponent<MeshRenderer>();
                    Material mat = CreateOrCloneMeshMaterial(entityIdx);
                    ApplyDoubleSidedToMaterial(mat);
                    bool hasExplicitColor2 = geomData.color != null && geomData.color.Length >= 3;
                    bool isRobotGeom2 = entityShapeTypeMap.TryGetValue(entityIdx, out string shapePre2) && shapePre2 == "robot";
                    if (isRobotGeom2 && defaultRobotMaterial != null && !hasExplicitColor2)
                        ApplyLitAlbedoTint(mat, Color.white);

                    bool textureLoaded = false;
                    if (!string.IsNullOrEmpty(geomData.texture_path))
                    {
                        Texture2D texture = LoadTextureForGeom(geomData.texture_path);
                        if (texture != null)
                        {
                            if (mat.HasProperty("_BaseMap"))
                            {
                                mat.SetTexture("_BaseMap", texture);
                            }
                            else
                            {
                                mat.mainTexture = texture; 
                            }
                            textureLoaded = true;
                        }
                        else
                        {
                            if (showDebugLog)
                            {
                                Debug.LogWarning($"[Sync] ✗ Geom {geomData.geom_idx} texture loading failed: {geomData.texture_path}");
                            }
                        }
                    }
                    else
                    {
                        if (showDebugLog)
                        {
                            Debug.Log($"[Sync] Geom {geomData.geom_idx} has no texture path");
                        }
                    }
                    bool isPlane = IsPlaneEntity(geomGo) || IsPlaneEntity(linkGo) || IsPlaneEntity(entityRoot);
                    
                    if (geomData.color != null && geomData.color.Length >= 3)
                    {
                        float r = geomData.color[0];
                        float g = geomData.color[1];
                        float b = geomData.color[2];
                        float a = isPlane ? 0.1f : (geomData.color.Length >= 4 ? geomData.color[3] : 1.0f);

                        // If we have a texture, avoid darkening by non-white MuJoCo geom_rgba.
                        // Robots: keep backend colors (black servos / milky shells).
                        Color colorValue;
                        if (textureLoaded)
                            colorValue = new Color(1f, 1f, 1f, a);
                        else if (!isPlane && !isRobotGeom2 && IsNeutralGreyAlbedoRgb(r, g, b))
                            colorValue = new Color(1f, 1f, 1f, a);
                        else
                            colorValue = new Color(r, g, b, a);
                        ApplyLitAlbedoTint(mat, colorValue);
                    }
                    else
                    {
                        Color defaultColor = isPlane ? new Color(0.3f, 0.3f, 0.3f, 0.1f) : new Color(0.8f, 0.8f, 0.8f, 1.0f);
                        ApplyLitAlbedoTint(mat, defaultColor);
                    }
                    
                    if (isPlane)
                    {
                        if (mat.HasProperty("_Surface"))
                        {
                            mat.SetFloat("_Surface", 1); // 1 = Transparent
                        }
                        if (mat.HasProperty("_Blend"))
                        {
                            mat.SetFloat("_Blend", 0); // 0 = Alpha
                        }
                        if (mat.HasProperty("_SrcBlend"))
                        {
                            mat.SetFloat("_SrcBlend", 5); // 5 = SrcAlpha
                        }
                        if (mat.HasProperty("_DstBlend"))
                        {
                            mat.SetFloat("_DstBlend", 10); // 10 = OneMinusSrcAlpha
                        }
                        if (mat.HasProperty("_ZWrite"))
                        {
                            mat.SetFloat("_ZWrite", 0); // 0 = Off
                        }
                        mat.renderQueue = 3000; // Transparent queue
                        
                    }

                    if (textureLoaded)
                    {
                        float a = 1f;
                        if (geomData.color != null && geomData.color.Length >= 4)
                            a = Mathf.Clamp01(geomData.color[3]);
                        else if (isPlane)
                            a = 0.1f;
                        ApplyLitAlbedoTint(mat, new Color(1f, 1f, 1f, a));
                    }

                    ApplyRobotMetallicGloss(entityIdx, mat);
                    if (!TryAssignSyncedMeshMaterial(meshRenderer, mat))
                        meshRenderer.material = mat;

                    meshRenderer.enabled = true;
                    geomGo.SetActive(true);

                    if (WantsEntityPhysicsColliders())
                    {
                        MeshCollider meshCollider = geomGo.AddComponent<MeshCollider>();
                        meshCollider.sharedMesh = mesh;
                        meshCollider.convex = false; 
                    }
                    
                    totalGeoms++;
                }
                else
                {
                    Debug.LogError($"[Sync] ✗ Failed to create mesh: geom_idx={geomData.geom_idx}, vertices={geomData.vertices?.Length ?? 0}, faces={geomData.faces?.Length ?? 0}");

                    if (linkData.link_idx_local == 0)
                    {
                        Debug.LogError($"[Sync] ⚠⚠⚠ Failed to create link0's geom: geom_idx={geomData.geom_idx}");
                    }
                }
            }
            
            linkMap[entityIdx][linkData.link_idx_local] = linkGo;
        }
        
        meshDataReceived[entityIdx] = true;
        NotifyMeshLoadSucceeded(entityIdx);
        
        
        if (linkMap.ContainsKey(entityIdx) && linkMap[entityIdx].ContainsKey(0))
        {
            GameObject link0Go = linkMap[entityIdx][0];
            for (int i = 0; i < link0Go.transform.childCount; i++)
            {
                Transform child = link0Go.transform.GetChild(i);
                MeshRenderer mr = child.GetComponent<MeshRenderer>();
            }
        }
        else
        {
            Debug.LogError($"[Sync] ⚠⚠⚠ Critical warning: link0 not found in linkMap! linkMap[entityIdx] exists={linkMap.ContainsKey(entityIdx)}, if exists then contained keys={string.Join(",", linkMap.ContainsKey(entityIdx) ? linkMap[entityIdx].Keys : new int[0])}");
        }
        
        MeshRenderer[] renderers = entityRoot.GetComponentsInChildren<MeshRenderer>();
        MeshCollider[] colliders = entityRoot.GetComponentsInChildren<MeshCollider>();
        
        if (renderers.Length == 0)
        {
            Debug.LogError("[Sync] ✗✗✗ Warning: No MeshRenderer found! Mesh may not have been created properly!");
        }
        else
        {
            for (int i = 0; i < Mathf.Min(5, renderers.Length); i++)
            {
                MeshCollider collider = renderers[i].GetComponent<MeshCollider>();
            }
        }
        
        
        entityRoot.SetActive(true);

        // Links are created at identity; apply last SceneState now or robot stays collapsed until
        // the next pose packet (e.g. user nudges something in Unisis).
        SnapPosesFromCachedSceneState();
        
        ReapplyStoredCameraSensors($"after mesh load for entity {entityIdx}");
        ReapplyStoredTactileSensors($"after mesh load for entity {entityIdx}");
        MarkMirageDirty();
    }
    
    // Removed: CreateSideCamera method - no longer create automatic side camera
    
    // Removed: CreateOrGetCameraCanvas and CreateCameraRawImages methods - no longer create automatic cameras
    

    void EnsureMeshHttpBaseUrl(string meshUrl)
    {
        if (!string.IsNullOrEmpty(meshUrl))
        {
            string origin = MeshDataLoader.ResolveHttpOrigin(meshUrl, GetSyncSignalHost());
            if (!string.IsNullOrEmpty(origin))
                _meshHttpBaseUrl = origin;
            return;
        }

        string host = GetSyncSignalHost();
        if (!string.IsNullOrWhiteSpace(host))
        {
            int meshPort = connectedPort > 0 ? connectedPort + 200 : 8080;
            _meshHttpBaseUrl = $"http://{host.Trim()}:{meshPort}";
        }
    }

    System.Collections.Generic.List<string> CollectTexturePathCandidates(string texturePath)
    {
        var candidates = new System.Collections.Generic.List<string>();
        if (string.IsNullOrEmpty(texturePath))
            return candidates;

        string normalized = texturePath.Replace('\\', '/');
        if (System.IO.Path.IsPathRooted(texturePath))
            candidates.Add(texturePath);

        if (!string.IsNullOrEmpty(_meshProjectRoot))
        {
            candidates.Add(System.IO.Path.Combine(_meshProjectRoot, normalized));
            const string texPrefix = "unity_mesh_data/textures/";
            int marker = normalized.IndexOf(texPrefix, StringComparison.Ordinal);
            if (marker >= 0)
                candidates.Add(System.IO.Path.Combine(_meshProjectRoot, normalized.Substring(marker)));
            string fileName = System.IO.Path.GetFileName(normalized);
            if (!string.IsNullOrEmpty(fileName))
                candidates.Add(System.IO.Path.Combine(_meshProjectRoot, "unity_mesh_data", "textures", fileName));
        }

        string unityRoot = System.IO.Directory.GetCurrentDirectory();
        candidates.Add(System.IO.Path.Combine(unityRoot, normalized));
        int texMarker = normalized.IndexOf("unity_mesh_data/textures/", StringComparison.Ordinal);
        if (texMarker >= 0)
            candidates.Add(System.IO.Path.Combine(unityRoot, normalized.Substring(texMarker)));

        return candidates;
    }

    void PersistTextureToDiskCache(string texturePath, string cacheKey, byte[] bytes)
    {
        if (string.IsNullOrEmpty(cacheKey) || bytes == null || bytes.Length == 0)
            return;
        if (UnisisAssetDiskCache.TryReadTextureBytes(cacheKey, out _))
            return;
        UnisisAssetDiskCache.TryWriteTextureBytes(cacheKey, bytes);
    }

    Texture2D TryLoadTextureFromLocalPaths(string texturePath)
    {
        if (string.IsNullOrEmpty(texturePath))
            return null;

        string cacheKey = UnisisAssetDiskCache.NormalizeTextureCacheKey(texturePath);
        foreach (string candidate in CollectTexturePathCandidates(texturePath))
        {
            if (string.IsNullOrEmpty(candidate) || !System.IO.File.Exists(candidate))
                continue;
            try
            {
                byte[] bytes = System.IO.File.ReadAllBytes(candidate);
                Texture2D tex = TextureFromImageBytes(bytes, System.IO.Path.GetFileName(candidate));
                if (tex != null)
                {
                    PersistTextureToDiskCache(texturePath, cacheKey, bytes);
                    if (showDebugLog)
                        Debug.Log($"[Sync] Texture loaded from local path: {candidate}");
                    return tex;
                }
            }
            catch (Exception ex)
            {
                if (showDebugLog)
                    Debug.LogWarning($"[Sync] Local texture read failed ({candidate}): {ex.Message}");
            }
        }
        return null;
    }

    Texture2D LoadTextureForGeom(string texturePath)
    {
        if (string.IsNullOrEmpty(texturePath))
            return null;

        string cacheKey = UnisisAssetDiskCache.NormalizeTextureCacheKey(texturePath);
        if (!string.IsNullOrEmpty(cacheKey) &&
            UnisisSharedAssetPool.TryGetTexture(cacheKey, out Texture2D sharedCached) && sharedCached != null)
        {
            _httpTextureCache[cacheKey] = sharedCached;
            return sharedCached;
        }

        if (!string.IsNullOrEmpty(cacheKey) &&
            _httpTextureCache.TryGetValue(cacheKey, out Texture2D memCached) && memCached != null)
            return memCached;

        if (!string.IsNullOrEmpty(cacheKey) &&
            UnisisAssetDiskCache.TryReadTextureBytes(cacheKey, out byte[] diskBytes))
        {
            Texture2D diskTex = TextureFromImageBytes(diskBytes, System.IO.Path.GetFileName(cacheKey));
            if (diskTex != null)
            {
                if (showDebugLog)
                    Debug.Log($"[Sync] Texture disk cache hit: {cacheKey}");
                RememberSharedTexture(cacheKey, diskTex);
                return diskTex;
            }
        }

        Texture2D localTex = TryLoadTextureFromLocalPaths(texturePath);
        if (localTex != null)
        {
            if (!string.IsNullOrEmpty(cacheKey))
                RememberSharedTexture(cacheKey, localTex);
            return localTex;
        }

        if (string.IsNullOrEmpty(_meshHttpBaseUrl))
            return null;

        string fileName = System.IO.Path.GetFileName(texturePath.Replace('\\', '/'));
        if (string.IsNullOrEmpty(fileName))
            return null;

        string url = $"{_meshHttpBaseUrl}/textures/{Uri.EscapeDataString(fileName)}";
        if (!MeshDataLoader.TryDownloadTextureBytes(url, out byte[] downloadedBytes) ||
            downloadedBytes == null || downloadedBytes.Length == 0)
        {
            if (showDebugLog)
                Debug.LogWarning($"[Sync] Texture HTTP load failed: {url}");
            return null;
        }

        if (!string.IsNullOrEmpty(cacheKey))
            UnisisAssetDiskCache.TryWriteTextureBytes(cacheKey, downloadedBytes);

        Texture2D downloaded = TextureFromImageBytes(downloadedBytes, fileName);
        if (downloaded == null)
            return null;

        if (!string.IsNullOrEmpty(cacheKey))
            RememberSharedTexture(cacheKey, downloaded);
        if (showDebugLog)
            Debug.Log($"[Sync] Texture loaded via HTTP: {url}");
        return downloaded;
    }

    void RememberSharedTexture(string cacheKey, Texture2D texture)
    {
        if (string.IsNullOrEmpty(cacheKey) || texture == null)
            return;
        UnisisSharedAssetPool.StoreTexture(cacheKey, texture);
        _httpTextureCache[cacheKey] = texture;
    }

    static Texture2D TextureFromImageBytes(byte[] bytes, string nameHint)
    {
        if (bytes == null || bytes.Length == 0)
            return null;

        Texture2D texture = new Texture2D(2, 2);
        if (!texture.LoadImage(bytes))
        {
            UnityEngine.Object.Destroy(texture);
            return null;
        }

        if (!string.IsNullOrEmpty(nameHint))
            texture.name = nameHint;
        texture.wrapMode = TextureWrapMode.Repeat;
        texture.filterMode = FilterMode.Bilinear;
        return texture;
    }
    
    Mesh CreateMeshFromData(GeomMeshData geomData)
    {
        if (geomData.vertices == null || geomData.faces == null)
        {
            Debug.LogError("[Sync] CreateMeshFromData: Data is null");
            return null;
        }

        // Check data format
        if (geomData.vertices.Length % 3 != 0)
        {
            Debug.LogError($"[Sync] Vertex data length is not a multiple of 3: {geomData.vertices.Length}");
            return null;
        }

        if (geomData.faces.Length % 3 != 0)
        {
            Debug.LogError($"[Sync] Face data length is not a multiple of 3: {geomData.faces.Length}");
            return null;
        }
        
        Mesh mesh = new Mesh();
        mesh.name = $"Mesh_Geom_{geomData.geom_idx}";
        
        int vertexCount = geomData.vertices.Length / 3;
        int faceCount = geomData.faces.Length / 3;
        
        // Always use UInt32 for complex meshes to avoid 16-bit index limit issues.
        // Threshold set conservatively at 40000 to catch meshes approaching the 65535 limit.
        if (vertexCount > 40000)
            mesh.indexFormat = UnityEngine.Rendering.IndexFormat.UInt32;

        // Convert vertices (Genesis coordinate system to Unity coordinate system)
        Vector3[] vertices = new Vector3[vertexCount];
        for (int i = 0; i < vertexCount; i++)
        {
            int idx = i * 3;
            // Genesis: X-right, Y-forward, Z-up
            // Unity: X-right, Y-up, Z-forward
            vertices[i] = new Vector3(
                geomData.vertices[idx],     // X unchanged
                geomData.vertices[idx + 2], // Z -> Y
                -geomData.vertices[idx + 1] // -Y -> Z
            );
        }
        mesh.vertices = vertices;
        
        // Triangle indices must be in [0, vertexCount-1]. Out-of-range can cause "stitching", missing hand, or wireframe.
        int[] triangles = new int[geomData.faces.Length];
        int maxVert = vertexCount - 1;
        bool hadOutOfRange = false;
        for (int i = 0; i < faceCount; i++)
        {
            int baseIdx = i * 3;
            int a = geomData.faces[baseIdx];
            int b = geomData.faces[baseIdx + 1];
            int c = geomData.faces[baseIdx + 2];
            if (a < 0 || a > maxVert || b < 0 || b > maxVert || c < 0 || c > maxVert)
            {
                hadOutOfRange = true;
                a = Mathf.Clamp(a, 0, maxVert);
                b = Mathf.Clamp(b, 0, maxVert);
                c = Mathf.Clamp(c, 0, maxVert);
            }
            triangles[baseIdx] = a;
            triangles[baseIdx + 1] = b;
            triangles[baseIdx + 2] = c;
        }
        if (hadOutOfRange && showDebugLog)
            Debug.LogWarning($"[Sync] Geom {geomData.geom_idx} had face indices out of range [0,{maxVert}], clamped. Check export (0-based vs 1-based).");
        mesh.triangles = triangles;
        
        // Normals (if available)
        if (geomData.normals != null && geomData.normals.Length == vertices.Length * 3)
        {
            Vector3[] normals = new Vector3[vertices.Length];
            for (int i = 0; i < normals.Length; i++)
            {
                int idx = i * 3;
                normals[i] = new Vector3(
                    geomData.normals[idx],
                    geomData.normals[idx + 2],  // Z -> Y
                    -geomData.normals[idx + 1]  // -Y -> Z
                ).normalized;
            }
            mesh.normals = normals;
        }
        else
        {
            // Recalculate normals (based on face winding order)
            mesh.RecalculateNormals();
        }

        // Ensure mesh has tangents (required by some shaders)
        mesh.RecalculateTangents();

        // UV coordinates (if available)
        if (geomData.uvs != null && geomData.uvs.Length == vertices.Length * 2)
        {
            Vector2[] uvs = new Vector2[vertices.Length];
            for (int i = 0; i < uvs.Length; i++)
            {
                int idx = i * 2;
                float u = geomData.uvs[idx];
                float v = geomData.uvs[idx + 1];
                if (flipMeshUvV)
                {
                    v = 1.0f - v;
                }
                uvs[i] = new Vector2(u, v);
            }
            mesh.uv = uvs;
        }
        
        mesh.RecalculateBounds();
        
        return mesh;
    }

    const string UnisisSceneRootName = "UnisisScene";

    /// <summary>
    /// Get or create the root GameObject for all Genesis-synced entities. Move this in Unity to move the whole synced scene.
    /// </summary>
    public GameObject GetOrCreateUnisisSceneRoot()
    {
        if (unisisSceneRoot == null)
        {
            // IMPORTANT: In multi-instance setups (multiple UnisisObject prefabs),
            // we must NOT use GameObject.Find("UnisisScene") because that would create a single
            // shared global root and cause instances to destroy/overwrite each other's entities.
            // Instead, keep an instance-local root under this Sync's GameObject.
            Transform existing = transform.Find(UnisisSceneRootName);
            if (existing != null)
            {
                unisisSceneRoot = existing.gameObject;
            }
            else
            {
                unisisSceneRoot = new GameObject(UnisisSceneRootName);
                unisisSceneRoot.transform.SetParent(transform, false);
                if (showDebugLog)
                    Debug.Log("[Sync] Created instance-local UnisisScene root for synced content.");
            }
            // Ensure instance-local layer for camera culling isolation
            SetLayerRecursively(unisisSceneRoot, gameObject.layer);
            // Root localScale affects world scale of entire subtree: X=-1 corrects unisis mesh X-axis flip
            unisisSceneRoot.transform.localScale = new Vector3(-1f, 1f, 1f);
            ApplyYamlSceneTransformOnRoot();
        }

        return unisisSceneRoot;
    }

    /// <summary>YAML scene.offset / scene_rotation → UnisisScene local pose when the root is first created/bound.</summary>
    void ApplyYamlSceneTransformOnRoot()
    {
        if (unisisSceneRoot == null)
            return;

        if (HasEffectiveSceneOffset())
        {
            Vector3 offset = ResolveEffectiveSceneOffset();
            if (!_unisisSceneRootYamlPositionApplied || _appliedYamlSceneOffset != offset)
            {
                unisisSceneRoot.transform.localPosition = offset;
                _appliedYamlSceneOffset = offset;
                _unisisSceneRootYamlPositionApplied = true;
                string source = _connectionSceneOffsetOverridesPython
                    ? "connections.yaml scene_offset"
                    : (_pythonVisualSceneOffsetKnown ? "Python scene.offset" : "unknown");
                Debug.Log($"{LogTag()} UnisisScene localPosition = {offset} ({source})");
            }
        }

        if (_configuredConnectionSceneRotationConfigured)
        {
            Vector3 euler = _configuredConnectionSceneRotation;
            if (!_unisisSceneRootYamlRotationApplied || _appliedYamlSceneRotation != euler)
            {
                unisisSceneRoot.transform.localEulerAngles = euler;
                _appliedYamlSceneRotation = euler;
                _unisisSceneRootYamlRotationApplied = true;
                Debug.Log($"{LogTag()} UnisisScene localEulerAngles = {euler} (connections.yaml scene_rotation)");
            }
        }
    }

    void ApplyYamlOffsetOnRootCreate() => ApplyYamlSceneTransformOnRoot();

    void ProcessPendingSceneOriginLocked()
    {
        if (string.IsNullOrEmpty(latestSceneOriginJson))
            return;
        string originLine = latestSceneOriginJson;
        latestSceneOriginJson = null;
        try
        {
            SceneOriginMessage om = JsonUtility.FromJson<SceneOriginMessage>(originLine);
            if (TryParseSceneOriginMessage(originLine, out Vector3 parsedOff))
            {
                NotePythonVisualSceneOffset(parsedOff);
            }
            else if (om != null && om.active != 0)
            {
                NotePythonVisualSceneOffset(new Vector3(om.x, om.y, om.z));
            }
            if (om != null)
                CaptureSceneOriginCacheMeta(om, originLine);
            if (om != null)
                _pythonClickOpensGodView = om.click_god_view != 0;
            if (NeedsYamlTransformApply())
            {
                GetOrCreateUnisisSceneRoot();
                ApplyYamlSceneTransformOnRoot();
            }
            if (om != null)
            {
                SendSceneOriginAck(om.seq);
                if (showDebugLog)
                {
                    Debug.Log($"{LogTag()} scene_origin: seq={om.seq}, offset={_pythonVisualSceneOffset}");
                }
            }
        }
        catch (Exception ex)
        {
            Debug.LogWarning($"{LogTag()} scene_origin parse failed: {ex.Message}");
        }
    }

    static bool TryParseSceneOriginMessage(string json, out Vector3 offset)
    {
        offset = Vector3.zero;
        if (string.IsNullOrEmpty(json))
            return false;

        bool isDedicated = json.Contains("\"type\":\"scene_origin\"") || json.Contains("\"type\": \"scene_origin\"");
        if (isDedicated)
        {
            if (!TryReadJsonFloat(json, "active", out float active) || active < 0.5f)
                return false;
            if (!TryReadJsonFloat(json, "x", out offset.x))
                return false;
            if (!TryReadJsonFloat(json, "y", out offset.y))
                return false;
            return TryReadJsonFloat(json, "z", out offset.z);
        }

        if (!TryReadJsonFloat(json, "scene_origin_active", out float stateActive) || stateActive < 0.5f)
            return false;
        if (!TryReadJsonFloat(json, "scene_origin_x", out offset.x))
            return false;
        if (!TryReadJsonFloat(json, "scene_origin_y", out offset.y))
            return false;
        return TryReadJsonFloat(json, "scene_origin_z", out offset.z);
    }

    static bool TryReadJsonString(string json, string key, out string value)
    {
        value = null;
        string needle = "\"" + key + "\":";
        int i = json.IndexOf(needle, StringComparison.Ordinal);
        if (i < 0)
        {
            needle = "\"" + key + "\": ";
            i = json.IndexOf(needle, StringComparison.Ordinal);
        }
        if (i < 0)
            return false;
        i += needle.Length;
        while (i < json.Length && char.IsWhiteSpace(json[i]))
            i++;
        if (i >= json.Length || json[i] != '"')
            return false;
        i++;
        int start = i;
        while (i < json.Length && json[i] != '"')
            i++;
        if (i <= start)
            return false;
        value = json.Substring(start, i - start);
        return !string.IsNullOrEmpty(value);
    }

    static bool TryReadJsonInt(string json, string key, out int value)
    {
        value = 0;
        string needle = "\"" + key + "\":";
        int i = json.IndexOf(needle, StringComparison.Ordinal);
        if (i < 0)
        {
            needle = "\"" + key + "\": ";
            i = json.IndexOf(needle, StringComparison.Ordinal);
        }
        if (i < 0)
            return false;
        i += needle.Length;
        while (i < json.Length && char.IsWhiteSpace(json[i]))
            i++;
        int start = i;
        while (i < json.Length && (char.IsDigit(json[i]) || json[i] == '-'))
            i++;
        if (i <= start)
            return false;
        return int.TryParse(json.Substring(start, i - start), out value);
    }

    static bool TryReadJsonFloat(string json, string key, out float value)
    {
        value = 0f;
        string needle = "\"" + key + "\":";
        int i = json.IndexOf(needle, StringComparison.Ordinal);
        if (i < 0)
        {
            needle = "\"" + key + "\": ";
            i = json.IndexOf(needle, StringComparison.Ordinal);
        }
        if (i < 0)
            return false;
        i += needle.Length;
        while (i < json.Length && char.IsWhiteSpace(json[i]))
            i++;
        int j = i;
        while (j < json.Length && "0123456789.eE+-".IndexOf(json[j]) >= 0)
            j++;
        if (j <= i)
            return false;
        return float.TryParse(
            json.Substring(i, j - i),
            System.Globalization.NumberStyles.Float,
            System.Globalization.CultureInfo.InvariantCulture,
            out value);
    }
    
    GameObject GetOrCreateEntityRoot(int idx, string name)
    {
        if (entityMap.ContainsKey(idx))
        {
            return entityMap[idx];
        }
        
        GameObject go = new GameObject($"Entity_{idx}_{name}");
        SetLayerRecursively(go, gameObject.layer);
        go.transform.SetParent(GetOrCreateUnisisSceneRoot().transform, false);
        entityMap[idx] = go;
        return go;
    }
    
    /// <summary>
    /// Get GameObject for an entity by index (public method for other scripts)
    /// </summary>
    public GameObject GetEntityGameObject(int entityIdx)
    {
        if (entityMap.ContainsKey(entityIdx))
        {
            return entityMap[entityIdx];
        }

        // Try to find under this instance's root as fallback (avoid cross-instance collisions)
        Transform root = GetOrCreateUnisisSceneRoot().transform;
        string prefix = $"Entity_{entityIdx}_";
        for (int i = 0; i < root.childCount; i++)
        {
            Transform child = root.GetChild(i);
            if (child != null && child.name.StartsWith(prefix))
                return child.gameObject;
        }

        return null;
    }

    /// <summary>Display label for semantic coloring (entity root name).</summary>
    public string GetEntityDisplayName(int entityIdx)
    {
        GameObject go = GetEntityGameObject(entityIdx);
        if (go != null && !string.IsNullOrEmpty(go.name))
            return go.name;
        return $"Entity_{entityIdx}";
    }

    public bool TryGetEntityShapeType(int entityIdx, out string shapeType)
    {
        return entityShapeTypeMap.TryGetValue(entityIdx, out shapeType);
    }

    /// <summary>
    /// Mesh/skinned renderers on synced entities with mesh data (for semantic sensor views).
    /// Skips renderers under <paramref name="excludeSubtree"/>.
    /// </summary>
    public void CollectEntityRenderersForSemantic(
        System.Collections.Generic.List<(int entityIdx, Renderer renderer)> outList,
        Transform excludeSubtree = null)
    {
        if (outList == null)
            return;
        outList.Clear();

        var seenRenderers = new System.Collections.Generic.HashSet<int>();

        foreach (var kv in entityMap)
        {
            int entityIdx = kv.Key;
            GameObject root = kv.Value;
            if (root == null)
                continue;
            AppendEntityRenderersForSemantic(entityIdx, root, excludeSubtree, outList, seenRenderers);
        }

        GameObject sceneRootGo = GetOrCreateUnisisSceneRoot();
        if (sceneRootGo != null)
        {
            Renderer[] all = sceneRootGo.GetComponentsInChildren<Renderer>(true);
            for (int i = 0; i < all.Length; i++)
            {
                Renderer r = all[i];
                if (r == null || !r.enabled || !r.gameObject.activeInHierarchy)
                    continue;
                if (r is ParticleSystemRenderer || r is LineRenderer || r is TrailRenderer)
                    continue;
                if (excludeSubtree != null && r.transform.IsChildOf(excludeSubtree))
                    continue;
                int rid = r.GetInstanceID();
                if (!seenRenderers.Add(rid))
                    continue;
                int entityIdx = ResolveEntityIdxForRenderer(r);
                outList.Add((entityIdx, r));
            }
        }
    }

    /// <summary>Walk parents to find Entity_{idx} root; else use renderer id for coloring.</summary>
    public int ResolveEntityIdxForRenderer(Renderer r)
    {
        if (r == null)
            return 0;

        Transform t = r.transform;
        Transform sceneRoot = GetOrCreateUnisisSceneRoot()?.transform;
        while (t != null && t != sceneRoot)
        {
            if (TryParseEntityIndexFromName(t.name, out int idx))
                return idx;
            foreach (var kv in entityMap)
            {
                if (kv.Value == null)
                    continue;
                if (t == kv.Value.transform || t.IsChildOf(kv.Value.transform))
                    return kv.Key;
            }
            t = t.parent;
        }

        return r.GetInstanceID();
    }

    static void AppendEntityRenderersForSemantic(
        int entityIdx,
        GameObject root,
        Transform excludeSubtree,
        System.Collections.Generic.List<(int entityIdx, Renderer renderer)> outList,
        System.Collections.Generic.HashSet<int> seenRenderers)
    {
        if (root == null || outList == null || seenRenderers == null)
            return;

        Renderer[] renderers = root.GetComponentsInChildren<Renderer>(true);
        for (int i = 0; i < renderers.Length; i++)
        {
            Renderer r = renderers[i];
            if (r == null || !r.enabled || !r.gameObject.activeInHierarchy)
                continue;
            if (r is ParticleSystemRenderer || r is LineRenderer || r is TrailRenderer)
                continue;
            if (excludeSubtree != null && r.transform.IsChildOf(excludeSubtree))
                continue;
            int rid = r.GetInstanceID();
            if (!seenRenderers.Add(rid))
                continue;
            outList.Add((entityIdx, r));
        }
    }

    /// <summary>
    /// Get link GameObject for an entity by entity index and link index (for camera sensor placement).
    /// </summary>
    public GameObject GetLinkGameObject(int entityIdx, int linkIdxLocal)
    {
        if (linkMap.ContainsKey(entityIdx) && linkMap[entityIdx].ContainsKey(linkIdxLocal))
            return linkMap[entityIdx][linkIdxLocal];
        return null;
    }

    /// <summary>
    /// Resolve entity / link from a physics raycast hit (Genesis spring-drag pick parity).
    /// </summary>
    public bool TryResolveRigidPick(RaycastHit hit, out int entityIdx, out int linkIdxLocal)
    {
        entityIdx = -1;
        linkIdxLocal = 0;
        if (hit.collider == null)
            return false;

        bool foundLink = false;
        Transform t = hit.collider.transform;
        for (int depth = 0; depth < 24 && t != null; depth++)
        {
            string name = t.name;
            if (!foundLink && name.StartsWith("Link_", StringComparison.Ordinal))
            {
                string rest = name.Substring(5);
                int underscore = rest.IndexOf('_');
                if (underscore > 0 && int.TryParse(rest.Substring(0, underscore), out linkIdxLocal))
                    foundLink = true;
            }

            if (name.StartsWith("Entity_", StringComparison.Ordinal))
            {
                string rest = name.Substring(7);
                int underscore = rest.IndexOf('_');
                if (underscore > 0 && int.TryParse(rest.Substring(0, underscore), out entityIdx))
                    return entityIdx >= 0;
            }

            t = t.parent;
        }

        entityIdx = FindEntityIndexFromObject(hit.collider.gameObject);
        return entityIdx >= 0;
    }

    int FindEntityIndexFromObject(GameObject go)
    {
        Transform current = go.transform;
        int depth = 0;
        while (current != null && depth < 12)
        {
            string name = current.name;
            if (name.StartsWith("Entity_", StringComparison.Ordinal))
            {
                string rest = name.Substring(7);
                int underscore = rest.IndexOf('_');
                if (underscore > 0 && int.TryParse(rest.Substring(0, underscore), out int idx))
                    return idx;
            }
            current = current.parent;
            depth++;
        }
        return -1;
    }

    /// <summary>Resolve link by MJCF/URDF name when <paramref name="linkIdxLocal"/> lookup fails.</summary>
    public GameObject GetLinkGameObjectByName(int entityIdx, string linkName)
    {
        if (string.IsNullOrEmpty(linkName) || !linkMap.TryGetValue(entityIdx, out var dict))
            return null;

        string suffix = "_" + linkName;
        foreach (var kv in dict)
        {
            GameObject go = kv.Value;
            if (go == null)
                continue;
            if (go.name.EndsWith(suffix, System.StringComparison.Ordinal))
                return go;
        }

        return null;
    }

    /// <summary>True when <paramref name="t"/> is under UnisisScene or a mirage render clone owned by this Sync.</summary>
    public bool IsTransformUnderUnisisScene(Transform t)
    {
        if (t == null) return false;
        Transform root = GetOrCreateUnisisSceneRoot().transform;
        if (t == root || t.IsChildOf(root))
            return true;

        MirageRenderClone mirage = t.GetComponentInParent<MirageRenderClone>();
        if (mirage == null)
            return false;
        Sync owner = mirage.GetComponentInParent<Sync>();
        return owner == this;
    }

    /// <summary>
    /// Whether the entity is a scene robot (<c>robot: true</c> in YAML).
    /// Libero/MJCF props also sync as <c>shape_type == "robot"</c> for link articulation but must not
    /// appear in the robot-only preview unless they carry the <c>robot</c> tag from Python.
    /// </summary>
    public bool IsRobotEntity(int entityIdx)
    {
        GameObject go = GetEntityGameObject(entityIdx);
        if (go != null)
        {
            UnisisObject uo = go.GetComponent<UnisisObject>();
            if (uo?.tags != null && uo.tags.Length > 0)
            {
                for (int i = 0; i < uo.tags.Length; i++)
                {
                    if (string.Equals(uo.tags[i], "robot", System.StringComparison.OrdinalIgnoreCase))
                        return true;
                }
                return false;
            }
        }

        // Legacy fallback before tags are synced.
        return entityShapeTypeMap.TryGetValue(entityIdx, out string shape) &&
               string.Equals(shape, "robot", System.StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>Fill <paramref name="results"/> with entity indices that are robots and have a scene root.</summary>
    public void CollectRobotEntityIndices(System.Collections.Generic.List<int> results)
    {
        if (results == null) return;
        results.Clear();
        var seen = new System.Collections.Generic.HashSet<int>();
        foreach (var kv in entityShapeTypeMap)
        {
            if (!IsRobotEntity(kv.Key)) continue;
            if (GetEntityGameObject(kv.Key) == null) continue;
            if (seen.Add(kv.Key))
                results.Add(kv.Key);
        }

        Transform root = GetOrCreateUnisisSceneRoot().transform;
        for (int i = 0; i < root.childCount; i++)
        {
            Transform child = root.GetChild(i);
            if (child == null) continue;
            if (!TryParseEntityIndexFromName(child.gameObject.name, out int idx)) continue;
            if (!IsRobotEntity(idx)) continue;
            if (GetEntityGameObject(idx) == null) continue;
            if (seen.Add(idx))
                results.Add(idx);
        }
    }

    /// <summary>Parse <c>Entity_{idx}_...</c> from a synced entity root name.</summary>
    public static bool TryParseEntityIndexFromName(string objectName, out int entityIdx)
    {
        entityIdx = -1;
        if (string.IsNullOrEmpty(objectName) || !objectName.StartsWith("Entity_"))
            return false;
        string[] parts = objectName.Split('_');
        return parts.Length >= 2 && int.TryParse(parts[1], out entityIdx);
    }

    /// <summary>Extract YAML entity id from root name <c>Entity_{idx}_{id}</c>.</summary>
    public static bool TryExtractEntityIdFromRootName(string rootName, out string entityId)
    {
        entityId = null;
        if (!TryParseEntityIndexFromName(rootName, out int idx))
            return false;
        string prefix = $"Entity_{idx}_";
        if (string.IsNullOrEmpty(rootName) || !rootName.StartsWith(prefix, System.StringComparison.Ordinal))
            return false;
        entityId = rootName.Substring(prefix.Length);
        return !string.IsNullOrEmpty(entityId);
    }

    /// <summary>Number of entity roots currently synced for this scene.</summary>
    public int SyncedEntityCount => entityMap.Count;

    /// <summary>Task description from connections.yaml for this Sync instance.</summary>
    public string GetConnectionTaskDescription()
    {
        UnisisConnectionEntry entry = ResolveConnectionEntry();
        return entry != null && !string.IsNullOrWhiteSpace(entry.task)
            ? entry.task.Trim()
            : string.Empty;
    }

    /// <summary>Target keyword(s) from connections.yaml (substring match for the Target UI row).</summary>
    public string GetConnectionTargetKeyword()
    {
        UnisisConnectionEntry entry = ResolveConnectionEntry();
        return entry != null && !string.IsNullOrWhiteSpace(entry.target)
            ? entry.target.Trim()
            : string.Empty;
    }

    /// <summary>
    /// Best-effort target/distractor labels from synced entity ids and tags already on Unity.
    /// Target/Others are reliable only when scene YAML tags entities (e.g. target, distractor).
    /// </summary>
    public bool TryBuildTaskPanelEntityInfo(out string target, out string others)
    {
        CollectTaskPanelOthersEntityIndices(null, out target, out System.Collections.Generic.List<string> othersIds);
        others = FormatTaskPanelEntityIds(othersIds);
        return !string.IsNullOrEmpty(target) || othersIds.Count > 0;
    }

    static string FormatTaskPanelEntityIds(System.Collections.Generic.List<string> ids)
    {
        if (ids == null || ids.Count == 0)
            return string.Empty;
        ids.Sort(System.StringComparer.Ordinal);
        return string.Join(", ", ids);
    }

    void CollectTaskPanelEntityClassifications(
        System.Collections.Generic.List<string> targetIds,
        System.Collections.Generic.List<string> distractorIds,
        System.Collections.Generic.List<string> manipulableIds)
    {
        if (targetIds != null)
            targetIds.Clear();
        if (distractorIds != null)
            distractorIds.Clear();
        if (manipulableIds != null)
            manipulableIds.Clear();

        foreach (var kv in entityMap)
        {
            int entityIdx = kv.Key;
            GameObject root = kv.Value;
            if (root == null || !root.activeInHierarchy)
                continue;
            if (!TryExtractEntityIdFromRootName(root.name, out string entityId))
                continue;
            if (IsSceneFixtureEntityId(entityId))
                continue;
            if (IsRobotEntity(entityIdx))
                continue;

            UnisisObject uo = root.GetComponent<UnisisObject>();
            string[] tags = uo != null ? uo.tags : null;
            if (HasEntityTag(tags, "hidden"))
                continue;
            if (TryGetEntityShapeType(entityIdx, out string shapeType) &&
                string.Equals(shapeType, "plane", System.StringComparison.OrdinalIgnoreCase))
                continue;

            if (HasEntityTag(tags, "target", "goal", "goal_object", "grasp_target", "task_target"))
            {
                targetIds?.Add(entityId);
                continue;
            }

            if (HasEntityTag(tags, "distractor", "distraction", "other", "others"))
            {
                distractorIds?.Add(entityId);
                continue;
            }

            manipulableIds?.Add(entityId);
        }

        targetIds?.Sort(System.StringComparer.Ordinal);
        distractorIds?.Sort(System.StringComparer.Ordinal);
        manipulableIds?.Sort(System.StringComparer.Ordinal);
    }

    /// <summary>Entity indices for the Others task-panel row (same rules as <see cref="TryBuildTaskPanelEntityInfo"/>).</summary>
    public void CollectTaskPanelOthersEntityIndices(System.Collections.Generic.List<int> outEntityIndices)
    {
        CollectTaskPanelOthersEntityIndices(outEntityIndices, out _, out _);
    }

    void CollectTaskPanelOthersEntityIndices(
        System.Collections.Generic.List<int> outEntityIndices,
        out string target,
        out System.Collections.Generic.List<string> othersIds)
    {
        target = string.Empty;
        othersIds = new System.Collections.Generic.List<string>();

        var targetIds = new System.Collections.Generic.List<string>();
        var distractorIds = new System.Collections.Generic.List<string>();
        var manipulableIds = new System.Collections.Generic.List<string>();
        CollectTaskPanelEntityClassifications(targetIds, distractorIds, manipulableIds);

        if (distractorIds.Count > 0)
            othersIds.AddRange(distractorIds);
        else if (targetIds.Count > 0)
        {
            for (int i = 0; i < manipulableIds.Count; i++)
            {
                if (!targetIds.Contains(manipulableIds[i]))
                    othersIds.Add(manipulableIds[i]);
            }
        }
        else
            othersIds.AddRange(manipulableIds);

        othersIds.Sort(System.StringComparer.Ordinal);
        target = targetIds.Count > 0 ? string.Join(", ", targetIds) : string.Empty;

        if (outEntityIndices == null)
            return;

        outEntityIndices.Clear();
        var wanted = new System.Collections.Generic.HashSet<string>(othersIds, System.StringComparer.OrdinalIgnoreCase);
        foreach (var kv in entityMap)
        {
            GameObject root = kv.Value;
            if (root == null)
                continue;
            if (!TryExtractEntityIdFromRootName(root.name, out string entityId))
                continue;
            if (wanted.Contains(entityId))
                outEntityIndices.Add(kv.Key);
        }

        outEntityIndices.Sort();
    }

    /// <summary>Find synced entity index by YAML entity id (e.g. alphabet_soup_1).</summary>
    public bool TryFindEntityIndexById(string entityId, out int entityIdx)
    {
        entityIdx = -1;
        if (string.IsNullOrWhiteSpace(entityId))
            return false;

        foreach (var kv in entityMap)
        {
            GameObject root = kv.Value;
            if (root == null)
                continue;
            if (TryExtractEntityIdFromRootName(root.name, out string id) &&
                string.Equals(id, entityId.Trim(), System.StringComparison.Ordinal))
            {
                entityIdx = kv.Key;
                return true;
            }
        }

        return false;
    }

    static bool IsSceneFixtureEntityId(string entityId)
    {
        if (string.IsNullOrEmpty(entityId))
            return true;
        string lower = entityId.ToLowerInvariant();
        return lower == "floor"
               || lower == "ground"
               || lower == "wall"
               || lower == "ceiling"
               || lower == "table"
               || lower.StartsWith("scene_", System.StringComparison.Ordinal);
    }

    static bool HasEntityTag(string[] tags, params string[] keys)
    {
        if (tags == null || tags.Length == 0 || keys == null || keys.Length == 0)
            return false;
        for (int i = 0; i < tags.Length; i++)
        {
            if (string.IsNullOrEmpty(tags[i]))
                continue;
            for (int k = 0; k < keys.Length; k++)
            {
                if (string.Equals(tags[i], keys[k], System.StringComparison.OrdinalIgnoreCase))
                    return true;
            }
        }
        return false;
    }

    /// <summary>World pose for the overview camera when this scene is selected.</summary>
    public bool TryGetObservationViewPose(out Vector3 worldPosition, out Quaternion worldRotation)
    {
        return TryGetObservationViewPose(null, out worldPosition, out worldRotation);
    }

    /// <summary>
    /// Focus scene A: offsets in A's local space (rotates with mirage yaw); camera always looks at lookAt.
    /// </summary>
    public bool TryGetObservationViewPose(Transform focusRoot, out Vector3 worldPosition, out Quaternion worldRotation)
    {
        worldPosition = default;
        worldRotation = Quaternion.identity;
        if (!enableObservationViewOnSelect)
            return false;

        RefreshFocusSettingsFromConnectionManager();

        if (_useLegacyObservationPose)
        {
            worldPosition = transform.TransformPoint(observationViewLocalPosition);
            worldRotation = NormalizeQuaternion(transform.rotation * observationViewLocalRotation);
            return true;
        }

        focusRoot = ResolveFocusRoot(focusRoot);
        if (focusRoot == null)
            return false;

        Quaternion targetRot = focusRoot.rotation;
        Vector3 targetWorldPos = focusRoot.position;
        Vector3 lookAt = targetWorldPos + targetRot * focusLookAtWorldOffset;
        worldPosition = targetWorldPos + targetRot * focusCameraWorldOffset;

        Vector3 forward = lookAt - worldPosition;
        if (forward.sqrMagnitude < 1e-8f)
            worldRotation = targetRot;
        else
            worldRotation = Quaternion.LookRotation(forward.normalized, Vector3.up);

        if (showDebugLog)
        {
            Debug.Log(
                $"{LogTag()} Focus A={focusRoot.name} pos={targetWorldPos} rot={targetRot.eulerAngles} " +
                $"cam={worldPosition} lookAt={lookAt} dist={Vector3.Distance(worldPosition, lookAt):F2}");
        }

        return true;
    }

    /// <summary>Lab background (e.g. LabEnvironment :6000) — not a focusable workstation.</summary>
    public bool IsBackgroundSceneConnection()
    {
        return UnisisConnectionSceneLabels.IsBackgroundConnection(ResolveConnectionEntry());
    }

    bool WantsEntityPhysicsColliders()
    {
        return enableMeshColliders && !IsBackgroundSceneConnection();
    }

    bool WantsScreenPickColliders()
    {
        return !enableMeshColliders && !IsBackgroundSceneConnection();
    }

    bool _workstationSceneHiddenByFocus;

    /// <summary>True when another workstation is focused and this scene is hidden.</summary>
    public bool WorkstationSceneHiddenByFocus => _workstationSceneHiddenByFocus;

    /// <summary>Hide or show this workstation's UnisisScene + mirage mounts during scene focus.</summary>
    public void SetWorkstationSceneHiddenByFocus(bool hidden, bool forceApply = false)
    {
        if (IsBackgroundSceneConnection())
            return;
        if (!forceApply && _workstationSceneHiddenByFocus == hidden)
            return;
        _workstationSceneHiddenByFocus = hidden;
        ApplyWorkstationSceneFocusVisibility();
    }

    /// <summary>
    /// Within the focused workstation: show only the picked root (UnisisScene or one mirage mount).
    /// </summary>
    public void ApplyWithinSyncFocusIsolation(Transform focusedRoot)
    {
        if (IsBackgroundSceneConnection() || _workstationSceneHiddenByFocus)
            return;

        GameObject sceneRootGo = ResolveUnisisSceneRootObject();
        Transform mainRoot = sceneRootGo != null ? sceneRootGo.transform : null;
        if (focusedRoot == null)
            focusedRoot = mainRoot;

        bool showMain = focusedRoot == mainRoot;
        if (sceneRootGo != null)
            sceneRootGo.SetActive(showMain);

        Transform mirageMounts = FindDirectChild(transform, SyncMirageRenderer.MountsRootName);
        if (mirageMounts == null)
            return;

        if (showMain)
        {
            mirageMounts.gameObject.SetActive(false);
            return;
        }

        mirageMounts.gameObject.SetActive(true);
        for (int i = 0; i < mirageMounts.childCount; i++)
        {
            Transform mount = mirageMounts.GetChild(i);
            if (mount != null)
                mount.gameObject.SetActive(mount == focusedRoot);
        }
    }

    public void ClearWithinSyncFocusIsolation()
    {
        GameObject sceneRootGo = ResolveUnisisSceneRootObject();
        if (sceneRootGo != null)
            sceneRootGo.SetActive(true);

        Transform mirageMounts = FindDirectChild(transform, SyncMirageRenderer.MountsRootName);
        if (mirageMounts != null)
        {
            mirageMounts.gameObject.SetActive(true);
            for (int i = 0; i < mirageMounts.childCount; i++)
            {
                Transform mount = mirageMounts.GetChild(i);
                if (mount != null)
                    mount.gameObject.SetActive(true);
            }
        }
    }

    GameObject ResolveUnisisSceneRootObject()
    {
        if (unisisSceneRoot != null)
            return unisisSceneRoot;
        Transform existing = FindDirectChild(transform, UnisisSceneRootName);
        return existing != null ? existing.gameObject : null;
    }

    void ApplyWorkstationSceneFocusVisibility()
    {
        bool visible = !_workstationSceneHiddenByFocus;

        GameObject sceneRoot = ResolveUnisisSceneRootObject();
        if (sceneRoot != null)
            sceneRoot.SetActive(visible);

        Transform mirageMounts = FindDirectChild(transform, SyncMirageRenderer.MountsRootName);
        if (mirageMounts != null)
            mirageMounts.gameObject.SetActive(visible);

        UnisisConnectionSceneLabels.RefreshAllBoardVisibility();
    }

    public static Transform FindDirectChild(Transform parent, string childName)
    {
        if (parent == null || string.IsNullOrEmpty(childName))
            return null;
        for (int i = 0; i < parent.childCount; i++)
        {
            Transform child = parent.GetChild(i);
            if (child != null && child.name == childName)
                return child;
        }
        return null;
    }

    UnisisConnectionEntry ResolveConnectionEntry()
    {
        UnisisConnectionManager mgr = UnisisConnectionManager.Instance;
        if (mgr != null)
        {
            UnisisConnectionEntry entry = mgr.FindEntryByPort(localPort);
            if (entry != null)
                return entry;
        }

        return new UnisisConnectionEntry
        {
            label = string.IsNullOrWhiteSpace(runtimeConfigKey) ? gameObject.name : runtimeConfigKey,
            cacheProfile = GetActiveClientCacheProfile() ?? "",
            port = localPort,
        };
    }

    /// <summary>Resolve focus root from a physics pick (UnisisScene or mirage mount).</summary>
    public Transform ResolveFocusRootFromPick(Transform hitTransform)
    {
        if (hitTransform == null)
            return ResolveFocusRoot(null);

        if (MirageRenderClone.IsMiragePick(hitTransform))
        {
            Transform mount = SyncMirageRenderer.ResolveMountRootFromHit(hitTransform);
            if (mount != null)
                return mount;
        }

        return GetOrCreateUnisisSceneRoot()?.transform;
    }

    Transform ResolveFocusRoot(Transform focusRoot)
    {
        if (focusRoot != null)
            return focusRoot;
        return GetOrCreateUnisisSceneRoot()?.transform;
    }

    static bool TryComputeFocusBoundsCenter(Transform root, out Vector3 center)
    {
        center = root != null ? root.position : Vector3.zero;
        if (root == null)
            return false;

        Bounds? merged = null;
        Renderer[] renderers = root.GetComponentsInChildren<Renderer>(true);
        for (int i = 0; i < renderers.Length; i++)
        {
            Renderer r = renderers[i];
            if (r == null || !r.enabled || !r.gameObject.activeInHierarchy)
                continue;

            if (!merged.HasValue)
                merged = r.bounds;
            else
            {
                Bounds b = merged.Value;
                b.Encapsulate(r.bounds);
                merged = b;
            }
        }

        if (!merged.HasValue)
            return false;

        center = merged.Value.center;
        return true;
    }

    static Quaternion NormalizeQuaternion(Quaternion q)
    {
        if (q.x == 0f && q.y == 0f && q.z == 0f && q.w == 0f)
            return Quaternion.identity;
        return q.normalized;
    }

    /// <summary>Set default Sync only if none is assigned yet (first connected / first scene).</summary>
    public static void RegisterAsDefaultSyncIfUnset(Sync candidate)
    {
        if (candidate == null) return;
        if (s_defaultSync != null) return;
        SetDefaultSync(candidate);
    }

    public static void SetDefaultSync(Sync candidate)
    {
        SetDefaultSync(candidate, forceNotify: false);
    }

    /// <param name="forceNotify">True when the user clicked this scene again — still refresh camera UI.</param>
    public static void SetDefaultSync(Sync candidate, bool forceNotify)
    {
        if (candidate == null) return;
        bool changed = s_defaultSync != candidate;
        if (!changed && !forceNotify) return;

        s_defaultSync = candidate;
        if (candidate.showDebugLog)
            Debug.Log($"[Sync] Default Sync set to {candidate.gameObject.name} (#{candidate.GetInstanceID()}) changed={changed} force={forceNotify}");
        DefaultSyncChanged?.Invoke(s_defaultSync);

        if (UnisisConnectionLoadGate.IsInitialQueueActive && !forceNotify)
        {
            if (changed)
                candidate.QueueEndMeshBuildPresentationSideEffects();
            return;
        }

        if (changed)
            UnisisMaterialOverrideStore.ReloadForSync(candidate);

        candidate.TryApplyStoredMaterialOverrides();
        candidate.RefreshCameraSensorViews();
        candidate.RefreshTactileSensorViews();
        candidate.RefreshRobotTelemetry();
    }

    /// <summary>Re-push camera_sensors to this instance's CameraSensorViewUi (e.g. after scene click).</summary>
    public void RefreshCameraSensorViews()
    {
        ReapplyStoredCameraSensors("scene selected");
    }

    /// <summary>Re-push tactile_sensors to this instance's TactileSensorViewUi (e.g. after scene click).</summary>
    public void RefreshTactileSensorViews()
    {
        ReapplyStoredTactileSensors("scene selected");
    }

    static void ClearDefaultSyncOnPark(Sync instance)
    {
        if (instance == null || s_defaultSync != instance)
            return;
        s_defaultSync = null;
        UnisisConnectionManager manager = UnisisConnectionManager.Instance;
        if (manager != null)
        {
            Sync replacement = manager.FindFirstConnectedSync(instance);
            if (replacement != null)
            {
                SetDefaultSync(replacement);
                return;
            }
        }
        if (!UnisisConnectionLoadGate.IsInitialQueueActive)
            Debug.Log("[Sync] Default Sync cleared (no connected instance).");
        DefaultSyncChanged?.Invoke(null);
    }

    static void ClearDefaultSyncIf(Sync instance)
    {
        if (s_defaultSync != instance) return;
        s_defaultSync = null;

        UnisisConnectionManager manager = UnisisConnectionManager.Instance;
        if (manager != null)
        {
            Sync replacement = manager.FindFirstConnectedSync(instance);
            if (replacement != null)
            {
                SetDefaultSync(replacement);
                return;
            }
        }

        Sync[] all = FindObjectsOfType<Sync>(true);
        for (int i = 0; i < all.Length; i++)
        {
            if (all[i] == null || all[i] == instance || !all[i].IsConnected()) continue;
            SetDefaultSync(all[i]);
            return;
        }
        if (!UnisisConnectionLoadGate.IsInitialQueueActive)
            Debug.Log("[Sync] Default Sync cleared (no connected instance).");
        DefaultSyncChanged?.Invoke(null);
    }

    void RegisterAsDefaultSyncIfUnset()
    {
        RegisterAsDefaultSyncIfUnset(this);
    }

    bool _robotPreviewRefreshQueued;

    void NotifyRobotPreviewUiRefresh()
    {
        _robotPreviewRefreshQueued = true;
    }

    void FlushQueuedRobotPreviewUiRefresh()
    {
        if (!_robotPreviewRefreshQueued)
            return;
        _robotPreviewRefreshQueued = false;

        if (UnisisConnectionLoadGate.IsInitialQueueActive)
            return;

        RobotScenePreviewUi[] previews = GetComponentsInChildren<RobotScenePreviewUi>(true);
        for (int i = 0; i < previews.Length; i++)
        {
            RobotScenePreviewUi p = previews[i];
            if (p != null)
                p.RefreshRobotPreview();
        }
    }

    GameObject GetOrCreateEntity(int idx, string name, string shapeType, ShapeParams shapeParams)
    {
        // If mesh data has already been received, return the root GameObject directly
        if (meshDataReceived.ContainsKey(idx) && meshDataReceived[idx])
        {
            return GetOrCreateEntityRoot(idx, name);
        }
        
        if (entityMap.ContainsKey(idx))
        {
            return entityMap[idx];
        }

        // Create new GameObject (instance-local; do not search globally)
        GameObject go = null;
        Transform root = GetOrCreateUnisisSceneRoot().transform;
        string exactName = $"Entity_{idx}_{name}";
        for (int i = 0; i < root.childCount; i++)
        {
            Transform child = root.GetChild(i);
            if (child != null && child.name == exactName)
            {
                go = child.gameObject;
                break;
            }
        }
        if (go == null)
        {
            go = new GameObject(exactName);
            go.transform.SetParent(root, false);

            // Create corresponding geometry based on shape type
            GameObject shapeObject = null;

            if (shapeType == "box" && shapeParams != null && shapeParams.size != null && shapeParams.size.Length >= 3)
            {
                float sx = shapeParams.size[0], sy = shapeParams.size[1], sz = shapeParams.size[2];
                shapeObject = GameObject.CreatePrimitive(PrimitiveType.Cube);
                SetLayerRecursively(shapeObject, gameObject.layer);
                shapeObject.transform.localScale = new Vector3(sx, sz, sy);
            }
            else if (shapeType == "sphere" && shapeParams != null)
            {
                shapeObject = GameObject.CreatePrimitive(PrimitiveType.Sphere);
                SetLayerRecursively(shapeObject, gameObject.layer);
                float radius = shapeParams.radius > 0 ? shapeParams.radius : 0.5f;
                shapeObject.transform.localScale = Vector3.one * (radius * 2.0f); // Sphere default radius is 0.5
            }
            else if (shapeType == "cylinder" && shapeParams != null)
            {
                shapeObject = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
                SetLayerRecursively(shapeObject, gameObject.layer);
                float radius = shapeParams.radius > 0 ? shapeParams.radius : 0.5f;
                float height = shapeParams.height > 0 ? shapeParams.height : 1.0f;
                // Cylinder default is height 2, radius 0.5
                shapeObject.transform.localScale = new Vector3(
                    radius * 2.0f,
                    height * 0.5f,  // Height needs to be divided by 2
                    radius * 2.0f
                );
            }
            else if (shapeType == "plane")
            {
                // Genesis plane: render as Unity Plane (10x10 default); scale from shape_params.size.
                shapeObject = GameObject.CreatePrimitive(PrimitiveType.Plane);
                SetLayerRecursively(shapeObject, gameObject.layer);
                float sx = 10f;
                float sz = 10f;
                if (shapeParams != null && shapeParams.size != null && shapeParams.size.Length >= 2)
                {
                    sx = Mathf.Max(0.01f, shapeParams.size[0]);
                    sz = Mathf.Max(0.01f, shapeParams.size[1]);
                }
                else if (shapeParams != null && shapeParams.size != null && shapeParams.size.Length >= 1)
                {
                    sx = sz = Mathf.Max(0.01f, shapeParams.size[0]);
                }
                // Unity default Plane is 10 units; match Genesis (x, z) extent with axis swap used for boxes.
                shapeObject.transform.localScale = new Vector3(sx / 10f, 1f, sz / 10f);
            }
            else if (shapeType == "robot")
            {
                // Robot type, waiting for mesh data
                if (showDebugLog)
                {
                    Debug.Log($"[Sync] Robot entity {idx} waiting for mesh data...");
                }
            }
            else if (shapeType == "mesh")
            {
                // Mesh type - try to load the actual mesh
                if (showDebugLog)
                {
                    Debug.Log($"[Sync] Mesh entity {idx} ({name}) - attempting to load mesh");
                }

                // For now, create a small cube as placeholder until mesh loading is implemented
                // TODO: Implement proper OBJ file loading from Genesis assets
                shapeObject = GameObject.CreatePrimitive(PrimitiveType.Cube);
                SetLayerRecursively(shapeObject, gameObject.layer);
                shapeObject.transform.localScale = Vector3.one * 0.1f;  // Small cube instead of large sphere

                // Set color to distinguish from other objects
                Renderer renderer = shapeObject.GetComponent<Renderer>();
                if (renderer != null)
                {
                    renderer.material.color = Color.green;  // Green for mesh entities
                }
            }
            else
            {
                // Default to sphere (for other unknown types)
                shapeObject = GameObject.CreatePrimitive(PrimitiveType.Sphere);
                SetLayerRecursively(shapeObject, gameObject.layer);
                shapeObject.transform.localScale = Vector3.one * 0.5f;
            }
            
            if (shapeObject != null)
            {
                if (IsBackgroundSceneConnection() || !enableMeshColliders)
                    RemoveDefaultPrimitiveCollider(shapeObject);
                shapeObject.transform.SetParent(go.transform, false);
                shapeObject.transform.localPosition = Vector3.zero;
                
                // Set material for distinction
                Renderer renderer = shapeObject.GetComponent<Renderer>();
                if (renderer != null)
                {
                    // Try to use predefined material first
                    Material selectedMaterial = GetMaterialForShape(shapeType);
                    if (selectedMaterial != null)
                    {
                        // Use predefined material
                        renderer.material = selectedMaterial;
                    }
                    else
                    {
                        // Fallback: create material with default colors (pipeline-aware or defaultMeshMaterial)
                        Material mat = CreateOrCloneMeshMaterial();

                        // Plane uses dark gray, other shapes use HSV colors
                        Color shapeColor;
                        if (shapeType == "plane")
                        {
                            // Opaque default; SceneState surface_color overwrites via ApplyEntityColor.
                            shapeColor = new Color(0.8f, 0.76f, 0.64f, 1.0f);
                        }
                        else
                        {
                            float hue = (idx * 0.1f) % 1.0f;
                            shapeColor = Color.HSVToRGB(hue, 0.8f, 1.0f);
                        }

                        // URP uses _BaseColor
                        if (mat.HasProperty("_BaseColor"))
                        {
                            mat.SetColor("_BaseColor", shapeColor);
                        }
                        else
                        {
                            mat.color = shapeColor; // Fallback support
                        }

                        renderer.material = mat;
                    }
                }
            }
            
            if (showDebugLog)
            {
                Debug.Log($"[Sync] Created new entity GameObject: Entity_{idx}_{name}, Shape: {shapeType}");
            }

            MarkMirageDirty();
        }

        entityMap[idx] = go;
        return go;
    }

    /// <summary>
    /// Get material for shape type
    /// </summary>
    Material GetMaterialForShape(string shapeType)
    {
        switch (shapeType.ToLower())
        {
            case "box":
            case "cube":
                return boxMaterial;
            case "sphere":
                return sphereMaterial;
            case "cylinder":
                return cylinderMaterial;
            default:
                return null;
        }
    }

    /// <summary>
    /// Get the first matching material from tagMaterialOverrides for the given tag list; returns null if no match.
    /// </summary>
    Material GetMaterialForTags(string[] tags)
    {
        if (tags == null || tagMaterialOverrides == null || tagMaterialOverrides.Count == 0)
            return null;
        for (int i = 0; i < tagMaterialOverrides.Count; i++)
        {
            var entry = tagMaterialOverrides[i];
            if (entry == null || string.IsNullOrEmpty(entry.tag) || entry.material == null)
                continue;
            for (int t = 0; t < tags.Length; t++)
            {
                if (string.Equals(entry.tag, tags[t], StringComparison.OrdinalIgnoreCase))
                    return entry.material;
            }
        }
        return null;
    }

    /// <summary>
    /// Apply material to all Renderers on the GameObject and its children based on entity tags (only when a tag matches tagMaterialOverrides).
    /// Do not call this for entities that already received mesh_data — it would replace per-geom synced materials.
    /// </summary>
    void ApplyMaterialByTags(GameObject go, string[] tags)
    {
        Material mat = GetMaterialForTags(tags);
        if (mat == null)
            return;
        Renderer[] renderers = go.GetComponentsInChildren<Renderer>(true);
        for (int i = 0; i < renderers.Length; i++)
        {
            renderers[i].material = mat;
        }
    }

    void ApplyEntityColor(GameObject go, float[] color)
    {
        if (go == null || color == null || color.Length < 3)
            return;
        float r = color[0];
        float g = color[1];
        float b = color[2];
        float a = color.Length >= 4 ? color[3] : 1.0f;
        Color c = new Color(r, g, b, a);
        Renderer[] renderers = go.GetComponentsInChildren<Renderer>(true);
        for (int i = 0; i < renderers.Length; i++)
        {
            Material mat = renderers[i].material;
            if (mat == null)
                continue;
            if (mat.HasProperty("_BaseColor"))
                mat.SetColor("_BaseColor", c);
            else
                mat.color = c;
        }
    }

    /// <summary>
    /// Add grid lines to plane for easier observation of object movement
    /// </summary>
    void AddGridLinesToPlane(GameObject planeObject, float planeSize)
    {
        // Create grid lines container
        GameObject gridContainer = new GameObject("GridLines");
        gridContainer.transform.SetParent(planeObject.transform);
        gridContainer.transform.localPosition = Vector3.zero;
        gridContainer.transform.localRotation = Quaternion.identity;
        gridContainer.transform.localScale = Vector3.one;

        // Grid line parameters
        float gridSpacing = 1.0f; // One line per 1 unit
        float lineWidth = 0.02f; // Line width
        Color gridColor = new Color(0.3f, 0.3f, 0.3f, 0.8f); // Dark gray, semi-transparent
        
        int lineCount = 0;
        float halfSize = planeSize * 0.5f;
        int numLines = Mathf.CeilToInt(planeSize / gridSpacing) + 1;
        
        // Create X-direction grid lines (along Z-axis direction)
        for (int i = 0; i < numLines; i++)
        {
            float x = -halfSize + i * gridSpacing;
            if (x > halfSize + 0.01f) break;

            GameObject lineObj = new GameObject($"GridLine_X_{i}");
            lineObj.transform.SetParent(gridContainer.transform);
            lineObj.transform.localPosition = Vector3.zero;
            lineObj.transform.localRotation = Quaternion.identity;

            LineRenderer lr = lineObj.AddComponent<LineRenderer>();
            lr.material = CreateOrCloneLineMaterial();
            lr.startColor = gridColor;
            lr.endColor = gridColor;
            lr.startWidth = lineWidth;
            lr.endWidth = lineWidth;
            lr.useWorldSpace = false;
            lr.positionCount = 2;

            // Set line start and end points (in plane coordinate system, Y=0, X and Z within range)
            lr.SetPosition(0, new Vector3(x, 0.01f, -halfSize)); // Slightly elevated to avoid z-fighting
            lr.SetPosition(1, new Vector3(x, 0.01f, halfSize));

            lineCount++;
        }

        // Create Z-direction grid lines (along X-axis direction)
        for (int i = 0; i < numLines; i++)
        {
            float z = -halfSize + i * gridSpacing;
            if (z > halfSize + 0.01f) break;

            GameObject lineObj = new GameObject($"GridLine_Z_{i}");
            lineObj.transform.SetParent(gridContainer.transform);
            lineObj.transform.localPosition = Vector3.zero;
            lineObj.transform.localRotation = Quaternion.identity;

            LineRenderer lr = lineObj.AddComponent<LineRenderer>();
            lr.material = CreateOrCloneLineMaterial();
            lr.startColor = gridColor;
            lr.endColor = gridColor;
            lr.startWidth = lineWidth;
            lr.endWidth = lineWidth;
            lr.useWorldSpace = false;
            lr.positionCount = 2;

            // Set line start and end points
            lr.SetPosition(0, new Vector3(-halfSize, 0.01f, z));
            lr.SetPosition(1, new Vector3(halfSize, 0.01f, z));

            lineCount++;
        }
    }

    /// <summary>
    /// Capture a Unity-rendered frame from the built-in sensor RenderTexture and send it back to Python.
    /// The payload is raw RGB bytes base64-encoded (format="rgb24") so Python can reshape without image codecs.
    /// </summary>
    void CaptureAndSendCameraFrame(CameraFrameRequestMessage req)
    {
        if (req == null || string.IsNullOrEmpty(req.handle_id) || string.IsNullOrEmpty(req.request_id))
            return;

        CameraFrameResponseMessage resp = new CameraFrameResponseMessage();
        resp.type = "camera_frame";
        resp.handle_id = req.handle_id;
        resp.request_id = req.request_id;
        resp.format = string.IsNullOrEmpty(req.format) ? "rgb24" : req.format;

        try
        {
            CameraSensorViewUi camUi = ResolveCameraSensorViewUi();
            if (camUi == null)
            {
                resp.error = "camera_sensor_view_ui_not_found";
                SendJsonLine(resp);
                return;
            }

            RenderTexture rt = camUi.GetRenderTexture(req.handle_id);
            if (rt == null)
            {
                resp.error = "render_texture_not_found";
                SendJsonLine(resp);
                return;
            }

            int w = rt.width;
            int h = rt.height;
            if (w <= 0 || h <= 0)
            {
                resp.error = "invalid_render_texture_size";
                SendJsonLine(resp);
                return;
            }

            RenderTexture prev = RenderTexture.active;
            RenderTexture.active = rt;

            // RGB24, no mipmaps
            Texture2D tex = new Texture2D(w, h, TextureFormat.RGB24, false);
            tex.ReadPixels(new Rect(0, 0, w, h), 0, 0);
            tex.Apply(false, false);

            byte[] raw = tex.GetRawTextureData();
            resp.width = w;
            resp.height = h;
            resp.channels = 3;
            resp.data_b64 = Convert.ToBase64String(raw);

            RenderTexture.active = prev;
            Destroy(tex);

            SendJsonLine(resp);
        }
        catch (Exception e)
        {
            resp.error = "exception:" + e.GetType().Name;
            SendJsonLine(resp);
        }
    }

    void SendJsonLine(object obj)
    {
        if (!IsConnected() || stream == null)
            return;
        try
        {
            string json = JsonUtility.ToJson(obj);
            byte[] data = System.Text.Encoding.UTF8.GetBytes(json + "\n");
            lock (streamLock)
            {
                stream.Write(data, 0, data.Length);
            }
        }
        catch (Exception)
        {
            // Ignore errors when sending response
        }
    }

    // Compact FPS / traffic / mode (bottom-left). Only HUD — no world-space duplicate.
    void OnGUI()
    {
        if (!showFPS)
            return;
        if (Event.current == null || Event.current.type != EventType.Repaint)
            return;
        if (GUI.skin == null)
            return;

        float fps = Mathf.Round(fpsAccum);
        string mode = interactionControlMode.ToString();
        if (interactionControlMode == InteractionControlMode.Joint)
            mode = "Hand Guiding";
        else if (interactionControlMode == InteractionControlMode.Interaction)
        {
            InteractionUI ui = cachedInteractionUI != null
                ? cachedInteractionUI
                : GetComponent<InteractionUI>();
            if (ui != null)
            {
                if (ui.currentMode == InteractionUI.InteractionMode.ApplyForce)
                    mode = "Apply Force";
                else
                    mode = "Physics Dragging";
            }
            else
                mode = "Physics Dragging";
        }

        int fontSize = Mathf.Clamp(Screen.height / 40, 14, 22);
        var style = new GUIStyle(GUI.skin.label)
        {
            fontSize = fontSize,
            fontStyle = FontStyle.Bold,
            alignment = TextAnchor.LowerLeft,
        };
        style.normal.textColor = new Color(1f, 0.92f, 0.15f, 1f);
        string line = string.Format(
            System.Globalization.CultureInfo.InvariantCulture,
            "FPS {0:0}   {1:0.00} MB/s   {2}",
            fps,
            displayMbPerSecond,
            mode);
        const float pad = 12f;
        float h = fontSize + 14f;
        float w = Mathf.Max(420f, style.CalcSize(new GUIContent(line)).x + 28f);
        var rect = new Rect(pad, Screen.height - h - pad, w, h);
        Color prev = GUI.color;
        GUI.color = new Color(0f, 0f, 0f, 0.72f);
        GUI.DrawTexture(rect, Texture2D.whiteTexture);
        GUI.color = prev;
        GUI.Label(new Rect(rect.x + 10f, rect.y + 2f, rect.width - 12f, rect.height), line, style);
    }

    void OnDestroy()
    {
        // Removed: Camera cleanup - no longer create automatic cameras
        ClearHttpTextureCache();
        Disconnect();
    }

    /// <summary>
    /// Process IK gizmos command in main thread
    /// </summary>
    void ProcessIKGizmosCommand(string commandJson)
    {
        try
        {
            // Parse the IK gizmos command
            // Expected format: {"command_type":"ik_gizmos","enable":true,"end_effectors":[...]}
            var command = JsonUtility.FromJson<IKGizmosCommand>(commandJson);
            if (command == null)
            {
                Debug.LogError("[Sync] Failed to parse IK gizmos command");
                return;
            }

            // Find InteractionUI component (instance-local)
            InteractionUI interactionUI = cachedInteractionUI != null
                ? cachedInteractionUI
                : GetComponentInChildren<InteractionUI>(includeInactive: true);
            if (interactionUI == null)
            {
                Debug.LogError("[Sync] InteractionUI component not found, cannot process IK gizmos command");
                return;
            }

            if (command.enable && command.end_effectors != null && command.end_effectors.Length > 0)
            {
                // Create IK gizmos for end-effectors
                interactionUI.CreateIKGizmos(command.end_effectors);

                if (showDebugLog)
                {
                    Debug.Log($"[Sync] Created IK gizmos for {command.end_effectors.Length} end-effectors");
                }
            }
            else
            {
                // Clear IK gizmos
                interactionUI.ClearIKGizmos();

                if (showDebugLog)
                {
                    Debug.Log("[Sync] Cleared all IK gizmos");
                }
            }
        }
        catch (System.Exception e)
        {
            Debug.LogError($"[Sync] Error processing IK gizmos command: {e.Message}");
        }
    }

    void OnApplicationQuit()
    {
        // Removed: Camera cleanup - no longer create automatic cameras
        Disconnect();
    }
}



