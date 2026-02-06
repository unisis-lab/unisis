using System;
using System.Collections.Generic;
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
/// Sync script - Receive entity states from Python Genesis and update Unity GameObjects
/// </summary>
public class Sync : MonoBehaviour
{
    [Header("Connection Settings")]
    public string host = "127.0.0.1";
    public int port = 8888;
    public bool autoConnect = true;

    [Header("Debug")]
    public bool showDebugLog = true;

    [Header("Rendering Settings")]
    [Tooltip("Whether to enable horizontal mirroring to fix mesh Z-axis mirroring issues")]
    public bool enableHorizontalMirror = true;
    [Tooltip("If true, each mesh geom uses init_pos/init_quat from backend; if false, use identity (zero position, no rotation) to see default model state")]
    public bool applyMeshTransformFromBackend = true;

    [Header("Material Settings")]
    [Tooltip("Optional: assign a material from your scene's pipeline (URP/HDRP/custom). Synced meshes (robots, imported mesh) will clone this so they match your scene style. Leave empty to auto-detect pipeline and use built-in shader fallbacks.")]
    public Material defaultMeshMaterial;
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

    private TcpClient tcpClient;
    private NetworkStream stream;
    private Thread receiveThread;
    private bool isConnected = false;
    private bool shouldStop = false;
    private object streamLock = new object();  // Lock to protect stream access
    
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
            
            // Check if stream is really available (stream may exist but socket is closed)
            try
            {
                // Simple check, don't call CanWrite/CanRead (may be inaccurate)
                // Only check if stream and tcpClient exist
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
            return new Material(defaultRobotMaterial);
        if (defaultMeshMaterial != null && defaultMeshMaterial.shader != null)
            return new Material(defaultMeshMaterial);
        Shader litShader = GetLitShaderForCurrentPipeline();
        if (litShader == null)
        {
            Debug.LogWarning("[Sync] No Lit shader found for current pipeline. Assign defaultMeshMaterial in Sync to match your scene.");
            return new Material(Shader.Find("Standard"));
        }
        return new Material(litShader);
    }

    /// <summary>
    /// Apply metallic/smoothness to a material (URP/Built-in). Used for robot meshes when no defaultRobotMaterial is set.
    /// </summary>
    static void ApplyMetallicToMaterial(Material mat)
    {
        if (mat.HasProperty("_Metallic"))
            mat.SetFloat("_Metallic", 0.65f);
        if (mat.HasProperty("_Smoothness"))
            mat.SetFloat("_Smoothness", 0.75f);
        else if (mat.HasProperty("_Glossiness"))
            mat.SetFloat("_Glossiness", 0.75f);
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

    // Latest IK gizmos command (processed in main thread)
    private string latestIKGizmosCommand = null;

    // Camera related: store two cameras for each entity (head camera and side camera)
    [System.Serializable]
    public class EntityCameras
    {
        public Camera headCamera;      // Robotic arm head camera
        public Camera sideCamera;      // Side observation camera
    }
    private Dictionary<int, EntityCameras> entityCameras = new Dictionary<int, EntityCameras>();
    
    // Canvas and RawImage for displaying camera footage
    private Canvas cameraCanvas = null;
    private RawImage cameraRawImageHead = null;  // Head camera footage
    private RawImage cameraRawImageSide = null;   // Side camera footage

    [Header("Side Camera Settings")]
    [Tooltip("Distance of side camera from robotic arm (Unity units)")]
    public float sideCameraDistance = 1.0f;

    [Header("Robot Camera Display")]
    [Tooltip("When enabled, show two auxiliary cameras (head and side) in the top-right. Uncheck to hide them.")]
    public bool showAuxiliaryCameras = true;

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
        public EntityState[] entities; // JsonUtility requires array instead of List
    }

    private SceneState latestState = null;
    private MeshDataMessage latestMeshData = null;
    private MeshDataFileMessage latestMeshFileData = null;
    // Queue for multiple mesh file messages (multi-robot: G1 + Go2 each send one)
    private System.Collections.Generic.Queue<MeshDataFileMessage> pendingMeshFileQueue = new System.Collections.Generic.Queue<MeshDataFileMessage>();
    private object stateLock = new object();
    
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
    
    private EntityCreatedMessage latestEntityCreated = null;
    private CreateEntityLimitMessage latestCreateLimit = null;

    void Start()
    {
        if (autoConnect)
        {
            ConnectToGenesis();
        }
    }

    void Update()
    {
        // Update GameObject in main thread (Unity requirement)
        lock (stateLock)
        {
            // Process mesh file data first (highest priority); queue supports multiple (e.g. G1 + Go2)
            while (pendingMeshFileQueue.Count > 0)
            {
                MeshDataFileMessage fileMsg = pendingMeshFileQueue.Dequeue();
                ProcessMeshDataFromFile(fileMsg);
            }
            
            // Then process mesh data (TCP method)
            if (latestMeshData != null)
            {
                ProcessMeshData(latestMeshData);
                latestMeshData = null;
            }

            // Process entity creation related messages
            if (latestCreateLimit != null)
            {
                Debug.LogWarning($"[Sync] {latestCreateLimit.message}");
                latestCreateLimit = null;
            }
            
            if (latestEntityCreated != null)
            {
                // Entity has been created, Unity side will automatically see new entity through SceneState update
                if (showDebugLog)
                {
                    Debug.Log($"[Sync] Entity created: entity_idx={latestEntityCreated.entity_idx}, type={latestEntityCreated.entity_type}, size={latestEntityCreated.size}");
                }
                latestEntityCreated = null;
            }
            
            // Finally update state
            if (latestState != null)
            {
                UpdateGameObjects(latestState);
                latestState = null;
            }
            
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
                JointVisualizer jointVisualizer = FindObjectOfType<JointVisualizer>();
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
        }
    }

    public void ConnectToGenesis()
    {
        lock (streamLock)
        {
            if (isConnected)
            {
                Debug.LogWarning("[Sync] Already connected, disconnect first then reconnect");
                Disconnect();
            }
        }

        try
        {
            TcpClient newClient = new TcpClient();
            newClient.Connect(host, port);
            NetworkStream newStream = newClient.GetStream();
            
            lock (streamLock)
            {
                tcpClient = newClient;
                stream = newStream;
                isConnected = true;
            }
            
            shouldStop = false;

            Debug.Log($"[Sync] Connected to Genesis: {host}:{port}");

            // Start receiving thread
            receiveThread = new Thread(ReceiveData);
            receiveThread.IsBackground = true;
            receiveThread.Start();
        }
        catch (Exception e)
        {
            Debug.LogError($"[Sync] Connection failed: {e.Message}");
            lock (streamLock)
            {
                isConnected = false;
            }
        }
    }

    public void Disconnect()
    {
        shouldStop = true;
        
        lock (streamLock)
        {
            isConnected = false;
        }

        if (receiveThread != null && receiveThread.IsAlive)
        {
            receiveThread.Join(1000);
        }

        lock (streamLock)
        {
            if (stream != null)
            {
                try
                {
                    stream.Close();
                }
                catch { }
                stream = null;
            }

            if (tcpClient != null)
            {
                try
                {
                    tcpClient.Close();
                }
                catch { }
                tcpClient = null;
            }
        }

        Debug.Log("[Sync] Disconnected");
    }

    void ReceiveData()
    {
        byte[] buffer = new byte[8 * 1024 * 1024]; // 8MB buffer, supports larger mesh data (link0 may exceed 3MB)
        StringBuilder messageBuilder = new StringBuilder();

        while (!shouldStop && isConnected)
        {
            try
            {
                if (stream.DataAvailable)
                {
                    int bytesRead = stream.Read(buffer, 0, buffer.Length);
                    if (bytesRead > 0)
                    {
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
                                    // Check if it's mesh data related message (check first to avoid unnecessary string operations)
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
                                                lock (stateLock)
                                                {
                                                    pendingMeshFileQueue.Enqueue(fileMsg);
                                                }
                                            }
                                        }
                                        else
                                        {
                                            // Compatible with old format (send all data at once)
                                            Debug.Log($"[Sync] ✓✓✓ Detected old format mesh data message! Length={msg.Length}");
                                            MeshDataMessage meshData = JsonUtility.FromJson<MeshDataMessage>(msg);
                                            if (meshData != null && meshData.links != null && meshData.links.Length > 0)
                                            {
                                                lock (stateLock)
                                                {
                                                    latestMeshData = meshData;
                                                }
                                                Debug.Log($"[Sync] Mesh data has been set to latestMeshData (old format)");
                                            }
                                        }
                                    }
                                    else if (msg.Contains("\"command_type\":\"joint_info_response\"") || msg.Contains("\"command_type\": \"joint_info_response\""))
                                    {
                                        // Handle joint info response (needs to be processed in main thread to avoid thread safety issues)
                                        if (showDebugLog)
                                        {
                                            Debug.Log($"[Sync] Received joint info response");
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
                                                if (state.entities != null && state.entities.Length > 0)
                                                {
                                                    lock (stateLock)
                                                    {
                                                        latestState = state;
                                                    }

                                                    if (showDebugLog)
                                                    {
                                                        if (state.frame_id == 0 || state.frame_id % 60 == 0)
                                                        {
                                                            Debug.Log($"[Sync] ✓ Successfully parsed frame {state.frame_id}, entity count: {state.entities.Length}");
                                                        }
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
                }
                else
                {
                    Thread.Sleep(10); 
                }
            }
            catch (Exception e)
            {
                if (!shouldStop)
                {
                    Debug.LogError($"[Sync] Receive data error: {e.Message}");
                    lock (streamLock)
                    {
                        isConnected = false;
                    }
                }
                break;
            }
        }
    }

    void UpdateGameObjects(SceneState state)
    {
        if (state.entities == null)
        {
            if (showDebugLog)
            {
                Debug.LogWarning("[Sync] UpdateGameObjects: entities is null");
            }
            return;
        }
        
        if (showDebugLog && state.frame_id % 60 == 0)
        {
            Debug.Log($"[Sync] Updating {state.entities.Length} entities (frame {state.frame_id})");
        }

        // Remember shape_type per entity so ProcessMeshData can use robot material when building mesh
        foreach (EntityState entityState in state.entities)
        {
            entityShapeTypeMap[entityState.idx] = entityState.shape_type ?? "unknown";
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
                // Tag → material: if entity tags match an entry in tagMaterialOverrides, apply that material
                ApplyMaterialByTags(go, entityState.tags);
            }

            if (go != null && entityState.position != null && entityState.position.Length >= 3)
            {
                // Unity(x, y, z) = Genesis(x, z, -y). Store as local under UnisisScene so moving UnisisScene moves everything.
                Vector3 pos = new Vector3(
                    entityState.position[0],  
                    entityState.position[2],  // Genesis Z -> Unity Y
                    -entityState.position[1]  // Genesis Y -> Unity -Z
                );
                go.transform.localPosition = pos;

                // Update rotation (quaternion) — local so UnisisScene rotation/position affect the whole scene
                if (entityState.rotation != null && entityState.rotation.Length >= 4)
                {
                    // Unity quaternion order: (x, y, z, w)
                    // Genesis quaternion order: (w, x, y, z)
                    Quaternion rot = new Quaternion(
                        entityState.rotation[1], // x
                        entityState.rotation[3], // z (after conversion)
                        -entityState.rotation[2], // -y (after conversion)
                        entityState.rotation[0]  // w
                    );
                    go.transform.localRotation = rot;
                }
                
                // If it's a robot, update position and rotation of all links (all in UnisisScene-local space so moving UnisisScene moves the whole robot)
                if (entityState.shape_type == "robot" && entityState.links != null && 
                    linkMap.ContainsKey(entityState.idx))
                {
                    // Use entity root's LOCAL position/rotation so link locals are in scene-local space (independent of UnisisScene transform)
                    Vector3 entityLocalPos = go.transform.localPosition;
                    Quaternion entityLocalRot = go.transform.localRotation;
                    
                    foreach (LinkState linkState in entityState.links)
                    {
                        if (linkMap[entityState.idx].ContainsKey(linkState.idx_local))
                        {
                            GameObject linkGo = linkMap[entityState.idx][linkState.idx_local];
                            
                            if (linkState.position != null && linkState.position.Length >= 3)
                            {
                                // Link position in same scene-local space (Genesis coords converted to Unity)
                                Vector3 linkScenePos = new Vector3(
                                    linkState.position[0],
                                    linkState.position[2],  // Z -> Y
                                    -linkState.position[1] // -Y -> Z
                                );
                                
                                // Link local position relative to entity root (both in UnisisScene-local space)
                                Vector3 localPos = Quaternion.Inverse(entityLocalRot) * (linkScenePos - entityLocalPos);
                                linkGo.transform.localPosition = localPos;
                            }
                            
                            if (linkState.rotation != null && linkState.rotation.Length >= 4)
                            {
                                // Link rotation in Unity coords (scene-local)
                                Quaternion linkSceneRot = new Quaternion(
                                    linkState.rotation[1],  // x
                                    linkState.rotation[3],  // z -> y
                                    -linkState.rotation[2], // -y -> z
                                    linkState.rotation[0]   // w
                                );
                                
                                // Link local rotation relative to entity root
                                Quaternion localRot = Quaternion.Inverse(entityLocalRot) * linkSceneRot;
                                linkGo.transform.localRotation = localRot;
                            }
                        }
                    }
                }
                
                if (showDebugLog && state.frame_id % 60 == 0)
                {
                    Debug.Log($"[Sync] Entity {entityState.idx} ({entityState.name}) position: {pos}");
                }
            }
            else
            {
                if (showDebugLog)
                {
                    Debug.LogWarning($"[Sync] Entity {entityState.idx} data invalid: go={go != null}, position={entityState.position?.Length}");
                }
            }
        }
    }
    
    void ProcessMeshDataFromFile(MeshDataFileMessage fileMsg)
    {
        Debug.Log("[Sync] ========== ProcessMeshDataFromFile start ==========");

        if (fileMsg == null)
        {
            Debug.LogError("[Sync] Mesh file message is null!");
            return;
        }

        // Prefer URL when present (server/client mode): download then parse
        if (!string.IsNullOrEmpty(fileMsg.mesh_url))
        {
            Debug.Log($"[Sync] Loading mesh from URL: {fileMsg.mesh_url}");
            MeshDataLoader.LoadFromUrl(this, fileMsg.mesh_url,
                onDone: ProcessMeshData,
                onError: err => Debug.LogError($"[Sync] Mesh load from URL failed: {err}"));
            return;
        }

        // Local path mode: resolve path then load via loader
        string filePath = null;
        if (!string.IsNullOrEmpty(fileMsg.file_path))
        {
            string absPath = fileMsg.file_path.Replace('\\', '/');
            if (System.IO.File.Exists(absPath))
            {
                filePath = absPath;
                Debug.Log($"[Sync] Using absolute path: {filePath}");
            }
        }
        if (string.IsNullOrEmpty(filePath) && !string.IsNullOrEmpty(fileMsg.file_path_relative) && !string.IsNullOrEmpty(fileMsg.project_root))
        {
            string combinedPath = System.IO.Path.Combine(fileMsg.project_root, fileMsg.file_path_relative);
            combinedPath = combinedPath.Replace('\\', '/');
            if (System.IO.File.Exists(combinedPath))
            {
                filePath = combinedPath;
                Debug.Log($"[Sync] Using combined path: {filePath}");
            }
        }
        if (string.IsNullOrEmpty(filePath) && !string.IsNullOrEmpty(fileMsg.file_path_relative))
        {
            string unityProjectRoot = System.IO.Directory.GetCurrentDirectory();
            string relativePath = System.IO.Path.Combine(unityProjectRoot, fileMsg.file_path_relative);
            relativePath = relativePath.Replace('\\', '/');
            if (System.IO.File.Exists(relativePath))
            {
                filePath = relativePath;
                Debug.Log($"[Sync] Using Unity project relative path: {filePath}");
            }
        }

        if (string.IsNullOrEmpty(filePath))
        {
            Debug.LogError("[Sync] Cannot find mesh file!");
            Debug.LogError($"[Sync] Attempted paths: relative={fileMsg.file_path_relative}, absolute={fileMsg.file_path}, project_root={fileMsg.project_root}");
            return;
        }

        if (!System.IO.File.Exists(filePath))
        {
            Debug.LogError($"[Sync] Mesh file does not exist: {filePath}");
            return;
        }

        if (MeshDataLoader.LoadFromPath(filePath, out MeshDataMessage meshData))
            ProcessMeshData(meshData);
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
            
            if (linkData.geoms == null || linkData.geoms.Length == 0)
            {
                Debug.LogWarning($"[Sync] Link {linkData.link_idx_local} has no geoms");
                continue;
            }
            
            
            if (linkData.link_idx_local == 0)
            {
                Debug.LogWarning($"[Sync] ⚠⚠⚠ Special attention: This is link0 (base), geoms count={linkData.geoms?.Length ?? 0}, link_name={linkData.link_name}");
            }
            
            GameObject linkGo = new GameObject($"Link_{linkData.link_idx_local}_{linkData.link_name}");
            linkGo.transform.SetParent(entityRoot.transform, false);
            linkGo.transform.localPosition = Vector3.zero;
            linkGo.transform.localRotation = Quaternion.identity;
            
            if (linkData.link_idx_local == 0)
            {
                linkGo.SetActive(true); 
            }
            
            foreach (GeomMeshData geomData in linkData.geoms)
            {
                if (geomData.vertices == null || geomData.faces == null)
                {
                    Debug.LogWarning($"[Sync] Geom {geomData.geom_idx} data is invalid");
                    continue;
                }
                
                Mesh mesh = CreateMeshFromData(geomData);
                if (mesh != null)
                {
                    GameObject geomGo = new GameObject($"Geom_{geomData.geom_idx}");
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
                    meshFilter.mesh = mesh;
                    
                    MeshRenderer meshRenderer = geomGo.AddComponent<MeshRenderer>();
                    Material mat = CreateOrCloneMeshMaterial(entityIdx);
                    if (entityShapeTypeMap.TryGetValue(entityIdx, out string entityShape) && entityShape == "robot")
                        ApplyMetallicToMaterial(mat);
                    mat.SetInt("_Cull", (int)UnityEngine.Rendering.CullMode.Off);
                    
                    bool textureLoaded = false;
                    if (!string.IsNullOrEmpty(geomData.texture_path))
                    {
                        Texture2D texture = LoadTextureFromPath(geomData.texture_path);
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
                        
                        Color colorValue = new Color(r, g, b, a);
                        if (mat.HasProperty("_BaseColor"))
                        {
                            mat.SetColor("_BaseColor", colorValue);
                        }
                        else
                        {
                            mat.color = colorValue;
                        }
                        
                    }
                    else
                    {
                        Color defaultColor = isPlane ? new Color(0.3f, 0.3f, 0.3f, 0.1f) : new Color(0.8f, 0.8f, 0.8f, 1.0f);
                        if (mat.HasProperty("_BaseColor"))
                        {
                            mat.SetColor("_BaseColor", defaultColor);
                        }
                        else
                        {
                            mat.color = defaultColor;
                        }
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
                    
                    meshRenderer.material = mat;
                    
                    meshRenderer.enabled = true;
                    
                    
                    if (linkData.link_idx_local == 0)
                        geomGo.SetActive(true);

                    MeshCollider meshCollider = geomGo.AddComponent<MeshCollider>();
                    meshCollider.sharedMesh = mesh;
                    meshCollider.convex = false; 
                    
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
        
        AttachCameraToLastMesh(entityIdx, meshData);
    }
    
    /// <summary>
    /// Attach Camera to the last mesh
    /// </summary>
    void AttachCameraToLastMesh(int entityIdx, MeshDataMessage meshData)
    {
        if (meshData == null || meshData.links == null || meshData.links.Length == 0)
        {
            Debug.LogWarning("[Sync] Cannot bind Camera: mesh data is invalid");
            return;
        }
        
        // Find the last valid link
        LinkMeshData lastLink = null;
        for (int i = meshData.links.Length - 1; i >= 0; i--)
        {
            if (meshData.links[i] != null && 
                meshData.links[i].geoms != null && 
                meshData.links[i].geoms.Length > 0)
            {
                lastLink = meshData.links[i];
                break;
            }
        }
        
        if (lastLink == null)
        {
            Debug.LogWarning("[Sync] Cannot bind Camera: no valid link found");
            return;
        }
        
        // Find the last valid geom
        GeomMeshData lastGeom = null;
        for (int i = lastLink.geoms.Length - 1; i >= 0; i--)
        {
            if (lastLink.geoms[i] != null && 
                lastLink.geoms[i].vertices != null && 
                lastLink.geoms[i].vertices.Length > 0)
            {
                lastGeom = lastLink.geoms[i];
                break;
            }
        }
        
        if (lastGeom == null)
        {
            Debug.LogWarning("[Sync] Cannot bind Camera: no valid geom found");
            return;
        }
        
        if (!linkMap.ContainsKey(entityIdx) || !linkMap[entityIdx].ContainsKey(lastLink.link_idx_local))
        {
            Debug.LogWarning($"[Sync] Cannot bind Camera: link {lastLink.link_idx_local} GameObject not found");
            return;
        }
        
        GameObject linkGo = linkMap[entityIdx][lastLink.link_idx_local];
        if (linkGo == null)
        {
            Debug.LogWarning("[Sync] Cannot bind Camera: link GameObject is null");
            return;
        }
        
        Transform geomTransform = linkGo.transform.Find($"Geom_{lastGeom.geom_idx}");
        if (geomTransform == null)
        {
            Debug.LogWarning($"[Sync] Cannot bind Camera: Geom_{lastGeom.geom_idx} GameObject not found");
            return;
        }
        
        GameObject geomGo = geomTransform.gameObject;
        
        GameObject cameraGo = new GameObject("RobotHeadCamera");
        cameraGo.transform.SetParent(geomGo.transform, false);
        
        MeshFilter meshFilter = geomGo.GetComponent<MeshFilter>();
        if (meshFilter != null && meshFilter.mesh != null)
        {
            Bounds bounds = meshFilter.mesh.bounds;
            Vector3 cameraOffset = new Vector3(0, bounds.center.y, bounds.max.z + 0.05f);
            cameraGo.transform.localPosition = cameraOffset;
        }
        else
        {
            cameraGo.transform.localPosition = new Vector3(0, 0, 0.1f);
        }
        
        cameraGo.transform.localRotation = Quaternion.identity;
        
        Camera robotCamera = cameraGo.AddComponent<Camera>();
        robotCamera.fieldOfView = 60f;
        robotCamera.nearClipPlane = 0.01f;
        robotCamera.farClipPlane = 100f;
        robotCamera.depth = 1;
        robotCamera.clearFlags = CameraClearFlags.SolidColor;
        robotCamera.backgroundColor = Color.red; 
        
        RenderTexture renderTexture = new RenderTexture(640, 480, 24);
        renderTexture.name = $"RobotCameraRT_{entityIdx}";
        robotCamera.targetTexture = renderTexture;
        
        GameObject entityRoot = GetOrCreateEntityRoot(entityIdx, meshData.entity_name);
        Camera sideCamera = CreateSideCamera(entityIdx, entityRoot, meshData);
        
        EntityCameras cameras = new EntityCameras
        {
            headCamera = robotCamera,
            sideCamera = sideCamera
        };
        
        if (entityCameras.ContainsKey(entityIdx))
        {
            EntityCameras oldCameras = entityCameras[entityIdx];
            if (oldCameras.headCamera != null)
            {
                if (oldCameras.headCamera.targetTexture != null)
                {
                    oldCameras.headCamera.targetTexture.Release();
                }
                Destroy(oldCameras.headCamera.gameObject);
            }
            if (oldCameras.sideCamera != null)
            {
                if (oldCameras.sideCamera.targetTexture != null)
                {
                    oldCameras.sideCamera.targetTexture.Release();
                }
                Destroy(oldCameras.sideCamera.gameObject);
            }
        }
        entityCameras[entityIdx] = cameras;
        
        CreateOrGetCameraCanvas();
        
        if (cameraRawImageHead != null)
        {
            cameraRawImageHead.texture = renderTexture;
        }
        
        if (sideCamera != null && sideCamera.targetTexture != null && cameraRawImageSide != null)
        {
            cameraRawImageSide.texture = sideCamera.targetTexture;
        }
    }
    
    /// <summary>
    /// Create side observation camera, based on the first link's first geom, always shoot from the side of the robot arm
    /// </summary>
    Camera CreateSideCamera(int entityIdx, GameObject entityRoot, MeshDataMessage meshData)
    {
        if (entityRoot == null)
        {
            return null;
        }
        
        if (meshData == null || meshData.links == null || meshData.links.Length == 0)
        {
            return null;
        }
        
        LinkMeshData firstLink = null;
        for (int i = 0; i < meshData.links.Length; i++)
        {
            if (meshData.links[i] != null && 
                meshData.links[i].geoms != null && 
                meshData.links[i].geoms.Length > 0)
            {
                firstLink = meshData.links[i];
                break;
            }
        }
        
        if (firstLink == null)
        {
            return null;
        }
        
        GeomMeshData firstGeom = null;
        for (int i = 0; i < firstLink.geoms.Length; i++)
        {
            if (firstLink.geoms[i] != null && 
                firstLink.geoms[i].vertices != null && 
                firstLink.geoms[i].vertices.Length > 0)
            {
                firstGeom = firstLink.geoms[i];
                break;
            }
        }
        
        if (firstGeom == null)
        {
            return null;
        }
        
        if (!linkMap.ContainsKey(entityIdx) || !linkMap[entityIdx].ContainsKey(firstLink.link_idx_local))
        {
            return null;
        }
        
        GameObject linkGo = linkMap[entityIdx][firstLink.link_idx_local];
        if (linkGo == null)
        {
            return null;
        }
        
        Transform geomTransform = linkGo.transform.Find($"Geom_{firstGeom.geom_idx}");
        if (geomTransform == null)
        {
            return null;
        }
        
        GameObject geomGo = geomTransform.gameObject;
        
        GameObject sideCameraGo = new GameObject("RobotSideCamera");
        sideCameraGo.transform.SetParent(geomGo.transform, false);
        
        MeshFilter meshFilter = geomGo.GetComponent<MeshFilter>();
        if (meshFilter != null && meshFilter.mesh != null)
        {
            Bounds bounds = meshFilter.mesh.bounds;
            Vector3 cameraOffset = new Vector3(
                bounds.max.x + sideCameraDistance,  
                bounds.max.y + bounds.size.y * 0.3f, 
                bounds.center.z  
            );
            cameraOffset.y = 0.8f;
            sideCameraGo.transform.localPosition = cameraOffset;
            
            Vector3 geomCenterLocal = bounds.center;
            Vector3 directionToGeomCenter = geomCenterLocal - cameraOffset;
            
            sideCameraGo.transform.localRotation = Quaternion.Euler(0, -90, 0);
        }
        
        Camera sideCamera = sideCameraGo.AddComponent<Camera>();
        sideCamera.fieldOfView = 60f;
        sideCamera.nearClipPlane = 0.01f; 
        sideCamera.farClipPlane = 100f;
        sideCamera.depth = 2; 
        sideCamera.clearFlags = CameraClearFlags.SolidColor;
        sideCamera.backgroundColor = Color.red;
        
        RenderTexture renderTexture = new RenderTexture(640, 480, 24);
        renderTexture.name = $"RobotSideCameraRT_{entityIdx}";
        sideCamera.targetTexture = renderTexture;
        
        
        return sideCamera;
    }
    
    /// <summary>
    /// Create or get Canvas for displaying Camera screen
    /// </summary>
    void CreateOrGetCameraCanvas()
    {
        if (cameraCanvas != null)
        {
            if (cameraRawImageHead == null || cameraRawImageSide == null)
            {
                CreateCameraRawImages(cameraCanvas);
            }
            cameraCanvas.gameObject.SetActive(showAuxiliaryCameras);
            return;
        }
        
        cameraCanvas = FindObjectOfType<Canvas>();
        if (cameraCanvas != null && cameraCanvas.name == "RobotCameraCanvas")
        {
            CreateCameraRawImages(cameraCanvas);
            cameraCanvas.gameObject.SetActive(showAuxiliaryCameras);
            return;
        }
        
        GameObject canvasObj = new GameObject("RobotCameraCanvas");
        cameraCanvas = canvasObj.AddComponent<Canvas>();
        cameraCanvas.renderMode = RenderMode.ScreenSpaceOverlay;
        cameraCanvas.sortingOrder = 100; 
        
        CanvasScaler scaler = canvasObj.AddComponent<CanvasScaler>();
        scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
        scaler.referenceResolution = new Vector2(1920, 1080);
        scaler.matchWidthOrHeight = 0.5f;
        
        canvasObj.AddComponent<GraphicRaycaster>();
        
        CreateCameraRawImages(cameraCanvas);
        cameraCanvas.gameObject.SetActive(showAuxiliaryCameras);

        Debug.Log("[Sync] ✓ Created RobotCameraCanvas for displaying robot camera screen");
    }
    
    /// <summary>
    /// Create two RawImage on Canvas for displaying Camera screen (head camera and side camera)
    /// Head camera and side camera
    /// </summary>
    void CreateCameraRawImages(Canvas canvas)
    {
        if (cameraRawImageHead == null)
        {
            GameObject rawImageObjHead = new GameObject("RobotCameraRawImageHead");
            rawImageObjHead.transform.SetParent(canvas.transform, false);
            
            RectTransform rectTransformHead = rawImageObjHead.AddComponent<RectTransform>();
            
            rectTransformHead.anchorMin = new Vector2(1, 1);
            rectTransformHead.anchorMax = new Vector2(1, 1);
            rectTransformHead.pivot = new Vector2(1, 1);
            rectTransformHead.anchoredPosition = new Vector2(-20, -20); // 20 pixels from the top right corner
            rectTransformHead.sizeDelta = new Vector2(320, 240); // Aspect ratio 4:3
            
            cameraRawImageHead = rawImageObjHead.AddComponent<RawImage>();
            cameraRawImageHead.color = Color.white;
        }
        
        if (cameraRawImageSide == null)
        {
            GameObject rawImageObjSide = new GameObject("RobotCameraRawImageSide");
            rawImageObjSide.transform.SetParent(canvas.transform, false);
            
            RectTransform rectTransformSide = rawImageObjSide.AddComponent<RectTransform>();
            
            rectTransformSide.anchorMin = new Vector2(1, 1);
            rectTransformSide.anchorMax = new Vector2(1, 1);
            rectTransformSide.pivot = new Vector2(1, 1);
            rectTransformSide.anchoredPosition = new Vector2(-20, -270); // 270 pixels from the top right corner
            rectTransformSide.sizeDelta = new Vector2(320, 240);
            
            cameraRawImageSide = rawImageObjSide.AddComponent<RawImage>();
            cameraRawImageSide.color = Color.white;
            
        }
    }
    

    Texture2D LoadTextureFromPath(string texturePath)
    {
        try
        {
            if (string.IsNullOrEmpty(texturePath))
            {
                return null;
            }
            
            string fullPath = null;
            string unityProjectRoot = System.IO.Directory.GetCurrentDirectory();
            string genesisProjectRoot = unityProjectRoot;
            if (unityProjectRoot.EndsWith("U3D") || unityProjectRoot.Contains("U3D"))
            {
                System.IO.DirectoryInfo dir = new System.IO.DirectoryInfo(unityProjectRoot);
                while (dir != null && dir.Name != "Genesis" && dir.Parent != null)
                {
                    dir = dir.Parent;
                }
                if (dir != null && dir.Name == "Genesis")
                {
                    genesisProjectRoot = dir.FullName;
                    if (showDebugLog)
                    {
                        Debug.Log($"[Sync] Detected Unity in U3D directory, Genesis project root: {genesisProjectRoot}");
                    }
                }
            }
            
            string relativePath = System.IO.Path.Combine(genesisProjectRoot, texturePath);
            relativePath = relativePath.Replace('\\', '/');
            if (System.IO.File.Exists(relativePath))
            {
                fullPath = relativePath;
            }
            else if (showDebugLog)
            {
                Debug.LogWarning($"[Sync] Path does not exist: {relativePath}");
            }
            
            if (string.IsNullOrEmpty(fullPath) && System.IO.Path.IsPathRooted(texturePath))
            {
                if (System.IO.File.Exists(texturePath))
                {
                    fullPath = texturePath;
                    if (showDebugLog)
                    {
                        Debug.Log($"[Sync] Found texture file (absolute path): {fullPath}");
                    }
                }
            }

            if (string.IsNullOrEmpty(fullPath))
            {
                // If texturePath is already a relative path (like genesis/assets/urdf/plane/checker.png), use it directly
                // If texturePath is just a filename (like checker.png), try to find it in genesis/assets/textures/ directory
                string textureSearchPath = texturePath;
                if (!texturePath.Contains("/") && !texturePath.Contains("\\"))
                {
                    // Just a filename, try to find it in genesis/assets/textures/ directory
                    textureSearchPath = System.IO.Path.Combine("genesis", "assets", "textures", texturePath);
                }
                
                string genesisAssetsPath = System.IO.Path.Combine(genesisProjectRoot, textureSearchPath);
                genesisAssetsPath = genesisAssetsPath.Replace('\\', '/');
                if (System.IO.File.Exists(genesisAssetsPath))
                {
                    fullPath = genesisAssetsPath;
                }
            }
            
            // Method 4: Try relative to Assets directory (Unity special path)
            if (string.IsNullOrEmpty(fullPath))
            {
                string assetsPath = System.IO.Path.Combine(unityProjectRoot, "Assets", texturePath);
                assetsPath = assetsPath.Replace('\\', '/');
                if (System.IO.File.Exists(assetsPath))
                {
                    fullPath = assetsPath;
                }
            }
            
            if (string.IsNullOrEmpty(fullPath))
            {
                if (showDebugLog)
                {
                    string textureSearchPath = texturePath.Contains("/") || texturePath.Contains("\\") ? texturePath : System.IO.Path.Combine("genesis", "assets", "textures", texturePath);
                   
                }
                return null;
            }
            
            // Read file bytes
            byte[] fileData = System.IO.File.ReadAllBytes(fullPath);
            if (fileData == null || fileData.Length == 0)
            {
                return null;
            }

            // Create Texture2D and load image
            Texture2D texture = new Texture2D(2, 2); // Temporary size, LoadImage will adjust automatically
            bool loaded = texture.LoadImage(fileData);
            
            if (loaded)
            {
                // Set texture parameters
                texture.wrapMode = TextureWrapMode.Repeat;
                texture.filterMode = FilterMode.Bilinear;
                texture.name = System.IO.Path.GetFileName(fullPath); // Set texture name for debugging
                return texture;
            }
            else
            {
                if (showDebugLog)
                {
                    // Check file format (via file header)
                    if (fileData.Length >= 4)
                    {
                        string header = System.Text.Encoding.ASCII.GetString(fileData, 0, Math.Min(4, fileData.Length));
                    }
                }
                Destroy(texture);
                return null;
            }
        }
        catch (System.Exception ex)
        {
            if (showDebugLog)
            {
                Debug.LogError($"[Sync] Texture loading exception: {ex.Message}");
                Debug.LogError($"[Sync] Texture path: {texturePath}");
            }
            return null;
        }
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
                uvs[i] = new Vector2(geomData.uvs[idx], geomData.uvs[idx + 1]);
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
        if (unisisSceneRoot != null)
            return unisisSceneRoot;
        unisisSceneRoot = GameObject.Find(UnisisSceneRootName);
        if (unisisSceneRoot == null)
        {
            unisisSceneRoot = new GameObject(UnisisSceneRootName);
            if (showDebugLog)
                Debug.Log("[Sync] Created UnisisScene root for all synced content.");
        }
        // Root localScale affects world scale of entire subtree: X=-1 corrects unisis mesh X-axis flip
        unisisSceneRoot.transform.localScale = new Vector3(-1f, 1f, 1f);
        return unisisSceneRoot;
    }
    
    GameObject GetOrCreateEntityRoot(int idx, string name)
    {
        if (entityMap.ContainsKey(idx))
        {
            return entityMap[idx];
        }
        
        GameObject go = new GameObject($"Entity_{idx}_{name}");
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
        
        // Try to find by name as fallback
        GameObject found = GameObject.Find($"Entity_{entityIdx}_");
        if (found != null)
        {
            return found;
        }
        
        return null;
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

        // Create new GameObject
        GameObject go = GameObject.Find($"Entity_{idx}_{name}");
        if (go == null)
        {
            go = new GameObject($"Entity_{idx}_{name}");
            go.transform.SetParent(GetOrCreateUnisisSceneRoot().transform, false);

            // Create corresponding geometry based on shape type
            GameObject shapeObject = null;

            if (shapeType == "box" && shapeParams != null && shapeParams.size != null && shapeParams.size.Length >= 3)
            {
                float sx = shapeParams.size[0], sy = shapeParams.size[1], sz = shapeParams.size[2];
                shapeObject = GameObject.CreatePrimitive(PrimitiveType.Cube);
                shapeObject.transform.localScale = new Vector3(sx, sz, sy);
            }
            else if (shapeType == "sphere" && shapeParams != null)
            {
                shapeObject = GameObject.CreatePrimitive(PrimitiveType.Sphere);
                float radius = shapeParams.radius > 0 ? shapeParams.radius : 0.5f;
                shapeObject.transform.localScale = Vector3.one * (radius * 2.0f); // Sphere default radius is 0.5
            }
            else if (shapeType == "cylinder" && shapeParams != null)
            {
                shapeObject = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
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
                // Default plane type: no mesh rendered; keep entity node for sync only, do not create Plane geometry
                shapeObject = null;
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
                shapeObject.transform.localScale = Vector3.one * 0.5f;
            }
            
            if (shapeObject != null)
            {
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
                            // Plane uses semi-transparent dark gray with alpha 0.1
                            shapeColor = new Color(0.3f, 0.3f, 0.3f, 0.1f);

                            // Set Material to transparent mode (URP)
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
                                mat.SetFloat("_ZWrite", 0); // 0 = Off (transparent objects usually don't write depth)
                            }
                            // Set render queue to transparent
                            mat.renderQueue = 3000; // Transparent queue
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

    void OnDestroy()
    {
        // Clean up Camera resources
        foreach (var cameras in entityCameras.Values)
        {
            if (cameras != null)
            {
                if (cameras.headCamera != null)
                {
                    if (cameras.headCamera.targetTexture != null)
                    {
                        cameras.headCamera.targetTexture.Release();
                    }
                    Destroy(cameras.headCamera.gameObject);
                }
                if (cameras.sideCamera != null)
                {
                    if (cameras.sideCamera.targetTexture != null)
                    {
                        cameras.sideCamera.targetTexture.Release();
                    }
                    Destroy(cameras.sideCamera.gameObject);
                }
            }
        }
        entityCameras.Clear();
        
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

            // Find InteractionUI component
            InteractionUI interactionUI = FindObjectOfType<InteractionUI>();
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
        // Clean up Camera resources
        foreach (var cameras in entityCameras.Values)
        {
            if (cameras != null)
            {
                if (cameras.headCamera != null)
                {
                    if (cameras.headCamera.targetTexture != null)
                    {
                        cameras.headCamera.targetTexture.Release();
                    }
                    Destroy(cameras.headCamera.gameObject);
                }
                if (cameras.sideCamera != null)
                {
                    if (cameras.sideCamera.targetTexture != null)
                    {
                        cameras.sideCamera.targetTexture.Release();
                    }
                    Destroy(cameras.sideCamera.gameObject);
                }
            }
        }
        entityCameras.Clear();
        
        Disconnect();
    }
}



