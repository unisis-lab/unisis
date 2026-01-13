using System.Collections.Generic;
using UnityEngine;
using UnityEngine.InputSystem;

/// <summary>
/// Genesis joint visualization script - Display robotic arm joints and support interaction
/// </summary>
public class JointVisualizer : MonoBehaviour
{
    [Header("References")]
    public Sync genesisSync;
    
    [Header("Visualization Settings")]
    [Tooltip("Joint sphere radius")]
    public float jointSphereRadius = 0.0167f; // Reduced by one-third, approximately 0.05/3
    
    [Tooltip("Joint sphere color (unselected)")]
    public Color jointNormalColor = new Color(0.8f, 0.8f, 0.9f, 0.8f); // Silver, translucent
    
    [Tooltip("Joint sphere color (selected)")]
    public Color jointSelectedColor = new Color(1f, 0f, 0f, 1f); // Red, opaque
    
    [Tooltip("Joint sphere color (hover)")]
    public Color jointHoverColor = new Color(1f, 0.8f, 0f, 1f); // Yellow, opaque
    
    [Tooltip("Skeleton line width")]
    public float skeletonLineWidth = 0.01f;
    
    [Tooltip("Skeleton line color")]
    public Color skeletonLineColor = new Color(0f, 0.5f, 1f, 1f); // Blue
    
    [Header("Interaction Settings")]
    [Tooltip("Clickable layers")]
    public LayerMask hitLayer = -1;
    
    [Tooltip("Angle increment when clicking joint sphere (radians)")]
    public float jointClickDeltaAngle = 0.5f; // Increase by 0.5 radians per click (approx. 28.6 degrees), adjustable
    
    [Header("Translucent Display Settings")]
    [Tooltip("Translucency degree when link is selected")]
    public float selectedLinkTransparency = 0.3f;

    [Tooltip("Translucent material color")]
    public Color selectedLinkColor = new Color(1f, 1f, 1f, 0.3f);

    [Tooltip("Whether to show wireframe")]
    public bool showWireframe = true;

    [Tooltip("Wireframe color")]
    public Color wireframeColor = new Color(0.2f, 0.4f, 0.8f, 1f); // Tech deep blue

    [Tooltip("Wireframe width")]
    public float wireframeWidth = 0.001f;

    [Header("Debug")]
    public bool showDebugLog = true;
    
    // Currently selected link information
    private int selectedEntityIdx = -1;
    private int selectedLinkIdxLocal = -1;
    private GameObject selectedLinkGo = null;
    
    // Currently displayed joint spheres
    private List<GameObject> jointSpheres = new List<GameObject>();
    
    // Currently hovered joint sphere
    private GameObject hoveredJointSphere = null;
    
    // Currently selected joint sphere
    private GameObject selectedJointSphere = null;
    
    // Skeleton line
    private GameObject skeletonLineGo = null;
    private LineRenderer skeletonLineRenderer = null;
    
    // Store hidden renderer information (for restoring display)
    private class HiddenRendererInfo
    {
        public Renderer renderer;
        public Material originalMaterial;
        public bool wasEnabled;
        public GameObject wireframeObject; // Wireframe object
    }
    private List<HiddenRendererInfo> hiddenRendererInfos = new List<HiddenRendererInfo>();
    
    // Structure for storing joint information
    private class JointInfo
    {
        public GameObject sphere;
        public int entityIdx;
        public int linkIdxLocal;
        public bool isParentJoint; // true=parent joint, false=child joint
        public Transform targetTransform; // Transform that the sphere should follow
        public string jointName; // Joint name
        public Vector3 anchorPosition; // Joint anchor position (Unity world coordinates)
        public Vector3 anchorAxis; // Joint rotation axis direction (Unity world coordinates)
        public float lowerLimit; // Rotation lower limit (radians)
        public float upperLimit; // Rotation upper limit (radians)
        public float currentPosition; // Current angle (radians)
    }
    
    private List<JointInfo> jointInfos = new List<JointInfo>();
    
    // Currently selected joint information (for rotation axis control)
    private JointInfo selectedJointInfo = null;
    private GameObject rotationAxisLine = null; // Rotation axis visualization line (straight line, shows rotation axis direction)
    private LineRenderer rotationAxisRenderer = null;
    private GameObject rotationRing = null; // Rotation ring (circular, around joint sphere)
    private ParticleSystem rotationRingParticles = null;
    private bool isDraggingAxis = false; // Whether currently dragging rotation axis
    private Vector3 lastMouseWorldPos; // Mouse world coordinates position from last frame
    
    [Header("Rotation Ring Settings")]
    [Tooltip("Rotation ring radius (relative to joint sphere, unit: meters)")]
    public float rotationRingRadius = 0.08f; // Rotation ring radius (meters), default 0.08m (8cm), slightly larger than sphere
    
    [Tooltip("Rotation ring segment count (more segments = smoother but lower performance)")]
    public int rotationRingSegments = 64; // Circle segment count
    
    void Start()
    {
        if (genesisSync == null)
        {
            genesisSync = FindObjectOfType<Sync>();
            if (genesisSync == null)
            {
                Debug.LogError("[JointVisualizer] Sync component not found!");
            }
        }
    }
    
    void Update()
    {
        if (Mouse.current.leftButton.wasPressedThisFrame)
        {
            HandleMouseClick();
        }
        
        if (isDraggingAxis && Mouse.current.leftButton.isPressed)
        {
            HandleAxisDrag();
        }
        else if (isDraggingAxis && Mouse.current.leftButton.wasReleasedThisFrame)
        {
            isDraggingAxis = false;
        }
        
        UpdateJointSpheres();
        
        UpdateSkeletonLine();
        
        if (rotationAxisRenderer != null)
        {
            UpdateRotationAxis();
        }
        
        if (rotationRingParticles != null)
        {
            UpdateRotationRing();
        }
        
        HandleMouseHover();
    }
    
    void HandleMouseClick()
    {
        Camera mainCamera = Camera.main;
        if (mainCamera == null)
        {
            mainCamera = FindObjectOfType<Camera>();
        }
        
        if (mainCamera == null)
        {
            return;
        }
        
        Vector2 mousePos = Mouse.current.position.ReadValue();
        Ray ray = mainCamera.ScreenPointToRay(mousePos);
        RaycastHit hit;
        
        if (Physics.Raycast(ray, out hit, Mathf.Infinity, hitLayer))
        {
            GameObject hitObject = hit.collider.gameObject;
            
            // Check if clicked on rotation ring
            if (rotationRing != null && hitObject == rotationRing)
            {
                // Clicked rotation ring, start dragging
                isDraggingAxis = true;
                lastMouseWorldPos = hit.point;
                if (showDebugLog)
                {
                    Debug.Log("[JointVisualizer] Clicked rotation ring, start dragging");
                }
                return;
            }
            
            if (IsJointSphere(hitObject))
            {
                SelectJointSphere(hitObject);
                return;
            }
            
            LinkInfo linkInfo = FindLinkInfo(hitObject);
            if (linkInfo != null)
            {
                SelectLink(linkInfo.entityIdx, linkInfo.linkIdxLocal, linkInfo.linkGo);
                return;
            }
        }
        
        ClearSelection();
    }
    
    void HandleMouseHover()
    {
        Camera mainCamera = Camera.main;
        if (mainCamera == null)
        {
            mainCamera = FindObjectOfType<Camera>();
        }
        
        if (mainCamera == null)
        {
            return;
        }
        
        Vector2 mousePos = Mouse.current.position.ReadValue();
        Ray ray = mainCamera.ScreenPointToRay(mousePos);
        RaycastHit hit;
        
        GameObject newHovered = null;
        
        if (Physics.Raycast(ray, out hit, Mathf.Infinity, hitLayer))
        {
            GameObject hitObject = hit.collider.gameObject;
            
            // Check if hovering over joint sphere
            if (IsJointSphere(hitObject))
            {
                newHovered = hitObject;
            }
        }
        
        // Update hover state
        if (newHovered != hoveredJointSphere)
        {
            if (hoveredJointSphere != null && hoveredJointSphere != selectedJointSphere)
            {
                SetSphereColor(hoveredJointSphere, jointNormalColor);
            }
            
            hoveredJointSphere = newHovered;
            
            if (hoveredJointSphere != null && hoveredJointSphere != selectedJointSphere)
            {
                SetSphereColor(hoveredJointSphere, jointHoverColor);
            }
        }
    }
    
    bool IsJointSphere(GameObject go)
    {
        return go != null && go.name.StartsWith("JointSphere_");
    }
    
    void SelectJointSphere(GameObject sphere)
    {
        JointInfo jointInfo = FindJointInfo(sphere);
        if (jointInfo == null)
        {
            return;
        }
        
        if (selectedJointSphere != sphere)
        {
            if (selectedJointSphere != null)
            {
                SetSphereColor(selectedJointSphere, jointNormalColor);
            }
            
            ClearRotationAxis();
            
            selectedJointSphere = sphere;
            selectedJointInfo = jointInfo;
            SetSphereColor(selectedJointSphere, jointSelectedColor);
            

            RequestJointInfo(jointInfo.entityIdx, jointInfo.linkIdxLocal, jointInfo.isParentJoint);
        }
        else
        {

            Camera mainCamera = Camera.main;
            if (mainCamera == null)
            {
                mainCamera = FindObjectOfType<Camera>();
            }
            
            if (mainCamera != null)
            {

                Vector3 cameraPos = mainCamera.transform.position;
                Vector3 spherePos = sphere.transform.position;
                Vector3 direction = (spherePos - cameraPos).normalized;
                
                // Calculate angle increment: determine increment sign based on direction vector
                float deltaAngle = jointClickDeltaAngle;
                
                // Adjust increment sign based on Y component of direction vector
                if (direction.y < 0)
                {
                    deltaAngle = -deltaAngle; // Camera below, rotate upward (negative increment)
                }
                
                // Send joint control command (direct control, no info request)
                SendJointControlCommand(jointInfo.entityIdx, jointInfo.linkIdxLocal, jointInfo.isParentJoint, deltaAngle);
                
                if (showDebugLog)
                {
                    Debug.Log($"[JointVisualizer] Clicked selected joint sphere, executing direct control: entity={jointInfo.entityIdx}, link={jointInfo.linkIdxLocal}, isParent={jointInfo.isParentJoint}, deltaAngle={deltaAngle}");
                }
            }
        }
        
        if (showDebugLog)
        {
            Debug.Log($"[JointVisualizer] Selected joint sphere: entity={jointInfo.entityIdx}, link={jointInfo.linkIdxLocal}, isParent={jointInfo.isParentJoint}");
        }
    }
    
    void SendJointControlCommand(int entityIdx, int linkIdxLocal, bool isParentJoint, float deltaAngle)
    {
        // Use Sync's connection
        if (genesisSync == null || !genesisSync.IsConnected())
        {
            if (showDebugLog)
            {
                Debug.LogWarning("[JointVisualizer] Sync not connected, cannot send joint control command");
            }
            return;
        }

        System.Net.Sockets.NetworkStream stream = genesisSync.GetStream();
        if (stream == null)
        {
            if (showDebugLog)
            {
                Debug.LogWarning("[JointVisualizer] Cannot get network stream");
            }
            return;
        }

        try
        {
            JointControlCommand cmd = new JointControlCommand
            {
                command_type = "joint_control",
                entity_idx = entityIdx,
                link_idx_local = linkIdxLocal,
                is_parent_joint = isParentJoint,
                control_type = "delta",  // Use delta control
                delta_value = deltaAngle  // Angle increment (radians)
            };

            string json = JsonUtility.ToJson(cmd);
            byte[] data = System.Text.Encoding.UTF8.GetBytes(json + "\n");

            stream.Write(data, 0, data.Length);
            stream.Flush();

            if (showDebugLog)
            {
                Debug.Log($"[JointVisualizer] Joint control command sent: {json}");
            }
        }
        catch (System.Exception e)
        {
            Debug.LogError($"[JointVisualizer] Failed to send joint control command: {e.Message}");
        }
    }
    

    [System.Serializable]
    public class JointControlCommand
    {
        public string command_type;
        public int entity_idx;
        public int link_idx_local;
        public bool is_parent_joint;
        public string control_type;  // "delta", "position", "velocity", "force"
        public float target_value;  // Target value (for position/velocity/force control)
        public float delta_value;  // Delta value (for delta control)
    }
    
    void SelectLink(int entityIdx, int linkIdxLocal, GameObject linkGo)
    {
        if (selectedEntityIdx == entityIdx && selectedLinkIdxLocal == linkIdxLocal)
        {
            return;
        }
        
        if (showDebugLog)
        {
            Debug.Log($"[JointVisualizer] Selected Link: entity={entityIdx}, link={linkIdxLocal}");
        }
        

        RestoreLinkVisibility();
        
 
        ClearJointSpheres();
        ClearSkeletonLine();
        

        selectedEntityIdx = entityIdx;
        selectedLinkIdxLocal = linkIdxLocal;
        selectedLinkGo = linkGo;
        

        HideLinkMesh(linkGo);
        
        CreateJointSpheres(entityIdx, linkIdxLocal, linkGo);
        
        CreateSkeletonLine();
    }
    
    void RequestJointInfo(int entityIdx, int linkIdxLocal, bool isParentJoint)
    {
        // Use Sync's connection
        if (genesisSync == null || !genesisSync.IsConnected())
        {
            if (showDebugLog)
            {
                Debug.LogWarning("[JointVisualizer] Sync not connected, cannot request joint info");
            }
            return;
        }

        System.Net.Sockets.NetworkStream stream = genesisSync.GetStream();
        if (stream == null)
        {
            if (showDebugLog)
            {
                Debug.LogWarning("[JointVisualizer] Cannot get network stream");
            }
            return;
        }

        try
        {
            JointInfoRequest cmd = new JointInfoRequest
            {
                command_type = "get_joint_info",
                entity_idx = entityIdx,
                link_idx_local = linkIdxLocal,
                is_parent_joint = isParentJoint
            };

            // Serialize to JSON
            string json = JsonUtility.ToJson(cmd);
            byte[] data = System.Text.Encoding.UTF8.GetBytes(json + "\n");

            // Send data
            stream.Write(data, 0, data.Length);
            stream.Flush();

            if (showDebugLog)
            {
                Debug.Log($"[JointVisualizer] Joint info request command sent: {json}");
            }
        }
        catch (System.Exception e)
        {
            Debug.LogError($"[JointVisualizer] Failed to send joint info request command: {e.Message}");
        }
    }
    
    [System.Serializable]
    public class JointInfoRequest
    {
        public string command_type = "get_joint_info";
        public int entity_idx;
        public int link_idx_local;
        public bool is_parent_joint;
    }
    
    // Process joint info response received from Python
    public void OnJointInfoReceived(string jsonResponse)
    {
        try
        {
            if (string.IsNullOrEmpty(jsonResponse))
            {
                Debug.LogError("[JointVisualizer] Received empty joint info response");
                return;
            }
            
            if (showDebugLog)
            {
                Debug.Log($"[JointVisualizer] Received joint info response: {jsonResponse}");
            }
            
            var response = JsonUtility.FromJson<JointInfoResponse>(jsonResponse);
            
            if (response == null)
            {
                Debug.LogError("[JointVisualizer] Failed to parse joint info response: response is null");
                return;
            }
            
            // Validate response data integrity
            if (response.anchor_position == null || response.anchor_position.Length < 3)
            {
                Debug.LogError($"[JointVisualizer] Joint info response missing anchor_position or data incomplete: {jsonResponse}");
                return;
            }
            
            if (response.anchor_axis == null || response.anchor_axis.Length < 3)
            {
                Debug.LogError($"[JointVisualizer] Joint info response missing anchor_axis or data incomplete: {jsonResponse}");
                return;
            }
            
            if (selectedJointInfo == null)
            {
                if (showDebugLog)
                {
                    Debug.LogWarning("[JointVisualizer] Received joint info response but no selected joint, ignoring response");
                }
                return; 
            }
            
            // Validate if response matches currently selected joint
            if (response.entity_idx != selectedJointInfo.entityIdx || 
                response.link_idx_local != selectedJointInfo.linkIdxLocal || 
                response.is_parent_joint != selectedJointInfo.isParentJoint)
            {
                if (showDebugLog)
                {
                    Debug.LogWarning($"[JointVisualizer] Joint info response doesn't match currently selected joint. Response: entity={response.entity_idx}, link={response.link_idx_local}, isParent={response.is_parent_joint}. Currently selected: entity={selectedJointInfo.entityIdx}, link={selectedJointInfo.linkIdxLocal}, isParent={selectedJointInfo.isParentJoint}");
                }
                return;
            }
            
            selectedJointInfo.anchorPosition = new Vector3(
                response.anchor_position[0],     
                response.anchor_position[2],      // Z -> Y
                -response.anchor_position[1]     // -Y -> Z
            );
            
            selectedJointInfo.anchorAxis = new Vector3(
                response.anchor_axis[0],          
                response.anchor_axis[2],          // Z -> Y
                -response.anchor_axis[1]          // -Y -> Z
            ).normalized;
            
            selectedJointInfo.lowerLimit = response.lower_limit;
            selectedJointInfo.upperLimit = response.upper_limit;
            selectedJointInfo.currentPosition = response.current_position;
            selectedJointInfo.jointName = response.joint_name ?? "unknown";
            
            // Create rotation axis visualization
            CreateRotationAxis();
            
            if (showDebugLog)
            {
                Debug.Log($"[JointVisualizer] Received joint info: {selectedJointInfo.jointName}, position={selectedJointInfo.anchorPosition}, axis={selectedJointInfo.anchorAxis}, limits=[{selectedJointInfo.lowerLimit:.3f}, {selectedJointInfo.upperLimit:.3f}], current={selectedJointInfo.currentPosition:.3f}");
            }
        }
        catch (System.Exception e)
        {
            Debug.LogError($"[JointVisualizer] Failed to parse joint info response: {e.Message}\nStack trace: {e.StackTrace}\nJSON response: {jsonResponse}");
        }
    }
    
    [System.Serializable]
    public class JointInfoResponse
    {
        public string command_type = "";
        public int entity_idx = -1;
        public int link_idx_local = -1;
        public bool is_parent_joint = true;
        public string joint_name = "";
        public float[] anchor_position = null;
        public float[] anchor_axis = null;
        public float lower_limit = 0f;
        public float upper_limit = 0f;
        public float current_position = 0f;
    }
    
    void CreateRotationAxis()
    {
        if (showDebugLog)
        {
            Debug.Log("[JointVisualizer] CreateRotationAxis called");
        }
        
        if (selectedJointInfo == null)
        {
            if (showDebugLog)
            {
                Debug.LogWarning("[JointVisualizer] CreateRotationAxis: selectedJointInfo is null");
            }
            return;
        }
        
        ClearRotationAxis();
        CreateRotationRing();
        
        
        if (showDebugLog)
        {
            if (selectedJointInfo != null)
            {
                Debug.Log($"[JointVisualizer] ✓ Rotation ring created successfully: anchor={selectedJointInfo.anchorPosition}, axis direction={selectedJointInfo.anchorAxis}, rotation ring radius={rotationRingRadius}");
            }
            else
            {
                Debug.LogWarning("[JointVisualizer] selectedJointInfo became null after creating rotation ring");
            }
        }
    }
    
    void CreateRotationRing()
    {
        if (selectedJointInfo == null)
        {
            return;
        }

        ClearRotationRing();

        rotationRing = new GameObject("RotationRing");
        rotationRing.transform.SetParent(null);

        // Add Collider for click detection (using SphereCollider, radius slightly larger than rotation ring)
        SphereCollider ringCollider = rotationRing.AddComponent<SphereCollider>();
        ringCollider.radius = rotationRingRadius * 1.2f; // Slightly larger for easier clicking
        ringCollider.isTrigger = true; // Set as trigger to avoid affecting physics

        // Add ParticleSystem component
        rotationRingParticles = rotationRing.AddComponent<ParticleSystem>();

        if (rotationRingParticles == null)
        {
            Debug.LogError("[JointVisualizer] Cannot add ParticleSystem component to rotation ring!");
            Destroy(rotationRing);
            rotationRing = null;
            return;
        }

        ConfigureParticleSystem();

        UpdateRotationRing();
    }

    void ConfigureParticleSystem()
    {
        if (rotationRingParticles == null)
            return;

        var main = rotationRingParticles.main;
        var emission = rotationRingParticles.emission;
        var shape = rotationRingParticles.shape;
        var renderer = rotationRingParticles.GetComponent<ParticleSystemRenderer>();


        main.loop = true;
        main.prewarm = false;
        main.playOnAwake = true;
        main.startLifetime = Mathf.Infinity; // Permanent existence
        main.startSpeed = 0f; // Stationary particles
        main.startSize = new ParticleSystem.MinMaxCurve(0.003f, 0.008f);
        main.startColor = new ParticleSystem.MinMaxGradient(
            new Color(0.1f, 0.3f, 1.0f, 1.0f), 
            new Color(1.0f, 0.6f, 0.2f, 1.0f)
        ); 

        emission.enabled = true;
        emission.rateOverTime = rotationRingSegments * 2f;
        emission.SetBursts(new ParticleSystem.Burst[0]); 


        shape.enabled = true;
        shape.shapeType = ParticleSystemShapeType.Circle;
        shape.radius = rotationRingRadius;
        shape.radiusThickness = 0f; 
        shape.arc = 360f; 
        shape.position = Vector3.zero;
        shape.rotation = Vector3.zero;
        shape.scale = Vector3.one;

        shape.arcSpeed = new ParticleSystem.MinMaxCurve(30f, 60f); // Rotate 30-60 degrees per second

        renderer.renderMode = ParticleSystemRenderMode.Billboard;
        renderer.material = CreateParticleMaterial();
        renderer.sortingOrder = 10; // Ensure rendered in front

        var colorOverLifetime = rotationRingParticles.colorOverLifetime;
        colorOverLifetime.enabled = false;


        var sizeOverLifetime = rotationRingParticles.sizeOverLifetime;
        sizeOverLifetime.enabled = true;
        sizeOverLifetime.size = new ParticleSystem.MinMaxCurve(1f, new AnimationCurve(
            new Keyframe(0f, 0.8f),
            new Keyframe(0.5f, 1.2f),
            new Keyframe(1f, 0.8f)
        ));


        var rotationOverLifetime = rotationRingParticles.rotationOverLifetime;
        rotationOverLifetime.enabled = true;
        rotationOverLifetime.separateAxes = false;
        rotationOverLifetime.z = new ParticleSystem.MinMaxCurve(0f, 360f * 3f); // Self-rotate 3 circles

        var velocityOverLifetime = rotationRingParticles.velocityOverLifetime;
        velocityOverLifetime.enabled = true;
        velocityOverLifetime.orbitalX = new ParticleSystem.MinMaxCurve(0f, 0f);
        velocityOverLifetime.orbitalY = new ParticleSystem.MinMaxCurve(0f, 0f);
        velocityOverLifetime.orbitalZ = new ParticleSystem.MinMaxCurve(-10f, 10f); // Orbital rotation
    }

    Material CreateParticleMaterial()
    {
        Shader particleShader = Shader.Find("Sprites/Default");
        if (particleShader == null)
        {
            particleShader = Shader.Find("Particles/Standard Unlit");
        }
        if (particleShader == null)
        {
            particleShader = Shader.Find("Unlit/Color");
        }

        Material particleMat = new Material(particleShader);
        particleMat.color = new Color(0.3f, 0.7f, 1.0f, 0.8f); // Tech blue

        return particleMat;
    }
    
    void UpdateRotationRing()
    {
        if (rotationRingParticles == null || selectedJointInfo == null || selectedJointSphere == null)
        {
            return;
        }

        Vector3 spherePos = selectedJointSphere.transform.position;
        Vector3 axisDir = selectedJointInfo.anchorAxis.normalized;

        if (axisDir.magnitude < 0.001f)
        {
            axisDir = Vector3.up;
        }

        if (rotationRing != null)
        {
            rotationRing.transform.position = spherePos;
            rotationRing.transform.rotation = Quaternion.LookRotation(axisDir);

            if (!rotationRingParticles.isPlaying)
            {
                rotationRingParticles.Play();
            }
        }


        if (rotationRing != null)
        {
            SphereCollider collider = rotationRing.GetComponent<SphereCollider>();
            if (collider != null)
            {
                collider.center = Vector3.zero;
                rotationRing.transform.position = spherePos;
            }
        }

    }

    
    void ClearRotationRing()
    {
        if (rotationRing != null)
        {
            Destroy(rotationRing);
            rotationRing = null;
            rotationRingParticles = null;
        }
    }
    
    void UpdateRotationAxis()
    {
        if (rotationAxisRenderer == null)
        {
            if (showDebugLog)
            {
                Debug.LogWarning("[JointVisualizer] UpdateRotationAxis: rotationAxisRenderer is null");
            }
            return;
        }
        
        if (selectedJointInfo == null)
        {
            if (showDebugLog)
            {
                Debug.LogWarning("[JointVisualizer] UpdateRotationAxis: selectedJointInfo is null");
            }
            return;
        }
        

        float axisLength = 0.3f;
        Vector3 anchorPos = selectedJointInfo.anchorPosition;
        Vector3 axisDir = selectedJointInfo.anchorAxis;
        
        if (axisDir.magnitude < 0.001f)
        {
            axisDir = Vector3.up;
        }
        else
        {
            axisDir = axisDir.normalized;
        }
        
        Vector3 startPoint = anchorPos - axisDir * axisLength;
        Vector3 endPoint = anchorPos + axisDir * axisLength;
        

        if (rotationAxisRenderer.positionCount >= 2)
        {
            rotationAxisRenderer.SetPosition(0, startPoint);
            rotationAxisRenderer.SetPosition(1, endPoint);
        }
        

        Color axisColor = GetAxisColor();
        rotationAxisRenderer.startColor = axisColor;
        rotationAxisRenderer.endColor = axisColor;
    }
    
    Color GetAxisColor()
    {
        if (selectedJointInfo == null)
        {
            return Color.cyan;
        }
        
        float range = selectedJointInfo.upperLimit - selectedJointInfo.lowerLimit;
        if (range <= 0)
        {
            return Color.cyan;
        }
        
        float normalizedPos = (selectedJointInfo.currentPosition - selectedJointInfo.lowerLimit) / range;
        
        if (normalizedPos < 0.1f || normalizedPos > 0.9f)
        {
            return Color.red;
        }
        else if (normalizedPos < 0.2f || normalizedPos > 0.8f)
        {
            return Color.yellow; 
        }
        else
        {
            return Color.cyan; 
        }
    }
    
    void ClearRotationAxis()
    {
        if (rotationAxisLine != null)
        {
            Destroy(rotationAxisLine);
            rotationAxisLine = null;
            rotationAxisRenderer = null;
        }
        
        ClearRotationRing();
        isDraggingAxis = false;
    }
    
    void HandleAxisDrag()
    {
        if (selectedJointInfo == null || selectedJointSphere == null)
        {
            return;
        }
        
        Camera mainCamera = Camera.main;
        if (mainCamera == null)
        {
            mainCamera = FindObjectOfType<Camera>();
        }
        
        if (mainCamera == null)
        {
            return;
        }
        
        Vector2 mousePos = Mouse.current.position.ReadValue();
        Ray ray = mainCamera.ScreenPointToRay(mousePos);
        Vector3 spherePos = selectedJointSphere.transform.position;
        Vector3 axisDir = selectedJointInfo.anchorAxis.normalized;
        
        Vector3 up = Vector3.up;
        if (Vector3.Dot(axisDir, up) > 0.9f)
        {
            up = Vector3.forward;
        }
        Vector3 right = Vector3.Cross(axisDir, up).normalized;
        Vector3 forward = Vector3.Cross(right, axisDir).normalized;
        
        Plane ringPlane = new Plane(axisDir, spherePos);
        float enter;
        if (ringPlane.Raycast(ray, out enter))
        {
            Vector3 hitPoint = ray.GetPoint(enter);
            Vector3 toHit = hitPoint - spherePos;
            
            Vector3 projectedPoint = spherePos + Vector3.ProjectOnPlane(toHit, axisDir);
            Vector3 toProjected = projectedPoint - spherePos;
            
            if (toProjected.magnitude > 0.001f)
            {
                float currentAngle = Mathf.Atan2(Vector3.Dot(toProjected, forward), Vector3.Dot(toProjected, right));
                
                if (!isDraggingAxis)
                {
                    lastMouseWorldPos = hitPoint;
                    isDraggingAxis = true;
                    return;
                }
                
                Vector3 toLast = lastMouseWorldPos - spherePos;
                Vector3 projectedLast = spherePos + Vector3.ProjectOnPlane(toLast, axisDir);
                Vector3 toProjectedLast = projectedLast - spherePos;
                float lastAngle = 0f;
                if (toProjectedLast.magnitude > 0.001f)
                {
                    lastAngle = Mathf.Atan2(Vector3.Dot(toProjectedLast, forward), Vector3.Dot(toProjectedLast, right));
                }
                
                float angleDelta = -(currentAngle - lastAngle);
                
                if (angleDelta > Mathf.PI)
                {
                    angleDelta -= 2f * Mathf.PI;
                }
                else if (angleDelta < -Mathf.PI)
                {
                    angleDelta += 2f * Mathf.PI;
                }
                
                angleDelta = Mathf.Clamp(angleDelta, -0.2f, 0.2f);
                
                float newTargetAngle = selectedJointInfo.currentPosition + angleDelta;
                
                newTargetAngle = Mathf.Clamp(newTargetAngle, selectedJointInfo.lowerLimit, selectedJointInfo.upperLimit);
                
                SendJointPositionCommand(selectedJointInfo.entityIdx, selectedJointInfo.linkIdxLocal, selectedJointInfo.isParentJoint, newTargetAngle);
                
                selectedJointInfo.currentPosition = newTargetAngle;
                
                lastMouseWorldPos = hitPoint;
                
                if (showDebugLog && Time.frameCount % 10 == 0)
                {
                    Debug.Log($"[JointVisualizer] Dragging rotation ring: angle={newTargetAngle:.3f}, limits=[{selectedJointInfo.lowerLimit:.3f}, {selectedJointInfo.upperLimit:.3f}]");
                }
            }
        }
    }
    
    void SendJointPositionCommand(int entityIdx, int linkIdxLocal, bool isParentJoint, float targetAngle)
    {
        if (genesisSync == null || !genesisSync.IsConnected())
        {
            return;
        }

        System.Net.Sockets.NetworkStream stream = genesisSync.GetStream();
        if (stream == null)
        {
            return;
        }

        try
        {
            JointControlCommand cmd = new JointControlCommand
            {
                command_type = "joint_control",
                entity_idx = entityIdx,
                link_idx_local = linkIdxLocal,
                is_parent_joint = isParentJoint,
                control_type = "position", 
                target_value = targetAngle 
            };

            string json = JsonUtility.ToJson(cmd);
            byte[] data = System.Text.Encoding.UTF8.GetBytes(json + "\n");

            stream.Write(data, 0, data.Length);
            stream.Flush();
        }
        catch (System.Exception e)
        {
            Debug.LogError($"[JointVisualizer] Failed to send joint position control command: {e.Message}");
        }
    }
    
    void ClearSelection()
    {
        if (showDebugLog)
        {
            Debug.Log("[JointVisualizer] Clear selection");
        }
        
        RestoreLinkVisibility();
        
        selectedEntityIdx = -1;
        selectedLinkIdxLocal = -1;
        selectedLinkGo = null;
        selectedJointSphere = null;
        hoveredJointSphere = null;
        
        ClearJointSpheres();
        ClearSkeletonLine();
        ClearRotationAxis();
    }
    
    void CreateJointSpheres(int entityIdx, int linkIdxLocal, GameObject linkGo)
    {
        if (linkGo == null)
        {
            return;
        }
        
        Transform parentJointTransform = linkGo.transform;
        
        CreateJointSphere(entityIdx, linkIdxLocal, true, parentJointTransform, "ParentJoint");
        
        GameObject childLinkGo = FindChildLink(entityIdx, linkIdxLocal + 1);
        if (childLinkGo != null)
        {
            CreateJointSphere(entityIdx, linkIdxLocal, false, childLinkGo.transform, "ChildJoint");
        }
        else
        {
            Transform linkTransform = linkGo.transform;
            for (int i = 0; i < linkTransform.childCount; i++)
            {
                Transform child = linkTransform.GetChild(i);
                
                if (child.name.StartsWith("Link_"))
                {
                    CreateJointSphere(entityIdx, linkIdxLocal, false, child, "ChildJoint");
                    break;
                }
            }
            
            if (jointInfos.Count == 1)
            {
                Renderer renderer = linkGo.GetComponentInChildren<Renderer>();
                if (renderer != null)
                {
                    Bounds bounds = renderer.bounds;
                    Vector3 endWorldPosition = bounds.center + (bounds.max - bounds.center).normalized * bounds.size.magnitude * 0.5f;
                    
                    GameObject tempEnd = new GameObject("TempJointEnd");
                    tempEnd.transform.SetParent(linkGo.transform);
                    tempEnd.transform.localPosition = linkGo.transform.InverseTransformPoint(endWorldPosition);
                    tempEnd.transform.localRotation = Quaternion.identity;
                    
                    CreateJointSphere(entityIdx, linkIdxLocal, false, tempEnd.transform, "ChildJoint");
                }
            }
        }
    }
    
    GameObject FindChildLink(int entityIdx, int childLinkIdxLocal)
    {
        if (genesisSync == null)
        {
            return null;
        }
        GameObject entityRoot = GameObject.Find($"Entity_{entityIdx}_");
        if (entityRoot == null)
        {
            GameObject[] entities = GameObject.FindGameObjectsWithTag("Untagged");
            foreach (GameObject entity in entities)
            {
                if (entity.name.StartsWith($"Entity_{entityIdx}_"))
                {
                    entityRoot = entity;
                    break;
                }
            }
        }
        
        if (entityRoot == null)
        {
            return null;
        }
        Transform entityTransform = entityRoot.transform;
        for (int i = 0; i < entityTransform.childCount; i++)
        {
            Transform child = entityTransform.GetChild(i);
            if (child.name.StartsWith($"Link_{childLinkIdxLocal}_"))
            {
                return child.gameObject;
            }
        }
        
        return null;
    }
    
    void CreateJointSphere(int entityIdx, int linkIdxLocal, bool isParentJoint, Transform targetTransform, string nameSuffix)
    {
        GameObject sphere = GameObject.CreatePrimitive(PrimitiveType.Sphere);
        sphere.name = $"JointSphere_{entityIdx}_{linkIdxLocal}_{(isParentJoint ? "P" : "C")}";
        sphere.transform.localScale = Vector3.one * jointSphereRadius * 2f;
        sphere.transform.position = targetTransform.position;
        sphere.transform.rotation = Quaternion.identity; 
        
        Renderer renderer = sphere.GetComponent<Renderer>();
        if (renderer != null)
        {
            Material mat = new Material(Shader.Find("Universal Render Pipeline/Lit"));
            if (mat == null)
            {
                mat = new Material(Shader.Find("Standard"));
            }
            mat.color = jointNormalColor;
            renderer.material = mat;
            
            // Set to transparent (if color has alpha)
            if (jointNormalColor.a < 1f)
            {
                mat.SetFloat("_Surface", 1); // Transparent
                mat.SetFloat("_Blend", 0); // Alpha
                mat.SetFloat("_SrcBlend", 5); // SrcAlpha
                mat.SetFloat("_DstBlend", 10); // OneMinusSrcAlpha
                mat.SetFloat("_ZWrite", 0); // Off
                mat.renderQueue = 3000; // Transparent queue
            }
        }
        
        Collider collider = sphere.GetComponent<Collider>();
        if (collider != null)
        {
            collider.isTrigger = true; 
        }
        
        jointSpheres.Add(sphere);
        
        JointInfo jointInfo = new JointInfo
        {
            sphere = sphere,
            entityIdx = entityIdx,
            linkIdxLocal = linkIdxLocal,
            isParentJoint = isParentJoint,
            targetTransform = targetTransform
        };
        jointInfos.Add(jointInfo);
        
        if (showDebugLog)
        {
            Vector3 sphereWorldPos = sphere.transform.position;
            Vector3 targetWorldPos = targetTransform.position;
            float posDiff = Vector3.Distance(sphereWorldPos, targetWorldPos);
        }
    }
    
    void UpdateJointSpheres()
    {
        foreach (JointInfo jointInfo in jointInfos)
        {
            if (jointInfo.sphere != null && jointInfo.targetTransform != null)
            {
                jointInfo.sphere.transform.position = jointInfo.targetTransform.position;
                if (jointInfo.sphere.transform.localScale.x != jointSphereRadius * 2f)
                {
                    jointInfo.sphere.transform.localScale = Vector3.one * jointSphereRadius * 2f;
                }
            }
        }
    }
    
    void ClearJointSpheres()
    {
        foreach (GameObject sphere in jointSpheres)
        {
            if (sphere != null)
            {
                Destroy(sphere);
            }
        }
        jointSpheres.Clear();
        jointInfos.Clear();
    }
    
    void SetSphereColor(GameObject sphere, Color color)
    {
        if (sphere == null)
        {
            return;
        }
        
        Renderer renderer = sphere.GetComponent<Renderer>();
        if (renderer != null && renderer.material != null)
        {
            renderer.material.color = color;
            if (color.a < 1f)
            {
                renderer.material.SetFloat("_Surface", 1);
                renderer.material.SetFloat("_Blend", 0);
                renderer.material.SetFloat("_SrcBlend", 5);
                renderer.material.SetFloat("_DstBlend", 10);
                renderer.material.SetFloat("_ZWrite", 0);
                renderer.material.renderQueue = 3000;
            }
        }
    }
    
    JointInfo FindJointInfo(GameObject sphere)
    {
        foreach (JointInfo jointInfo in jointInfos)
        {
            if (jointInfo.sphere == sphere)
            {
                return jointInfo;
            }
        }
        return null;
    }
    
    class LinkInfo
    {
        public int entityIdx;
        public int linkIdxLocal;
        public GameObject linkGo;
    }
    
    LinkInfo FindLinkInfo(GameObject go)
    {
        if (go == null)
        {
            return null;
        }
        
        if (go.name.StartsWith("Link_"))
        {
            return ParseLinkName(go);
        }
        
        Transform current = go.transform;
        while (current != null)
        {
            if (current.name.StartsWith("Link_"))
            {
                return ParseLinkName(current.gameObject);
            }
            current = current.parent;
        }
        
        return null;
    }
    
    LinkInfo ParseLinkName(GameObject linkGo)
    {
        string name = linkGo.name;
        string[] parts = name.Split('_');
        
        if (parts.Length >= 2 && parts[0] == "Link")
        {
            if (int.TryParse(parts[1], out int linkIdxLocal))
            {
                Transform entityRoot = linkGo.transform.parent;
                while (entityRoot != null && !entityRoot.name.StartsWith("Entity_"))
                {
                    entityRoot = entityRoot.parent;
                }
                
                if (entityRoot != null)
                {
                    string entityName = entityRoot.name;
                    string[] entityParts = entityName.Split('_');
                    if (entityParts.Length >= 2 && int.TryParse(entityParts[1], out int entityIdx))
                    {
                        return new LinkInfo
                        {
                            entityIdx = entityIdx,
                            linkIdxLocal = linkIdxLocal,
                            linkGo = linkGo
                        };
                    }
                }
            }
        }
        
        return null;
    }
    
    void HideLinkMesh(GameObject linkGo)
    {
        if (linkGo == null)
        {
            return;
        }

        Renderer[] renderers = linkGo.GetComponentsInChildren<Renderer>(true);
        foreach (Renderer renderer in renderers)
        {
            if (renderer != null && renderer is MeshRenderer)
            {
                HiddenRendererInfo info = new HiddenRendererInfo
                {
                    renderer = renderer,
                    originalMaterial = renderer.material,
                    wasEnabled = renderer.enabled,
                    wireframeObject = null
                };

                renderer.enabled = false;

                if (showWireframe)
                {
                    info.wireframeObject = CreateWireframeObject(renderer as MeshRenderer);
                }

                hiddenRendererInfos.Add(info);
            }
        }

        if (showDebugLog)
        {
            Debug.Log($"[JointVisualizer] Set translucent display for {hiddenRendererInfos.Count} renderers");
        }
    }

    Material CreateTransparentMaterial(Material originalMaterial)
    {
        Material transparentMat = new Material(originalMaterial);
        transparentMat.SetFloat("_Surface", 1); // Transparent
        transparentMat.SetFloat("_Blend", 0); // Alpha
        transparentMat.SetFloat("_SrcBlend", 5); // SrcAlpha
        transparentMat.SetFloat("_DstBlend", 10); // OneMinusSrcAlpha
        transparentMat.SetFloat("_ZWrite", 0); // Off
        transparentMat.renderQueue = 3000; // Transparent queue

        Color baseColor = originalMaterial.HasProperty("_Color") ? originalMaterial.color : Color.white;
        baseColor.a = selectedLinkTransparency;
        transparentMat.color = baseColor;

        return transparentMat;
    }

    GameObject CreateWireframeObject(MeshRenderer meshRenderer)
    {
        if (meshRenderer == null)
            return null;

        MeshFilter meshFilter = meshRenderer.GetComponent<MeshFilter>();
        if (meshFilter == null || meshFilter.sharedMesh == null)
            return null;

 
        GameObject wireframeObj = new GameObject("Wireframe_" + meshRenderer.gameObject.name);
        wireframeObj.transform.SetParent(meshRenderer.transform);
        wireframeObj.transform.localPosition = Vector3.zero;
        wireframeObj.transform.localRotation = Quaternion.identity;
        wireframeObj.transform.localScale = Vector3.one;


        LineRenderer lineRenderer = wireframeObj.AddComponent<LineRenderer>();


        Shader lineShader = Shader.Find("Sprites/Default");
        if (lineShader == null)
            lineShader = Shader.Find("Unlit/Color");
        if (lineShader != null)
        {
            lineRenderer.material = new Material(lineShader);
            lineRenderer.material.color = wireframeColor;
        }

        lineRenderer.startColor = wireframeColor;
        lineRenderer.endColor = wireframeColor;
        lineRenderer.startWidth = wireframeWidth;
        lineRenderer.endWidth = wireframeWidth;
        lineRenderer.useWorldSpace = false; 
        lineRenderer.loop = false;

        
        Mesh mesh = meshFilter.sharedMesh;
        Vector3[] vertices = mesh.vertices;
        int[] triangles = mesh.triangles;

        
        List<Vector3> lines = new List<Vector3>();

        
        HashSet<string> edgeSet = new HashSet<string>();

        for (int i = 0; i < triangles.Length; i += 3)
        {
            int v0 = triangles[i];
            int v1 = triangles[i + 1];
            int v2 = triangles[i + 2];

            
            AddEdge(lines, edgeSet, vertices[v0], vertices[v1]);
            AddEdge(lines, edgeSet, vertices[v1], vertices[v2]);
            AddEdge(lines, edgeSet, vertices[v2], vertices[v0]);
        }

        lineRenderer.positionCount = lines.Count;
        for (int i = 0; i < lines.Count; i++)
        {
            lineRenderer.SetPosition(i, lines[i]);
        }

        return wireframeObj;
    }

    void AddEdge(List<Vector3> lines, HashSet<string> edgeSet, Vector3 v1, Vector3 v2)
    {
        string edgeKey = v1.x < v2.x || (v1.x == v2.x && v1.y < v2.y) || (v1.x == v2.x && v1.y == v2.y && v1.z < v2.z)
            ? $"{v1.x:F6},{v1.y:F6},{v1.z:F6}-{v2.x:F6},{v2.y:F6},{v2.z:F6}"
            : $"{v2.x:F6},{v2.y:F6},{v2.z:F6}-{v1.x:F6},{v1.y:F6},{v1.z:F6}";

        if (!edgeSet.Contains(edgeKey))
        {
            edgeSet.Add(edgeKey);
            lines.Add(v1);
            lines.Add(v2);
        }
    }
    
    void RestoreLinkVisibility()
    {
        foreach (HiddenRendererInfo info in hiddenRendererInfos)
        {
            if (info.renderer != null)
            {
                info.renderer.material = info.originalMaterial;
                info.renderer.enabled = info.wasEnabled;
            }

            if (info.wireframeObject != null)
            {
                Destroy(info.wireframeObject);
            }
        }
        hiddenRendererInfos.Clear();
    }
    
    void CreateSkeletonLine()
    {
        if (jointInfos.Count < 2)
        {
            return;
        }
        
        JointInfo parentJoint = null;
        JointInfo childJoint = null;
        
        foreach (JointInfo jointInfo in jointInfos)
        {
            if (jointInfo.isParentJoint)
            {
                parentJoint = jointInfo;
            }
            else
            {
                childJoint = jointInfo;
            }
        }
        
        if (parentJoint == null || childJoint == null)
        {
            return;
        }
        
        skeletonLineGo = new GameObject("SkeletonLine");
        skeletonLineRenderer = skeletonLineGo.AddComponent<LineRenderer>();
        
        skeletonLineRenderer.material = new Material(Shader.Find("Universal Render Pipeline/Unlit"));
        if (skeletonLineRenderer.material == null)
        {
            skeletonLineRenderer.material = new Material(Shader.Find("Unlit/Color"));
        }
        skeletonLineRenderer.material.color = skeletonLineColor;
        
        skeletonLineRenderer.startWidth = skeletonLineWidth;
        skeletonLineRenderer.endWidth = skeletonLineWidth;
        skeletonLineRenderer.positionCount = 2;
        skeletonLineRenderer.useWorldSpace = true;
        skeletonLineRenderer.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
        skeletonLineRenderer.receiveShadows = false;
        
        UpdateSkeletonLine();
        
        if (showDebugLog)
        {
            Debug.Log("[JointVisualizer] Create skeleton line");
        }
    }
    
    void UpdateSkeletonLine()
    {
        if (skeletonLineRenderer == null || jointInfos.Count < 2)
        {
            return;
        }
        
        JointInfo parentJoint = null;
        JointInfo childJoint = null;
        
        foreach (JointInfo jointInfo in jointInfos)
        {
            if (jointInfo.isParentJoint)
            {
                parentJoint = jointInfo;
            }
            else
            {
                childJoint = jointInfo;
            }
        }
        
        if (parentJoint == null || childJoint == null || 
            parentJoint.sphere == null || childJoint.sphere == null)
        {
            return;
        }
        
        Vector3 parentPos = parentJoint.sphere.transform.position;
        Vector3 childPos = childJoint.sphere.transform.position;
        skeletonLineRenderer.SetPosition(0, parentPos);
        skeletonLineRenderer.SetPosition(1, childPos);
    }
    
    void ClearSkeletonLine()
    {
        if (skeletonLineGo != null)
        {
            Destroy(skeletonLineGo);
            skeletonLineGo = null;
            skeletonLineRenderer = null;
        }
    }
    
    void OnDestroy()
    {
        RestoreLinkVisibility();
        ClearJointSpheres();
        ClearSkeletonLine();
    }
}

