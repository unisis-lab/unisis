using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;
using UnityEngine.InputSystem;
using UnityEngine.EventSystems;

/// <summary>
/// Genesis joint visualization script - Display robotic arm joints and support interaction
/// </summary>
public class JointVisualizer : MonoBehaviour
{
    [Header("References")]
    public Sync genesisSync;
    
    [Header("Visualization Settings")]
    [Tooltip("Joint sphere radius")]
    public float jointSphereRadius = 0.028f;
    
    [Tooltip("Joint sphere color (unselected)")]
    public Color jointNormalColor = new Color(0.8f, 0.8f, 0.9f, 0.8f); // Silver, translucent
    
    [Tooltip("Joint sphere color (selected)")]
    public Color jointSelectedColor = new Color(1f, 0f, 0f, 1f); // Red, opaque
    
    [Tooltip("Joint sphere color (hover)")]
    public Color jointHoverColor = new Color(1f, 0.8f, 0f, 1f); // Yellow, opaque
    
    [Tooltip("Skeleton line width")]
    public float skeletonLineWidth = 0.0035f;
    
    [Tooltip("Skeleton line color (keep dark — HDRP bloom turns bright lines into neon)")]
    public Color skeletonLineColor = new Color(0.14f, 0.34f, 0.5f, 1f);
    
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

    [Tooltip("Selected-link outer outline color.")]
    public Color outlineColor = new Color(0.15f, 0.75f, 1f, 1f);

    [Tooltip("Outline shell scale vs original mesh (larger = thicker rim).")]
    [Range(1.01f, 1.12f)]
    public float outlineScale = 1.06f;

    [Header("Debug")]
    public bool showDebugLog = true;

    [Header("Picture-in-Picture Settings")]
    [Tooltip("Whether to show picture-in-picture for selected mesh")]
    public bool showPictureInPicture = true;

    [Tooltip("Picture-in-picture size (screen pixels)")]
    public Vector2 pictureInPictureSize = new Vector2(200, 150);

    [Tooltip("Picture-in-picture position anchor (0,0 = bottom-left, 1,1 = top-right)")]
    public Vector2 pictureInPictureAnchor = new Vector2(1, 0); // Bottom-right corner

    [Tooltip("Picture-in-picture position offset from anchor (pixels)")]
    public Vector2 pictureInPictureOffset = new Vector2(-10, 10);

    [Tooltip("Picture-in-picture background color")]
    public Color pictureInPictureBackgroundColor = Color.black;

    [Tooltip("Mesh transparency in picture-in-picture")]
    public float pipMeshTransparency = 0.4f;

    [Tooltip("Mesh wireframe color in picture-in-picture")]
    public Color pipMeshWireframeColor = new Color(0.3f, 0.7f, 1.0f, 1.0f);

    [Tooltip("Link cylinder color in picture-in-picture")]
    public Color pipLinkCylinderColor = new Color(0.8f, 0.6f, 0.2f, 1.0f);

    [Tooltip("Layer for picture-in-picture objects (must be different from main scene layers)")]
    public int pictureInPictureLayer = 31; // Layer 31 is typically unused
    
    // Currently selected link information
    private int selectedEntityIdx = -1;
    private int selectedLinkIdxLocal = -1;
    private GameObject selectedLinkGo = null; // Store reference to original link GameObject for camera positioning
    
    // Currently displayed joint spheres
    private List<GameObject> jointSpheres = new List<GameObject>();
    private readonly List<GameObject> jointHelperGos = new List<GameObject>();
    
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
    private bool isDraggingAxis = false; // Whether currently dragging rotation axis
    Vector2 _lastDragScreenPos;
    bool _loggedFirstDragCommand;
    private Vector3 lastMouseWorldPos; // Mouse world coordinates position from last frame
    
    // Electron input state tracking
    private bool electronLeftButtonDown = false;
    private Vector2 electronMousePosition = Vector2.zero;

    // Picture-in-picture related
    private Canvas pictureInPictureCanvas = null;
    private RawImage pictureInPictureRawImage = null;
    private Text pictureInPictureTitleText = null;
    private Text pictureInPictureSubtitleText = null;
    private RectTransform pictureInPicturePanelRect = null;
    private GameObject pictureInPictureSceneRoot = null;
    private Camera pictureInPictureCamera = null;
    private RenderTexture pictureInPictureRenderTexture = null;
    private Light pictureInPictureLight = null; // Independent light for picture-in-picture scene
    private GameObject pictureInPictureExposureVolume = null;
    
    // Picture-in-picture rotation (3D viewer style)
    private bool isRotatingPictureInPicture = false;
    private Vector2 lastPictureInPictureMousePos;
    private Vector2 pictureInPictureMouseStartPos; // Initial mouse position when button was pressed
    private float pictureInPictureRotationX = 0f; // Horizontal rotation (yaw)
    private float pictureInPictureRotationY = 0f; // Vertical rotation (pitch)
    private Vector3 pictureInPictureRotationCenter = Vector3.zero; // Center point for rotation
    private float pictureInPictureCameraDistance = 2f; // Distance from center
    private float pictureInPictureRotationSensitivity = 2f; // Rotation sensitivity
    [Tooltip("Zoom sensitivity for picture-in-picture (distance change per scroll unit)")]
    public float pictureInPictureZoomSensitivity = 0.5f;
    [Tooltip("Minimum camera distance for picture-in-picture zoom")]
    public float pictureInPictureMinDistance = 0.5f;
    [Tooltip("Maximum camera distance for picture-in-picture zoom")]
    public float pictureInPictureMaxDistance = 10f;
    
    // Picture-in-picture click markers
    private List<GameObject> pictureInPictureClickMarkers = new List<GameObject>();
    [Tooltip("Size of click marker sphere in picture-in-picture")]
    public float pictureInPictureMarkerSize = 0.02f; // 2cm radius
    
    // Store main camera's original culling mask to restore later
    private Camera mainCamera = null;
    private int mainCameraOriginalCullingMask = -1;
    
    // Dynamic cameras created from click markers
    private class ClickCameraInfo
    {
        public GameObject marker;
        public Camera camera;
        public RenderTexture renderTexture;
        public RawImage rawImage;
        public Vector3 localPosition; // Position relative to original mesh
        public Quaternion localRotation; // Rotation relative to original mesh
        public GameObject originalLinkGo; // Reference to original link GameObject
    }
    private List<ClickCameraInfo> clickCameras = new List<ClickCameraInfo>();
    private Canvas leftSideCameraCanvas = null;

    [Tooltip("Size of each camera view on left side (pixels, relative to 640x480 reference resolution)")]
    public Vector2 leftCameraViewSize = new Vector2(160, 120); // Reduced by half (was 320x240)
    [Tooltip("Spacing between camera views on left side (pixels)")]
    public float leftCameraViewSpacing = 10f;
    [Tooltip("Offset from top-left corner (pixels)")]
    public Vector2 leftCameraViewOffset = new Vector2(20, -20);

    // Tactile sensors (right-side overlay with 2D grid + displacement arrows + heatmap)
    private class TactileOverlayInfo
    {
        public string handleId;
        public string displayName;
        public Texture2D texture;
        public RawImage rawImage;
        public Texture2D heatmapTexture;
        public RawImage heatmapRawImage;
        public GameObject container;
        public Vector2[] probePos2D;
        public Vector3 ortho1, ortho2;
        public float maxMagnitude;
        public int texWidth = 256;
        public int texHeight = 256;
        public float margin;
        public float scaleU, scaleV;
        public float minU, minV;
    }
    private List<TactileOverlayInfo> tactileOverlays = new List<TactileOverlayInfo>();
    private Canvas rightSideTactileCanvas = null;
    [Tooltip("Size of each tactile view on right side (in 640x480 reference); large so displacement arrows are readable")]
    public Vector2 rightTactileViewSize = new Vector2(160, 120);
    [Tooltip("Spacing between tactile views on right side (pixels)")]
    public float rightTactileViewSpacing = 10f;
    [Tooltip("Offset from top-right corner (pixels)")]
    public Vector2 rightTactileViewOffset = new Vector2(-20, -20);
    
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
        
        // Subscribe to Electron input events from ElectronEventManager
        ElectronEventManager.OnLeftMouseDown += HandleElectronLeftMouseDown;
        ElectronEventManager.OnLeftMouseUp += HandleElectronLeftMouseUp;
    }
    
    /// <summary>
    /// Handle Electron left mouse button down event
    /// </summary>
    void HandleElectronLeftMouseDown(Vector2 unityPos)
    {
        electronLeftButtonDown = true;
        electronMousePosition = unityPos;
        
        // Use Electron mouse position for click handling
        HandleMouseClickWithPosition(unityPos, true);
        
        if (showDebugLog)
        {
            Debug.Log($"[JointVisualizer] Electron left mouse down at Unity coordinates: ({unityPos.x}, {unityPos.y})");
        }
    }
    
    /// <summary>
    /// Handle Electron left mouse button up event
    /// </summary>
    void HandleElectronLeftMouseUp(Vector2 unityPos)
    {
        electronLeftButtonDown = false;
        electronMousePosition = unityPos;
        
        // Stop dragging if was dragging
        if (isDraggingAxis)
        {
            isDraggingAxis = false;
        }
    }
    
    void Update()
    {
        bool unityLeftPressed = Mouse.current != null && Mouse.current.leftButton.wasPressedThisFrame;
        bool unityLeftHeld = Mouse.current != null && Mouse.current.leftButton.isPressed;

        // Only skip Unity click when Electron actually owns this press.
        // (Old LastMousePosition!=0 check permanently blocked Editor Play clicks after any Electron move.)
        if (unityLeftPressed && !electronLeftButtonDown)
            HandleMouseClick();

        if (isDraggingAxis)
        {
            if (electronLeftButtonDown && ElectronEventManager.Instance != null &&
                ElectronEventManager.LastMousePosition != Vector2.zero)
            {
                electronMousePosition = ElectronEventManager.LastMousePosition;
            }

            if (unityLeftHeld || electronLeftButtonDown)
                HandleAxisDrag();
            else
                isDraggingAxis = false;
        }

        UpdateJointSpheres();
        UpdateSkeletonLine();

        if (rotationAxisRenderer != null)
            UpdateRotationAxis();
        if (rotationRing != null)
            UpdateRotationRing();

        HandleMouseHover();
        HandlePictureInPictureRotation();
        HandlePictureInPictureZoom();
    }
    
    void HandleMouseClick()
    {
        Vector2 mousePos = Mouse.current.position.ReadValue();
        HandleMouseClickWithPosition(mousePos, false);
    }
    
    /// <summary>
    /// Handle mouse click with specified screen position (works for both Unity Input System and Electron input)
    /// </summary>
    void HandleMouseClickWithPosition(Vector2 mousePos, bool fromElectronInput)
    {
        UnisisScreenPick.EnsureMeshCollidersForPicking(force: true);

        Camera pickCamera = UnisisScreenPick.GetCameraForScreenPoint(mousePos);
        if (pickCamera == null)
            pickCamera = Camera.main;
        if (pickCamera == null)
            pickCamera = FindObjectOfType<Camera>();

        if (pickCamera == null)
        {
            return;
        }

        bool rawImageRay = UnisisScreenPick.TryRenderTextureRawImageRay(mousePos, out Ray rawRay, out Camera rawCam, out RawImage rawImage);
        if (rawImageRay)
        {
            pickCamera = rawCam;
        }

        Vector2 rayInputPos = ConvertElectronScreenPointToRayInput(pickCamera, mousePos, fromElectronInput);
        Debug.Log(
            $"[JointVisualizer] Click source={(fromElectronInput ? "Electron" : "Unity")} raw=({mousePos.x:F2},{mousePos.y:F2}) ray=({rayInputPos.x:F2},{rayInputPos.y:F2}) " +
            $"| Screen={Screen.width}x{Screen.height} pick={UnisisScreenPick.DescribePick(mousePos)} pickCam={pickCamera.name} pickPixelRect={pickCamera.pixelRect}");

        Ray ray = rawImageRay ? rawRay : pickCamera.ScreenPointToRay(rayInputPos);

        // Prefer gizmo hits (ring / joint spheres). A single Raycast often hits robot MeshColliders
        // in front of the ring's trigger SphereCollider — SelectLink then no-ops on the same link
        // and drag never starts.
        RaycastHit[] hits = Physics.RaycastAll(ray, Mathf.Infinity, hitLayer, QueryTriggerInteraction.Collide);
        if (hits != null && hits.Length > 1)
            System.Array.Sort(hits, (a, b) => a.distance.CompareTo(b.distance));

        RaycastHit? ringHit = null;
        RaycastHit? sphereHit = null;
        RaycastHit? linkHit = null;
        if (hits != null)
        {
            for (int i = 0; i < hits.Length; i++)
            {
                GameObject go = hits[i].collider != null ? hits[i].collider.gameObject : null;
                if (go == null)
                    continue;
                if (rotationRing != null && go == rotationRing)
                {
                    if (ringHit == null)
                        ringHit = hits[i];
                    continue;
                }
                if (IsJointSphere(go))
                {
                    if (sphereHit == null)
                        sphereHit = hits[i];
                    continue;
                }
                if (linkHit == null && FindLinkInfo(go) != null)
                    linkHit = hits[i];
            }
        }

        // Switching joints/links must beat ring drag — the selected ring plane is a huge
        // disc and otherwise steals clicks meant for Joint3 while Joint4 is selected.
        if (sphereHit.HasValue)
        {
            GameObject hitSphere = sphereHit.Value.collider.gameObject;
            if (hitSphere != selectedJointSphere)
            {
                SelectJointSphere(hitSphere);
                return;
            }
        }

        if (linkHit.HasValue)
        {
            LinkInfo linkInfo = FindLinkInfo(linkHit.Value.collider.gameObject);
            if (linkInfo != null
                && (linkInfo.entityIdx != selectedEntityIdx || linkInfo.linkIdxLocal != selectedLinkIdxLocal))
            {
                SelectLink(linkInfo.entityIdx, linkInfo.linkIdxLocal, linkInfo.linkGo);
                return;
            }
        }

        if (ringHit.HasValue)
        {
            isDraggingAxis = true;
            _loggedFirstDragCommand = false;
            lastMouseWorldPos = ringHit.Value.point;
            _lastDragScreenPos = mousePos;
            Debug.Log("[JointVisualizer] Ring collider drag START");
            return;
        }

        // Geometric ring pick: click near the visible circle even if mesh occludes collider.
        if (TryBeginAxisDragFromRingPlane(ray))
            return;

        if (sphereHit.HasValue)
        {
            SelectJointSphere(sphereHit.Value.collider.gameObject);
            return;
        }

        if (showDebugLog)
            Debug.Log($"[JointVisualizer] Click raycast missed. pick={UnisisScreenPick.DescribePick(mousePos)} layerMask={hitLayer.value}");

        ClearSelection();
    }

    /// <summary>
    /// Start axis drag when the ray hits the joint ring plane within the particle ring band.
    /// </summary>
    bool TryBeginAxisDragFromRingPlane(Ray ray)
    {
        if (rotationRing == null || selectedJointInfo == null || selectedJointSphere == null)
            return false;

        Vector3 spherePos = selectedJointSphere.transform.position;
        Vector3 axisDir = selectedJointInfo.anchorAxis;
        if (axisDir.sqrMagnitude < 1e-8f)
            return false;
        axisDir.Normalize();

        Plane ringPlane = new Plane(axisDir, spherePos);
        if (!ringPlane.Raycast(ray, out float enter))
            return false;

        Vector3 hitPoint = ray.GetPoint(enter);
        float radial = Vector3.ProjectOnPlane(hitPoint - spherePos, axisDir).magnitude;
        // Keep band close to the visible torus so it does not swallow nearby joint picks.
        float outer = Mathf.Max(rotationRingRadius * 1.35f, 0.09f);
        float inner = Mathf.Max(0f, rotationRingRadius * 0.55f);
        if (radial > outer || radial < inner)
            return false;

        isDraggingAxis = true;
        _loggedFirstDragCommand = false;
        lastMouseWorldPos = hitPoint;
        _lastDragScreenPos = Mouse.current != null
            ? Mouse.current.position.ReadValue()
            : Vector2.zero;
        Debug.Log($"[JointVisualizer] Ring-plane drag START radial={radial:F3}");
        return true;
    }

    /// <summary>
    /// Convert Electron-provided full-screen coordinates into the camera's actual pixel rect.
    /// This avoids center-position drift when the main camera does not render to a full-screen rect.
    /// </summary>
    Vector2 ConvertElectronScreenPointToRayInput(Camera camera, Vector2 inputPos, bool fromElectronInput)
    {
        if (!fromElectronInput || camera == null)
        {
            return inputPos;
        }

        Rect pixelRect = camera.pixelRect;
        if (pixelRect.width <= 0f || pixelRect.height <= 0f || Screen.width <= 0 || Screen.height <= 0)
        {
            return inputPos;
        }

        // If camera already occupies the full game screen, keep input untouched.
        if (Mathf.Approximately(pixelRect.xMin, 0f) &&
            Mathf.Approximately(pixelRect.yMin, 0f) &&
            Mathf.Approximately(pixelRect.width, Screen.width) &&
            Mathf.Approximately(pixelRect.height, Screen.height))
        {
            return inputPos;
        }

        float normalizedX = Mathf.Clamp01(inputPos.x / Screen.width);
        float normalizedY = Mathf.Clamp01(inputPos.y / Screen.height);
        return new Vector2(
            pixelRect.xMin + normalizedX * pixelRect.width,
            pixelRect.yMin + normalizedY * pixelRect.height
        );
    }
    
    /// <summary>
    /// Check if mouse position is over picture-in-picture area
    /// </summary>
    bool IsMouseOverPictureInPicture(Vector2 mousePos)
    {
        if (pictureInPictureCanvas == null || pictureInPictureRawImage == null)
        {
            return false;
        }
        
        // Use EventSystem to check if UI element is under mouse
        EventSystem eventSystem = EventSystem.current;
        if (eventSystem != null)
        {
            PointerEventData pointerData = new PointerEventData(eventSystem);
            pointerData.position = mousePos;
            
            var results = new List<RaycastResult>();
            GraphicRaycaster raycaster = pictureInPictureCanvas.GetComponent<GraphicRaycaster>();
            if (raycaster != null)
            {
                raycaster.Raycast(pointerData, results);
                foreach (var result in results)
                {
                    if (result.gameObject == pictureInPictureRawImage.gameObject || 
                        result.gameObject.transform.IsChildOf(pictureInPictureCanvas.transform))
                    {
                        return true;
                    }
                }
            }
        }
        
        // Fallback: check using RectTransform
        RectTransform rawImageRect = pictureInPictureRawImage.GetComponent<RectTransform>();
        if (rawImageRect == null)
        {
            return false;
        }
        
        // Convert screen position to local position in canvas
        Vector2 localPoint;
        RectTransformUtility.ScreenPointToLocalPointInRectangle(
            rawImageRect, 
            mousePos, 
            pictureInPictureCanvas.worldCamera, 
            out localPoint);
        
        // Check if point is within the raw image bounds
        Rect rect = rawImageRect.rect;
        return rect.Contains(localPoint);
    }
    
    /// <summary>
    /// Handle click in picture-in-picture area
    /// </summary>
    void HandlePictureInPictureClick(Vector2 mousePos)
    {
        if (pictureInPictureCamera == null || pictureInPictureSceneRoot == null)
        {
            return;
        }
        
        // Convert screen position to viewport position for picture-in-picture camera
        RectTransform rawImageRect = pictureInPictureRawImage.GetComponent<RectTransform>();
        if (rawImageRect == null)
        {
            return;
        }
        
        Vector2 localPoint;
        RectTransformUtility.ScreenPointToLocalPointInRectangle(
            rawImageRect,
            mousePos,
            pictureInPictureCanvas.worldCamera,
            out localPoint);
        
        Rect rect = rawImageRect.rect;
        // Normalize to 0-1 range
        Vector2 viewportPos = new Vector2(
            (localPoint.x - rect.x) / rect.width,
            (localPoint.y - rect.y) / rect.height
        );
        
        // Create ray from picture-in-picture camera
        Ray ray = pictureInPictureCamera.ViewportPointToRay(viewportPos);
        RaycastHit hit;
        
        // Only raycast against picture-in-picture layer
        int layerMask = 1 << pictureInPictureLayer;
        
        if (Physics.Raycast(ray, out hit, Mathf.Infinity, layerMask))
        {
            GameObject hitObject = hit.collider.gameObject;
            
            // Check if clicked on mesh (not cylinder/link)
            if (hitObject.name.StartsWith("MeshPreview"))
            {
                // Create click marker and camera at hit point
                CreateClickMarkerAndCamera(hit.point, hit.normal, hitObject);
                
                if (showDebugLog)
                {
                    Debug.Log($"[JointVisualizer] Clicked on picture-in-picture mesh at {hit.point}, normal: {hit.normal}");
                }
            }
            else if (showDebugLog)
            {
                Debug.Log($"[JointVisualizer] Clicked on picture-in-picture object: {hitObject.name}");
            }
        }
    }
    
    /// <summary>
    /// Create a red marker sphere at the clicked position
    /// </summary>
    void CreateClickMarker(Vector3 position)
    {
        CreateClickMarkerAndCamera(position, Vector3.up, null);
    }
    
    /// <summary>
    /// Create a red marker sphere and camera at the clicked position
    /// </summary>
    void CreateClickMarkerAndCamera(Vector3 worldPosition, Vector3 surfaceNormal, GameObject hitObject)
    {
        if (pictureInPictureSceneRoot == null || selectedLinkGo == null)
        {
            return;
        }
        
        // Create sphere marker
        GameObject marker = GameObject.CreatePrimitive(PrimitiveType.Sphere);
        marker.name = $"ClickMarker_{clickCameras.Count}";
        marker.transform.SetParent(pictureInPictureSceneRoot.transform, false);
        marker.transform.position = worldPosition;
        marker.transform.localScale = Vector3.one * pictureInPictureMarkerSize;
        marker.layer = pictureInPictureLayer;
        
        // Set color to red
        Renderer renderer = marker.GetComponent<Renderer>();
        if (renderer != null)
        {
            Material markerMaterial = new Material(Shader.Find("Standard"));
            markerMaterial.color = Color.red;
            renderer.material = markerMaterial;
        }
        
        // Remove collider to avoid interfering with future clicks
        Collider collider = marker.GetComponent<Collider>();
        if (collider != null)
        {
            Destroy(collider);
        }
        
        // Store marker reference
        pictureInPictureClickMarkers.Add(marker);
        
        // Calculate local position relative to original mesh
        Vector3 localPosition = selectedLinkGo.transform.InverseTransformPoint(worldPosition);
        
        // Calculate rotation: camera looks along surface normal (perpendicular to triangle face, pointing outward)
        // Surface normal points outward from the mesh surface
        Quaternion localRotation = Quaternion.LookRotation(surfaceNormal);
        // Convert to local rotation relative to original mesh
        Quaternion worldRotation = Quaternion.LookRotation(surfaceNormal);
        Quaternion localRotationRelative = Quaternion.Inverse(selectedLinkGo.transform.rotation) * worldRotation;
        
        // Create radar pulse effect at marker position
        CreateRadarPulseEffect(marker.transform, surfaceNormal);
        
        // Create camera at this position
        CreateCameraAtPosition(worldPosition, surfaceNormal, localPosition, localRotationRelative, marker);
        
        if (showDebugLog)
        {
            Debug.Log($"[JointVisualizer] Created click marker and camera at {worldPosition}, local: {localPosition}, normal: {surfaceNormal}");
        }
    }
    
    /// <summary>
    /// Create camera at specified position with specified orientation
    /// </summary>
    void CreateCameraAtPosition(Vector3 worldPosition, Vector3 lookDirection, Vector3 localPosition, Quaternion localRotation, GameObject marker)
    {
        // Ensure left side canvas exists
        CreateOrGetLeftSideCameraCanvas();
        
        // Create camera GameObject
        GameObject cameraObj = new GameObject($"ClickCamera_{clickCameras.Count}");
        cameraObj.transform.SetParent(selectedLinkGo.transform, false); // Parent to original link for relative positioning
        cameraObj.transform.localPosition = localPosition; // Use local position relative to mesh
        cameraObj.transform.localRotation = localRotation; // Use local rotation relative to mesh
        
        // Create camera component
        Camera camera = cameraObj.AddComponent<Camera>();
        camera.fieldOfView = 60f;
        camera.nearClipPlane = 0.01f;
        camera.farClipPlane = 100f;
        camera.depth = 1; // Render after main camera but before picture-in-picture
        // Skybox matches main scene / environment; SolidColor would hide skybox in RT preview.
        camera.clearFlags = CameraClearFlags.Skybox;
        
        // Camera should render main scene layers (not picture-in-picture layer)
        // Exclude picture-in-picture layer from camera culling mask
        int cullingMask = ~(1 << pictureInPictureLayer);
        camera.cullingMask = cullingMask;
        
        // Create render texture
        RenderTexture renderTexture = new RenderTexture(640, 480, 24);
        renderTexture.name = $"ClickCameraRT_{clickCameras.Count}";
        camera.targetTexture = renderTexture;
        
        // Create RawImage on left side canvas (after built-in sensor cameras)
        RawImage rawImage = CreateLeftSideCameraRawImage(clickCameras.Count);
        rawImage.texture = renderTexture;
        
        // Store camera info
        ClickCameraInfo cameraInfo = new ClickCameraInfo
        {
            marker = marker,
            camera = camera,
            renderTexture = renderTexture,
            rawImage = rawImage,
            localPosition = localPosition,
            localRotation = localRotation,
            originalLinkGo = selectedLinkGo
        };
        clickCameras.Add(cameraInfo);
        
        if (showDebugLog)
        {
            Debug.Log($"[JointVisualizer] Created camera {clickCameras.Count} at world position {worldPosition}, local position {localPosition}");
        }
    }
    
    /// <summary>
    /// Create or get canvas for left side camera views
    /// </summary>
    void CreateOrGetLeftSideCameraCanvas()
    {
        if (leftSideCameraCanvas != null)
        {
            return;
        }
        
        GameObject canvasObj = new GameObject("LeftSideCameraCanvas");
        canvasObj.transform.SetParent(transform, false);
        canvasObj.SetActive(true);
        
        leftSideCameraCanvas = canvasObj.AddComponent<Canvas>();
        leftSideCameraCanvas.renderMode = RenderMode.ScreenSpaceOverlay;
        leftSideCameraCanvas.sortingOrder = 60; // Above picture-in-picture but below main UI
        leftSideCameraCanvas.enabled = true;
        
        CanvasScaler scaler = canvasObj.AddComponent<CanvasScaler>();
        scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
        scaler.referenceResolution = new Vector2(1920, 1080); // Same as right side cameras for consistent scaling
        scaler.matchWidthOrHeight = 0.5f;
        
        canvasObj.AddComponent<GraphicRaycaster>();
        
        if (showDebugLog)
        {
            Debug.Log("[JointVisualizer] Created left side camera canvas");
        }
    }
    
    /// <summary>
    /// Create RawImage for camera view on left side
    /// </summary>
    RawImage CreateLeftSideCameraRawImage(int cameraIndex)
    {
        if (leftSideCameraCanvas == null)
        {
            CreateOrGetLeftSideCameraCanvas();
        }
        
        GameObject rawImageObj = new GameObject($"LeftCameraView_{cameraIndex}");
        rawImageObj.transform.SetParent(leftSideCameraCanvas.transform, false);
        
        RawImage rawImage = rawImageObj.AddComponent<RawImage>();
        rawImage.color = Color.white;
        
        RectTransform rectTransform = rawImageObj.GetComponent<RectTransform>();
        rectTransform.anchorMin = new Vector2(0, 1); // Top-left anchor
        rectTransform.anchorMax = new Vector2(0, 1);
        rectTransform.pivot = new Vector2(0, 1); // Top-left pivot
        rectTransform.sizeDelta = leftCameraViewSize;
        
        // Position: top-left corner, offset by specified amount, then down by (index * (height + spacing))
        float yOffset = leftCameraViewOffset.y - (cameraIndex * (leftCameraViewSize.y + leftCameraViewSpacing));
        rectTransform.anchoredPosition = new Vector2(leftCameraViewOffset.x, yOffset);
        
        if (showDebugLog)
        {
            Debug.Log($"[JointVisualizer] Created left side camera view {cameraIndex} at position {rectTransform.anchoredPosition}");
        }
        
        return rawImage;
    }

    /// <summary>
    /// Two orthonormal vectors in the plane perpendicular to normal (for 2D projection of tactile data).
    /// </summary>
    static void Orthogonals(Vector3 normal, out Vector3 ortho1, out Vector3 ortho2)
    {
        Vector3 n = normal.normalized;
        if (Mathf.Abs(n.y) < 0.5f)
        {
            ortho1 = new Vector3(-n.x * n.y, 1f - n.y * n.y, -n.z * n.y);
        }
        else
        {
            ortho1 = new Vector3(-n.x * n.z, -n.y * n.z, 1f - n.z * n.z);
        }
        ortho1 = ortho1.normalized;
        ortho2 = Vector3.Cross(n, ortho1);
    }

    void CreateOrGetRightSideTactileCanvas()
    {
        if (rightSideTactileCanvas != null) return;
        GameObject canvasObj = new GameObject("RightSideTactileCanvas");
        canvasObj.transform.SetParent(transform, false);
        canvasObj.SetActive(true);
        rightSideTactileCanvas = canvasObj.AddComponent<Canvas>();
        rightSideTactileCanvas.renderMode = RenderMode.ScreenSpaceOverlay;
        rightSideTactileCanvas.sortingOrder = 60;
        rightSideTactileCanvas.enabled = true;
        CanvasScaler scaler = canvasObj.AddComponent<CanvasScaler>();
        scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
        scaler.referenceResolution = new Vector2(640, 480);
        scaler.matchWidthOrHeight = 0.5f;
        canvasObj.AddComponent<GraphicRaycaster>();
        // Globally shrink the right-side tactile canvas so panels appear smaller on screen.
        RectTransform rt = canvasObj.GetComponent<RectTransform>();
        if (rt != null)
        {
            rt.localScale = new Vector3(0.33f, 0.33f, 1f);
        }
        if (showDebugLog)
            Debug.Log("[JointVisualizer] Created right side tactile canvas");
    }

    /// <summary>
    /// Called by Sync when tactile_sensors message is received. Creates right-side overlay panels.
    /// </summary>
    public void OnTactileSensorsReceived(Sync.TactileSensorsMessage message)
    {
        if (message == null || message.sensors == null || message.sensors.Length == 0)
            return;
        foreach (var info in tactileOverlays)
        {
            if (info.container != null)
                Destroy(info.container);
            if (info.texture != null)
                Destroy(info.texture);
        }
        tactileOverlays.Clear();
        CreateOrGetRightSideTactileCanvas();
        if (rightSideTactileCanvas != null)
        {
            rightSideTactileCanvas.gameObject.SetActive(true);
            rightSideTactileCanvas.enabled = true;
        }
        for (int i = 0; i < message.sensors.Length; i++)
        {
            var s = message.sensors[i];
            if (s.probe_positions == null || s.probe_positions.Length < 3 || s.normal == null || s.normal.Length < 3)
                continue;
            Vector3 normal = new Vector3(s.normal[0], s.normal[2], -s.normal[1]);
            Orthogonals(normal, out Vector3 ortho1, out Vector3 ortho2);
            int n = s.probe_positions.Length / 3;
            Vector2[] pos2D = new Vector2[n];
            float minU = float.MaxValue, maxU = float.MinValue, minV = float.MaxValue, maxV = float.MinValue;
            for (int k = 0; k < n; k++)
            {
                float x = s.probe_positions[k * 3];
                float y = s.probe_positions[k * 3 + 1];
                float z = s.probe_positions[k * 3 + 2];
                Vector3 p = new Vector3(x, z, -y);
                float u = Vector3.Dot(p, ortho1);
                float v = Vector3.Dot(p, ortho2);
                pos2D[k] = new Vector2(u, v);
                if (u < minU) minU = u; if (u > maxU) maxU = u;
                if (v < minV) minV = v; if (v > maxV) maxV = v;
            }
            float rangeU = Mathf.Max(maxU - minU, 1e-6f);
            float rangeV = Mathf.Max(maxV - minV, 1e-6f);
            float margin = 0.1f * Mathf.Max(rangeU, rangeV);
            int texW = 512;
            int texH = 512;
            float scaleU = (texW - 1) / (rangeU + 2f * margin);
            float scaleV = (texH - 1) / (rangeV + 2f * margin);
            Texture2D tex = new Texture2D(texW, texH);
            tex.filterMode = FilterMode.Bilinear;
            var info = new TactileOverlayInfo
            {
                handleId = s.handle_id ?? ("tactile_" + i),
                displayName = (s.link_name != null && s.link_name.Length > 0) ? s.link_name : ("Tactile " + (i + 1)),
                texture = tex,
                heatmapTexture = new Texture2D(texW, texH, TextureFormat.RGBA32, false),
                probePos2D = pos2D,
                ortho1 = ortho1,
                ortho2 = ortho2,
                maxMagnitude = s.max_magnitude > 0 ? s.max_magnitude : 1e-4f,
                texWidth = texW,
                texHeight = texH,
                margin = margin,
                scaleU = scaleU,
                scaleV = scaleV,
                minU = minU - margin,
                minV = minV - margin
            };

            // Each tactile sensor now uses two stacked views (vector field + heatmap),
            // so the vertical stride is 2 * viewHeight + spacing.
            float strideY = (rightTactileViewSize.y * 2.0f) + rightTactileViewSpacing;
            float yOffset = rightTactileViewOffset.y - (i * strideY);
            GameObject container = new GameObject($"TactilePanel_{info.handleId}");
            container.transform.SetParent(rightSideTactileCanvas.transform, false);
            RectTransform containerRt = container.AddComponent<RectTransform>();
            containerRt.anchorMin = new Vector2(1, 1);
            containerRt.anchorMax = new Vector2(1, 1);
            containerRt.pivot = new Vector2(1, 1);
            containerRt.sizeDelta = new Vector2(rightTactileViewSize.x + 4, rightTactileViewSize.y * 2.0f + 4);
            containerRt.anchoredPosition = new Vector2(rightTactileViewOffset.x, yOffset);

            // Top: vector field (existing view)
            GameObject rawImageObj = new GameObject("TactileVectorView");
            rawImageObj.transform.SetParent(container.transform, false);
            RawImage rawImage = rawImageObj.AddComponent<RawImage>();
            rawImage.color = Color.white;
            RectTransform imgRt = rawImageObj.GetComponent<RectTransform>();
            imgRt.anchorMin = new Vector2(1, 0);
            imgRt.anchorMax = new Vector2(1, 0);
            imgRt.pivot = new Vector2(1, 0);
            imgRt.anchoredPosition = new Vector2(0, rightTactileViewSize.y);
            imgRt.sizeDelta = rightTactileViewSize;
            info.rawImage = rawImage;
            rawImage.texture = tex;

            // Bottom: heatmap view (same size)
            GameObject heatmapObj = new GameObject("TactileHeatmapView");
            heatmapObj.transform.SetParent(container.transform, false);
            RawImage heatmapImage = heatmapObj.AddComponent<RawImage>();
            heatmapImage.color = Color.white;
            RectTransform heatmapRt = heatmapObj.GetComponent<RectTransform>();
            heatmapRt.anchorMin = new Vector2(1, 0);
            heatmapRt.anchorMax = new Vector2(1, 0);
            heatmapRt.pivot = new Vector2(1, 0);
            heatmapRt.anchoredPosition = Vector2.zero;
            heatmapRt.sizeDelta = rightTactileViewSize;
            info.heatmapRawImage = heatmapImage;
            info.heatmapRawImage.texture = info.heatmapTexture;

            info.container = container;
            tactileOverlays.Add(info);
        }
        if (showDebugLog)
            Debug.Log($"[JointVisualizer] Created {tactileOverlays.Count} tactile overlay(s) on right");
    }

    /// <summary>
    /// Called by Sync when state contains tactile displacement data. Updates arrow visualization.
    /// </summary>
    public void OnTactileDataReceived(Sync.TactileDataEntry[] entries)
    {
        if (entries == null) return;
        foreach (var entry in entries)
        {
            if (entry.displacement == null || entry.displacement.Length < 3) continue;
            TactileOverlayInfo info = null;
            foreach (var o in tactileOverlays)
            {
                if (o.handleId == entry.handle_id) { info = o; break; }
            }
            if (info == null || info.texture == null) continue;
            int n = info.probePos2D.Length;
            int dispLen = entry.displacement.Length / 3;
            if (dispLen != n) continue;
            DrawTactileToTexture(info, entry.displacement);
            DrawTactileHeatmapToTexture(info, entry.displacement);
        }
    }

    /// <summary>Plasma-like colormap (dark purple -> magenta -> orange -> yellow) for magnitude, matching Python tactile_plot.</summary>
    static Color MagnitudeToPlasmaColor(float t)
    {
        t = Mathf.Clamp01(t);
        if (t <= 0.25f)
        {
            float s = t / 0.25f;
            return Color.Lerp(new Color(0.05f, 0.03f, 0.53f), new Color(0.28f, 0.02f, 0.72f), s);
        }
        if (t <= 0.5f)
        {
            float s = (t - 0.25f) / 0.25f;
            return Color.Lerp(new Color(0.28f, 0.02f, 0.72f), new Color(0.77f, 0.11f, 0.49f), s);
        }
        if (t <= 0.75f)
        {
            float s = (t - 0.5f) / 0.25f;
            return Color.Lerp(new Color(0.77f, 0.11f, 0.49f), new Color(0.98f, 0.44f, 0.17f), s);
        }
        float u = (t - 0.75f) / 0.25f;
        return Color.Lerp(new Color(0.98f, 0.44f, 0.17f), new Color(0.94f, 0.98f, 0.13f), u);
    }

    void DrawTactileToTexture(TactileOverlayInfo info, float[] displacement)
    {
        Texture2D tex = info.texture;
        int w = info.texWidth;
        int h = info.texHeight;
        Color bg = new Color(0.08f, 0.06f, 0.12f, 1f);
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                tex.SetPixel(x, y, bg);
        int n = info.probePos2D.Length;
        float maxLenPixels = 0.11f * Mathf.Min(w, h);
        float scaleFactor = info.maxMagnitude > 1e-12f ? (maxLenPixels / info.maxMagnitude) : 0f;
        const int dotRadius = 4;
        const int arrowThickness = 3;
        const float arrowHeadLen = 12f;
        const float arrowHeadHalfWidth = 5f;
        for (int i = 0; i < n; i++)
        {
            float dx = displacement[i * 3];
            float dy = displacement[i * 3 + 1];
            float dz = displacement[i * 3 + 2];
            Vector3 disp = new Vector3(dx, dz, -dy);
            float u = info.probePos2D[i].x;
            float v = info.probePos2D[i].y;
            float px = (u - info.minU) * info.scaleU;
            float py = (v - info.minV) * info.scaleV;
            int ix = Mathf.Clamp(Mathf.RoundToInt(px), 0, w - 1);
            int iy = Mathf.Clamp(Mathf.RoundToInt(py), 0, h - 1);
            float mag = disp.magnitude;
            float t = info.maxMagnitude > 0 ? Mathf.Clamp01(mag / info.maxMagnitude) : 0f;
            Color color = MagnitudeToPlasmaColor(t);
            DrawCircle(tex, ix, iy, dotRadius, color, w, h);
            if (mag > 1e-9f)
            {
                float du = Vector3.Dot(disp, info.ortho1);
                float dv = Vector3.Dot(disp, info.ortho2);
                float lenPx = Mathf.Min(maxLenPixels, scaleFactor * mag);
                if (lenPx < 4f) lenPx = 4f;
                float dirLen = Mathf.Sqrt(du * du + dv * dv);
                if (dirLen < 1e-9f) continue;
                float ex = px + (du / dirLen) * lenPx;
                float ey = py + (dv / dirLen) * lenPx;
                int endIx = Mathf.RoundToInt(ex);
                int endIy = Mathf.RoundToInt(ey);
                DrawThickLine(tex, ix, iy, endIx, endIy, arrowThickness, color, w, h);
                float tipIx = ex;
                float tipIy = ey;
                float backIx = ex - (du / dirLen) * arrowHeadLen;
                float backIy = ey - (dv / dirLen) * arrowHeadLen;
                float perpX = -dv / dirLen;
                float perpY = du / dirLen;
                float leftIx = backIx + perpX * arrowHeadHalfWidth;
                float leftIy = backIy + perpY * arrowHeadHalfWidth;
                float rightIx = backIx - perpX * arrowHeadHalfWidth;
                float rightIy = backIy - perpY * arrowHeadHalfWidth;
                DrawFilledTriangle(tex, (int)tipIx, (int)tipIy, (int)leftIx, (int)leftIy, (int)rightIx, (int)rightIy, color, w, h);
            }
        }
        tex.Apply();
    }

    /// <summary>
    /// Heatmap rendering: fill heatmapTexture using nearest-probe magnitude (simple Voronoi-like shading).
    /// </summary>
    void DrawTactileHeatmapToTexture(TactileOverlayInfo info, float[] displacement)
    {
        if (info.heatmapTexture == null) return;
        Texture2D tex = info.heatmapTexture;
        int w = info.texWidth;
        int h = info.texHeight;

        int n = info.probePos2D.Length;
        if (n == 0) return;

        // Precompute probe pixel coordinates and magnitudes
        Vector2[] probePixels = new Vector2[n];
        float[] mags = new float[n];
        float maxMag = 0f;
        for (int i = 0; i < n; i++)
        {
            float dx = displacement[i * 3];
            float dy = displacement[i * 3 + 1];
            float dz = displacement[i * 3 + 2];
            Vector3 disp = new Vector3(dx, dz, -dy);

            float u = info.probePos2D[i].x;
            float v = info.probePos2D[i].y;
            float px = (u - info.minU) * info.scaleU;
            float py = (v - info.minV) * info.scaleV;
            int ix = Mathf.Clamp(Mathf.RoundToInt(px), 0, w - 1);
            int iy = Mathf.Clamp(Mathf.RoundToInt(py), 0, h - 1);
            probePixels[i] = new Vector2(ix, iy);

            float m = disp.magnitude;
            mags[i] = m;
            if (m > maxMag) maxMag = m;
        }

        // If nothing is happening, just clear to dark background.
        if (maxMag <= 0f)
        {
            Color bg = new Color(0.0f, 0.0f, 0.0f, 1f);
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                    tex.SetPixel(x, y, bg);
            tex.Apply();
            return;
        }

        // Fill each pixel with color based on nearest probe's magnitude.
        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                float bestDistSq = float.MaxValue;
                float bestMag = 0f;
                for (int i = 0; i < n; i++)
                {
                    float dx = x - probePixels[i].x;
                    float dy = y - probePixels[i].y;
                    float d2 = dx * dx + dy * dy;
                    if (d2 < bestDistSq)
                    {
                        bestDistSq = d2;
                        bestMag = mags[i];
                    }
                }
                float t = info.maxMagnitude > 0f ? Mathf.Clamp01(bestMag / info.maxMagnitude) : 0f;
                Color c = MagnitudeToPlasmaColor(t);
                tex.SetPixel(x, y, c);
            }
        }
        tex.Apply();
    }

    static void DrawCircle(Texture2D tex, int cx, int cy, int r, Color c, int w, int h)
    {
        int r2 = r * r;
        for (int dy = -r; dy <= r; dy++)
            for (int dx = -r; dx <= r; dx++)
                if (dx * dx + dy * dy <= r2)
                {
                    int x = cx + dx;
                    int y = cy + dy;
                    if (x >= 0 && x < w && y >= 0 && y < h)
                        tex.SetPixel(x, y, c);
                }
    }

    static void DrawThickLine(Texture2D tex, int x0, int y0, int x1, int y1, int thickness, Color c, int w, int h)
    {
        int steps = Mathf.Max(Mathf.Abs(x1 - x0), Mathf.Abs(y1 - y0), 1) * 2;
        int half = thickness / 2;
        for (int i = 0; i <= steps; i++)
        {
            float t = (float)i / steps;
            int cx = Mathf.RoundToInt(Mathf.Lerp(x0, x1, t));
            int cy = Mathf.RoundToInt(Mathf.Lerp(y0, y1, t));
            for (int oy = -half; oy <= half; oy++)
                for (int ox = -half; ox <= half; ox++)
                {
                    int x = cx + ox;
                    int y = cy + oy;
                    if (x >= 0 && x < w && y >= 0 && y < h)
                        tex.SetPixel(x, y, c);
                }
        }
    }

    static void DrawFilledTriangle(Texture2D tex, int x0, int y0, int x1, int y1, int x2, int y2, Color c, int w, int h)
    {
        int minX = Mathf.Clamp(Mathf.Min(x0, x1, x2), 0, w - 1);
        int maxX = Mathf.Clamp(Mathf.Max(x0, x1, x2), 0, w - 1);
        int minY = Mathf.Clamp(Mathf.Min(y0, y1, y2), 0, h - 1);
        int maxY = Mathf.Clamp(Mathf.Max(y0, y1, y2), 0, h - 1);
        float denom = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
        if (Mathf.Abs(denom) < 1e-6f) return;
        float invDenom = 1f / denom;
        for (int y = minY; y <= maxY; y++)
            for (int x = minX; x <= maxX; x++)
            {
                float s = ((y2 - y0) * (x - x0) - (x2 - x0) * (y - y0)) * invDenom;
                float t = ((x1 - x0) * (y - y0) - (y1 - y0) * (x - x0)) * invDenom;
                if (s >= -0.02f && t >= -0.02f && (s + t) <= 1.02f)
                    tex.SetPixel(x, y, c);
            }
    }
    
    /// <summary>
    /// Create click marker at screen position (raycast to find hit point)
    /// </summary>
    void CreateClickMarkerAtScreenPosition(Vector2 screenPos)
    {
        if (pictureInPictureCamera == null || pictureInPictureSceneRoot == null)
        {
            return;
        }
        
        // Convert screen position to viewport position for picture-in-picture camera
        RectTransform rawImageRect = pictureInPictureRawImage.GetComponent<RectTransform>();
        if (rawImageRect == null)
        {
            return;
        }
        
        Vector2 localPoint;
        RectTransformUtility.ScreenPointToLocalPointInRectangle(
            rawImageRect,
            screenPos,
            pictureInPictureCanvas.worldCamera,
            out localPoint);
        
        Rect rect = rawImageRect.rect;
        // Normalize to 0-1 range
        Vector2 viewportPos = new Vector2(
            (localPoint.x - rect.x) / rect.width,
            (localPoint.y - rect.y) / rect.height
        );
        
        // Create ray from picture-in-picture camera
        Ray ray = pictureInPictureCamera.ViewportPointToRay(viewportPos);
        RaycastHit hit;
        
        // Only raycast against picture-in-picture layer
        int layerMask = 1 << pictureInPictureLayer;
        
        if (Physics.Raycast(ray, out hit, Mathf.Infinity, layerMask))
        {
            // Check if clicked on mesh (not cylinder/link)
            if (hit.collider.gameObject.name.StartsWith("MeshPreview"))
            {
                // Create marker and camera at hit point
                CreateClickMarkerAndCamera(hit.point, hit.normal, hit.collider.gameObject);
            }
        }
    }
    
    /// <summary>
    /// Handle picture-in-picture 3D rotation (like OBJ viewer)
    /// </summary>
    void HandlePictureInPictureRotation()
    {
        if (pictureInPictureCamera == null || pictureInPictureSceneRoot == null)
        {
            return;
        }
        
        // Check if mouse is over picture-in-picture area
        Vector2 mousePos = Mouse.current.position.ReadValue();
        bool mouseOverPiP = IsMouseOverPictureInPicture(mousePos);
        
        // Start rotation (only if mouse moved significantly, to distinguish from click)
        if (mouseOverPiP && Mouse.current.leftButton.wasPressedThisFrame)
        {
            isRotatingPictureInPicture = true;
            pictureInPictureMouseStartPos = mousePos; // Save initial position
            lastPictureInPictureMousePos = mousePos;
        }
        
        // Continue rotation
        if (isRotatingPictureInPicture && Mouse.current.leftButton.isPressed)
        {
            Vector2 delta = mousePos - lastPictureInPictureMousePos;
            
            // Only rotate if mouse moved significantly (more than 3 pixels) to distinguish from click
            if (delta.magnitude > 3f)
            {
                // Apply rotation
                pictureInPictureRotationX += delta.x * pictureInPictureRotationSensitivity;
                pictureInPictureRotationY -= delta.y * pictureInPictureRotationSensitivity;
                
                // Clamp vertical rotation to prevent flipping
                pictureInPictureRotationY = Mathf.Clamp(pictureInPictureRotationY, -89f, 89f);
                
                // Update camera position (orbit around center)
                UpdatePictureInPictureCameraPosition();
            }
            
            lastPictureInPictureMousePos = mousePos;
        }
        
        // Stop rotation
        if (isRotatingPictureInPicture && Mouse.current.leftButton.wasReleasedThisFrame)
        {
            // Check if it was a click (minimal movement) or drag
            Vector2 totalDelta = mousePos - pictureInPictureMouseStartPos;
            
            if (totalDelta.magnitude <= 3f)
            {
                // It was a click, create marker at click position
                CreateClickMarkerAtScreenPosition(mousePos);
            }
            
            isRotatingPictureInPicture = false;
        }
        
        // Also stop if mouse leaves picture-in-picture area
        if (isRotatingPictureInPicture && !mouseOverPiP)
        {
            isRotatingPictureInPicture = false;
        }
    }
    
    /// <summary>
    /// Handle mouse wheel zoom for picture-in-picture
    /// </summary>
    void HandlePictureInPictureZoom()
    {
        if (pictureInPictureCamera == null || pictureInPictureSceneRoot == null)
        {
            return;
        }
        
        // Check if mouse is over picture-in-picture area
        Vector2 mousePos = Mouse.current.position.ReadValue();
        bool mouseOverPiP = IsMouseOverPictureInPicture(mousePos);
        
        if (!mouseOverPiP)
        {
            return;
        }
        
        // Get mouse scroll delta
        Vector2 scrollDelta = Mouse.current.scroll.ReadValue();
        if (scrollDelta.y != 0)
        {
            // Adjust camera distance based on scroll
            float zoomDelta = -scrollDelta.y * pictureInPictureZoomSensitivity * 0.01f; // Negative for natural zoom direction
            pictureInPictureCameraDistance += zoomDelta;
            
            // Clamp distance to min/max
            pictureInPictureCameraDistance = Mathf.Clamp(
                pictureInPictureCameraDistance, 
                pictureInPictureMinDistance, 
                pictureInPictureMaxDistance
            );
            
            // Update camera position
            UpdatePictureInPictureCameraPosition();
            
            if (showDebugLog)
            {
                Debug.Log($"[JointVisualizer] Picture-in-picture zoom: distance = {pictureInPictureCameraDistance}");
            }
        }
    }
    
    /// <summary>
    /// Update picture-in-picture camera position for orbit rotation
    /// </summary>
    void UpdatePictureInPictureCameraPosition()
    {
        if (pictureInPictureCamera == null)
        {
            return;
        }
        
        // Calculate camera position using spherical coordinates
        float radX = pictureInPictureRotationX * Mathf.Deg2Rad;
        float radY = pictureInPictureRotationY * Mathf.Deg2Rad;
        
        // Spherical to Cartesian conversion
        float x = pictureInPictureCameraDistance * Mathf.Cos(radY) * Mathf.Sin(radX);
        float y = pictureInPictureCameraDistance * Mathf.Sin(radY);
        float z = pictureInPictureCameraDistance * Mathf.Cos(radY) * Mathf.Cos(radX);
        
        // Set camera position relative to rotation center
        pictureInPictureCamera.transform.position = pictureInPictureRotationCenter + new Vector3(x, y, z);
        
        // Make camera look at the center
        pictureInPictureCamera.transform.LookAt(pictureInPictureRotationCenter);
    }
    
    void HandleMouseHover()
    {
        Vector2 mousePos = Mouse.current.position.ReadValue();
        if (!UnisisScreenPick.TryScreenPointToRay(mousePos, out Ray ray))
            return;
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
            RefreshPictureInPictureTitle();

            RequestJointInfo(jointInfo.entityIdx, jointInfo.linkIdxLocal, jointInfo.isParentJoint);
        }
        else
        {
            Vector2 mp = Mouse.current != null ? Mouse.current.position.ReadValue() : Vector2.zero;
            Camera pickCam = UnisisScreenPick.GetCameraForScreenPoint(mp);
            if (pickCam == null)
                pickCam = Camera.main;
            if (pickCam == null)
                pickCam = FindObjectOfType<Camera>();

            if (pickCam != null)
            {

                Vector3 cameraPos = pickCam.transform.position;
                Vector3 spherePos = sphere.transform.position;
                Vector3 direction = (spherePos - cameraPos).normalized;
                
                // Calculate angle increment: determine increment sign based on direction vector
                float deltaAngle = jointClickDeltaAngle;
                
                // Adjust increment sign based on Y component of direction vector
                if (direction.y < 0)
                {
                    deltaAngle = -deltaAngle; // Camera below, rotate upward (negative increment)
                }
                
                // Optimistic local angle so PiP title tracks clicks (not only get_joint_info).
                if (selectedJointInfo != null)
                {
                    float next = selectedJointInfo.currentPosition + deltaAngle;
                    if (selectedJointInfo.upperLimit > selectedJointInfo.lowerLimit)
                        next = Mathf.Clamp(next, selectedJointInfo.lowerLimit, selectedJointInfo.upperLimit);
                    selectedJointInfo.currentPosition = next;
                    RefreshPictureInPictureTitle();
                }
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
                joint_name = selectedJointInfo != null ? selectedJointInfo.jointName : null,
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
        public string joint_name; // From get_joint_info — preferred by Python over remapping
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

        // Drop joint gizmo (ring / spheres) before building the new link selection.
        selectedJointSphere = null;
        selectedJointInfo = null;
        ClearRotationAxis();
        ClearJointSpheres();
        ClearSkeletonLine();

        selectedEntityIdx = entityIdx;
        selectedLinkIdxLocal = linkIdxLocal;
        selectedLinkGo = linkGo;
        

        HideLinkMesh(linkGo);
        
        CreateJointSpheres(entityIdx, linkIdxLocal, linkGo);

        CreateSkeletonLine();

        CreatePictureInPicture(entityIdx, linkIdxLocal, linkGo);

        // Auto-focus parent joint so PiP title gets joint_name without a second click.
        for (int i = 0; i < jointInfos.Count; i++)
        {
            JointInfo ji = jointInfos[i];
            if (ji == null || !ji.isParentJoint)
                continue;
            selectedJointInfo = ji;
            selectedJointSphere = ji.sphere;
            if (ji.sphere != null)
                SetSphereColor(ji.sphere, jointSelectedColor);
            break;
        }
        RefreshPictureInPictureTitle();
        RequestJointInfo(entityIdx, linkIdxLocal, isParentJoint: true);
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
            
            // Genesis world → same local space as entity/link poses under UnisisSceneRoot
            // (root has scale.x=-1 + scene offset). MUST NOT treat this as Unity world.
            Vector3 anchorLocal = GenesisToUnitySceneLocal(response.anchor_position);
            Vector3 axisLocal = GenesisToUnitySceneLocal(response.anchor_axis).normalized;
            selectedJointInfo.anchorPosition = SceneLocalToWorldPoint(anchorLocal);
            selectedJointInfo.anchorAxis = SceneLocalToWorldDirection(axisLocal);
            
            selectedJointInfo.lowerLimit = response.lower_limit;
            selectedJointInfo.upperLimit = response.upper_limit;
            selectedJointInfo.currentPosition = response.current_position;
            selectedJointInfo.jointName = response.joint_name ?? "unknown";

            // Keep the handle on the joint — prefer link frame if Python anchor is still far.
            Vector3 handlePos = selectedJointInfo.anchorPosition;
            Transform linkTf = selectedJointInfo.targetTransform != null
                ? selectedJointInfo.targetTransform
                : (selectedLinkGo != null ? selectedLinkGo.transform : null);
            if (linkTf != null)
            {
                float drift = Vector3.Distance(handlePos, linkTf.position);
                if (drift > 0.35f)
                {
                    if (showDebugLog)
                        Debug.LogWarning(
                            $"[JointVisualizer] Anchor {drift:F2}m from link frame — using link position.");
                    handlePos = linkTf.position;
                    selectedJointInfo.anchorPosition = handlePos;
                }
            }

            GameObject anchorGo = new GameObject("JointAnchor");
            anchorGo.transform.position = handlePos;
            jointHelperGos.Add(anchorGo);
            selectedJointInfo.targetTransform = anchorGo.transform;
            if (selectedJointSphere != null)
                selectedJointSphere.transform.position = handlePos;
            
            // Create rotation axis visualization
            CreateRotationAxis();
            RefreshPictureInPictureTitle();
            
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

    static Vector3 GenesisToUnitySceneLocal(float[] v)
    {
        if (v == null || v.Length < 3)
            return Vector3.zero;
        return new Vector3(v[0], v[2], -v[1]);
    }

    Transform GetSyncSceneRoot()
    {
        if (genesisSync == null)
            genesisSync = Sync.ResolveCommandSync(null);
        if (genesisSync == null)
            return null;
        GameObject root = genesisSync.GetOrCreateUnisisSceneRoot();
        return root != null ? root.transform : null;
    }

    Vector3 SceneLocalToWorldPoint(Vector3 local)
    {
        Transform root = GetSyncSceneRoot();
        return root != null ? root.TransformPoint(local) : local;
    }

    Vector3 SceneLocalToWorldDirection(Vector3 localDir)
    {
        Transform root = GetSyncSceneRoot();
        return root != null ? root.TransformDirection(localDir).normalized : localDir.normalized;
    }
    
    void CreateRotationAxis()
    {
        if (showDebugLog)
        {
            Debug.Log("[JointVisualizer] CreateRotationAxis called");
        }
        
        if (selectedJointInfo == null || selectedJointSphere == null)
        {
            if (showDebugLog)
            {
                Debug.LogWarning("[JointVisualizer] CreateRotationAxis: no selected joint sphere");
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
            return;

        ClearRotationRing();

        rotationRing = new GameObject("RotationRing");
        rotationRing.transform.SetParent(null);

        SphereCollider ringCollider = rotationRing.AddComponent<SphereCollider>();
        ringCollider.radius = rotationRingRadius * 1.35f;
        ringCollider.isTrigger = true;

        // Solid torus mesh (not LineRenderer) — bright LineRenderer + scene Bloom = neon ring.
        float tubeR = Mathf.Clamp(jointSphereRadius * 0.12f, 0.0012f, 0.0032f);
        Mesh torus = CreateTorusMesh(rotationRingRadius, tubeR, Mathf.Max(24, rotationRingSegments), 10);
        MeshFilter mf = rotationRing.AddComponent<MeshFilter>();
        mf.sharedMesh = torus;
        MeshRenderer mr = rotationRing.AddComponent<MeshRenderer>();
        mr.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
        mr.receiveShadows = false;
        // Lighter matte blue (still LDR — keep peak channel under bloom threshold).
        Material ringMat = CreateMatteGizmoMaterial(new Color(0.42f, 0.62f, 0.82f, 1f));
        if (ringMat != null)
            mr.sharedMaterial = ringMat;

        UpdateRotationRing();
    }

    static Mesh CreateTorusMesh(float majorRadius, float minorRadius, int majorSegments, int minorSegments)
    {
        var mesh = new Mesh { name = "JointRotationTorus" };
        int vCount = majorSegments * minorSegments;
        var verts = new Vector3[vCount];
        var norms = new Vector3[vCount];
        var tris = new int[majorSegments * minorSegments * 6];

        for (int i = 0; i < majorSegments; i++)
        {
            float u = (i / (float)majorSegments) * Mathf.PI * 2f;
            float cu = Mathf.Cos(u);
            float su = Mathf.Sin(u);
            for (int j = 0; j < minorSegments; j++)
            {
                float v = (j / (float)minorSegments) * Mathf.PI * 2f;
                float cv = Mathf.Cos(v);
                float sv = Mathf.Sin(v);
                Vector3 center = new Vector3(cu * majorRadius, su * majorRadius, 0f);
                Vector3 normal = new Vector3(cu * cv, su * cv, sv);
                int idx = i * minorSegments + j;
                verts[idx] = center + normal * minorRadius;
                norms[idx] = normal;
            }
        }

        int t = 0;
        for (int i = 0; i < majorSegments; i++)
        {
            int i2 = (i + 1) % majorSegments;
            for (int j = 0; j < minorSegments; j++)
            {
                int j2 = (j + 1) % minorSegments;
                int a = i * minorSegments + j;
                int b = i2 * minorSegments + j;
                int c = i2 * minorSegments + j2;
                int d = i * minorSegments + j2;
                tris[t++] = a;
                tris[t++] = b;
                tris[t++] = c;
                tris[t++] = a;
                tris[t++] = c;
                tris[t++] = d;
            }
        }

        mesh.vertices = verts;
        mesh.normals = norms;
        mesh.triangles = tris;
        mesh.RecalculateBounds();
        return mesh;
    }
    
    void UpdateRotationRing()
    {
        if (rotationRing == null || selectedJointInfo == null || selectedJointSphere == null)
            return;

        Vector3 spherePos = selectedJointSphere.transform.position;
        Vector3 axisDir = selectedJointInfo.anchorAxis;
        if (axisDir.sqrMagnitude < 1e-6f)
            axisDir = Vector3.up;
        else
            axisDir.Normalize();

        rotationRing.transform.position = spherePos;
        // Torus lies in plane perpendicular to joint axis.
        rotationRing.transform.rotation = Quaternion.LookRotation(axisDir);
    }

    
    void ClearRotationRing()
    {
        if (rotationRing != null)
        {
            Destroy(rotationRing);
            rotationRing = null;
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
            return;

        Vector2 mousePos;
        bool fromElectronInput = false;
        if (electronLeftButtonDown)
        {
            mousePos = electronMousePosition;
            fromElectronInput = true;
        }
        else if (Mouse.current != null)
        {
            mousePos = Mouse.current.position.ReadValue();
        }
        else
            return;

        Camera pickCamera = UnisisScreenPick.GetCameraForScreenPoint(mousePos);
        if (pickCamera == null)
            pickCamera = Camera.main;
        if (pickCamera == null)
            pickCamera = FindObjectOfType<Camera>();
        if (pickCamera == null)
            return;

        Vector2 rayInputPos = ConvertElectronScreenPointToRayInput(pickCamera, mousePos, fromElectronInput);
        Ray ray = pickCamera.ScreenPointToRay(rayInputPos);
        Vector3 spherePos = selectedJointSphere.transform.position;
        Vector3 axisDir = selectedJointInfo.anchorAxis;
        if (axisDir.sqrMagnitude < 1e-8f)
            return;
        axisDir.Normalize();

        Vector3 up = Mathf.Abs(Vector3.Dot(axisDir, Vector3.up)) > 0.9f ? Vector3.forward : Vector3.up;
        Vector3 right = Vector3.Cross(axisDir, up).normalized;
        Vector3 forward = Vector3.Cross(right, axisDir).normalized;

        float angleDelta = 0f;
        bool gotDelta = false;
        Plane ringPlane = new Plane(axisDir, spherePos);
        if (ringPlane.Raycast(ray, out float enter))
        {
            Vector3 hitPoint = ray.GetPoint(enter);
            Vector3 toProjected = Vector3.ProjectOnPlane(hitPoint - spherePos, axisDir);
            if (toProjected.sqrMagnitude > 1e-6f)
            {
                float currentAngle = Mathf.Atan2(Vector3.Dot(toProjected, forward), Vector3.Dot(toProjected, right));
                Vector3 toLast = Vector3.ProjectOnPlane(lastMouseWorldPos - spherePos, axisDir);
                if (toLast.sqrMagnitude > 1e-6f)
                {
                    float lastAngle = Mathf.Atan2(Vector3.Dot(toLast, forward), Vector3.Dot(toLast, right));
                    // Match visual drag on the ring (previous leading '-' felt inverted).
                    angleDelta = currentAngle - lastAngle;
                    if (angleDelta > Mathf.PI) angleDelta -= 2f * Mathf.PI;
                    else if (angleDelta < -Mathf.PI) angleDelta += 2f * Mathf.PI;
                    gotDelta = true;
                }
                lastMouseWorldPos = hitPoint;
            }
        }

        // Edge-on ring / plane miss: screen X drag still turns the joint.
        if (!gotDelta)
        {
            Vector2 screenDelta = mousePos - _lastDragScreenPos;
            if (screenDelta.sqrMagnitude > 0.25f)
            {
                angleDelta = screenDelta.x * 0.01f;
                gotDelta = true;
            }
        }
        _lastDragScreenPos = mousePos;

        if (!gotDelta)
            return;

        angleDelta = Mathf.Clamp(angleDelta, -0.25f, 0.25f);
        if (Mathf.Abs(angleDelta) < 1e-5f)
            return;

        float newTarget = Mathf.Clamp(
            selectedJointInfo.currentPosition + angleDelta,
            selectedJointInfo.lowerLimit,
            selectedJointInfo.upperLimit);
        float appliedDelta = newTarget - selectedJointInfo.currentPosition;
        if (Mathf.Abs(appliedDelta) < 1e-6f)
            return;

        selectedJointInfo.currentPosition = newTarget;
        RefreshPictureInPictureTitle();
        SendJointDeltaCommand(
            selectedJointInfo.entityIdx,
            selectedJointInfo.linkIdxLocal,
            selectedJointInfo.isParentJoint,
            appliedDelta,
            newTarget);
    }

    void SendJointDeltaCommand(int entityIdx, int linkIdxLocal, bool isParentJoint, float delta, float targetAngle)
    {
        if (genesisSync == null)
            genesisSync = Sync.ResolveCommandSync(null);
        if (genesisSync == null || !genesisSync.IsConnected())
        {
            Debug.LogWarning("[JointVisualizer] Cannot send joint_control — Sync not connected");
            return;
        }

        System.Net.Sockets.NetworkStream stream = genesisSync.GetStream();
        if (stream == null)
            return;

        try
        {
            // Send both delta and absolute — Python prefers position, falls back to delta.
            JointControlCommand cmd = new JointControlCommand
            {
                command_type = "joint_control",
                entity_idx = entityIdx,
                link_idx_local = linkIdxLocal,
                is_parent_joint = isParentJoint,
                joint_name = selectedJointInfo != null ? selectedJointInfo.jointName : null,
                control_type = "position",
                target_value = targetAngle,
                delta_value = delta,
            };

            string json = JsonUtility.ToJson(cmd);
            byte[] data = System.Text.Encoding.UTF8.GetBytes(json + "\n");
            stream.Write(data, 0, data.Length);
            stream.Flush();

            if (!_loggedFirstDragCommand)
            {
                _loggedFirstDragCommand = true;
                Debug.Log($"[JointVisualizer] joint_control SENT {json}");
            }
        }
        catch (System.Exception e)
        {
            Debug.LogError($"[JointVisualizer] Failed to send joint_control: {e.Message}");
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
        selectedJointInfo = null;
        hoveredJointSphere = null;

        ClearRotationAxis();
        ClearJointSpheres();
        ClearSkeletonLine();
        ClearPictureInPicture();
    }

    /// <summary>
    /// Check if a mesh is currently selected
    /// </summary>
    public bool IsMeshSelected()
    {
        return selectedEntityIdx >= 0 && selectedLinkIdxLocal >= 0;
    }
    
    void CreateJointSpheres(int entityIdx, int linkIdxLocal, GameObject linkGo)
    {
        if (linkGo == null)
            return;

        // Parent handle at this link's frame (joint attaching this link).
        CreateJointSphere(entityIdx, linkIdxLocal, true, linkGo.transform, "ParentJoint");

        // Child handle: next link if pose looks sane; otherwise a short local tip.
        // Old path used GameObject.Find("Entity_N_") (exact) + tag "Untagged" → often failed,
        // then fell back to a tip from bad bounds / a link stuck at identity → kilometre blue line.
        Transform childTarget = ResolveChildJointTarget(entityIdx, linkIdxLocal, linkGo);
        if (childTarget != null)
            CreateJointSphere(entityIdx, linkIdxLocal, false, childTarget, "ChildJoint");
    }

    Transform ResolveChildJointTarget(int entityIdx, int linkIdxLocal, GameObject linkGo)
    {
        GameObject childLinkGo = FindChildLink(entityIdx, linkIdxLocal + 1);
        if (childLinkGo != null)
        {
            float dist = Vector3.Distance(linkGo.transform.position, childLinkGo.transform.position);
            float maxSeg = Mathf.Clamp(EstimateLinkVisualLength(linkGo) * 5f, 0.35f, 1.25f);
            if (dist > 1e-4f && dist <= maxSeg)
                return childLinkGo.transform;

            if (showDebugLog)
            {
                Debug.LogWarning(
                    $"[JointVisualizer] Next link {linkIdxLocal + 1} is {dist:F2}m away " +
                    $"(max {maxSeg:F2}m) — likely bad pose; using local tip instead.");
            }
        }

        return CreateLocalJointTip(linkGo);
    }

    float EstimateLinkVisualLength(GameObject linkGo)
    {
        Bounds b = CalculateLinkMeshBounds(linkGo);
        float m = b.extents.magnitude;
        return m > 1e-4f ? m : 0.08f;
    }

    Bounds CalculateLinkMeshBounds(GameObject linkGo)
    {
        Bounds bounds = new Bounds(linkGo.transform.position, Vector3.zero);
        bool any = false;
        MeshRenderer[] renderers = linkGo.GetComponentsInChildren<MeshRenderer>(true);
        for (int i = 0; i < renderers.Length; i++)
        {
            MeshRenderer r = renderers[i];
            if (r == null || !r.enabled)
                continue;
            string n = r.gameObject.name;
            if (n.StartsWith("Outline_") || n.StartsWith("JointSphere_") || n.StartsWith("JointTip"))
                continue;
            if (!any)
            {
                bounds = r.bounds;
                any = true;
            }
            else
            {
                bounds.Encapsulate(r.bounds);
            }
        }
        return bounds;
    }

    Transform CreateLocalJointTip(GameObject linkGo)
    {
        Bounds b = CalculateLinkMeshBounds(linkGo);
        Vector3 origin = linkGo.transform.position;
        Vector3 dir = b.center - origin;
        if (dir.sqrMagnitude < 1e-6f)
            dir = linkGo.transform.up;
        dir.Normalize();
        float len = Mathf.Clamp(b.extents.magnitude * 0.85f, 0.04f, 0.28f);
        Vector3 tipWorld = origin + dir * len;

        GameObject tipGo = new GameObject("JointTip");
        tipGo.transform.SetParent(linkGo.transform, false);
        tipGo.transform.position = tipWorld;
        tipGo.transform.rotation = Quaternion.identity;
        jointHelperGos.Add(tipGo);
        return tipGo.transform;
    }

    GameObject FindChildLink(int entityIdx, int childLinkIdxLocal)
    {
        if (genesisSync != null)
        {
            GameObject fromMap = genesisSync.GetLinkGameObject(entityIdx, childLinkIdxLocal);
            if (fromMap != null)
                return fromMap;

            GameObject entityRoot = genesisSync.GetEntityGameObject(entityIdx);
            if (entityRoot != null)
            {
                string prefix = $"Link_{childLinkIdxLocal}_";
                Transform et = entityRoot.transform;
                for (int i = 0; i < et.childCount; i++)
                {
                    Transform child = et.GetChild(i);
                    if (child != null && child.name.StartsWith(prefix))
                        return child.gameObject;
                }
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
            Material mat = CreatePipelinePlasticMaterial(jointNormalColor);
            if (mat != null)
                renderer.sharedMaterial = mat;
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
                Destroy(sphere);
        }
        jointSpheres.Clear();
        jointInfos.Clear();

        for (int i = 0; i < jointHelperGos.Count; i++)
        {
            if (jointHelperGos[i] != null)
                Destroy(jointHelperGos[i]);
        }
        jointHelperGos.Clear();
    }
    
    void SetSphereColor(GameObject sphere, Color color)
    {
        if (sphere == null)
        {
            return;
        }
        
        Renderer renderer = sphere.GetComponent<Renderer>();
        if (renderer != null)
        {
            Material mat = CreatePipelinePlasticMaterial(color);
            if (mat != null)
                renderer.material = mat;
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
            return;

        // Keep solid mesh; only add a thin outer outline shell (no dense wireframe fill).
        MeshRenderer[] renderers = linkGo.GetComponentsInChildren<MeshRenderer>(true);
        foreach (MeshRenderer renderer in renderers)
        {
            if (renderer == null)
                continue;
            // Skip gizmo spheres / outline shells we create.
            if (renderer.gameObject.name.StartsWith("JointSphere_")
                || renderer.gameObject.name.StartsWith("Outline_"))
                continue;

            HiddenRendererInfo info = new HiddenRendererInfo
            {
                renderer = renderer,
                originalMaterial = renderer.sharedMaterial,
                wasEnabled = renderer.enabled,
                wireframeObject = CreateOutlineShell(renderer),
            };
            hiddenRendererInfos.Add(info);
        }

        if (showDebugLog)
            Debug.Log($"[JointVisualizer] Outline highlight on {hiddenRendererInfos.Count} mesh renderer(s)");
    }

    /// <summary>
    /// Inverted-hull outline: slightly larger mesh, front-face culled, HDRP/URP Unlit.
    /// </summary>
    GameObject CreateOutlineShell(MeshRenderer source)
    {
        if (source == null)
            return null;
        MeshFilter mf = source.GetComponent<MeshFilter>();
        if (mf == null || mf.sharedMesh == null)
            return null;

        GameObject outlineGo = new GameObject("Outline_" + source.gameObject.name);
        outlineGo.transform.SetParent(source.transform, false);
        outlineGo.transform.localPosition = Vector3.zero;
        outlineGo.transform.localRotation = Quaternion.identity;
        outlineGo.transform.localScale = Vector3.one * outlineScale;
        outlineGo.layer = source.gameObject.layer;

        MeshFilter omf = outlineGo.AddComponent<MeshFilter>();
        omf.sharedMesh = mf.sharedMesh;
        MeshRenderer omr = outlineGo.AddComponent<MeshRenderer>();
        omr.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
        omr.receiveShadows = false;
        omr.sharedMaterial = CreateOutlineMaterial(outlineColor);

        // No collider — outline is visual only.
        return outlineGo;
    }

    Material CreateOutlineMaterial(Color c)
    {
        Material mat = CreatePipelineGizmoMaterial(c);
        if (mat == null)
            return null;
        // Cull front faces so only the expanded backfaces draw as a rim.
        if (mat.HasProperty("_CullMode"))
            mat.SetFloat("_CullMode", (float)UnityEngine.Rendering.CullMode.Front);
        if (mat.HasProperty("_CullModeForward"))
            mat.SetFloat("_CullModeForward", (float)UnityEngine.Rendering.CullMode.Front);
        if (mat.HasProperty("_OpaqueCullMode"))
            mat.SetFloat("_OpaqueCullMode", (float)UnityEngine.Rendering.CullMode.Front);
        mat.doubleSidedGI = false;
        return mat;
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
        
        // Dark matte Unlit — bright LineRenderer colors bloom into neon under HDRP.
        Color lineColor = ClampLdrGizmoColor(skeletonLineColor);
        Material lineMat = CreateMatteGizmoMaterial(lineColor);
        if (lineMat != null)
            skeletonLineRenderer.sharedMaterial = lineMat;
        
        skeletonLineRenderer.startWidth = skeletonLineWidth;
        skeletonLineRenderer.endWidth = skeletonLineWidth;
        skeletonLineRenderer.startColor = lineColor;
        skeletonLineRenderer.endColor = lineColor;
        skeletonLineRenderer.positionCount = 2;
        skeletonLineRenderer.useWorldSpace = true;
        skeletonLineRenderer.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
        skeletonLineRenderer.receiveShadows = false;
        skeletonLineRenderer.allowOcclusionWhenDynamic = false;
        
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
    
    /// <summary>
    /// Create picture-in-picture display for selected mesh
    /// </summary>
    void CreatePictureInPicture(int entityIdx, int linkIdxLocal, GameObject linkGo)
    {
        if (!showPictureInPicture || linkGo == null)
        {
            return;
        }

        if (showDebugLog)
        {
            Debug.Log($"[JointVisualizer] Creating picture-in-picture for link: entity={entityIdx}, link={linkIdxLocal}");
        }

        // Clear existing picture-in-picture
        ClearPictureInPicture();

        // Ensure main camera doesn't render picture-in-picture layer
        ExcludePictureInPictureLayerFromMainCamera();

        // Create canvas
        CreatePictureInPictureCanvas();

        // Create independent 3D scene
        CreatePictureInPicture3DScene(entityIdx, linkIdxLocal, linkGo);

        // Create camera
        CreatePictureInPictureCamera();

        // Setup render texture
        SetupPictureInPictureRenderTexture();
    }
    
    /// <summary>
    /// Exclude picture-in-picture layer from main camera's culling mask
    /// </summary>
    void ExcludePictureInPictureLayerFromMainCamera()
    {
        // Find main camera
        mainCamera = Camera.main;
        if (mainCamera == null)
        {
            mainCamera = FindObjectOfType<Camera>();
        }
        
        if (mainCamera != null)
        {
            // Store original culling mask
            mainCameraOriginalCullingMask = mainCamera.cullingMask;
            
            // Exclude picture-in-picture layer from main camera
            int layerMask = mainCamera.cullingMask;
            layerMask &= ~(1 << pictureInPictureLayer); // Remove picture-in-picture layer
            mainCamera.cullingMask = layerMask;
            
            if (showDebugLog)
            {
                Debug.Log($"[JointVisualizer] Excluded layer {pictureInPictureLayer} from main camera culling mask");
            }
        }
    }
    
    /// <summary>
    /// Restore main camera's original culling mask
    /// </summary>
    void RestoreMainCameraCullingMask()
    {
        if (mainCamera != null && mainCameraOriginalCullingMask >= 0)
        {
            mainCamera.cullingMask = mainCameraOriginalCullingMask;
            mainCameraOriginalCullingMask = -1;
            
            if (showDebugLog)
            {
                Debug.Log("[JointVisualizer] Restored main camera culling mask");
            }
        }
    }

    /// <summary>
    /// Create picture-in-picture canvas
    /// </summary>
    void CreatePictureInPictureCanvas()
    {
        // Create canvas game object
        GameObject canvasObj = new GameObject("PictureInPictureCanvas");
        canvasObj.transform.SetParent(transform, false);

        pictureInPictureCanvas = canvasObj.AddComponent<Canvas>();
        pictureInPictureCanvas.renderMode = RenderMode.ScreenSpaceOverlay;
        pictureInPictureCanvas.sortingOrder = 50; // Below main UI but above most 3D content

        // Add required components - use ScaleWithScreenSize like other camera windows
        // Use smaller referenceResolution to make UI larger, but keep RenderTexture high-res for quality
        CanvasScaler scaler = canvasObj.AddComponent<CanvasScaler>();
        scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
        scaler.referenceResolution = new Vector2(640, 480); // Smaller reference = larger UI display
        scaler.matchWidthOrHeight = 0.5f;
        canvasObj.AddComponent<GraphicRaycaster>();

        // Create background panel
        GameObject panelObj = new GameObject("BackgroundPanel");
        panelObj.transform.SetParent(canvasObj.transform, false);

        Image backgroundImage = panelObj.AddComponent<Image>();
        // Match robot-preview clear (near-black); pure white panel was reading as "broken".
        pictureInPictureBackgroundColor = new Color(0.08f, 0.08f, 0.09f, 1f);
        backgroundImage.color = pictureInPictureBackgroundColor;

        RectTransform panelRect = panelObj.GetComponent<RectTransform>();
        panelRect.anchorMin = pictureInPictureAnchor;
        panelRect.anchorMax = pictureInPictureAnchor;
        panelRect.pivot = new Vector2(1, 0); // Bottom-right pivot
        panelRect.anchoredPosition = pictureInPictureOffset;
        // Header strip: joint name + angle/limits + entity/link (not one crammed line).
        const float titleStripH = 58f;
        panelRect.sizeDelta = new Vector2(pictureInPictureSize.x, pictureInPictureSize.y + titleStripH);
        pictureInPicturePanelRect = panelRect;
        
        if (showDebugLog)
        {
            Debug.Log($"[JointVisualizer] Picture-in-picture size set to: {pictureInPictureSize}, actual sizeDelta: {panelRect.sizeDelta}");
        }

        GameObject headerObj = new GameObject("PictureInPictureHeader");
        headerObj.transform.SetParent(panelObj.transform, false);
        Image headerBg = headerObj.AddComponent<Image>();
        headerBg.color = new Color(0.05f, 0.055f, 0.06f, 0.96f);
        headerBg.raycastTarget = false;
        RectTransform headerRect = headerObj.GetComponent<RectTransform>();
        headerRect.anchorMin = new Vector2(0f, 1f);
        headerRect.anchorMax = new Vector2(1f, 1f);
        headerRect.pivot = new Vector2(0.5f, 1f);
        headerRect.anchoredPosition = Vector2.zero;
        headerRect.sizeDelta = new Vector2(0f, titleStripH);
        headerRect.offsetMin = new Vector2(0f, -titleStripH);
        headerRect.offsetMax = Vector2.zero;

        Font uiFont = ResolveBuiltinUiFont();

        GameObject titleObj = new GameObject("PictureInPictureTitle");
        titleObj.transform.SetParent(headerObj.transform, false);
        pictureInPictureTitleText = titleObj.AddComponent<Text>();
        pictureInPictureTitleText.font = uiFont;
        pictureInPictureTitleText.fontSize = 13;
        pictureInPictureTitleText.fontStyle = FontStyle.Bold;
        pictureInPictureTitleText.alignment = TextAnchor.MiddleLeft;
        pictureInPictureTitleText.color = new Color(0.95f, 0.96f, 0.98f, 1f);
        pictureInPictureTitleText.horizontalOverflow = HorizontalWrapMode.Overflow;
        pictureInPictureTitleText.verticalOverflow = VerticalWrapMode.Truncate;
        pictureInPictureTitleText.raycastTarget = false;
        pictureInPictureTitleText.text = "Joint —";
        RectTransform titleRect = titleObj.GetComponent<RectTransform>();
        titleRect.anchorMin = new Vector2(0f, 0.52f);
        titleRect.anchorMax = new Vector2(1f, 1f);
        titleRect.offsetMin = new Vector2(8f, 0f);
        titleRect.offsetMax = new Vector2(-8f, -4f);

        GameObject subObj = new GameObject("PictureInPictureSubtitle");
        subObj.transform.SetParent(headerObj.transform, false);
        pictureInPictureSubtitleText = subObj.AddComponent<Text>();
        pictureInPictureSubtitleText.font = uiFont;
        pictureInPictureSubtitleText.fontSize = 10;
        pictureInPictureSubtitleText.fontStyle = FontStyle.Normal;
        pictureInPictureSubtitleText.alignment = TextAnchor.UpperLeft;
        pictureInPictureSubtitleText.color = new Color(0.72f, 0.76f, 0.80f, 1f);
        pictureInPictureSubtitleText.horizontalOverflow = HorizontalWrapMode.Wrap;
        pictureInPictureSubtitleText.verticalOverflow = VerticalWrapMode.Truncate;
        pictureInPictureSubtitleText.raycastTarget = false;
        pictureInPictureSubtitleText.lineSpacing = 1.05f;
        pictureInPictureSubtitleText.text = "Angle  —\nEntity  —";
        RectTransform subRect = subObj.GetComponent<RectTransform>();
        subRect.anchorMin = new Vector2(0f, 0f);
        subRect.anchorMax = new Vector2(1f, 0.52f);
        subRect.offsetMin = new Vector2(8f, 4f);
        subRect.offsetMax = new Vector2(-8f, 0f);

        // Create raw image for render texture
        GameObject rawImageObj = new GameObject("PictureInPictureImage");
        rawImageObj.transform.SetParent(panelObj.transform, false);

        pictureInPictureRawImage = rawImageObj.AddComponent<RawImage>();
        pictureInPictureRawImage.color = Color.white;
        pictureInPictureRawImage.raycastTarget = true; // Enable raycast to intercept clicks

        RectTransform rawImageRect = rawImageObj.GetComponent<RectTransform>();
        rawImageRect.anchorMin = Vector2.zero;
        rawImageRect.anchorMax = Vector2.one;
        rawImageRect.offsetMin = new Vector2(5, 5); // Small margin
        rawImageRect.offsetMax = new Vector2(-5, -titleStripH - 2f); // Leave room for title
    }

    static Font ResolveBuiltinUiFont()
    {
        Font f = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        if (f != null)
            return f;
        try
        {
            f = Resources.GetBuiltinResource<Font>("Arial.ttf");
            if (f != null)
                return f;
        }
        catch (System.ArgumentException)
        {
            // Unity 2022+ removed Arial.ttf as a built-in font.
        }
        return Font.CreateDynamicFontFromOSFont("Arial", 12);
    }

    void RefreshPictureInPictureTitle()
    {
        if (pictureInPictureTitleText == null)
            return;

        string entityName = ResolveSelectedEntityDisplayName() ?? $"entity {selectedEntityIdx}";
        string linkName = ResolveSelectedLinkDisplayName() ?? $"link {selectedLinkIdxLocal}";
        string jointName = "—";
        if (selectedJointInfo != null && !string.IsNullOrEmpty(selectedJointInfo.jointName)
            && selectedJointInfo.jointName != "unknown")
            jointName = selectedJointInfo.jointName;

        pictureInPictureTitleText.text = jointName != "—" ? jointName : "Joint —";

        if (pictureInPictureSubtitleText == null)
            return;

        if (selectedJointInfo != null && jointName != "—")
        {
            float deg = selectedJointInfo.currentPosition * Mathf.Rad2Deg;
            float lo = selectedJointInfo.lowerLimit * Mathf.Rad2Deg;
            float hi = selectedJointInfo.upperLimit * Mathf.Rad2Deg;
            pictureInPictureSubtitleText.text =
                $"Angle   {deg:0.0}°     Limits   [{lo:0.0}°, {hi:0.0}°]\n" +
                $"Entity  {entityName}     Link  {linkName}";
            return;
        }

        pictureInPictureSubtitleText.text =
            $"Angle   —     Limits   —\n" +
            $"Entity  {entityName}     Link  {linkName}";
    }

    string ResolveSelectedEntityDisplayName()
    {
        if (selectedEntityIdx < 0)
            return null;
        GameObject entityGo = null;
        if (genesisSync != null)
            entityGo = genesisSync.GetEntityGameObject(selectedEntityIdx);
        if (entityGo == null && selectedLinkGo != null)
        {
            Transform t = selectedLinkGo.transform;
            while (t != null && !t.name.StartsWith("Entity_"))
                t = t.parent;
            if (t != null)
                entityGo = t.gameObject;
        }
        if (entityGo == null)
            return $"entity {selectedEntityIdx}";

        string n = entityGo.name;
        // Entity_{idx}_{name}
        if (n.StartsWith("Entity_"))
        {
            int first = n.IndexOf('_');
            int second = first >= 0 ? n.IndexOf('_', first + 1) : -1;
            if (second > 0 && second + 1 < n.Length)
                return n.Substring(second + 1);
        }
        return n;
    }

    string ResolveSelectedLinkDisplayName()
    {
        if (selectedLinkGo == null)
            return selectedLinkIdxLocal >= 0 ? $"link {selectedLinkIdxLocal}" : null;
        string n = selectedLinkGo.name;
        // Link_{idx}_{name} or Link_{idx}
        if (n.StartsWith("Link_"))
        {
            int first = n.IndexOf('_');
            int second = first >= 0 ? n.IndexOf('_', first + 1) : -1;
            if (second > 0 && second + 1 < n.Length)
                return n.Substring(second + 1);
            return n;
        }
        return n;
    }

    /// <summary>
    /// Create independent 3D scene for picture-in-picture
    /// </summary>
    void CreatePictureInPicture3DScene(int entityIdx, int linkIdxLocal, GameObject linkGo)
    {
        // Create scene root in a separate layer (completely isolated from main scene)
        pictureInPictureSceneRoot = new GameObject("PictureInPictureScene");
        pictureInPictureSceneRoot.layer = pictureInPictureLayer;

        // Mesh only — skip bone cylinders (Standard shader + zero anchors = flat junk on HDRP).
        CreateMeshPreviewInPictureInPicture(linkGo);
        CreatePictureInPictureLighting();
        SetLayerRecursively(pictureInPictureSceneRoot, pictureInPictureLayer);
    }

    static void SetLayerRecursively(GameObject go, int layer)
    {
        if (go == null)
            return;
        go.layer = layer;
        Transform t = go.transform;
        for (int i = 0; i < t.childCount; i++)
            SetLayerRecursively(t.GetChild(i).gameObject, layer);
    }
    
    /// <summary>
    /// Create independent lighting for picture-in-picture scene to enhance shadows and contrast
    /// </summary>
    void CreatePictureInPictureLighting()
    {
        if (pictureInPictureSceneRoot == null)
            return;

        // Same recipe as RobotScenePreviewUi (which already looks correct in this HDRP app).
        // Shadows OFF — only one directional may cast cascades in the project.
        Bounds sceneBounds = CalculateSceneBounds(pictureInPictureSceneRoot);
        Vector3 center = sceneBounds.center;
        float radius = Mathf.Max(sceneBounds.extents.magnitude, 0.05f);

        GameObject keyGo = new GameObject("PictureInPictureKeyLight");
        keyGo.transform.SetParent(pictureInPictureSceneRoot.transform, false);
        keyGo.layer = pictureInPictureLayer;
        keyGo.transform.position = center + new Vector3(radius * 1.4f, radius * 2.2f, -radius * 1.6f);
        keyGo.transform.rotation = Quaternion.LookRotation((center - keyGo.transform.position).normalized, Vector3.up);
        pictureInPictureLight = keyGo.AddComponent<Light>();
        pictureInPictureLight.type = LightType.Directional;
        pictureInPictureLight.color = Color.white;
        pictureInPictureLight.intensity = 1.05f;
        pictureInPictureLight.shadows = LightShadows.None;
        pictureInPictureLight.cullingMask = 1 << pictureInPictureLayer;

        GameObject fillGo = new GameObject("PictureInPictureFillLight");
        fillGo.transform.SetParent(pictureInPictureSceneRoot.transform, false);
        fillGo.layer = pictureInPictureLayer;
        fillGo.transform.position = center + new Vector3(-radius * 1.2f, radius * 0.8f, radius * 1.4f);
        fillGo.transform.rotation = Quaternion.LookRotation((center - fillGo.transform.position).normalized, Vector3.up);
        Light fill = fillGo.AddComponent<Light>();
        fill.type = LightType.Directional;
        fill.color = new Color(0.75f, 0.8f, 0.9f, 1f);
        fill.intensity = 0.28f;
        fill.shadows = LightShadows.None;
        fill.cullingMask = 1 << pictureInPictureLayer;
    }

    /// <summary>
    /// Create mesh preview in picture-in-picture (using same 3D rendering as main scene)
    /// </summary>
    void CreateMeshPreviewInPictureInPicture(GameObject linkGo)
    {
        if (linkGo == null || pictureInPictureSceneRoot == null)
            return;

        var sources = new System.Collections.Generic.List<MeshRenderer>();
        MeshRenderer[] renderers = linkGo.GetComponentsInChildren<MeshRenderer>(true);
        for (int i = 0; i < renderers.Length; i++)
        {
            MeshRenderer mr = renderers[i];
            if (mr == null)
                continue;
            string n = mr.gameObject.name;
            if (n.StartsWith("Outline_") || n.StartsWith("JointSphere_"))
                continue;
            MeshFilter mf = mr.GetComponent<MeshFilter>();
            if (mf == null || mf.sharedMesh == null)
                continue;
            sources.Add(mr);
        }

        if (sources.Count == 0)
            return;

        // Recenter like RobotScenePreviewUi so framing/lights match a local preview scene.
        Bounds srcBounds = sources[0].bounds;
        for (int i = 1; i < sources.Count; i++)
            srcBounds.Encapsulate(sources[i].bounds);
        Vector3 center = srcBounds.center;

        for (int i = 0; i < sources.Count; i++)
            CloneMeshForPictureInPicture(sources[i], center);
    }

    /// <summary>
    /// Clone mesh + real HDRP Lit material. Exposure is controlled by PiP Fixed-Exposure Volume
    /// (scene Auto Exposure was washing white robots to a solid blob).
    /// </summary>
    void CloneMeshForPictureInPicture(MeshRenderer source, Vector3 boundsCenter)
    {
        MeshFilter srcFilter = source.GetComponent<MeshFilter>();
        if (srcFilter == null || srcFilter.sharedMesh == null)
            return;

        GameObject clone = new GameObject("PipMesh_" + source.name);
        clone.transform.SetParent(pictureInPictureSceneRoot.transform, false);
        clone.layer = pictureInPictureLayer;
        clone.transform.position = source.transform.position - boundsCenter;
        clone.transform.rotation = source.transform.rotation;
        clone.transform.localScale = source.transform.lossyScale;

        MeshFilter mf = clone.AddComponent<MeshFilter>();
        mf.sharedMesh = srcFilter.sharedMesh;

        MeshRenderer mr = clone.AddComponent<MeshRenderer>();
        mr.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
        mr.receiveShadows = false;

        Material srcMat = source.sharedMaterial != null ? source.sharedMaterial : source.material;
        Material previewMat = srcMat != null
            ? new Material(srcMat)
            : CreatePipelinePlasticMaterial(new Color(0.75f, 0.75f, 0.78f, 1f));
        StripPreviewEmission(previewMat);
        SoftenPipAlbedo(previewMat);
        mr.sharedMaterial = previewMat;

        MeshCollider col = clone.AddComponent<MeshCollider>();
        col.sharedMesh = srcFilter.sharedMesh;
        col.convex = false;
    }

    static void SoftenPipAlbedo(Material mat)
    {
        if (mat == null)
            return;
        Color c = mat.HasProperty("_BaseColor") ? mat.GetColor("_BaseColor")
            : mat.HasProperty("_Color") ? mat.GetColor("_Color") : mat.color;
        float peak = Mathf.Max(c.r, Mathf.Max(c.g, c.b));
        if (peak > 0.82f && peak > 1e-4f)
        {
            c *= 0.82f / peak;
            c.a = 1f;
            if (mat.HasProperty("_BaseColor"))
                mat.SetColor("_BaseColor", c);
            if (mat.HasProperty("_Color"))
                mat.SetColor("_Color", c);
        }
    }

    static void StripPreviewEmission(Material mat)
    {
        if (mat == null)
            return;
        if (mat.IsKeywordEnabled("_EMISSION"))
            mat.DisableKeyword("_EMISSION");
        if (mat.IsKeywordEnabled("_EMISSIVE_COLOR"))
            mat.DisableKeyword("_EMISSIVE_COLOR");
        if (mat.HasProperty("_EmissiveColor"))
            mat.SetColor("_EmissiveColor", Color.black);
        if (mat.HasProperty("_EmissionColor"))
            mat.SetColor("_EmissionColor", Color.black);
        if (mat.HasProperty("_EmissiveIntensity"))
            mat.SetFloat("_EmissiveIntensity", 0f);
        if (mat.HasProperty("_EmissiveColorMap"))
            mat.SetTexture("_EmissiveColorMap", null);
    }

    /// <summary>
    /// Create link preview in picture-in-picture (cylinders for bones)
    /// </summary>
    void CreateLinkPreviewInPictureInPicture(int entityIdx, int linkIdxLocal, GameObject linkGo)
    {
        if (linkGo == null)
        {
            return;
        }

        // Create cylinders between joint spheres
        for (int i = 0; i < jointInfos.Count - 1; i++)
        {
            JointInfo startJoint = jointInfos[i];
            JointInfo endJoint = jointInfos[i + 1];

            CreateCylinderBetweenJoints(startJoint, endJoint);
        }
    }

    /// <summary>
    /// Create cylinder between two joints
    /// </summary>
    void CreateCylinderBetweenJoints(JointInfo startJoint, JointInfo endJoint)
    {
        if (startJoint == null || endJoint == null)
        {
            return;
        }

        Vector3 startPos = startJoint.anchorPosition;
        Vector3 endPos = endJoint.anchorPosition;
        Vector3 direction = endPos - startPos;
        float length = direction.magnitude;

        if (length < 0.001f)
        {
            return;
        }

        GameObject cylinderObj = new GameObject("LinkCylinder");
        cylinderObj.transform.SetParent(pictureInPictureSceneRoot.transform, false);
        cylinderObj.layer = pictureInPictureLayer; // Set to isolated layer

        // Position at midpoint
        cylinderObj.transform.position = (startPos + endPos) / 2;

        // Rotate to align with direction
        cylinderObj.transform.rotation = Quaternion.LookRotation(direction.normalized);

        // Create cylinder mesh
        Mesh cylinderMesh = CreateCylinderMesh(length, 0.02f); // 2cm radius

        MeshFilter meshFilter = cylinderObj.AddComponent<MeshFilter>();
        meshFilter.sharedMesh = cylinderMesh;

        MeshRenderer meshRenderer = cylinderObj.AddComponent<MeshRenderer>();
        Material cylinderMaterial = new Material(Shader.Find("Standard"));
        cylinderMaterial.color = pipLinkCylinderColor;
        meshRenderer.material = cylinderMaterial;

        // Add collider for click detection in picture-in-picture
        MeshCollider collider = cylinderObj.AddComponent<MeshCollider>();
        collider.sharedMesh = cylinderMesh;
        collider.convex = true; // Use convex for better performance with cylinders
    }

    /// <summary>
    /// Create cylinder mesh
    /// </summary>
    Mesh CreateCylinderMesh(float height, float radius)
    {
        Mesh mesh = new Mesh();

        int segments = 16;
        Vector3[] vertices = new Vector3[segments * 2 + 2]; // +2 for top and bottom centers
        Vector2[] uv = new Vector2[vertices.Length];
        int[] triangles = new int[segments * 12]; // 12 triangles per segment (4 per side + 2 per end)

        // Create vertices
        float angleStep = 2 * Mathf.PI / segments;
        for (int i = 0; i < segments; i++)
        {
            float angle = i * angleStep;
            float x = Mathf.Cos(angle) * radius;
            float z = Mathf.Sin(angle) * radius;

            // Bottom vertices
            vertices[i] = new Vector3(x, -height / 2, z);
            // Top vertices
            vertices[i + segments] = new Vector3(x, height / 2, z);
        }

        // Center vertices for caps
        vertices[segments * 2] = new Vector3(0, -height / 2, 0); // Bottom center
        vertices[segments * 2 + 1] = new Vector3(0, height / 2, 0); // Top center

        // Create triangles
        int triIndex = 0;

        // Side faces
        for (int i = 0; i < segments; i++)
        {
            int next = (i + 1) % segments;

            // Bottom triangle
            triangles[triIndex++] = i;
            triangles[triIndex++] = next;
            triangles[triIndex++] = i + segments;

            // Top triangle
            triangles[triIndex++] = next;
            triangles[triIndex++] = next + segments;
            triangles[triIndex++] = i + segments;
        }

        // Bottom cap
        for (int i = 0; i < segments; i++)
        {
            int next = (i + 1) % segments;
            triangles[triIndex++] = segments * 2; // Bottom center
            triangles[triIndex++] = next;
            triangles[triIndex++] = i;
        }

        // Top cap
        for (int i = 0; i < segments; i++)
        {
            int next = (i + 1) % segments;
            triangles[triIndex++] = segments * 2 + 1; // Top center
            triangles[triIndex++] = i + segments;
            triangles[triIndex++] = next + segments;
        }

        mesh.vertices = vertices;
        mesh.triangles = triangles;
        mesh.RecalculateNormals();
        mesh.RecalculateBounds();

        return mesh;
    }

    /// <summary>
    /// Create picture-in-picture camera
    /// </summary>
    void CreatePictureInPictureCamera()
    {
        GameObject cameraObj = new GameObject("PictureInPictureCamera");
        cameraObj.transform.SetParent(transform, false);

        pictureInPictureCamera = cameraObj.AddComponent<Camera>();
        pictureInPictureCamera.fieldOfView = 32f;
        pictureInPictureCamera.nearClipPlane = 0.01f;
        pictureInPictureCamera.farClipPlane = 100f;
        pictureInPictureCamera.depth = 0;
        pictureInPictureCamera.cullingMask = 1 << pictureInPictureLayer;
        pictureInPictureCamera.allowHDR = false;
        ConfigurePipCameraWithFixedExposure(pictureInPictureCamera);

        if (pictureInPictureSceneRoot != null)
        {
            Bounds sceneBounds = CalculateSceneBounds(pictureInPictureSceneRoot);
            pictureInPictureRotationCenter = sceneBounds.center;
            float radius = Mathf.Max(sceneBounds.extents.magnitude, 0.05f);
            float halfFov = pictureInPictureCamera.fieldOfView * 0.5f * Mathf.Deg2Rad;
            pictureInPictureCameraDistance = Mathf.Max(radius / Mathf.Max(Mathf.Sin(halfFov), 0.01f), radius * 1.2f);
            pictureInPictureRotationX = 0f;
            pictureInPictureRotationY = 18f;
            UpdatePictureInPictureCameraPosition();
        }
    }

    /// <summary>
    /// Calculate bounds of the picture-in-picture scene
    /// </summary>
    Bounds CalculateSceneBounds(GameObject sceneRoot)
    {
        Bounds bounds = new Bounds();
        bool first = true;

        Renderer[] renderers = sceneRoot.GetComponentsInChildren<Renderer>();
        foreach (Renderer renderer in renderers)
        {
            if (first)
            {
                bounds = renderer.bounds;
                first = false;
            }
            else
            {
                bounds.Encapsulate(renderer.bounds);
            }
        }

        return bounds;
    }

    /// <summary>
    /// Position camera to properly view the scene
    /// </summary>
    void PositionCameraForScene(Camera camera, Bounds sceneBounds)
    {
        // Position camera to view the entire scene
        Vector3 center = sceneBounds.center;
        float radius = sceneBounds.extents.magnitude;

        // Position camera at a distance that can see the entire scene
        float distance = radius / Mathf.Sin(camera.fieldOfView * Mathf.Deg2Rad / 2);
        camera.transform.position = center + Vector3.forward * distance;
        camera.transform.LookAt(center);
    }

    /// <summary>
    /// Setup render texture for picture-in-picture
    /// </summary>
    void SetupPictureInPictureRenderTexture()
    {
        if (pictureInPictureCamera == null || pictureInPictureRawImage == null)
        {
            return;
        }

        // Use high-resolution RenderTexture for quality
        // Since referenceResolution is 640x480 (smaller = larger UI), we need high-res texture for quality
        // Calculate based on desired display size: if UI shows 480x360, use 1920x1440 texture (4x) for crisp quality
        int width = Mathf.RoundToInt(pictureInPictureSize.x * 4f); // 4x for high quality
        int height = Mathf.RoundToInt(pictureInPictureSize.y * 4f);
        
        // Clamp to reasonable maximum (1920x1440 for good quality)
        width = Mathf.Min(width, 1920);
        height = Mathf.Min(height, 1440);

        pictureInPictureRenderTexture = new RenderTexture(width, height, 24);
        pictureInPictureRenderTexture.name = "PictureInPictureRT";
        pictureInPictureRenderTexture.Create();

        RenderTexture prev = RenderTexture.active;
        RenderTexture.active = pictureInPictureRenderTexture;
        GL.Clear(true, true, new Color(0.08f, 0.08f, 0.09f, 1f));
        RenderTexture.active = prev;

        pictureInPictureCamera.targetTexture = pictureInPictureRenderTexture;
        pictureInPictureRawImage.texture = pictureInPictureRenderTexture;
        pictureInPictureRawImage.color = Color.white;
        
        if (showDebugLog)
        {
            Debug.Log($"[JointVisualizer] RenderTexture created: {width}x{height} (UI sizeDelta: {pictureInPictureSize})");
        }
    }

    /// <summary>
    /// Clear picture-in-picture display (but keep click cameras persistent)
    /// </summary>
    void ClearPictureInPicture()
    {
        // Restore main camera's original culling mask
        RestoreMainCameraCullingMask();
        
        // Clear all click markers (but keep cameras persistent)
        foreach (GameObject marker in pictureInPictureClickMarkers)
        {
            if (marker != null)
            {
                Destroy(marker);
            }
        }
        pictureInPictureClickMarkers.Clear();
        
        // NOTE: Do NOT clear click cameras here - they should persist even when selection is cleared
        // Click cameras and their views on the left side will remain visible
        
        // Reset rotation state
        isRotatingPictureInPicture = false;
        pictureInPictureRotationX = 0f;
        pictureInPictureRotationY = 0f;
        pictureInPictureRotationCenter = Vector3.zero;
        
        if (pictureInPictureCanvas != null)
        {
            Destroy(pictureInPictureCanvas.gameObject);
            pictureInPictureCanvas = null;
            pictureInPictureRawImage = null;
            pictureInPictureTitleText = null;
            pictureInPictureSubtitleText = null;
            pictureInPicturePanelRect = null;
        }

        // Clear lighting (lights are children of scene root, so they'll be destroyed with it)
        pictureInPictureLight = null;
        
        if (pictureInPictureSceneRoot != null)
        {
            Destroy(pictureInPictureSceneRoot);
            pictureInPictureSceneRoot = null;
        }

        if (pictureInPictureExposureVolume != null)
        {
            Destroy(pictureInPictureExposureVolume);
            pictureInPictureExposureVolume = null;
        }

        if (pictureInPictureCamera != null)
        {
            Destroy(pictureInPictureCamera.gameObject);
            pictureInPictureCamera = null;
        }

        if (pictureInPictureRenderTexture != null)
        {
            pictureInPictureRenderTexture.Release();
            pictureInPictureRenderTexture = null;
        }
    }
    
    /// <summary>
    /// Clear all click cameras (call this when needed, e.g., on scene reset)
    /// </summary>
    void ClearAllClickCameras()
    {
        // Clear all click cameras
        foreach (ClickCameraInfo cameraInfo in clickCameras)
        {
            if (cameraInfo.camera != null)
            {
                Destroy(cameraInfo.camera.gameObject);
            }
            if (cameraInfo.renderTexture != null)
            {
                cameraInfo.renderTexture.Release();
            }
            if (cameraInfo.rawImage != null)
            {
                Destroy(cameraInfo.rawImage.gameObject);
            }
        }
        clickCameras.Clear();
        
        // Clear left side canvas if no cameras remain
        if (leftSideCameraCanvas != null && clickCameras.Count == 0)
        {
            Destroy(leftSideCameraCanvas.gameObject);
            leftSideCameraCanvas = null;
        }
    }

    /// <summary>
    /// Create radar pulse effect at marker position
    /// </summary>
    void CreateRadarPulseEffect(Transform markerTransform, Vector3 cameraDirection)
    {
        GameObject radarEffectObj = new GameObject("RadarPulseEffect");
        radarEffectObj.transform.SetParent(markerTransform, false);
        radarEffectObj.transform.localPosition = Vector3.zero;
        // Rotate so that the torus rings are perpendicular to the camera direction
        // Torus should expand outward along the camera direction
        radarEffectObj.transform.localRotation = Quaternion.LookRotation(cameraDirection);
        radarEffectObj.layer = pictureInPictureLayer;
        
        if (showDebugLog)
        {
            Debug.Log($"[JointVisualizer] Creating radar pulse effect at {markerTransform.position}, direction={cameraDirection}, layer={pictureInPictureLayer}");
        }
        
        RadarPulseEffect radarEffect = radarEffectObj.AddComponent<RadarPulseEffect>();
        radarEffect.Initialize(cameraDirection);
    }

    /// <summary>HDRP/URP-safe unlit material (URP Lit alone → null shader on HDRP).</summary>
    static Material CreatePipelineGizmoMaterial(Color c)
    {
        Shader shader = FindPipelineGizmoShader();
        if (shader == null)
        {
            Debug.LogError("[JointVisualizer] No HDRP/URP Unlit shader for joint gizmo.");
            return null;
        }

        var mat = new Material(shader);
        ApplyMaterialColor(mat, c);
        if (c.a < 1f)
            ApplyTransparentSurface(mat);
        return mat;
    }

    /// <summary>Lit plastic look for joint pull-rod spheres / skeleton line.</summary>
    static Material CreatePipelinePlasticMaterial(Color c)
    {
        Shader shader = FindPipelineLitShader() ?? FindPipelineGizmoShader();
        if (shader == null)
        {
            Debug.LogError("[JointVisualizer] No Lit/Unlit shader for joint plastic gizmo.");
            return null;
        }

        var mat = new Material(shader);
        ApplyMaterialColor(mat, c);
        if (mat.HasProperty("_Smoothness"))
            mat.SetFloat("_Smoothness", 0.55f);
        if (mat.HasProperty("_Metallic"))
            mat.SetFloat("_Metallic", 0.08f);
        if (mat.HasProperty("_MetallicRemapMin"))
            mat.SetFloat("_MetallicRemapMin", 0f);
        if (mat.HasProperty("_MetallicRemapMax"))
            mat.SetFloat("_MetallicRemapMax", 0.08f);
        if (mat.HasProperty("_CoatMask"))
            mat.SetFloat("_CoatMask", 0.15f);
        if (c.a < 1f)
            ApplyTransparentSurface(mat);
        return mat;
    }

    static void ApplyMaterialColor(Material mat, Color c)
    {
        if (mat == null)
            return;
        if (mat.HasProperty("_UnlitColor"))
            mat.SetColor("_UnlitColor", c);
        if (mat.HasProperty("_BaseColor"))
            mat.SetColor("_BaseColor", c);
        if (mat.HasProperty("_Color"))
            mat.SetColor("_Color", c);
        mat.color = c;
    }

    static void ApplyTransparentSurface(Material mat)
    {
        if (mat == null)
            return;
        if (mat.HasProperty("_SurfaceType"))
            mat.SetFloat("_SurfaceType", 1f);
        if (mat.HasProperty("_Surface"))
            mat.SetFloat("_Surface", 1f);
        if (mat.HasProperty("_ZWrite"))
            mat.SetFloat("_ZWrite", 0f);
        mat.renderQueue = 3000;
    }

    /// <summary>
    /// PiP camera: dark clear + ONLY our Fixed-Exposure volume (ignores scene Auto Exposure
    /// that turns white robot meshes into a solid white blob on a black RT).
    /// </summary>
    void ConfigurePipCameraWithFixedExposure(Camera cam)
    {
        if (cam == null)
            return;
        Color clear = new Color(0.08f, 0.08f, 0.09f, 1f);
        cam.clearFlags = CameraClearFlags.SolidColor;
        cam.backgroundColor = clear;
        cam.allowHDR = false;

        System.Type hdType = System.Type.GetType(
            "UnityEngine.Rendering.HighDefinition.HDAdditionalCameraData, Unity.RenderPipelines.HighDefinition.Runtime");
        if (hdType == null)
            return;

        Component hd = cam.GetComponent(hdType);
        if (hd == null)
            hd = cam.gameObject.AddComponent(hdType);
        if (hd == null)
            return;

        System.Type clearModeType = hdType.GetNestedType("ClearColorMode");
        if (clearModeType != null)
            hdType.GetField("clearColorMode")?.SetValue(hd, System.Enum.ToObject(clearModeType, 1));
        hdType.GetField("backgroundColorHDR")?.SetValue(hd, clear);
        hdType.GetField("clearDepth")?.SetValue(hd, true);
        // Only see PiP-layer volumes — blocks the scene's Auto Exposure / Bloom.
        hdType.GetField("volumeLayerMask")?.SetValue(hd, (LayerMask)(1 << pictureInPictureLayer));
        hdType.GetField("probeLayerMask")?.SetValue(hd, (LayerMask)0);
        hdType.GetField("customRenderingSettings")?.SetValue(hd, false);

        EnsurePipFixedExposureVolume(cam);
    }

    void EnsurePipFixedExposureVolume(Camera cam)
    {
        if (cam == null)
            return;
        if (pictureInPictureExposureVolume != null)
            Destroy(pictureInPictureExposureVolume);

        System.Type volumeType = System.Type.GetType(
            "UnityEngine.Rendering.Volume, Unity.RenderPipelines.Core.Runtime");
        System.Type profileType = System.Type.GetType(
            "UnityEngine.Rendering.VolumeProfile, Unity.RenderPipelines.Core.Runtime");
        System.Type exposureType = System.Type.GetType(
            "UnityEngine.Rendering.HighDefinition.Exposure, Unity.RenderPipelines.HighDefinition.Runtime");
        System.Type exposureModeType = System.Type.GetType(
            "UnityEngine.Rendering.HighDefinition.ExposureMode, Unity.RenderPipelines.HighDefinition.Runtime");
        if (volumeType == null || profileType == null || exposureType == null || exposureModeType == null)
        {
            Debug.LogWarning("[JointVisualizer] HDRP Exposure types missing — PiP may wash out.");
            return;
        }

        pictureInPictureExposureVolume = new GameObject("PipFixedExposureVolume");
        pictureInPictureExposureVolume.transform.SetParent(cam.transform, false);
        pictureInPictureExposureVolume.layer = pictureInPictureLayer;

        Component volume = pictureInPictureExposureVolume.AddComponent(volumeType);
        var isGlobalField = volumeType.GetField("isGlobal");
        if (isGlobalField != null)
            isGlobalField.SetValue(volume, true);
        else
        {
            var isGlobalProp = volumeType.GetProperty("isGlobal");
            if (isGlobalProp != null && isGlobalProp.CanWrite)
                isGlobalProp.SetValue(volume, true);
        }

        var priority = volumeType.GetProperty("priority");
        if (priority != null && priority.CanWrite)
            priority.SetValue(volume, 100f);
        else
            volumeType.GetField("priority")?.SetValue(volume, 100f);

        ScriptableObject profile = ScriptableObject.CreateInstance(profileType);
        profile.hideFlags = HideFlags.HideAndDontSave;
        var sharedProfile = volumeType.GetProperty("sharedProfile");
        if (sharedProfile != null && sharedProfile.CanWrite)
            sharedProfile.SetValue(volume, profile);
        else
            volumeType.GetField("sharedProfile")?.SetValue(volume, profile);

        var add = profileType.GetMethod("Add", new[] { typeof(System.Type), typeof(bool) });
        if (add == null)
            return;
        object exposure = add.Invoke(profile, new object[] { exposureType, true });
        if (exposure == null)
            return;

        // ExposureMode.Fixed = 0 — higher fixedExposure EV → darker (stops washing white plastic).
        object fixedMode = System.Enum.ToObject(exposureModeType, 0);
        OverrideVolumeParam(exposureType.GetField("mode")?.GetValue(exposure), fixedMode);
        OverrideVolumeParam(exposureType.GetField("fixedExposure")?.GetValue(exposure), 12.5f);

        if (showDebugLog)
            Debug.Log("[JointVisualizer] PiP Fixed Exposure volume ready (EV 12.5)");
    }

    static void OverrideVolumeParam(object param, object value)
    {
        if (param == null || value == null)
            return;
        System.Type t = param.GetType();
        var overrideState = t.GetProperty("overrideState");
        if (overrideState != null && overrideState.CanWrite)
            overrideState.SetValue(param, true);
        var valueProp = t.GetProperty("value");
        if (valueProp != null && valueProp.CanWrite)
            valueProp.SetValue(param, value);
    }

    static void ConfigureSolidClearBackground(Camera cam, Color color)
    {
        if (cam == null)
            return;
        cam.clearFlags = CameraClearFlags.SolidColor;
        cam.backgroundColor = color;
        System.Type hdType = System.Type.GetType(
            "UnityEngine.Rendering.HighDefinition.HDAdditionalCameraData, Unity.RenderPipelines.HighDefinition.Runtime");
        if (hdType == null)
            return;
        Component hd = cam.GetComponent(hdType);
        if (hd == null)
            hd = cam.gameObject.AddComponent(hdType);
        if (hd == null)
            return;
        System.Type clearModeType = hdType.GetNestedType("ClearColorMode");
        if (clearModeType != null)
            hdType.GetField("clearColorMode")?.SetValue(hd, System.Enum.ToObject(clearModeType, 1));
        hdType.GetField("backgroundColorHDR")?.SetValue(hd, new Color(color.r, color.g, color.b, 1f));
    }

    static Color ClampLdrGizmoColor(Color c)
    {
        float peak = Mathf.Max(c.r, Mathf.Max(c.g, c.b));
        if (peak > 0.42f && peak > 1e-4f)
            c *= 0.42f / peak;
        c.a = 1f;
        return c;
    }

    /// <summary>Matte Unlit gizmo — no Lit specular, LDR color so scene Bloom won't neon it.</summary>
    static Material CreateMatteGizmoMaterial(Color c)
    {
        Color ldr = ClampLdrGizmoColor(c);
        Material mat = CreatePipelineGizmoMaterial(ldr);
        if (mat == null)
            return null;
        StripPreviewEmission(mat);
        // HDRP Unlit can still treat bright _UnlitColor as HDR; force LDR again.
        ApplyMaterialColor(mat, ldr);
        return mat;
    }

    static Shader FindPipelineGizmoShader()
    {
        var rp = UnityEngine.Rendering.GraphicsSettings.currentRenderPipeline;
        if (rp != null)
        {
            string n = rp.GetType().Name;
            if (n.IndexOf("HighDefinition", System.StringComparison.Ordinal) >= 0
                || n.IndexOf("HDRenderPipeline", System.StringComparison.Ordinal) >= 0)
            {
                return Shader.Find("HDRP/Unlit") ?? Shader.Find("HDRP/Lit");
            }

            if (n.IndexOf("Universal", System.StringComparison.Ordinal) >= 0)
            {
                return Shader.Find("Universal Render Pipeline/Unlit")
                    ?? Shader.Find("Universal Render Pipeline/Lit");
            }
        }

        return Shader.Find("Unlit/Color")
            ?? Shader.Find("Standard")
            ?? Shader.Find("Sprites/Default");
    }

    static Shader FindPipelineLitShader()
    {
        var rp = UnityEngine.Rendering.GraphicsSettings.currentRenderPipeline;
        if (rp != null)
        {
            string n = rp.GetType().Name;
            if (n.IndexOf("HighDefinition", System.StringComparison.Ordinal) >= 0
                || n.IndexOf("HDRenderPipeline", System.StringComparison.Ordinal) >= 0)
            {
                return Shader.Find("HDRP/Lit");
            }

            if (n.IndexOf("Universal", System.StringComparison.Ordinal) >= 0)
            {
                return Shader.Find("Universal Render Pipeline/Lit")
                    ?? Shader.Find("Universal Render Pipeline/Simple Lit");
            }
        }

        return Shader.Find("Standard");
    }
    
    void OnDestroy()
    {
        // Unsubscribe from Electron input events
        ElectronEventManager.OnLeftMouseDown -= HandleElectronLeftMouseDown;
        ElectronEventManager.OnLeftMouseUp -= HandleElectronLeftMouseUp;
        
        RestoreLinkVisibility();
        selectedJointInfo = null;
        selectedJointSphere = null;
        ClearRotationAxis();
        ClearJointSpheres();
        ClearSkeletonLine();
        ClearPictureInPicture();
    }
}

/// <summary>
/// Radar pulse effect component - creates expanding torus rings that fade out
/// </summary>
public class RadarPulseEffect : MonoBehaviour
{
    [Header("Radar Settings")]
    [Tooltip("Number of ring layers")]
    public int ringLayers = 5;
    
    [Tooltip("Initial ring radius")]
    public float initialRadius = 0.08f; // Further increased for better visibility
    
    [Tooltip("Maximum ring radius")]
    public float maxRadius = 1.0f; // Further increased
    
    [Tooltip("Maximum forward movement along camera direction (as multiple of radius expansion)")]
    public float forwardMovementMultiplier = 1.5f; // Move forward 1.5x the radius expansion
    
    [Tooltip("Ring thickness")]
    public float ringThickness = 0.015f; // Further increased for better visibility
    
    [Tooltip("Animation duration for one cycle (seconds)")]
    public float animationDuration = 2.0f;
    
    [Tooltip("Ring color")]
    public Color ringColor = new Color(1f, 0.4f, 0.4f, 1f); // Bright red, fully opaque initially
    
    [Tooltip("Ring segment count (more = smoother)")]
    public int ringSegments = 64;
    
    private List<GameObject> ringObjects = new List<GameObject>();
    private List<Material> ringMaterials = new List<Material>();
    private Vector3 cameraDirection;
    
    public void Initialize(Vector3 direction)
    {
        cameraDirection = direction.normalized;
        
        Debug.Log($"[RadarPulseEffect] Initializing radar effect with {ringLayers} rings, initialRadius={initialRadius}, maxRadius={maxRadius}, thickness={ringThickness}");
        
        // Create ring objects
        for (int i = 0; i < ringLayers; i++)
        {
            CreateRing(i);
        }
        
        Debug.Log($"[RadarPulseEffect] Created {ringObjects.Count} ring objects");
        
        // Start animation coroutine
        StartCoroutine(AnimateRings());
    }
    
    void CreateRing(int layerIndex)
    {
        GameObject ringObj = new GameObject($"RadarRing_{layerIndex}");
        ringObj.transform.SetParent(transform, false);
        ringObj.transform.localPosition = Vector3.zero;
        ringObj.transform.localRotation = Quaternion.identity;
        
        // Create torus mesh
        Mesh torusMesh = CreateTorusMesh(initialRadius, ringThickness, ringSegments);
        
        MeshFilter meshFilter = ringObj.AddComponent<MeshFilter>();
        meshFilter.mesh = torusMesh;
        
        // Create material for this ring - use Unlit shader for better visibility
        Material ringMat = new Material(Shader.Find("Unlit/Transparent"));
        ringMat.color = ringColor;
        
        // Fallback to Standard shader if Unlit/Transparent is not available
        if (ringMat.shader.name == "Hidden/InternalErrorShader")
        {
            ringMat = new Material(Shader.Find("Standard"));
            ringMat.SetFloat("_Mode", 3); // Transparent mode
            ringMat.SetInt("_SrcBlend", (int)UnityEngine.Rendering.BlendMode.SrcAlpha);
            ringMat.SetInt("_DstBlend", (int)UnityEngine.Rendering.BlendMode.OneMinusSrcAlpha);
            ringMat.SetInt("_ZWrite", 0);
            ringMat.DisableKeyword("_ALPHATEST_ON");
            ringMat.EnableKeyword("_ALPHABLEND_ON");
            ringMat.DisableKeyword("_ALPHAPREMULTIPLY_ON");
            ringMat.renderQueue = 3000;
            ringMat.color = ringColor;
        }
        
        MeshRenderer meshRenderer = ringObj.AddComponent<MeshRenderer>();
        meshRenderer.material = ringMat;
        meshRenderer.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
        meshRenderer.receiveShadows = false;
        
        // Set layer to match parent
        ringObj.layer = gameObject.layer;
        
        ringObjects.Add(ringObj);
        ringMaterials.Add(ringMat);
        
        // Ensure renderer is enabled
        meshRenderer.enabled = true;
        
        Debug.Log($"[RadarPulseEffect] Created ring {layerIndex}, vertices={torusMesh.vertexCount}, triangles={torusMesh.triangles.Length / 3}, radius={initialRadius}, thickness={ringThickness}, layer={ringObj.layer}");
    }
    
    Mesh CreateTorusMesh(float radius, float thickness, int segments)
    {
        Mesh mesh = new Mesh();
        mesh.name = "Torus";
        
        // Create a torus in XY plane (perpendicular to Z axis)
        // This will be rotated by the parent transform to align with camera direction
        int tubeSegments = Mathf.Max(12, segments / 3); // More tube segments for better visibility
        List<Vector3> vertices = new List<Vector3>();
        List<int> triangles = new List<int>();
        List<Vector3> normals = new List<Vector3>();
        List<Vector2> uvs = new List<Vector2>();
        
        // Generate vertices for torus
        // Torus is created in XY plane, centered at origin
        for (int i = 0; i <= segments; i++)
        {
            float majorAngle = 2f * Mathf.PI * i / segments;
            float cosMajor = Mathf.Cos(majorAngle);
            float sinMajor = Mathf.Sin(majorAngle);
            
            // Center point of the torus tube at this angle
            Vector3 tubeCenter = new Vector3(cosMajor * radius, sinMajor * radius, 0f);
            
            // Perpendicular direction in XY plane (tangent to the circle)
            Vector3 tangentDir = new Vector3(-sinMajor, cosMajor, 0f);
            // Up direction (Z axis)
            Vector3 upDir = Vector3.forward;
            
            for (int j = 0; j <= tubeSegments; j++)
            {
                float minorAngle = 2f * Mathf.PI * j / tubeSegments;
                float cosMinor = Mathf.Cos(minorAngle);
                float sinMinor = Mathf.Sin(minorAngle);
                
                // Offset from tube center in the tube's cross-section plane
                // The cross-section is a circle in the plane perpendicular to the tangent
                Vector3 offset = tangentDir * (cosMinor * thickness) + upDir * (sinMinor * thickness);
                Vector3 vertex = tubeCenter + offset;
                
                vertices.Add(vertex);
                
                // Normal points from tube center to vertex
                Vector3 normal = offset.normalized;
                normals.Add(normal);
                
                uvs.Add(new Vector2((float)i / segments, (float)j / tubeSegments));
            }
        }
        
        // Generate triangles
        for (int i = 0; i < segments; i++)
        {
            for (int j = 0; j < tubeSegments; j++)
            {
                int current = i * (tubeSegments + 1) + j;
                int next = current + tubeSegments + 1;
                
                // First triangle (winding order: counter-clockwise when viewed from outside)
                triangles.Add(current);
                triangles.Add(next);
                triangles.Add(current + 1);
                
                // Second triangle
                triangles.Add(next);
                triangles.Add(next + 1);
                triangles.Add(current + 1);
            }
        }
        
        mesh.vertices = vertices.ToArray();
        mesh.triangles = triangles.ToArray();
        mesh.normals = normals.ToArray();
        mesh.uv = uvs.ToArray();
        mesh.RecalculateBounds();
        mesh.RecalculateTangents();
        
        return mesh;
    }
    
    IEnumerator AnimateRings()
    {
        float[] ringPhases = new float[ringLayers];
        for (int i = 0; i < ringLayers; i++)
        {
            ringPhases[i] = (float)i / ringLayers; // Stagger the phases
            // Initialize ring at its starting phase
            UpdateRing(i, ringPhases[i]);
        }
        
        Debug.Log($"[RadarPulseEffect] Started animation coroutine with {ringLayers} rings");
        
        while (true)
        {
            float deltaTime = Time.deltaTime;
            float timeStep = deltaTime / animationDuration;
            
            // Update each ring independently
            for (int layer = 0; layer < ringObjects.Count; layer++)
            {
                ringPhases[layer] += timeStep;
                if (ringPhases[layer] >= 1f)
                {
                    ringPhases[layer] = 0f; // Reset to start
                }
                
                UpdateRing(layer, ringPhases[layer]);
            }
            
            yield return null;
        }
    }
    
    void UpdateRing(int layerIndex, float normalizedTime)
    {
        if (layerIndex >= ringObjects.Count || ringObjects[layerIndex] == null)
        {
            return;
        }
        
        GameObject ringObj = ringObjects[layerIndex];
        
        // Calculate scale (radius expansion)
        float currentRadius = Mathf.Lerp(initialRadius, maxRadius, normalizedTime);
        float scale = currentRadius / initialRadius;
        ringObj.transform.localScale = Vector3.one * scale;
        
        // Move forward along camera direction (Z axis) as it expands
        // The forward movement should be proportional to the radius expansion
        // This creates the radar scanning effect - rings expand outward from the center point
        float radiusExpansion = currentRadius - initialRadius;
        float forwardOffset = radiusExpansion * forwardMovementMultiplier;
        ringObj.transform.localPosition = new Vector3(0f, 0f, forwardOffset);
        
        // Calculate alpha (fade out)
        float alpha = 1f - normalizedTime;
        alpha = Mathf.Clamp01(alpha);
        
        // Update material color
        if (layerIndex < ringMaterials.Count && ringMaterials[layerIndex] != null)
        {
            Color color = ringColor;
            color.a = alpha * ringColor.a; // Preserve base alpha from ringColor
            ringMaterials[layerIndex].color = color;
            
            // Enable rendering
            Renderer renderer = ringObj.GetComponent<Renderer>();
            if (renderer != null)
            {
                renderer.enabled = true;
            }
        }
    }

    void OnDestroy()
    {
        foreach (Material mat in ringMaterials)
        {
            if (mat != null)
            {
                Destroy(mat);
            }
        }
        ringMaterials.Clear();
        
        foreach (GameObject ringObj in ringObjects)
        {
            if (ringObj != null)
            {
                Destroy(ringObj);
            }
        }
        ringObjects.Clear();
    }
}

