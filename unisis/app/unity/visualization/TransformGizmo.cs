using System.Collections.Generic;
using System.Net.Sockets;
using System.Text;
using UnityEngine;
using UnityEngine.InputSystem;

/// <summary>
/// 3D Transform Gizmo - Provides 3D axis-based dragging similar to Unity Editor's Move Tool
/// When an entity is selected, displays X/Y/Z axes at the entity center.
/// User can click and drag any axis to move the entity along that axis only.
/// </summary>
public class TransformGizmo : MonoBehaviour
{
    [Header("Gizmo Settings")]
    [Tooltip("Length of each axis line")]
    public float axisLength = 0.15f;  // Shorter, more reasonable size
    
    [Tooltip("Thickness of axis lines")]
    public float axisThickness = 0.008f;  // Thinner lines
    
    [Tooltip("Size of arrow head (radius)")]
    public float arrowHeadSize = 0.015f;  // Reduced by half (was 0.03f)
    
    [Tooltip("Length of arrow head")]
    public float arrowHeadLength = 0.025f;  // Reduced by half (was 0.05f)
    
    [Tooltip("Distance from camera to show gizmo (fade out when too close/far)")]
    public float minVisibleDistance = 0.5f;
    public float maxVisibleDistance = 20.0f;
    
    [Header("Colors")]
    public Color xAxisColor = new Color(1f, 0f, 0f, 1f);  // Pure Red
    public Color yAxisColor = new Color(0f, 1f, 0f, 1f);  // Pure Green
    public Color zAxisColor = new Color(0f, 0f, 1f, 1f);  // Pure Blue
    public Color highlightColor = new Color(1f, 1f, 0f, 1f);  // Yellow
    
    [Header("Selection")]
    [Tooltip("Layer for gizmo colliders")]
    public LayerMask gizmoLayer = 1 << 8;  // Default to layer 8
    
    [Header("Debug")]
    public bool showDebugLog = false;
    
    // Current selected entity
    private int selectedEntityIdx = -1;
    private GameObject selectedEntityGo = null;
    private GameObject gizmoRoot = null;
    
    // Axis objects
    private GameObject xAxisLine = null;
    private GameObject yAxisLine = null;
    private GameObject zAxisLine = null;
    private GameObject xAxisArrow = null;
    private GameObject yAxisArrow = null;
    private GameObject zAxisArrow = null;
    
    // Drag state
    private enum DragAxis { None, X, Y, Z }
    private DragAxis currentDragAxis = DragAxis.None;
    private Vector3 dragStartMouseWorldPos;
    private Vector3 dragStartEntityPos;
    private Vector3 dragStartPlanePoint;  // Starting point on the drag plane (for continuous movement)
    private Plane dragPlane;
    
    // Reference to Sync for finding entities
    private Sync genesisSync = null;
    
    void Start()
    {
        genesisSync = FindObjectOfType<Sync>();
        if (gizmoRoot == null)
        {
            CreateGizmoObjects();
        }
        HideGizmo();
        
        if (showDebugLog)
        {
            Debug.Log($"[TransformGizmo] Start completed. Gizmo root: {gizmoRoot != null}");
        }
    }
    
    void Update()
    {
        if (selectedEntityIdx >= 0 && selectedEntityGo != null)
        {
            UpdateGizmoPosition();
            // Only update visibility if not dragging (to prevent flickering)
            if (currentDragAxis == DragAxis.None)
            {
                UpdateGizmoVisibility();
            }
            HandleAxisInteraction();
        }
    }
    
    /// <summary>
    /// Create gizmo visual objects (lines and arrows)
    /// </summary>
    void CreateGizmoObjects()
    {
        if (gizmoRoot != null)
        {
            // Already created, destroy old one
            DestroyImmediate(gizmoRoot);
        }
        
        // Create root object
        gizmoRoot = new GameObject("TransformGizmo");
        gizmoRoot.transform.SetParent(transform);
        gizmoRoot.transform.localPosition = Vector3.zero;
        gizmoRoot.transform.localRotation = Quaternion.identity;
        gizmoRoot.transform.localScale = Vector3.one;
        
        if (showDebugLog)
        {
            Debug.Log("[TransformGizmo] Creating gizmo objects...");
        }
        
        // Create X axis (Red) - use pure red
        xAxisLine = CreateAxisLine("XAxis", Vector3.right, new Color(1f, 0f, 0f, 1f));
        xAxisArrow = CreateAxisArrow("XArrow", Vector3.right, new Color(1f, 0f, 0f, 1f));
        
        // Create Y axis (Green) - use pure green
        yAxisLine = CreateAxisLine("YAxis", Vector3.up, new Color(0f, 1f, 0f, 1f));
        yAxisArrow = CreateAxisArrow("YArrow", Vector3.up, new Color(0f, 1f, 0f, 1f));
        
        // Create Z axis (Blue) - use pure blue
        zAxisLine = CreateAxisLine("ZAxis", Vector3.forward, new Color(0f, 0f, 1f, 1f));
        zAxisArrow = CreateAxisArrow("ZArrow", Vector3.forward, new Color(0f, 0f, 1f, 1f));
        
        if (showDebugLog)
        {
            Debug.Log($"[TransformGizmo] Gizmo objects created. Root: {gizmoRoot != null}, X: {xAxisLine != null}, Y: {yAxisLine != null}, Z: {zAxisLine != null}");
        }
    }
    
    /// <summary>
    /// Create an axis line (cylinder)
    /// </summary>
    GameObject CreateAxisLine(string name, Vector3 direction, Color color)
    {
        GameObject line = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
        line.name = name;
        line.transform.SetParent(gizmoRoot.transform);
        line.transform.localScale = new Vector3(axisThickness, axisLength / 2f, axisThickness);
        line.transform.localPosition = direction * (axisLength / 2f);
        line.transform.localRotation = Quaternion.FromToRotation(Vector3.up, direction);
        
        // Set color - use URP shader (same as other code in project)
        Renderer renderer = line.GetComponent<Renderer>();
        if (renderer == null)
        {
            Debug.LogError($"[TransformGizmo] Renderer is null for {name}");
            return line;
        }
        
        // Use Unlit shader for better double-sided rendering (no lighting needed for gizmo)
        Shader shader = Shader.Find("Universal Render Pipeline/Unlit");
        if (shader == null)
        {
            shader = Shader.Find("Unlit/Color");
        }
        if (shader == null)
        {
            shader = Shader.Find("Sprites/Default");
        }
        if (shader == null)
        {
            // Fallback to Lit shader
            shader = Shader.Find("Universal Render Pipeline/Lit");
        }
        if (shader == null)
        {
            shader = Shader.Find("Standard");  // Final fallback
        }
        
        if (shader == null)
        {
            Debug.LogError($"[TransformGizmo] Failed to find any shader for {name}");
            return line;
        }
        
        Material mat = new Material(shader);
        if (mat == null)
        {
            Debug.LogError($"[TransformGizmo] Failed to create material for {name}");
            return line;
        }
        
        // Force pure colors based on name
        Color finalColor;
        if (name.Contains("XAxis") || name.Contains("X"))
        {
            finalColor = new Color(1f, 0f, 0f, 1f);  // Pure Red
        }
        else if (name.Contains("YAxis") || name.Contains("Y"))
        {
            finalColor = new Color(0f, 1f, 0f, 1f);  // Pure Green
        }
        else if (name.Contains("ZAxis") || name.Contains("Z"))
        {
            finalColor = new Color(0f, 0f, 1f, 1f);  // Pure Blue
        }
        else
        {
            finalColor = color;  // Fallback
        }
        
        // URP Unlit uses _BaseColor, Unlit/Color uses _Color, Standard uses _Color
        if (mat.HasProperty("_BaseColor"))
        {
            mat.SetColor("_BaseColor", finalColor);
        }
        else if (mat.HasProperty("_Color"))
        {
            mat.SetColor("_Color", finalColor);
        }
        else
        {
            mat.color = finalColor;  // Fallback
        }
        
        // Disable culling for double-sided rendering
        if (mat.HasProperty("_Cull"))
        {
            mat.SetInt("_Cull", (int)UnityEngine.Rendering.CullMode.Off);
        }
        // Also set render queue to ensure proper rendering
        mat.renderQueue = 3000;  // Transparent queue for better visibility
        
        // For Unlit shader, no need to set metallic/smoothness
        // But for Lit shader fallback, set them
        if (mat.HasProperty("_Metallic"))
        {
            mat.SetFloat("_Metallic", 0f);
        }
        if (mat.HasProperty("_Smoothness"))
        {
            mat.SetFloat("_Smoothness", 0f);
        }
        else if (mat.HasProperty("_Glossiness"))
        {
            mat.SetFloat("_Glossiness", 0f);
        }
        
        renderer.material = mat;
        
        if (showDebugLog)
        {
            Debug.Log($"[TransformGizmo] Created axis line {name} with color {finalColor}");
        }
        
        // Add collider for selection (use capsule collider for better interaction)
        Destroy(line.GetComponent<CapsuleCollider>());
        CapsuleCollider collider = line.AddComponent<CapsuleCollider>();
        collider.height = axisLength;
        collider.radius = axisThickness * 3f;  // Make it easier to click (larger hit area)
        collider.isTrigger = true;
        
        // Make sure the collider doesn't block raycasts
        line.layer = LayerMask.NameToLayer("Default");
        
        return line;
    }
    
    /// <summary>
    /// Create an arrow head (custom cone mesh)
    /// </summary>
    GameObject CreateAxisArrow(string name, Vector3 direction, Color color)
    {
        // Create empty GameObject
        GameObject arrow = new GameObject(name);
        arrow.transform.SetParent(gizmoRoot.transform);
        
        // Add mesh components
        MeshFilter meshFilter = arrow.AddComponent<MeshFilter>();
        MeshRenderer meshRenderer = arrow.AddComponent<MeshRenderer>();
        
        // Create refined cone mesh
        Mesh mesh = CreateConeMesh(arrowHeadSize, arrowHeadLength, 16);  // More segments for smoother cone
        meshFilter.mesh = mesh;
        
        // Position arrow at the end of axis - make it flush with the axis end (no gap)
        // Cone base is at y=0, tip is at y=height. After rotation, base points toward origin, tip points in direction.
        // To make arrow base flush with axis end at axisLength, arrow center should be at axisLength + arrowHeadLength/2
        arrow.transform.localPosition = direction * (axisLength + arrowHeadLength / 2f);
        arrow.transform.localRotation = Quaternion.FromToRotation(Vector3.up, direction);
        
        // Set color - use URP shader (same as other code in project)
        if (meshRenderer == null)
        {
            Debug.LogError($"[TransformGizmo] MeshRenderer is null for {name}");
            return arrow;
        }
        
        // Use Unlit shader for better double-sided rendering (no lighting needed for gizmo)
        Shader shader = Shader.Find("Universal Render Pipeline/Unlit");
        if (shader == null)
        {
            shader = Shader.Find("Unlit/Color");
        }
        if (shader == null)
        {
            shader = Shader.Find("Sprites/Default");
        }
        if (shader == null)
        {
            // Fallback to Lit shader
            shader = Shader.Find("Universal Render Pipeline/Lit");
        }
        if (shader == null)
        {
            shader = Shader.Find("Standard");  // Final fallback
        }
        
        if (shader == null)
        {
            Debug.LogError($"[TransformGizmo] Failed to find any shader for {name}");
            return arrow;
        }
        
        Material mat = new Material(shader);
        if (mat == null)
        {
            Debug.LogError($"[TransformGizmo] Failed to create material for {name}");
            return arrow;
        }
        
        // Force pure colors based on arrow name
        Color finalColor;
        if (name.Contains("XArrow") || name.Contains("X"))
        {
            finalColor = new Color(1f, 0f, 0f, 1f);  // Pure Red
        }
        else if (name.Contains("YArrow") || name.Contains("Y"))
        {
            finalColor = new Color(0f, 1f, 0f, 1f);  // Pure Green
        }
        else if (name.Contains("ZArrow") || name.Contains("Z"))
        {
            finalColor = new Color(0f, 0f, 1f, 1f);  // Pure Blue
        }
        else
        {
            finalColor = color;  // Fallback
        }
        
        // URP Unlit uses _BaseColor, Unlit/Color uses _Color, Standard uses _Color
        if (mat.HasProperty("_BaseColor"))
        {
            mat.SetColor("_BaseColor", finalColor);
        }
        else if (mat.HasProperty("_Color"))
        {
            mat.SetColor("_Color", finalColor);
        }
        else
        {
            mat.color = finalColor;  // Fallback
        }
        
        // Disable culling for double-sided rendering
        if (mat.HasProperty("_Cull"))
        {
            mat.SetInt("_Cull", (int)UnityEngine.Rendering.CullMode.Off);
        }
        // Also set render queue to ensure proper rendering
        mat.renderQueue = 3000;  // Transparent queue for better visibility
        
        // For Unlit shader, no need to set metallic/smoothness
        // But for Lit shader fallback, set them
        if (mat.HasProperty("_Metallic"))
        {
            mat.SetFloat("_Metallic", 0f);
        }
        if (mat.HasProperty("_Smoothness"))
        {
            mat.SetFloat("_Smoothness", 0f);
        }
        else if (mat.HasProperty("_Glossiness"))
        {
            mat.SetFloat("_Glossiness", 0f);
        }
        
        meshRenderer.material = mat;
        
        if (showDebugLog)
        {
            Debug.Log($"[TransformGizmo] Created arrow {name} with color {finalColor}");
        }
        
        // Add collider to arrow so user can click on the cone (arrow head)
        // Use sphere collider for better interaction with small cone
        SphereCollider arrowCollider = arrow.AddComponent<SphereCollider>();
        arrowCollider.radius = arrowHeadSize * 1.5f;  // Make it slightly larger than the cone for easier clicking
        arrowCollider.isTrigger = true;
        arrowCollider.center = Vector3.zero;  // Center of the cone
        
        // Make sure the collider doesn't block raycasts
        arrow.layer = LayerMask.NameToLayer("Default");
        
        return arrow;
    }
    
    /// <summary>
    /// Create a refined cone mesh (smooth, small arrow head)
    /// </summary>
    Mesh CreateConeMesh(float radius, float height, int segments)
    {
        Mesh mesh = new Mesh();
        mesh.name = "Cone";
        
        // More vertices for smooth cone: tip + base circle + center base
        Vector3[] vertices = new Vector3[segments + 2];
        Vector2[] uvs = new Vector2[segments + 2];
        // Front faces: sides (segments triangles) + base (segments triangles)
        int[] triangles = new int[segments * 6]; // 3 indices per triangle, 2 triangles per segment (sides + base)
        
        // Tip vertex (at top)
        vertices[0] = Vector3.up * height;
        uvs[0] = new Vector2(0.5f, 1f);
        
        // Base circle vertices
        float angleStep = 360f / segments;
        for (int i = 0; i < segments; i++)
        {
            float angle = i * angleStep * Mathf.Deg2Rad;
            vertices[i + 1] = new Vector3(
                Mathf.Cos(angle) * radius,
                0,
                Mathf.Sin(angle) * radius
            );
            uvs[i + 1] = new Vector2(
                0.5f + Mathf.Cos(angle) * 0.5f,
                0.5f + Mathf.Sin(angle) * 0.5f
            );
        }
        
        // Center of base
        vertices[segments + 1] = Vector3.zero;
        uvs[segments + 1] = new Vector2(0.5f, 0.5f);
        
        // Create triangles for cone sides (from tip to base)
        for (int i = 0; i < segments; i++)
        {
            int baseIndex = i + 1;
            int nextBaseIndex = ((i + 1) % segments) + 1;
            
            // Triangle: tip -> next base -> current base
            triangles[i * 6] = 0; // Tip
            triangles[i * 6 + 1] = nextBaseIndex;
            triangles[i * 6 + 2] = baseIndex;
        }
        
        // Create triangles for base (optional, but makes it look better)
        int baseTriangleStart = segments * 3;
        for (int i = 0; i < segments; i++)
        {
            int baseIndex = i + 1;
            int nextBaseIndex = ((i + 1) % segments) + 1;
            
            // Triangle: center -> current base -> next base
            triangles[baseTriangleStart + i * 3] = segments + 1; // Center
            triangles[baseTriangleStart + i * 3 + 1] = baseIndex;
            triangles[baseTriangleStart + i * 3 + 2] = nextBaseIndex;
        }
        
        mesh.vertices = vertices;
        mesh.uv = uvs;
        mesh.triangles = triangles;
        
        // Calculate proper normals for double-sided rendering
        // For Unlit shader, normals are less critical, but we'll calculate them properly
        Vector3[] normals = new Vector3[vertices.Length];
        for (int i = 0; i < vertices.Length; i++)
        {
            if (i == 0)
            {
                // Tip vertex - average direction
                normals[i] = Vector3.up;
            }
            else if (i <= segments)
            {
                // Base circle vertices - point outward
                Vector3 pos = vertices[i];
                Vector3 toTip = vertices[0] - pos;
                Vector3 outward = new Vector3(pos.x, 0, pos.z).normalized;
                // Normal should point outward from the cone surface
                normals[i] = (outward + toTip.normalized * 0.5f).normalized;
            }
            else
            {
                // Base center - point down
                normals[i] = Vector3.down;
            }
        }
        mesh.normals = normals;
        
        // Create back-facing triangles for true double-sided rendering
        // We need to duplicate all triangles with reversed winding
        int totalTriangles = segments * 2; // sides + base
        int[] allTriangles = new int[totalTriangles * 3 * 2]; // front + back
        
        // Copy front-facing triangles
        for (int i = 0; i < triangles.Length; i++)
        {
            allTriangles[i] = triangles[i];
        }
        
        // Create back-facing triangles (reverse winding)
        int backStart = triangles.Length;
        for (int i = 0; i < triangles.Length; i += 3)
        {
            allTriangles[backStart + i] = triangles[i];
            allTriangles[backStart + i + 1] = triangles[i + 2];  // Swap
            allTriangles[backStart + i + 2] = triangles[i + 1]; // Swap
        }
        
        mesh.triangles = allTriangles;
        
        mesh.RecalculateBounds();
        
        return mesh;
    }
    
    /// <summary>
    /// Select an entity and show gizmo
    /// </summary>
    public void SelectEntity(int entityIdx, GameObject entityGo = null)
    {
        if (entityIdx < 0)
        {
            DeselectEntity();
            return;
        }
        
        // If entityGo is null, try to find it from Sync
        if (entityGo == null && genesisSync != null)
        {
            entityGo = genesisSync.GetEntityGameObject(entityIdx);
        }
        
        // If still null, try to find by name
        if (entityGo == null)
        {
            entityGo = GameObject.Find($"Entity_{entityIdx}_");
            if (entityGo == null)
            {
                // Try to find any GameObject with Entity_ prefix
                GameObject[] allObjects = FindObjectsOfType<GameObject>();
                foreach (GameObject obj in allObjects)
                {
                    if (obj.name.StartsWith($"Entity_{entityIdx}_"))
                    {
                        entityGo = obj;
                        break;
                    }
                }
            }
        }
        
        if (entityGo == null)
        {
            if (showDebugLog)
            {
                Debug.LogWarning($"[TransformGizmo] Cannot find GameObject for entity {entityIdx}");
            }
            DeselectEntity();
            return;
        }
        
        selectedEntityIdx = entityIdx;
        selectedEntityGo = entityGo;
        
        // Ensure gizmo objects are created
        if (gizmoRoot == null)
        {
            Debug.LogWarning("[TransformGizmo] gizmoRoot is null, recreating...");
            CreateGizmoObjects();
        }
        
        ShowGizmo();
        
        if (showDebugLog)
        {
            Debug.Log($"[TransformGizmo] Selected entity {entityIdx}, gizmoRoot active: {gizmoRoot != null && gizmoRoot.activeSelf}");
        }
    }
    
    /// <summary>
    /// Deselect current entity and hide gizmo
    /// </summary>
    public void DeselectEntity()
    {
        selectedEntityIdx = -1;
        selectedEntityGo = null;
        currentDragAxis = DragAxis.None;
        HideGizmo();
        
        if (showDebugLog)
        {
            Debug.Log("[TransformGizmo] Deselected entity");
        }
    }
    
    /// <summary>
    /// Show gizmo at selected entity position
    /// </summary>
    void ShowGizmo()
    {
        if (gizmoRoot == null)
        {
            Debug.LogError("[TransformGizmo] gizmoRoot is null, cannot show gizmo");
            return;
        }
        
        gizmoRoot.SetActive(true);
        UpdateGizmoPosition();
        
        // Ensure all axis objects are active and visible
        if (xAxisLine != null)
        {
            xAxisLine.SetActive(true);
            if (xAxisLine.GetComponent<Renderer>() != null)
                xAxisLine.GetComponent<Renderer>().enabled = true;
        }
        if (yAxisLine != null)
        {
            yAxisLine.SetActive(true);
            if (yAxisLine.GetComponent<Renderer>() != null)
                yAxisLine.GetComponent<Renderer>().enabled = true;
        }
        if (zAxisLine != null)
        {
            zAxisLine.SetActive(true);
            if (zAxisLine.GetComponent<Renderer>() != null)
                zAxisLine.GetComponent<Renderer>().enabled = true;
        }
        if (xAxisArrow != null)
        {
            xAxisArrow.SetActive(true);
            if (xAxisArrow.GetComponent<Renderer>() != null)
                xAxisArrow.GetComponent<Renderer>().enabled = true;
        }
        if (yAxisArrow != null)
        {
            yAxisArrow.SetActive(true);
            if (yAxisArrow.GetComponent<Renderer>() != null)
                yAxisArrow.GetComponent<Renderer>().enabled = true;
        }
        if (zAxisArrow != null)
        {
            zAxisArrow.SetActive(true);
            if (zAxisArrow.GetComponent<Renderer>() != null)
                zAxisArrow.GetComponent<Renderer>().enabled = true;
        }
        
        // Force update colors to ensure they're visible
        UpdateGizmoAlpha(1f);
        
        if (showDebugLog)
        {
            Debug.Log($"[TransformGizmo] Gizmo shown at position {gizmoRoot.transform.position}");
        }
    }
    
    /// <summary>
    /// Hide gizmo
    /// </summary>
    void HideGizmo()
    {
        if (gizmoRoot != null)
        {
            gizmoRoot.SetActive(false);
        }
    }
    
    /// <summary>
    /// Update gizmo position to follow selected entity
    /// </summary>
    void UpdateGizmoPosition()
    {
        if (selectedEntityGo != null && gizmoRoot != null)
        {
            gizmoRoot.transform.position = selectedEntityGo.transform.position;
        }
    }
    
    /// <summary>
    /// Update gizmo visibility based on distance from camera
    /// </summary>
    void UpdateGizmoVisibility()
    {
        if (gizmoRoot == null || Camera.main == null) return;
        
        // Don't fade out when dragging - keep it visible
        if (currentDragAxis != DragAxis.None)
        {
            UpdateGizmoAlpha(1f);
            return;
        }
        
        float distance = Vector3.Distance(Camera.main.transform.position, gizmoRoot.transform.position);
        float alpha = 1f;
        
        if (distance < minVisibleDistance)
        {
            alpha = Mathf.Clamp01((distance - 0.1f) / (minVisibleDistance - 0.1f));
        }
        else if (distance > maxVisibleDistance)
        {
            alpha = Mathf.Clamp01(1f - (distance - maxVisibleDistance) / 5f);
        }
        
        // Update material alpha
        UpdateGizmoAlpha(alpha);
    }
    
    /// <summary>
    /// Update alpha of all gizmo materials
    /// </summary>
    void UpdateGizmoAlpha(float alpha)
    {
        // Use pure colors (red, green, blue) - force pure colors
        Color xColor = new Color(1f, 0f, 0f, alpha);  // Pure Red
        Color yColor = new Color(0f, 1f, 0f, alpha);  // Pure Green
        Color zColor = new Color(0f, 0f, 1f, alpha);  // Pure Blue
        
        // Helper function to update material color (handles both URP and Standard shaders)
        System.Action<Renderer, Color> updateColor = (renderer, finalColor) =>
        {
            if (renderer != null && renderer.material != null)
            {
                Material mat = renderer.material;
                // URP uses _BaseColor, Standard uses _Color
                if (mat.HasProperty("_BaseColor"))
                {
                    mat.SetColor("_BaseColor", finalColor);
                }
                else if (mat.HasProperty("_Color"))
                {
                    mat.SetColor("_Color", finalColor);
                }
                else
                {
                    mat.color = finalColor;  // Fallback
                }
            }
        };
        
        // Update X axis
        if (xAxisLine != null)
        {
            Color finalColor = currentDragAxis == DragAxis.X ? new Color(highlightColor.r, highlightColor.g, highlightColor.b, alpha) : xColor;
            updateColor(xAxisLine.GetComponent<Renderer>(), finalColor);
        }
        if (xAxisArrow != null)
        {
            Color finalColor = currentDragAxis == DragAxis.X ? new Color(highlightColor.r, highlightColor.g, highlightColor.b, alpha) : xColor;
            updateColor(xAxisArrow.GetComponent<Renderer>(), finalColor);
        }
        
        // Update Y axis
        if (yAxisLine != null)
        {
            Color finalColor = currentDragAxis == DragAxis.Y ? new Color(highlightColor.r, highlightColor.g, highlightColor.b, alpha) : yColor;
            updateColor(yAxisLine.GetComponent<Renderer>(), finalColor);
        }
        if (yAxisArrow != null)
        {
            Color finalColor = currentDragAxis == DragAxis.Y ? new Color(highlightColor.r, highlightColor.g, highlightColor.b, alpha) : yColor;
            updateColor(yAxisArrow.GetComponent<Renderer>(), finalColor);
        }
        
        // Update Z axis
        if (zAxisLine != null)
        {
            Color finalColor = currentDragAxis == DragAxis.Z ? new Color(highlightColor.r, highlightColor.g, highlightColor.b, alpha) : zColor;
            updateColor(zAxisLine.GetComponent<Renderer>(), finalColor);
        }
        if (zAxisArrow != null)
        {
            Color finalColor = currentDragAxis == DragAxis.Z ? new Color(highlightColor.r, highlightColor.g, highlightColor.b, alpha) : zColor;
            updateColor(zAxisArrow.GetComponent<Renderer>(), finalColor);
        }
    }
    
    /// <summary>
    /// Handle axis interaction (click and drag)
    /// </summary>
    void HandleAxisInteraction()
    {
        if (selectedEntityGo == null || gizmoRoot == null || !gizmoRoot.activeSelf) return;
        
        // Handle mouse click
        if (Mouse.current.leftButton.wasPressedThisFrame)
        {
            TryStartAxisDrag();
        }
        // Handle mouse drag
        else if (Mouse.current.leftButton.isPressed && currentDragAxis != DragAxis.None)
        {
            UpdateAxisDrag();
        }
        // Handle mouse release
        else if (Mouse.current.leftButton.wasReleasedThisFrame && currentDragAxis != DragAxis.None)
        {
            EndAxisDrag();
        }
    }
    
    /// <summary>
    /// Try to start dragging an axis
    /// </summary>
    void TryStartAxisDrag()
    {
        Camera mainCamera = Camera.main;
        if (mainCamera == null || gizmoRoot == null || !gizmoRoot.activeSelf) return;
        
        Vector2 mousePos = Mouse.current.position.ReadValue();
        Ray ray = mainCamera.ScreenPointToRay(mousePos);
        
        // Use RaycastAll to get all hits, then sort by distance to prioritize closest gizmo objects
        RaycastHit[] hits = Physics.RaycastAll(ray, Mathf.Infinity);
        
        // Sort hits by distance (closest first)
        System.Array.Sort(hits, (a, b) => a.distance.CompareTo(b.distance));
        
        // Check all hits to find axis (prioritize gizmo objects)
        foreach (RaycastHit hit in hits)
        {
            GameObject hitObject = hit.collider.gameObject;
            
            // Check if it's part of the gizmo (check parent hierarchy)
            Transform parent = hitObject.transform;
            bool isGizmoObject = false;
            int maxDepth = 5;
            int depth = 0;
            while (parent != null && depth < maxDepth)
            {
                if (parent == gizmoRoot.transform)
                {
                    isGizmoObject = true;
                    break;
                }
                parent = parent.parent;
                depth++;
            }
            
            if (!isGizmoObject) continue;
            
            // Determine which axis was clicked (check by name - both line and arrow)
            string objName = hitObject.name;
            
            // Check for X axis (line or arrow)
            if (objName == "XAxis" || objName.StartsWith("XAxis") || objName == "XArrow" || objName.StartsWith("XArrow"))
            {
                if (showDebugLog)
                {
                    Debug.Log($"[TransformGizmo] Clicked X axis: {objName}");
                }
                StartAxisDrag(DragAxis.X, hit.point);
                return;
            }
            // Check for Y axis (line or arrow)
            else if (objName == "YAxis" || objName.StartsWith("YAxis") || objName == "YArrow" || objName.StartsWith("YArrow"))
            {
                if (showDebugLog)
                {
                    Debug.Log($"[TransformGizmo] Clicked Y axis: {objName}");
                }
                StartAxisDrag(DragAxis.Y, hit.point);
                return;
            }
            // Check for Z axis (line or arrow)
            else if (objName == "ZAxis" || objName.StartsWith("ZAxis") || objName == "ZArrow" || objName.StartsWith("ZArrow"))
            {
                if (showDebugLog)
                {
                    Debug.Log($"[TransformGizmo] Clicked Z axis: {objName}");
                }
                StartAxisDrag(DragAxis.Z, hit.point);
                return;
            }
        }
        
        if (showDebugLog)
        {
            Debug.Log($"[TransformGizmo] No gizmo object clicked. Total hits: {hits.Length}");
        }
    }
    
    /// <summary>
    /// Start dragging an axis
    /// </summary>
    void StartAxisDrag(DragAxis axis, Vector3 hitPoint)
    {
        currentDragAxis = axis;
        dragStartEntityPos = selectedEntityGo.transform.position;
        
        // Create a plane perpendicular to camera view, passing through the axis
        Camera mainCamera = Camera.main;
        Vector3 axisDirection = GetAxisDirection(axis);
        Vector3 cameraForward = mainCamera.transform.forward;
        
        // Plane normal is perpendicular to both axis and camera forward
        Vector3 planeNormal = Vector3.Cross(axisDirection, cameraForward).normalized;
        if (planeNormal.magnitude < 0.1f)
        {
            // If axis is parallel to camera, use camera right as normal
            planeNormal = mainCamera.transform.right;
        }
        
        dragPlane = new Plane(planeNormal, dragStartEntityPos);
        
        // Calculate initial point on the drag plane
        Vector2 mousePos = Mouse.current.position.ReadValue();
        Ray ray = mainCamera.ScreenPointToRay(mousePos);
        float enter;
        if (dragPlane.Raycast(ray, out enter))
        {
            dragStartPlanePoint = ray.GetPoint(enter);
        }
        else
        {
            // Fallback: project hit point onto the plane
            dragStartPlanePoint = hitPoint;
        }
        
        if (showDebugLog)
        {
            Debug.Log($"[TransformGizmo] Started dragging {axis} axis, start point: {dragStartPlanePoint}");
        }
    }
    
    /// <summary>
    /// Update axis drag - use continuous movement like InteractionUI for smooth dragging
    /// </summary>
    void UpdateAxisDrag()
    {
        Camera mainCamera = Camera.main;
        if (mainCamera == null) return;
        
        Vector2 mousePos = Mouse.current.position.ReadValue();
        Ray ray = mainCamera.ScreenPointToRay(mousePos);
        float enter;
        
        if (dragPlane.Raycast(ray, out enter))
        {
            Vector3 currentPlanePoint = ray.GetPoint(enter);
            Vector3 axisDirection = GetAxisDirection(currentDragAxis);
            
            // Calculate movement on the plane (like InteractionUI)
            Vector3 planeMovement = currentPlanePoint - dragStartPlanePoint;
            
            // Project movement onto the axis
            float movementAlongAxis = Vector3.Dot(planeMovement, axisDirection);
            
            // Calculate moveDelta along the axis only
            Vector3 moveDelta = axisDirection * movementAlongAxis;
            
            // Limit movement speed
            float maxMovePerFrame = 0.5f;
            if (moveDelta.magnitude > maxMovePerFrame)
            {
                moveDelta = moveDelta.normalized * maxMovePerFrame;
            }
            
            // Only send command if moveDelta is significant (avoid sending zero or tiny movements)
            // This prevents command spam and reduces the chance of conflicting commands
            if (moveDelta.magnitude > 0.0001f)
            {
                // Update dragStartPlanePoint for continuous movement (like InteractionUI)
                // This ensures smooth dragging without accumulation errors
                dragStartPlanePoint = currentPlanePoint;
                
                // Send drag command (will be handled by InteractionUI)
                SendAxisDragCommand(selectedEntityIdx, moveDelta);
            }
        }
    }
    
    /// <summary>
    /// End axis drag
    /// </summary>
    void EndAxisDrag()
    {
        if (showDebugLog)
        {
            Debug.Log($"[TransformGizmo] Ended dragging {currentDragAxis} axis");
        }
        
        currentDragAxis = DragAxis.None;
    }
    
    /// <summary>
    /// Get direction vector for an axis
    /// </summary>
    Vector3 GetAxisDirection(DragAxis axis)
    {
        switch (axis)
        {
            case DragAxis.X:
                return gizmoRoot.transform.right;
            case DragAxis.Y:
                return gizmoRoot.transform.up;
            case DragAxis.Z:
                return gizmoRoot.transform.forward;
            default:
                return Vector3.zero;
        }
    }
    
    /// <summary>
    /// Send axis drag command to Python
    /// </summary>
    void SendAxisDragCommand(int entityIdx, Vector3 moveDelta)
    {
        if (genesisSync == null) return;
        
        // Convert Unity -> Genesis coordinate system
        float[] genesisMove = new float[]
        {
            moveDelta.x,
            -moveDelta.z,  // Unity Z -> Genesis Y
            moveDelta.y    // Unity Y -> Genesis Z
        };
        
        // Create command
        EntityCommand cmd = new EntityCommand
        {
            command_type = "drag_entity",
            entity_idx = entityIdx,
            position_delta = genesisMove
        };
        
        // Send via Sync (same way as InteractionUI)
        SendCommand(cmd);
    }
    
    /// <summary>
    /// Send command to Python (same implementation as InteractionUI)
    /// </summary>
    void SendCommand(EntityCommand cmd)
    {
        if (genesisSync == null) return;
        
        if (!genesisSync.IsConnected()) return;
        
        NetworkStream stream = genesisSync.GetStream();
        if (stream == null) return;
        
        try
        {
            string json = JsonUtility.ToJson(cmd);
            byte[] data = System.Text.Encoding.UTF8.GetBytes(json + "\n");
            stream.Write(data, 0, data.Length);
            stream.Flush();
        }
        catch (System.Exception)
        {
            // Silently fail (connection issues are handled by Sync)
        }
    }
    
    // Entity command data structure (same as InteractionUI)
    [System.Serializable]
    public class EntityCommand
    {
        public string command_type;
        public int entity_idx;
        public float[] position_delta;
    }
    
    /// <summary>
    /// Check if currently dragging an axis
    /// </summary>
    public bool IsDraggingAxis()
    {
        return currentDragAxis != DragAxis.None;
    }
    
    /// <summary>
    /// Get currently selected entity index
    /// </summary>
    public int GetSelectedEntityIdx()
    {
        return selectedEntityIdx;
    }
}

