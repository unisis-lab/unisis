using System;
using System.Collections.Generic;
using System.Net.Sockets;
using System.Text;
using UnityEngine;
using UnityEngine.UI;
using UnityEngine.InputSystem;

/// <summary>
/// Interaction Mode UI - Display mode switch buttons in bottom-left corner
/// </summary>
public class InteractionUI : MonoBehaviour
{
    public enum InteractionMode
    {
        ApplyForce,    // Apply external force
        DragObject,    // Drag objects
        RemoveObject   // Remove objects
    }

    [Header("Connection Settings")]
    public Sync genesisSync;  // Reference to Sync for getting connection

    [Header("UI Settings")]
    [Tooltip("Move object button (drag object mode)")]
    public Button moveObjectButton;
    
    [Tooltip("Hit object button (apply force mode)")]
    public Button hitObjectButton;
    
    [Tooltip("Remove object button (remove object mode)")]
    public Button removeObjectButton;
    
    [Header("Action Control")]
    [Tooltip("Auto play Toggle (control whether to loop play actions)")]
    [SerializeField] public Toggle autoPlayToggle;

    [Tooltip("Interactive IK Toggle (enable/disable inverse kinematics for end-effector dragging)")]
    [SerializeField] public Toggle interactiveIKToggle;
    
    [Tooltip("Action button 1 (execute first action)")]
    [SerializeField] public Button btnAction1;
    
    [Tooltip("Action button 2 (execute second action)")]
    [SerializeField] public Button btnAction2;
    
    [Tooltip("Action button 3 (execute third action)")]
    [SerializeField] public Button btnAction3;
    
    [Header("Create Objects")]
    [Tooltip("Create object button")]
    [SerializeField] public Button btnCreateObject;
    
    [Header("Button Color Settings")]
    [Tooltip("Button default color")]
    public Color buttonDefaultColor = new Color(0.5f, 0.5f, 0.5f, 1.0f);

    [Tooltip("Button highlight color - Move object")]
    public Color moveButtonHighlightColor = new Color(0.2f, 0.2f, 0.8f, 1.0f);  // Blue

    [Tooltip("Button highlight color - Hit object")]
    public Color hitButtonHighlightColor = new Color(0.2f, 0.8f, 0.2f, 1.0f);  // Green

    [Tooltip("Button highlight color - Remove object")]
    public Color removeButtonHighlightColor = new Color(0.8f, 0.2f, 0.2f, 1.0f);  // Red

    [Header("Interaction Settings")]
    public InteractionMode currentMode = InteractionMode.DragObject;  // Current mode (default: move object)
    public float dragSpeed = 5.0f;  // Movement speed when dragging objects
    
    [Header("3D Transform Gizmo")]
    [Tooltip("Transform Gizmo component for 3D axis-based dragging")]
    public TransformGizmo transformGizmo;

    [Header("IK Gizmos")]
    [Tooltip("Whether IK mode is currently active")]
    public bool ikModeActive = false;

    [Tooltip("Where to show IK gizmos: Marker (IK target) or EndEffector (actual robot end)")]
    public IKDisplayMode ikDisplayMode = IKDisplayMode.Marker;

    [Tooltip("List of IK gizmos for end-effectors")]
    public List<IKGizmo> ikGizmos = new List<IKGizmo>();

    public enum IKDisplayMode
    {
        Marker,      // Show at IK target marker position (current behavior)
        EndEffector  // Show at actual robot end-effector position
    }

    [Header("Debug")]
    public bool showDebugLog = true;

    private int draggingEntityIdx = -1;  // Index of currently dragging entity
    private Vector2 lastMousePosition;
    private int selectedEntityIdx = -1;  // Currently selected entity (for gizmo)

    // IK Gizmo dragging
    private IKGizmo draggingIKGizmo = null;  // Currently dragging IK gizmo
    private Vector3 ikDragStartMouseWorldPos;
    private Vector3 ikDragStartEntityPos;

    void Start()
    {
        // If Sync is not specified, try to find it
        if (genesisSync == null)
        {
            genesisSync = FindObjectOfType<Sync>();
        }
        
        // If TransformGizmo is not specified, try to find or create it
        if (transformGizmo == null)
        {
            transformGizmo = FindObjectOfType<TransformGizmo>();
            if (transformGizmo == null)
            {
                // Create TransformGizmo GameObject
                GameObject gizmoGo = new GameObject("TransformGizmo");
                transformGizmo = gizmoGo.AddComponent<TransformGizmo>();
            }
        }

        // Ensure default mode is move object (if other values are set in Inspector, this will override)
        // Note: If manual setting in Inspector is needed, comment out the line below
        currentMode = InteractionMode.DragObject;

        // Initialize button listeners
        InitializeButtons();
        
        // Initialize action controls
        InitializeActionControls();
        
        // Update button highlight states
        UpdateButtonHighlight();
    }

    void Update()
    {
        // Update IK gizmos positions if IK mode is active
        if (ikModeActive)
        {
            UpdateIKGizmoPositions();
        }

        // If joint sphere is clicked, completely ignore all interaction processing (handled by JointVisualizer)
        if (Mouse.current.leftButton.wasPressedThisFrame)
        {
            if (IsClickingJointSphere())
            {
                if (showDebugLog)
                {
                    Debug.Log("[InteractionUI] Detected joint sphere click, ignoring all interaction processing");
                }
                return; 
            }

            // Check if clicking on IK gizmos (highest priority in IK mode)
            if (ikModeActive && IsClickingIKGizmo())
            {
                if (showDebugLog)
                {
                    Debug.Log("[InteractionUI] Detected IK gizmo click, ignoring interaction processing");
                }
                return;  // Let IK gizmo handle it
            }
            
            // Check if clicking on TransformGizmo (highest priority)
            if (transformGizmo != null && IsClickingGizmo())
            {
                if (showDebugLog)
                {
                    Debug.Log("[InteractionUI] Detected gizmo click, ignoring interaction processing");
                }
                return;  // Let TransformGizmo handle it
            }
        }
        
        // Handle drag object mode or IK mode
        if (currentMode == InteractionMode.DragObject || ikModeActive)
        {
            // Check if IK gizmos are being dragged (highest priority in IK mode)
            if (ikModeActive && IsDraggingIKGizmo())
            {
                // IK gizmo is handling the drag, don't interfere
                return;
            }

            // Check if regular gizmo is being dragged (priority)
            if (transformGizmo != null && transformGizmo.IsDraggingAxis())
            {
                // Gizmo is handling the drag, don't interfere
                return;
            }
            
            if (Mouse.current.leftButton.wasPressedThisFrame)
            {
                if (ikModeActive)
                {
                    // In IK mode, try to start IK gizmo drag
                    TryStartIKGizmoDrag();
                }
                else
                {
                    // In normal mode, try to select entity or start plane drag
                TrySelectEntityOrStartDrag();
            }
            }
            else if (Mouse.current.leftButton.isPressed)
            {
                if (ikModeActive && draggingIKGizmo != null)
                {
                    UpdateIKGizmoDrag();
                }
                else if (draggingEntityIdx >= 0)
            {
                UpdateDrag();
                }
            }
            else if (Mouse.current.leftButton.wasReleasedThisFrame)
            {
                if (ikModeActive && draggingIKGizmo != null)
                {
                    EndIKGizmoDrag();
                }
                else if (draggingEntityIdx >= 0)
            {
                EndDrag();
                }
            }
        }
        // Handle remove object mode
        else if (currentMode == InteractionMode.RemoveObject)
        {
            if (Mouse.current.leftButton.wasPressedThisFrame)
            {
                HandleRemoveClick();
            }
        }
    }
    
    /// <summary>
    /// Check if current mouse click clicked on joint sphere
    /// </summary>
    bool IsClickingJointSphere()
    {
        Vector2 mousePos = Mouse.current.position.ReadValue();
        if (!UnisisScreenPick.TryScreenPointToRay(mousePos, out Ray ray))
            return false;
        RaycastHit hit;
        
        if (Physics.Raycast(ray, out hit))
        {
            GameObject hitObject = hit.collider.gameObject;
            // Check if it's a joint sphere
            if (hitObject != null && hitObject.name.StartsWith("JointSphere_"))
            {
                return true;
            }
        }
        
        return false;
    }
    
    /// <summary>
    /// Check if current mouse click clicked on TransformGizmo
    /// </summary>
    bool IsClickingGizmo()
    {
        if (transformGizmo == null) return false;
        
        Vector2 mousePos = Mouse.current.position.ReadValue();
        if (!UnisisScreenPick.TryScreenPointToRay(mousePos, out Ray ray))
            return false;
        RaycastHit[] hits = Physics.RaycastAll(ray, Mathf.Infinity);
        
        foreach (RaycastHit hit in hits)
        {
            GameObject hitObject = hit.collider.gameObject;
            // Check if it's part of the gizmo (check parent hierarchy)
            Transform parent = hitObject.transform;
            int maxDepth = 5;
            int depth = 0;
            while (parent != null && depth < maxDepth)
            {
                if (parent.name == "TransformGizmo" || 
                    parent.name == "XAxis" || parent.name == "YAxis" || parent.name == "ZAxis" ||
                    parent.name == "XArrow" || parent.name == "YArrow" || parent.name == "ZArrow")
                {
                    return true;
                }
                parent = parent.parent;
                depth++;
            }
        }
        
        return false;
    }

    /// <summary>
    /// Initialize button click listeners
    /// </summary>
    void InitializeButtons()
    {
        // Set up move object button (drag object mode)
        if (moveObjectButton != null)
        {
            moveObjectButton.onClick.RemoveAllListeners();
            moveObjectButton.onClick.AddListener(() => SetMode(InteractionMode.DragObject));
            if (showDebugLog)
            {
                Debug.Log("[InteractionUI] Move object button bound");
            }
        }
        else
        {
            Debug.LogWarning("[InteractionUI] Move object button not bound! Please bind in Inspector.");
        }
        
        // Set up hit object button (apply force mode)
        if (hitObjectButton != null)
        {
            hitObjectButton.onClick.RemoveAllListeners();
            hitObjectButton.onClick.AddListener(() => SetMode(InteractionMode.ApplyForce));
            if (showDebugLog)
            {
                Debug.Log("[InteractionUI] Hit object button bound");
            }
        }
        else
        {
            Debug.LogWarning("[InteractionUI] Hit object button not bound! Please bind in Inspector.");
        }
        
        // Set up remove object button (remove object mode)
        if (removeObjectButton != null)
        {
            removeObjectButton.onClick.RemoveAllListeners();
            removeObjectButton.onClick.AddListener(() => SetMode(InteractionMode.RemoveObject));
            if (showDebugLog)
            {
                Debug.Log("[InteractionUI] Remove object button bound");
            }
        }
        else
        {
            Debug.LogWarning("[InteractionUI] Remove object button not bound! Please bind in Inspector.");
        }
    }
    
    /// <summary>
    /// Set current mode
    /// </summary>
    void SetMode(InteractionMode mode)
    {
        if (currentMode == mode)
        {
            // If already current mode, don't set again
            return;
        }
        
        currentMode = mode;
        UpdateButtonHighlight();
        
        if (showDebugLog)
        {
            Debug.Log($"[InteractionUI] Switched to mode: {mode}");
        }
    }
    
    /// <summary>
    /// Initialize action controls (Toggle and 3 action buttons)
    /// </summary>
    void InitializeActionControls()
    {
        // Set up auto play Toggle
        if (autoPlayToggle != null)
        {
            autoPlayToggle.onValueChanged.RemoveAllListeners();
            autoPlayToggle.onValueChanged.AddListener(OnAutoPlayToggleChanged);
            // Default auto play enabled
            autoPlayToggle.isOn = true;
            if (showDebugLog)
            {
                Debug.Log("[InteractionUI] Auto play Toggle bound");
            }
        }
        else
        {
            Debug.LogWarning("[InteractionUI] Auto play Toggle not bound! Please bind in Inspector.");
        }

        // Set up interactive IK Toggle
        if (interactiveIKToggle != null)
        {
            interactiveIKToggle.onValueChanged.RemoveAllListeners();
            interactiveIKToggle.onValueChanged.AddListener(OnInteractiveIKToggleChanged);
            // Default IK disabled
            interactiveIKToggle.isOn = false;
            if (showDebugLog)
            {
                Debug.Log("[InteractionUI] Interactive IK Toggle bound");
            }
        }
        else
        {
            Debug.LogWarning("[InteractionUI] Interactive IK Toggle not bound! Please bind in Inspector.");
        }
        
        // Set up action button 1
        if (btnAction1 != null)
        {
            btnAction1.onClick.RemoveAllListeners();
            btnAction1.onClick.AddListener(() => SendActionCommand(1));
            if (showDebugLog)
            {
                Debug.Log("[InteractionUI] Action button 1 bound");
            }
        }
        else
        {
            Debug.LogWarning("[InteractionUI] Action button 1 not bound! Please bind in Inspector.");
        }
        
        // Set up action button 2
        if (btnAction2 != null)
        {
            btnAction2.onClick.RemoveAllListeners();
            btnAction2.onClick.AddListener(() => SendActionCommand(2));
            if (showDebugLog)
            {
                Debug.Log("[InteractionUI] Action button 2 bound");
            }
        }
        else
        {
            Debug.LogWarning("[InteractionUI] Action button 2 not bound! Please bind in Inspector.");
        }
        
        // Set up action button 3
        if (btnAction3 != null)
        {
            btnAction3.onClick.RemoveAllListeners();
            btnAction3.onClick.AddListener(() => SendActionCommand(3));
            if (showDebugLog)
            {
                Debug.Log("[InteractionUI] Action button 3 bound");
            }
        }
        else
        {
            Debug.LogWarning("[InteractionUI] Action button 3 not bound! Please bind in Inspector.");
        }
        
        // Set up create object button
        if (btnCreateObject != null)
        {
            btnCreateObject.onClick.RemoveAllListeners();
            btnCreateObject.onClick.AddListener(() => SendCreateEntityCommand());
            if (showDebugLog)
            {
                Debug.Log("[InteractionUI] Create object button bound");
            }
        }
        else
        {
            Debug.LogWarning("[InteractionUI] Create object button not bound! Please bind in Inspector.");
        }
    }
    
    /// <summary>
    /// Callback when auto play Toggle state changes
    /// </summary>
    void OnAutoPlayToggleChanged(bool isOn)
    {
        SendAutoPlayCommand(isOn);
        if (showDebugLog)
        {
            Debug.Log($"[InteractionUI] Auto play Toggle state changed: {isOn}");
        }
    }

    /// <summary>
    /// Callback when interactive IK Toggle state changes
    /// </summary>
    void OnInteractiveIKToggleChanged(bool isOn)
    {
        SendInteractiveIKCommand(isOn);
        if (showDebugLog)
        {
            Debug.Log($"[InteractionUI] Interactive IK Toggle state changed: {isOn}");
        }
    }
    
    /// <summary>
    /// Send auto play control command
    /// </summary>
    void SendAutoPlayCommand(bool enable)
    {
        SendCommand(new ActionCommand
        {
            command_type = "auto_play",
            enable = enable
        });
    }

    /// <summary>
    /// Send interactive IK control command
    /// </summary>
    void SendInteractiveIKCommand(bool enable)
    {
        SendCommand(new ActionCommand
        {
            command_type = "ik_mode",
            enable = enable
        });

        // Update IK mode state
        ikModeActive = enable;

        if (showDebugLog)
        {
            Debug.Log($"[InteractionUI] IK mode {(enable ? "activated" : "deactivated")}");
        }
    }
    
    /// <summary>
    /// Send action execution command
    /// </summary>
    void SendActionCommand(int actionIndex)
    {
        SendCommand(new ActionCommand
        {
            command_type = "execute_action",
            action_index = actionIndex
        });
        
        if (showDebugLog)
        {
            Debug.Log($"[InteractionUI] Send action execution command: action_index={actionIndex}");
        }
    }
    
    /// <summary>
    /// Send create entity command
    /// </summary>
    void SendCreateEntityCommand()
    {
        SendCommand(new EntityCommand
        {
            command_type = "create_entity",
            entity_idx = -1
        });
        
        if (showDebugLog)
        {
            Debug.Log("[InteractionUI] Send create entity command");
        }
    }
    
    /// <summary>
    /// Update button highlight state
    /// </summary>
    void UpdateButtonHighlight()
    {
        // Update move object button
        if (moveObjectButton != null)
        {
            Image img = moveObjectButton.GetComponent<Image>();
            if (img != null)
            {
                img.color = (currentMode == InteractionMode.DragObject) 
                    ? moveButtonHighlightColor 
                    : buttonDefaultColor;
            }
        }
        
        // Update hit object button
        if (hitObjectButton != null)
        {
            Image img = hitObjectButton.GetComponent<Image>();
            if (img != null)
            {
                img.color = (currentMode == InteractionMode.ApplyForce) 
                    ? hitButtonHighlightColor 
                    : buttonDefaultColor;
            }
        }
        
        // Update remove object button
        if (removeObjectButton != null)
        {
            Image img = removeObjectButton.GetComponent<Image>();
            if (img != null)
            {
                img.color = (currentMode == InteractionMode.RemoveObject) 
                    ? removeButtonHighlightColor 
                    : buttonDefaultColor;
            }
        }
    }

    private Vector3 dragStartPlanePoint;  // Mouse position on the plane when dragging starts
    private Plane groundPlane;  // Ground plane (Y=0, upward normal)

    /// <summary>
    /// Try to select an entity (show gizmo) or start plane-based drag
    /// </summary>
    void TrySelectEntityOrStartDrag()
    {
        Vector2 mousePos = Mouse.current.position.ReadValue();
        if (!UnisisScreenPick.TryScreenPointToRay(mousePos, out Ray ray))
            return;
        RaycastHit hit;
        
        if (Physics.Raycast(ray, out hit))
        {
            GameObject hitObject = hit.collider.gameObject;
            
            // Check if it's a joint sphere, if so, ignore (handled by JointVisualizer)
            if (hitObject.name.StartsWith("JointSphere_"))
            {
                return;
            }
            
            // Check if it's a plane, if so, ignore drag processing (plane cannot be dragged)
            if (genesisSync != null && genesisSync.IsPlaneEntity(hitObject))
            {
                return;
            }
            
            int entityIdx = FindEntityIndex(hitObject);
            
            if (entityIdx >= 0)
            {
                // Select entity (show gizmo)
                if (transformGizmo != null)
                {
                    transformGizmo.SelectEntity(entityIdx, hitObject.transform.root.gameObject);
                    selectedEntityIdx = entityIdx;
                }
                
                // Also start plane drag as fallback
                draggingEntityIdx = entityIdx;
                lastMousePosition = mousePos;
                
                groundPlane = new Plane(Vector3.up, Vector3.zero);
                float enter;
                if (groundPlane.Raycast(ray, out enter))
                {
                    dragStartPlanePoint = ray.GetPoint(enter);
                }
                else
                {
                    dragStartPlanePoint = new Vector3(hit.point.x, 0, hit.point.z);
                }
                
                SendStopEntityCommand(entityIdx);
            }
            else
            {
                // Clicked on nothing, deselect
                if (transformGizmo != null)
                {
                    transformGizmo.DeselectEntity();
                    selectedEntityIdx = -1;
                }
            }
        }
        else
        {
            // Clicked on nothing, deselect
            if (transformGizmo != null)
            {
                transformGizmo.DeselectEntity();
                selectedEntityIdx = -1;
            }
        }
    }
    
    void StartDrag()
    {
        // This method is kept for backward compatibility but TrySelectEntityOrStartDrag is used instead
        TrySelectEntityOrStartDrag();
    }

    void UpdateDrag()
    {
        if (draggingEntityIdx < 0) return;

        Vector2 mousePos = Mouse.current.position.ReadValue();
        if (!UnisisScreenPick.TryScreenPointToRay(mousePos, out Ray ray))
            return;

        float enter;
        Vector3 currentPlanePoint;
        
        if (groundPlane.Raycast(ray, out enter))
        {
            currentPlanePoint = ray.GetPoint(enter);
        }
        else
        {
            return;
        }
        
        Vector3 moveDelta = currentPlanePoint - dragStartPlanePoint;
        
        dragStartPlanePoint = currentPlanePoint;
        
        float maxMovePerFrame = 0.5f;
        if (moveDelta.magnitude > maxMovePerFrame)
        {
            moveDelta = moveDelta.normalized * maxMovePerFrame;
        }

        SendDragEntityCommand(draggingEntityIdx, moveDelta);
    }

    void EndDrag()
    {
        if (draggingEntityIdx >= 0)
        {
            draggingEntityIdx = -1;
        }
        // Note: Gizmo handles its own drag end
    }

    void HandleRemoveClick()
    {
        Vector2 mousePos = Mouse.current.position.ReadValue();
        if (!UnisisScreenPick.TryScreenPointToRay(mousePos, out Ray ray))
            return;
        RaycastHit hit;
        
        if (Physics.Raycast(ray, out hit))
        {
            GameObject hitObject = hit.collider.gameObject;
            
            // Check if it's a joint sphere, if so, ignore (handled by JointVisualizer)
            if (hitObject.name.StartsWith("JointSphere_"))
            {
                return;
            }
            
            // Check if it's a plane, if so, ignore removal processing (plane cannot be removed)
            if (genesisSync != null && genesisSync.IsPlaneEntity(hitObject))
            {
                return;
            }
            
            int entityIdx = FindEntityIndex(hitObject);
            
            if (entityIdx >= 0)
            {
                SendRemoveEntityCommand(entityIdx);
            }
        }
    }

    /// <summary>
    /// Check if any IK gizmo is being dragged
    /// </summary>
    bool IsDraggingIKGizmo()
    {
        foreach (var ikGizmo in ikGizmos)
        {
            if (ikGizmo.gizmo != null && ikGizmo.gizmo.IsDraggingAxis())
            {
                return true;
            }
        }
        return false;
    }

    /// <summary>
    /// Try to start dragging an IK gizmo
    /// </summary>
    void TryStartIKGizmoDrag()
    {
        Vector2 mousePos = Mouse.current.position.ReadValue();
        if (!UnisisScreenPick.TryScreenPointToRay(mousePos, out Ray ray))
            return;
        RaycastHit[] hits = Physics.RaycastAll(ray, Mathf.Infinity);

        foreach (RaycastHit hit in hits)
        {
            GameObject hitObject = hit.collider.gameObject;

            // Check if it's part of an IK gizmo
            foreach (var ikGizmo in ikGizmos)
            {
                if (ikGizmo.gizmo != null && IsPartOfGizmo(hitObject, ikGizmo.gizmo))
                {
                    // Start dragging this IK gizmo
                    draggingIKGizmo = ikGizmo;

                    // Store initial positions
                    ikDragStartMouseWorldPos = hit.point;
                    if (ikGizmo.gizmoGameObject != null)
                    {
                        ikDragStartEntityPos = ikGizmo.gizmoGameObject.transform.position;
                    }

                    if (showDebugLog)
                    {
                        Debug.Log($"[InteractionUI] Started dragging IK gizmo for entity {ikGizmo.entityIdx}");
                    }
                    return;
                }
            }
        }
    }

    /// <summary>
    /// Update IK gizmo dragging
    /// </summary>
    void UpdateIKGizmoDrag()
    {
        if (draggingIKGizmo == null || draggingIKGizmo.gizmo == null) return;

        // The IK gizmo handles its own dragging logic
        // Here we just need to send the drag command to Genesis
        // This is handled by the gizmo's drag events
    }

    /// <summary>
    /// End IK gizmo dragging
    /// </summary>
    void EndIKGizmoDrag()
    {
        if (draggingIKGizmo != null && showDebugLog)
        {
            Debug.Log($"[InteractionUI] Ended dragging IK gizmo for entity {draggingIKGizmo.entityIdx}");
        }
        draggingIKGizmo = null;
    }

    /// <summary>
    /// Check if a GameObject is part of a specific gizmo
    /// </summary>
    bool IsPartOfGizmo(GameObject go, TransformGizmo gizmo)
    {
        if (gizmo == null) return false;

        Transform parent = go.transform;
        int maxDepth = 5;
        int depth = 0;

        while (parent != null && depth < maxDepth)
        {
            if (parent.gameObject == gizmo.gameObject)
            {
                return true;
            }
            parent = parent.parent;
            depth++;
        }

        return false;
    }

    int FindEntityIndex(GameObject go)
    {
        Transform current = go.transform;
        int maxDepth = 10;
        int depth = 0;
        
        while (current != null && depth < maxDepth)
        {
            string name = current.gameObject.name;
            if (name.StartsWith("Entity_"))
            {
                string[] parts = name.Split('_');
                if (parts.Length >= 2 && int.TryParse(parts[1], out int idx))
                {
                    if (showDebugLog && depth > 0)
                    {
                        Debug.Log($"[InteractionUI] Found Entity_{idx} by searching up from {go.name} (depth: {depth})");
                    }
                    return idx;
                }
            }
            current = current.parent;
            depth++;
        }
        
        if (showDebugLog)
        {
            Debug.LogWarning($"[InteractionUI] Cannot find Entity index: {go.name}");
        }
        
        return -1;
    }

    void SendStopEntityCommand(int entityIdx)
    {
        SendCommand(new EntityCommand
        {
            command_type = "stop_entity",
            entity_idx = entityIdx
        });
    }

    void SendDragEntityCommand(int entityIdx, Vector3 moveDelta)
    {
        // Unity -> Genesis
        float[] genesisMove = new float[]
        {
            -moveDelta.x,        
            -moveDelta.z,       // Unity Z -> Genesis Y
            moveDelta.y         // Unity Y -> Genesis Z
        };

        SendCommand(new EntityCommand
        {
            command_type = "drag_entity",
            entity_idx = entityIdx,
            position_delta = genesisMove
        });
    }

    void SendRemoveEntityCommand(int entityIdx)
    {
        SendCommand(new EntityCommand
        {
            command_type = "remove_entity",
            entity_idx = entityIdx
        });
    }

    void SendCommand(EntityCommand cmd)
    {
        if (genesisSync == null)
        {
            if (showDebugLog)
            {
                Debug.LogWarning("[InteractionUI] Sync is null");
            }
            return;
        }

        // Check connection status
        if (!genesisSync.IsConnected())
        {
            if (showDebugLog)
            {
                Debug.LogWarning("[InteractionUI] Sync not connected, cannot send command");
            }
            return;
        }

        NetworkStream stream = genesisSync.GetStream();
        if (stream == null)
        {
            if (showDebugLog)
            {
                Debug.LogWarning("[InteractionUI] NetworkStream is null");
            }
            return;
        }

        try
        {
            string json = JsonUtility.ToJson(cmd);
            byte[] data = Encoding.UTF8.GetBytes(json + "\n");
            
            stream.Write(data, 0, data.Length);
            stream.Flush();
            
            if (showDebugLog)
            {
                Debug.Log($"[InteractionUI] ✓ Command sent: {cmd.command_type}");
            }
        }
        catch (System.IO.IOException e)
        {
            if (showDebugLog)
            {
                Debug.LogWarning($"[InteractionUI] Failed to send command (connection lost): {e.Message}");
            }
        }
        catch (System.Net.Sockets.SocketException e)
        {
            if (showDebugLog)
            {
                Debug.LogWarning($"[InteractionUI] Socket exception: {e.SocketErrorCode}");
            }
        }
        catch (Exception e)
        {
            Debug.LogError($"[InteractionUI] Failed to send command: {e.GetType().Name}: {e.Message}");
        }
    }
    
    /// <summary>
    /// Send action control command (overloaded method for ActionCommand)
    /// </summary>
    void SendCommand(ActionCommand cmd)
    {
        if (genesisSync == null)
        {
            if (showDebugLog)
            {
                Debug.LogWarning("[InteractionUI] Sync is null, cannot send action control command");
            }
            return;
        }

        // Check connection status
        if (!genesisSync.IsConnected())
        {
            if (showDebugLog)
            {
                Debug.LogWarning("[InteractionUI] Sync not connected, cannot send action control command (please ensure Python side is running)");
            }
            return;
        }

        NetworkStream stream = genesisSync.GetStream();
        if (stream == null)
        {
            if (showDebugLog)
            {
                Debug.LogWarning("[InteractionUI] NetworkStream is null, cannot send action control command");
            }
            return;
        }

        try
        {
            string json = JsonUtility.ToJson(cmd);
            byte[] data = Encoding.UTF8.GetBytes(json + "\n");
            
            // Try to write directly, exception will be thrown if socket is closed
            stream.Write(data, 0, data.Length);
            stream.Flush();
            
            if (showDebugLog)
            {
                Debug.Log($"[InteractionUI] ✓ Action control command sent: {cmd.command_type}, enable={cmd.enable}, action_index={cmd.action_index}");
            }
        }
        catch (System.IO.IOException e)
        {
            // Socket closed error, may be because Python side is not running or connection is broken
            // This should not be shown as error because it might be normal (Python side not started)
            if (showDebugLog)
            {
                Debug.LogWarning($"[InteractionUI] Failed to send action control command (connection may not be established, please ensure Python side is running): {e.GetType().Name}");
            }
        }
        catch (System.Net.Sockets.SocketException e)
        {
            // Socket exception
            if (showDebugLog)
            {
                Debug.LogWarning($"[InteractionUI] Socket exception: {e.Message}");
            }
        }
        catch (Exception e)
        {
            // Other exceptions are shown as errors
            Debug.LogError($"[InteractionUI] Failed to send action control command: {e.GetType().Name}: {e.Message}");
        }
    }

    // Entity command data structure
    [System.Serializable]
    public class EntityCommand
    {
        public string command_type;  // "stop_entity", "drag_entity", "remove_entity"
        public int entity_idx;
        public float[] position_delta;  // Position delta (used only for drag_entity)
    }
    
    // Action control command data structure
    [System.Serializable]
    public class ActionCommand
    {
        public string command_type;  // "auto_play", "execute_action", "ik_mode"
        public bool enable;  // For auto_play: true=enable auto play, false=disable auto play
        public int action_index;  // For execute_action: 1, 2, or 3
    }

    /// <summary>
    /// Check if clicking on IK gizmo
    /// </summary>
    bool IsClickingIKGizmo()
    {
        if (!ikModeActive) return false;

        Vector2 mousePos = Mouse.current.position.ReadValue();
        if (!UnisisScreenPick.TryScreenPointToRay(mousePos, out Ray ray))
            return false;
        RaycastHit[] hits = Physics.RaycastAll(ray, Mathf.Infinity);

        foreach (RaycastHit hit in hits)
        {
            GameObject hitObject = hit.collider.gameObject;

            // Check if it's part of any IK gizmo
            foreach (var ikGizmo in ikGizmos)
            {
                if (ikGizmo.gizmo != null && IsPartOfGizmo(hitObject, ikGizmo.gizmo))
                {
                    return true;
                }
            }
        }

        return false;
    }

    /// <summary>
    /// Update positions of all IK gizmos to follow their end-effectors
    /// </summary>
    void UpdateIKGizmoPositions()
    {
        foreach (var ikGizmo in ikGizmos)
        {
            if (ikGizmo.gizmoGameObject != null && ikGizmo.entityIdx >= 0)
            {
                Vector3 targetPosition = Vector3.zero;
                Quaternion targetRotation = Quaternion.identity;
                bool foundTarget = false;

                if (ikDisplayMode == IKDisplayMode.Marker)
                {
                    // Show at IK target marker position (current behavior)
                    GameObject entityGo = FindEntityGameObject(ikGizmo.entityIdx);
                    if (entityGo != null)
                    {
                        targetPosition = entityGo.transform.position;
                        targetRotation = entityGo.transform.rotation;
                        foundTarget = true;
                    }
                }
                else if (ikDisplayMode == IKDisplayMode.EndEffector)
                {
                    // Show at actual robot end-effector position
                    // Assume robot entity index is marker index - 1 (common pattern)
                    int robotEntityIdx = ikGizmo.entityIdx - 1;
                    GameObject linkGo = FindRobotLinkGameObject(robotEntityIdx, ikGizmo.linkName);
                    if (linkGo != null)
                    {
                        targetPosition = linkGo.transform.position;
                        targetRotation = linkGo.transform.rotation;
                        foundTarget = true;
                    }
                }

                if (foundTarget)
                {
                    // Update gizmo position and rotation
                    ikGizmo.gizmoGameObject.transform.position = targetPosition;
                    ikGizmo.gizmoGameObject.transform.rotation = targetRotation;

                    // Make sure gizmo is visible
                    if (!ikGizmo.gizmoGameObject.activeSelf)
                    {
                        ikGizmo.gizmoGameObject.SetActive(true);
                        if (showDebugLog)
                        {
                            Debug.Log($"[InteractionUI] Activated IK gizmo for entity {ikGizmo.entityIdx} in {ikDisplayMode} mode");
                        }
                    }
                }
                else if (ikGizmo.gizmoGameObject.activeSelf)
                {
                    // Hide gizmo if target is not found
                    ikGizmo.gizmoGameObject.SetActive(false);
                    if (showDebugLog)
                    {
                        Debug.LogWarning($"[InteractionUI] Could not find target for IK gizmo {ikGizmo.entityIdx} in {ikDisplayMode} mode");
                    }
                }
            }
        }
    }

    /// <summary>
    /// Find GameObject for a given entity index
    /// </summary>
    GameObject FindEntityGameObject(int entityIdx)
    {
        // Try to find GameObjects that start with "Entity_{entityIdx}"
        GameObject[] allObjects = GameObject.FindObjectsOfType<GameObject>();
        foreach (GameObject go in allObjects)
        {
            if (go.name.StartsWith($"Entity_{entityIdx}_"))
            {
                return go;
            }
        }

        if (showDebugLog)
        {
            Debug.LogWarning($"[InteractionUI] Could not find GameObject for entity {entityIdx}");
        }

        return null;
    }

    /// <summary>
    /// Find a specific link GameObject in a robot entity
    /// </summary>
    GameObject FindRobotLinkGameObject(int robotEntityIdx, string linkName)
    {
        // Find the robot entity GameObject first
        GameObject robotGo = FindEntityGameObject(robotEntityIdx);
        if (robotGo == null)
        {
            return null;
        }

        // Look for child GameObjects that represent links
        // Links are usually named with the link name
        Transform[] children = robotGo.GetComponentsInChildren<Transform>();
        foreach (Transform child in children)
        {
            // Skip the root transform
            if (child == robotGo.transform) continue;

            // Check if this child represents the link we want
            // Link names in Unity might be formatted differently
            if (child.name.Contains(linkName) || linkName.Contains(child.name))
            {
                return child.gameObject;
            }
        }

        // Try to find by exact name match
        Transform linkTransform = robotGo.transform.Find(linkName);
        if (linkTransform != null)
        {
            return linkTransform.gameObject;
        }

        // Try common naming patterns
        string[] possibleNames = {
            $"{linkName}_link",
            $"{linkName}Link",
            linkName
        };

        foreach (string name in possibleNames)
        {
            linkTransform = robotGo.transform.Find(name);
            if (linkTransform != null)
            {
                return linkTransform.gameObject;
            }
        }

        if (showDebugLog)
        {
            Debug.LogWarning($"[InteractionUI] Could not find link '{linkName}' in robot entity {robotEntityIdx}");
            // Debug: list all child names
            string childNames = "";
            foreach (Transform child in children)
            {
                if (child != robotGo.transform)
                {
                    childNames += child.name + ", ";
                }
            }
            Debug.Log($"[InteractionUI] Available links in robot {robotEntityIdx}: {childNames}");
        }

        return null;
    }

    /// <summary>
    /// Create IK gizmos for end-effectors
    /// </summary>
    public void CreateIKGizmos(IKGizmoInfo[] endEffectors)
    {
        // Clear existing IK gizmos
        ClearIKGizmos();

        foreach (var eeInfo in endEffectors)
        {
            IKGizmo ikGizmo = new IKGizmo(eeInfo.entity_idx, eeInfo.link_name, eeInfo.color);

            // Create gizmo GameObject
            GameObject gizmoGo = new GameObject($"IKGizmo_{eeInfo.entity_idx}_{eeInfo.link_name}");
            ikGizmo.gizmoGameObject = gizmoGo;

            // Add TransformGizmo component
            TransformGizmo gizmo = gizmoGo.AddComponent<TransformGizmo>();
            ikGizmo.gizmo = gizmo;

            // Configure gizmo appearance
            gizmo.axisLength = 0.1f;  // Smaller for end-effector
            gizmo.axisThickness = 0.005f;
            gizmo.arrowHeadSize = 0.01f;
            gizmo.arrowHeadLength = 0.015f;

            // Set colors based on end-effector
            SetGizmoColors(gizmo, eeInfo.color);

            // Initially hide the gizmo until positioned
            gizmoGo.SetActive(false);

            ikGizmos.Add(ikGizmo);

            if (showDebugLog)
            {
                Debug.Log($"[InteractionUI] Created IK gizmo for entity {eeInfo.entity_idx}, link {eeInfo.link_name}, color {eeInfo.color}");
            }
        }
    }

    /// <summary>
    /// Clear all IK gizmos
    /// </summary>
    public void ClearIKGizmos()
    {
        foreach (var ikGizmo in ikGizmos)
        {
            if (ikGizmo.gizmoGameObject != null)
            {
                Destroy(ikGizmo.gizmoGameObject);
            }
        }
        ikGizmos.Clear();

        if (showDebugLog)
        {
            Debug.Log("[InteractionUI] Cleared all IK gizmos");
        }
    }

    /// <summary>
    /// Test method to manually create IK gizmos (for debugging)
    /// Call this from Unity Editor or via code
    /// </summary>
    [ContextMenu("Test Create IK Gizmos (Marker Mode)")]
    public void TestCreateIKGizmos()
    {
        ikDisplayMode = IKDisplayMode.Marker;

        // Create test end-effector info for Franka robot
        IKGizmoInfo[] testEndEffectors = new IKGizmoInfo[]
        {
            new IKGizmoInfo
            {
                entity_idx = 2,  // Franka marker entity index (usually robot + 1)
                link_name = "hand",
                color = "green"
            }
        };

        CreateIKGizmos(testEndEffectors);
        ikModeActive = true;

        Debug.Log($"[InteractionUI] Test IK gizmos created in {ikDisplayMode} mode!");
    }

    /// <summary>
    /// Test method to create IK gizmos at end-effector position
    /// </summary>
    [ContextMenu("Test Create IK Gizmos (EndEffector Mode)")]
    public void TestCreateIKGizmosAtEndEffector()
    {
        ikDisplayMode = IKDisplayMode.EndEffector;

        // Create test end-effector info for Franka robot
        IKGizmoInfo[] testEndEffectors = new IKGizmoInfo[]
        {
            new IKGizmoInfo
            {
                entity_idx = 2,  // Franka marker entity index (for reference)
                link_name = "hand",  // Link name in the robot
                color = "blue"
            }
        };

        CreateIKGizmos(testEndEffectors);
        ikModeActive = true;

        Debug.Log($"[InteractionUI] Test IK gizmos created in {ikDisplayMode} mode!");
    }

    /// <summary>
    /// Set gizmo colors based on color name
    /// </summary>
    void SetGizmoColors(TransformGizmo gizmo, string colorName)
    {
        Color xColor, yColor, zColor;

        switch (colorName.ToLower())
        {
            case "red":
                xColor = Color.red;
                yColor = Color.red;
                zColor = Color.red;
                break;
            case "green":
                xColor = Color.green;
                yColor = Color.green;
                zColor = Color.green;
                break;
            case "blue":
                xColor = Color.blue;
                yColor = Color.blue;
                zColor = Color.blue;
                break;
            case "orange":
                xColor = new Color(1f, 0.5f, 0f);
                yColor = new Color(1f, 0.5f, 0f);
                zColor = new Color(1f, 0.5f, 0f);
                break;
            case "purple":
                xColor = new Color(0.5f, 0f, 0.5f);
                yColor = new Color(0.5f, 0f, 0.5f);
                zColor = new Color(0.5f, 0f, 0.5f);
                break;
            case "yellow":
                xColor = Color.yellow;
                yColor = Color.yellow;
                zColor = Color.yellow;
                break;
            default:
                xColor = Color.white;
                yColor = Color.white;
                zColor = Color.white;
                break;
        }

        gizmo.xAxisColor = xColor;
        gizmo.yAxisColor = yColor;
        gizmo.zAxisColor = zColor;
    }

    // IK Gizmos command data structure
    [System.Serializable]
    public class IKGizmosCommand
    {
        public string command_type;  // "ik_gizmos"
        public bool enable;
        public IKGizmoInfo[] end_effectors;
    }

    // IK Gizmo info
    [System.Serializable]
    public class IKGizmoInfo
    {
        public int entity_idx;
        public string link_name;
        public string color;
    }

    // IK Gizmo class
    [System.Serializable]
    public class IKGizmo
    {
        public int entityIdx;
        public string linkName;
        public string color;
        public TransformGizmo gizmo;
        public GameObject gizmoGameObject;

        public IKGizmo(int entityIdx, string linkName, string color)
        {
            this.entityIdx = entityIdx;
            this.linkName = linkName;
            this.color = color;
        }
    }
}

