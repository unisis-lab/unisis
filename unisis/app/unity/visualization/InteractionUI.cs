using System;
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

    [Header("Debug")]
    public bool showDebugLog = true;

    private int draggingEntityIdx = -1;  // Index of currently dragging entity
    private Vector2 lastMousePosition;

    void Start()
    {
        // If Sync is not specified, try to find it
        if (genesisSync == null)
        {
            genesisSync = FindObjectOfType<Sync>();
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
        }
        
        // Handle drag object mode
        if (currentMode == InteractionMode.DragObject)
        {
            if (Mouse.current.leftButton.wasPressedThisFrame)
            {
                StartDrag();
            }
            else if (Mouse.current.leftButton.isPressed && draggingEntityIdx >= 0)
            {
                UpdateDrag();
            }
            else if (Mouse.current.leftButton.wasReleasedThisFrame)
            {
                EndDrag();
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
        Ray ray = Camera.main.ScreenPointToRay(mousePos);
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

    void StartDrag()
    {
        Vector2 mousePos = Mouse.current.position.ReadValue();
        Ray ray = Camera.main.ScreenPointToRay(mousePos);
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
        }
    }

    void UpdateDrag()
    {
        if (draggingEntityIdx < 0) return;

        Camera mainCamera = Camera.main;
        if (mainCamera == null) return;

        Vector2 mousePos = Mouse.current.position.ReadValue();
        Ray ray = mainCamera.ScreenPointToRay(mousePos);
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
    }

    void HandleRemoveClick()
    {
        Vector2 mousePos = Mouse.current.position.ReadValue();
        Ray ray = Camera.main.ScreenPointToRay(mousePos);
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
            moveDelta.x,        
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
        public string command_type;  // "auto_play", "execute_action"
        public bool enable;  // For auto_play: true=enable auto play, false=disable auto play
        public int action_index;  // For execute_action: 1, 2, or 3
    }
}

