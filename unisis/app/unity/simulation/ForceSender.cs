using System;
using System.Net.Sockets;
using System.Text;
using UnityEngine;
using UnityEngine.InputSystem;

/// <summary>
/// Force sender script - Detect mouse clicks and send force commands to Genesis
/// </summary>
public class ForceSender : MonoBehaviour
{
    [Header("Connection Settings")]
    public string host = "127.0.0.1";
    public int port = 8888;  // Use the same port as Sync (bidirectional communication)
    public bool autoConnect = true;

    [Header("Force Settings")]
    public float forceMagnitude = 500.0f;  // Force magnitude
    public LayerMask hitLayer = -1;  // Clickable layers

    [Header("Debug")]
    public bool showDebugLog = true;

    // Reference Sync to reuse the same connection
    private Sync genesisSync;
    // Reference InteractionUI to get current mode
    private InteractionUI interactionUI;

    void Start()
    {
        // Get Sync component (needs to be on the same GameObject or found via Find)
        genesisSync = FindObjectOfType<Sync>();
        if (genesisSync == null)
        {
            Debug.LogWarning("[ForceSender] Sync component not found, cannot send force commands");
        }
        
        // Get InteractionUI component
        interactionUI = FindObjectOfType<InteractionUI>();

        // No need for separate connection, use Sync's connection
    }

    void Update()
    {
        // Only handle clicks in 'Apply Force' mode
        if (interactionUI == null || interactionUI.currentMode == InteractionUI.InteractionMode.ApplyForce)
        {
            // Detect left mouse button click
            if (Mouse.current.leftButton.wasPressedThisFrame)
            {
                HandleMouseClick();
            }
        }
    }

    void HandleMouseClick()
    {
        // Cast ray from camera
        Camera mainCamera = Camera.main;
        if (mainCamera == null)
        {
            mainCamera = FindObjectOfType<Camera>();
        }

        if (mainCamera == null)
        {
            if (showDebugLog)
            {
                Debug.LogWarning("[ForceSender] Camera not found");
            }
            return;
        }

        Vector2 mousePos = Mouse.current.position.ReadValue();
        Ray ray = mainCamera.ScreenPointToRay(mousePos);
        RaycastHit hit;

        // Detect raycast hit
        if (Physics.Raycast(ray, out hit, Mathf.Infinity, hitLayer))
        {
            GameObject hitObject = hit.collider.gameObject;
            
            // Check if it's a plane, if so don't send force command (planes cannot be pushed)
            if (genesisSync != null && genesisSync.IsPlaneEntity(hitObject))
            {
                if (showDebugLog)
                {
                    Debug.Log($"[ForceSender] Clicked object is a plane, not sending force command: {hitObject.name}");
                }
                return;
            }
            
            // Find corresponding entity ID (via GameObject name or parent object)
            int entityIdx = FindEntityIndex(hitObject);
            
            if (entityIdx >= 0)
            {
                // Calculate force direction: from camera position to hit point
                Vector3 cameraPos = mainCamera.transform.position;
                Vector3 hitPoint = hit.point;
                // Force direction: from camera to hit point (normalized)
                Vector3 forceDirection = (hitPoint - cameraPos).normalized;

                if (showDebugLog)
                {
                    Debug.Log($"[ForceSender] Camera position: {cameraPos}, hit point: {hitPoint}, force direction: {forceDirection}");
                }

                // Send force command
                SendForceCommand(entityIdx, forceDirection, forceMagnitude);

                if (showDebugLog)
                {
                    Debug.Log($"[ForceSender] Clicked entity {entityIdx}, force direction: {forceDirection}, magnitude: {forceMagnitude}");
                }
            }
            else
            {
                if (showDebugLog)
                {
                    Debug.LogWarning($"[ForceSender] Cannot find entity ID for clicked object: {hitObject.name}");
                }
            }
        }
    }

    int FindEntityIndex(GameObject go)
    {
        // Method 1: Find via Sync's entity mapping
        if (genesisSync != null)
        {
            // Sync's entityMap is private, we need to parse via GameObject name
            // GameObject name format: "Entity_{idx}_{name}"
            string name = go.name;
            if (name.StartsWith("Entity_"))
            {
                string[] parts = name.Split('_');
                if (parts.Length >= 2 && int.TryParse(parts[1], out int idx))
                {
                    return idx;
                }
            }

            // If it's a child object (shape object), find parent object
            Transform parent = go.transform.parent;
            if (parent != null)
            {
                return FindEntityIndex(parent.gameObject);
            }
        }

        return -1;
    }

    void SendForceCommand(int entityIdx, Vector3 forceDirection, float magnitude)
    {
        // Use Sync's connection
        if (genesisSync == null || !genesisSync.IsConnected())
        {
            if (showDebugLog)
            {
                Debug.LogWarning("[ForceSender] Sync not connected, cannot send force command");
            }
            return;
        }

        NetworkStream stream = genesisSync.GetStream();
        if (stream == null)
        {
            if (showDebugLog)
            {
                Debug.LogWarning("[ForceSender] Cannot get network stream");
            }
            return;
        }

        try
        {
            // Build force command JSON
            // Coordinate system conversion (refer to conversion logic in Sync.cs):
            // Unity: X-right, Y-up, Z-forward
            // Genesis: X-right, Y-forward, Z-up
            // Position conversion: Unity(x, y, z) = Genesis(x, z, -y)
            // Force direction conversion (consistent with position conversion): Genesis(x, y, z) = Unity(x, y, -z)
            // Note: Unity's Z(forward) corresponds to Genesis's Y(forward), but in opposite direction
            // Unity's Y(up) corresponds to Genesis's Z(up)
            
            // Create force command object
            // forceDirection is the direction from camera to hit point (Unity coordinate system)
            ForceCommand cmd = new ForceCommand
            {
                entity_idx = entityIdx,
                force = new float[]
                {
                    forceDirection.x,    // X unchanged (right)
                    -forceDirection.z,  // Unity Z(forward) -> Genesis Y(forward), but in opposite direction
                    forceDirection.y     // Unity Y(up) -> Genesis Z(up)
                },
                magnitude = magnitude  // The magnitude of force, will be applied by Genesis side
            };

            // Serialize to JSON
            string json = JsonUtility.ToJson(cmd);
            byte[] data = Encoding.UTF8.GetBytes(json + "\n");

            // Send data (using Sync's stream)
            stream.Write(data, 0, data.Length);
            stream.Flush();

            if (showDebugLog)
            {
                Debug.Log($"[ForceSender] Force command sent: {json}");
            }
        }
        catch (Exception e)
        {
            Debug.LogError($"[ForceSender] Failed to send force command: {e.Message}");
        }
    }

    // No longer need separate connection method, use Sync's connection

    // Force command data structure (must be marked as Serializable to use JsonUtility)
    [System.Serializable]
    public class ForceCommand
    {
        public int entity_idx;
        public float[] force;  // [x, y, z] force direction (converted to Genesis coordinate system)
        public float magnitude;  // Force magnitude
    }
}
