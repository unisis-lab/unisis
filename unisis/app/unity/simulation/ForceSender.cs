using System;
using System.Net.Sockets;
using System.Text;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.InputSystem;

/// <summary>
/// Detect mouse clicks in ApplyForce secondary mode and send force commands to Genesis.
/// </summary>
public class ForceSender : MonoBehaviour
{
    [Header("Connection Settings")]
    public string host = "127.0.0.1";
    public int port = 8888;
    public bool autoConnect = true;

    [Header("Force Settings")]
    [Tooltip("Impulse strength in newtons. Keep low for LIBERO tabletop objects or Genesis NaNs.")]
    public float forceMagnitude = 40f;
    [Tooltip("Hard cap sent to the backend (also clamped server-side).")]
    public float maxForceMagnitude = 120f;
    public LayerMask hitLayer = -1;
    [Tooltip("Minimum seconds between force commands.")]
    public float minIntervalSeconds = 0.35f;

    [Header("Debug")]
    public bool showDebugLog = true;

    [SerializeField] private Sync genesisSync;
    private InteractionUI interactionUI;
    float _lastSendTime = -999f;

    void Start()
    {
        if (genesisSync == null)
            genesisSync = GetComponentInParent<Sync>();
        if (genesisSync == null)
            genesisSync = FindObjectOfType<Sync>();
        ResolveInteractionUI();
    }

    public void BindSync(Sync sync)
    {
        genesisSync = sync;
        ResolveInteractionUI();
    }

    void ResolveInteractionUI()
    {
        if (genesisSync != null)
        {
            interactionUI = genesisSync.GetComponent<InteractionUI>();
            if (interactionUI == null)
                interactionUI = genesisSync.GetComponentInChildren<InteractionUI>(true);
        }
        if (interactionUI == null)
            interactionUI = GetComponentInParent<InteractionUI>();
        if (interactionUI == null)
            interactionUI = FindObjectOfType<InteractionUI>();
    }

    void Update()
    {
        if (Mouse.current == null || !Mouse.current.leftButton.wasPressedThisFrame)
            return;

        if (interactionUI == null)
            ResolveInteractionUI();

        // Fail closed: never push force unless secondary mode is ApplyForce.
        if (interactionUI == null || interactionUI.currentMode != InteractionUI.InteractionMode.ApplyForce)
            return;

        if (EventSystem.current != null && EventSystem.current.IsPointerOverGameObject())
            return;

        if (Time.unscaledTime - _lastSendTime < minIntervalSeconds)
            return;

        HandleMouseClick();
    }

    void HandleMouseClick()
    {
        Camera mainCamera = Camera.main;
        if (mainCamera == null)
            mainCamera = FindObjectOfType<Camera>();
        if (mainCamera == null)
        {
            if (showDebugLog)
                Debug.LogWarning("[ForceSender] Camera not found");
            return;
        }

        Vector2 mousePos = Mouse.current.position.ReadValue();
        Ray ray = mainCamera.ScreenPointToRay(mousePos);
        if (!Physics.Raycast(ray, out RaycastHit hit, Mathf.Infinity, hitLayer))
            return;

        GameObject hitObject = hit.collider.gameObject;
        if (genesisSync != null && genesisSync.IsPlaneEntity(hitObject))
        {
            if (showDebugLog)
                Debug.Log($"[ForceSender] Clicked plane, skip: {hitObject.name}");
            return;
        }

        int entityIdx = FindEntityIndex(hitObject);
        if (entityIdx < 0)
        {
            if (showDebugLog)
                Debug.LogWarning($"[ForceSender] No entity for: {hitObject.name}");
            return;
        }

        Vector3 forceDirection = (hit.point - mainCamera.transform.position).normalized;
        float mag = Mathf.Clamp(forceMagnitude, 0f, maxForceMagnitude);
        SendForceCommand(entityIdx, forceDirection, mag);
        _lastSendTime = Time.unscaledTime;

        if (showDebugLog)
            Debug.Log($"[ForceSender] entity {entityIdx} mag={mag:0.#}N dir={forceDirection}");
    }

    int FindEntityIndex(GameObject go)
    {
        if (go == null)
            return -1;

        string name = go.name;
        if (name.StartsWith("Entity_"))
        {
            string[] parts = name.Split('_');
            if (parts.Length >= 2 && int.TryParse(parts[1], out int idx))
                return idx;
        }

        Transform parent = go.transform.parent;
        return parent != null ? FindEntityIndex(parent.gameObject) : -1;
    }

    void SendForceCommand(int entityIdx, Vector3 forceDirection, float magnitude)
    {
        if (genesisSync == null || !genesisSync.IsConnected())
        {
            if (showDebugLog)
                Debug.LogWarning("[ForceSender] Sync not connected");
            return;
        }

        NetworkStream stream = genesisSync.GetStream();
        if (stream == null)
            return;

        try
        {
            // Unity: X right, Y up, Z forward → Genesis: X right, Y forward, Z up.
            ForceCommand cmd = new ForceCommand
            {
                entity_idx = entityIdx,
                force = new float[]
                {
                    -forceDirection.x,
                    -forceDirection.z,
                    forceDirection.y
                },
                magnitude = magnitude
            };

            string json = JsonUtility.ToJson(cmd);
            byte[] data = Encoding.UTF8.GetBytes(json + "\n");
            stream.Write(data, 0, data.Length);
            stream.Flush();
        }
        catch (Exception e)
        {
            Debug.LogError($"[ForceSender] Failed to send force: {e.Message}");
        }
    }

    [Serializable]
    public class ForceCommand
    {
        public int entity_idx;
        public float[] force;
        public float magnitude;
    }
}
