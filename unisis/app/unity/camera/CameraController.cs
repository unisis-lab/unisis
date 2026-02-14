using UnityEngine;
using UnityEngine.InputSystem;

/// <summary>
/// Camera Controller - Supports WASD movement and right mouse button rotation
/// </summary>
[RequireComponent(typeof(Camera))]
public class CameraController : MonoBehaviour
{
    [Header("Movement Settings")]
    [Tooltip("Movement Speed")]
    public float moveSpeed = 10.0f;
    
    [Tooltip("Fast Movement Speed (when holding Shift)")]
    public float fastMoveSpeed = 20.0f;

    [Header("Rotation Settings")]
    [Tooltip("Mouse Rotation Sensitivity")]
    public float mouseSensitivity = 2.0f;
    
    [Tooltip("Minimum Pitch Angle (downward looking limit)")]
    public float minPitch = -89.0f;
    
    [Tooltip("Maximum Pitch Angle (upward looking limit)")]
    public float maxPitch = 89.0f;

    [Header("Mouse Control (more stable mode)")]
    [Tooltip("Cursor mode when rotating while holding right button. Confined is more stable (no first-frame delta jump caused by locking), and will automatically recenter when approaching edges to support infinite rotation.")]
    public CursorLockMode cursorModeWhileRotating = CursorLockMode.Confined;

    [Tooltip("How many pixels from screen edge to automatically recenter (for infinite rotation support). Recommended 6~20.")]
    public float recenterEdgeThresholdPx = 12f;

    private float currentPitch = 0.0f;  // Current pitch angle
    private float currentYaw = 0.0f;    // Current yaw angle

    private bool isRotating = false;
    private Vector2 lastMousePosition;
    private int skipLookFrames = 0;

    void Start()
    {
        Cursor.visible = true;
        // Initialize rotation angles from current transform
        Vector3 euler = transform.eulerAngles;
        currentPitch = euler.x > 180 ? euler.x - 360 : euler.x; // Convert to -180 to 180 range
        currentYaw = euler.y;
    }

    void Update()
    {
        // Check if mesh is selected - if so, disable rotation completely
        JointVisualizer jointVisualizer = FindObjectOfType<JointVisualizer>();
        bool meshSelected = jointVisualizer != null && jointVisualizer.IsMeshSelected();

        if (meshSelected)
        {
            // Force exit rotation mode if mesh is selected
            if (isRotating)
            {
                isRotating = false;
                Cursor.lockState = CursorLockMode.None;
                Cursor.visible = true;
                skipLookFrames = 0;
            }
            // Only allow movement, no rotation
            HandleMovement();
            return;
        }

        HandleMovement();
        HandleRotation();
    }

    /// <summary>
    /// Handle camera movement
    /// </summary>
    void HandleMovement()
    {
        // Check if keyboard is available
        if (Keyboard.current == null)
            return;

        // Determine movement speed (use fast movement when holding Shift)
        float speed = Keyboard.current.leftShiftKey.isPressed ? fastMoveSpeed : moveSpeed;
        float deltaTime = Time.deltaTime;

        // Calculate movement direction (based on camera's local coordinate system)
        Vector3 moveDirection = Vector3.zero;

        // W - Move forward
        if (Keyboard.current.wKey.isPressed)
            moveDirection += transform.forward;

        // S - Move backward
        if (Keyboard.current.sKey.isPressed)
            moveDirection -= transform.forward;

        // A - Move left
        if (Keyboard.current.aKey.isPressed)
            moveDirection -= transform.right;

        // D - Move right
        if (Keyboard.current.dKey.isPressed)
            moveDirection += transform.right;

        // Apply movement
        if (moveDirection.magnitude > 0.1f)
        {
            moveDirection.Normalize();
            transform.position += moveDirection * speed * deltaTime;
        }
    }

    /// <summary>
    /// Handle camera rotation
    /// </summary>
    void HandleRotation()
    {
        // Check if mouse is available
        if (Mouse.current == null)
            return;

        bool pressed = Mouse.current.rightButton.isPressed;

        // Enter rotation mode: record current position as starting point (no 'locking-caused delta' reading)
        if (pressed && !isRotating)
        {
            isRotating = true;
            Cursor.lockState = cursorModeWhileRotating;
            Cursor.visible = true; // Always keep cursor visible
            lastMousePosition = Mouse.current.position.ReadValue();
            skipLookFrames = 1; // Safety: avoid any abnormal input generated at the moment of pressing
            return;
        }

        // Exit rotation mode
        if (!pressed && isRotating)
        {
            isRotating = false;
            Cursor.lockState = CursorLockMode.None;
            Cursor.visible = true;
            skipLookFrames = 0;
            return;
        }

        if (!isRotating)
            return;

        // Use position difference for view rotation (more stable than reading delta after Locked)
        Vector2 currentPos = Mouse.current.position.ReadValue();

        if (skipLookFrames > 0)
        {
            lastMousePosition = currentPos;
            skipLookFrames--;
            return;
        }

        Vector2 delta = currentPos - lastMousePosition;
        lastMousePosition = currentPos;

        float mouseX = delta.x * mouseSensitivity;
        float mouseY = delta.y * mouseSensitivity;

        // Apply rotations: update angle accumulators
        currentYaw += mouseX;
        currentPitch -= mouseY;
        currentPitch = Mathf.Clamp(currentPitch, minPitch, maxPitch);

        // Apply rotation using world rotation (FPS-style: rotate around camera's own position)
        // Using rotation (not localRotation) ensures camera rotates around its own position
        // regardless of parent transform hierarchy
        transform.rotation = Quaternion.Euler(currentPitch, currentYaw, 0);

        // Recenter when approaching edge: prevent inability to continue rotating after hitting edge in Confined mode
        // Warp brings a position jump, so skip one frame after recentering and reset lastMousePosition.
        float t = Mathf.Max(0f, recenterEdgeThresholdPx);
        if (t > 0f)
        {
            bool nearLeft = currentPos.x <= t;
            bool nearRight = currentPos.x >= (Screen.width - t);
            bool nearBottom = currentPos.y <= t;
            bool nearTop = currentPos.y >= (Screen.height - t);

            if (nearLeft || nearRight || nearBottom || nearTop)
            {
                Vector2 center = new Vector2(Screen.width * 0.5f, Screen.height * 0.5f);
                Mouse.current.WarpCursorPosition(center);
                lastMousePosition = center;
                skipLookFrames = 1;
            }
        }
    }

    private void OnDisable()
    {
        // Prevent cursor from being locked when script is disabled/scene changes
        if (Cursor.lockState != CursorLockMode.None)
            Cursor.lockState = CursorLockMode.None;
        Cursor.visible = true;
        isRotating = false;
        skipLookFrames = 0;
    }
}

