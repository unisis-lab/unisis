using UnityEngine;
using UnityEngine.InputSystem;

/// <summary>
/// Camera Controller - WASD moves in camera space; arrow keys pan on world XZ (Y fixed); right mouse rotates.
/// Receives input events from ElectronEventManager.
/// </summary>
[RequireComponent(typeof(Camera))]
public class CameraController : MonoBehaviour
{
    private Camera _cam;
    /// <summary>Right-drag look started with pointer inside this camera's pixelRect (Electron path).</summary>
    private bool electronLookActive;

    [Header("Movement Settings")]
    [Tooltip("Movement Speed")]
    public float moveSpeed = 1.67f;
    
    [Tooltip("Fast Movement Speed (when holding Shift)")]
    public float fastMoveSpeed = 3.33f;

    [Header("Rotation Settings")]
    [Tooltip("Mouse Rotation Sensitivity")]
    public float mouseSensitivity = 2.0f;
    
    [Tooltip("Minimum Pitch Angle (downward looking limit)")]
    public float minPitch = -89.0f;
    
    [Tooltip("Maximum Pitch Angle (upward looking limit)")]
    public float maxPitch = 89.0f;

    [Header("External fly-to")]
    [Tooltip("When true, manual look/move is paused (e.g. UnisisObservationCameraFly is animating).")]
    public bool suppressManualControl;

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

    // Mouse rotation delta from Electron input
    private Vector2 electronMouseDelta = Vector2.zero;

    void Awake()
    {
        _cam = GetComponent<Camera>();
    }

    Vector2 GetPointerScreen()
    {
        if (Mouse.current != null)
            return Mouse.current.position.ReadValue();
        return ElectronEventManager.LastMousePosition;
    }

    bool PointerInsideOurView(Vector2 screenPixels)
    {
        if (_cam == null || !_cam.enabled || !_cam.gameObject.activeInHierarchy)
            return false;
        return _cam.pixelRect.Contains(screenPixels);
    }

    void Start()
    {
        Cursor.visible = true;
        // Initialize rotation angles from current transform
        Vector3 euler = transform.eulerAngles;
        currentPitch = euler.x > 180 ? euler.x - 360 : euler.x; // Convert to -180 to 180 range
        currentYaw = euler.y;

        // Subscribe to Electron input events
        ElectronEventManager.OnRightMouseDown += HandleRightMouseDown;
        ElectronEventManager.OnRightMouseUp += HandleRightMouseUp;
        ElectronEventManager.OnMouseMove += HandleMouseMove;
    }

    void OnDestroy()
    {
        // Unsubscribe from events
        ElectronEventManager.OnRightMouseDown -= HandleRightMouseDown;
        ElectronEventManager.OnRightMouseUp -= HandleRightMouseUp;
        ElectronEventManager.OnMouseMove -= HandleMouseMove;
    }

    void Update()
    {
        if (suppressManualControl)
            return;

        // Scope JointVisualizer to this camera hierarchy (multi-Unisis / multi-view).
        JointVisualizer jointVisualizer = transform.root.GetComponentInChildren<JointVisualizer>(true);
        bool meshSelected = jointVisualizer != null && jointVisualizer.IsMeshSelected();

        if (meshSelected)
        {
            // Force exit rotation mode if mesh is selected
            if (isRotating)
            {
                isRotating = false;
                electronLookActive = false;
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

    bool IsKeyPressed(string electronKey, Key unityKey)
    {
        if (ElectronEventManager.Instance != null && ElectronEventManager.Instance.IsKeyPressed(electronKey))
            return true;
        if (Keyboard.current != null)
        {
            UnityEngine.InputSystem.Controls.KeyControl control = Keyboard.current[unityKey];
            if (control != null && control.isPressed)
                return true;
        }
        return false;
    }

    bool IsShiftPressed()
    {
        return (ElectronEventManager.Instance != null &&
                (ElectronEventManager.Instance.IsKeyPressed("ShiftLeft") ||
                 ElectronEventManager.Instance.IsKeyPressed("ShiftRight"))) ||
               (Keyboard.current != null && Keyboard.current.leftShiftKey.isPressed);
    }

    static Vector3 HorizontalOnXZ(Vector3 worldDirection, float yawDegrees)
    {
        Vector3 flat = worldDirection;
        flat.y = 0f;
        if (flat.sqrMagnitude > 1e-6f)
            return flat.normalized;
        return Quaternion.Euler(0f, yawDegrees, 0f) * Vector3.forward;
    }

    static Vector3 HorizontalRightOnXZ(Vector3 worldRight, float yawDegrees)
    {
        Vector3 flat = worldRight;
        flat.y = 0f;
        if (flat.sqrMagnitude > 1e-6f)
            return flat.normalized;
        return Quaternion.Euler(0f, yawDegrees, 0f) * Vector3.right;
    }

    /// <summary>
    /// Handle camera movement
    /// </summary>
    void HandleMovement()
    {
        if (!PointerInsideOurView(GetPointerScreen()))
            return;

        // Do not pan while editing text fields (arrow keys move the caret).
        if (UnityEngine.EventSystems.EventSystem.current != null)
        {
            GameObject sel = UnityEngine.EventSystems.EventSystem.current.currentSelectedGameObject;
            if (sel != null &&
                (sel.GetComponent<UnityEngine.UI.InputField>() != null ||
                 sel.GetComponentInParent<UnityEngine.UI.InputField>() != null))
                return;
        }

        // Check if keyboard is available
        if (Keyboard.current == null && ElectronEventManager.Instance == null)
            return;

        // Determine movement speed (use fast movement when holding Shift)
        bool shiftPressed = IsShiftPressed();
        float speed = shiftPressed ? fastMoveSpeed : moveSpeed;
        float deltaTime = Time.deltaTime;

        // WASD: full camera-local movement (can change height when pitched).
        Vector3 moveDirection = Vector3.zero;

        if (IsKeyPressed("KeyW", Key.W))
            moveDirection += transform.forward;

        if (IsKeyPressed("KeyS", Key.S))
            moveDirection -= transform.forward;

        if (IsKeyPressed("KeyA", Key.A))
            moveDirection -= transform.right;

        if (IsKeyPressed("KeyD", Key.D))
            moveDirection += transform.right;

        if (moveDirection.sqrMagnitude > 0.01f)
        {
            moveDirection.Normalize();
            transform.position += moveDirection * speed * deltaTime;
        }

        // Arrow keys: pan on world XZ only; keep current Y; do not change rotation.
        Vector3 flatForward = HorizontalOnXZ(transform.forward, currentYaw);
        Vector3 flatRight = HorizontalRightOnXZ(transform.right, currentYaw);
        Vector3 horizontalMove = Vector3.zero;

        if (IsKeyPressed("ArrowUp", Key.UpArrow))
            horizontalMove += flatForward;
        if (IsKeyPressed("ArrowDown", Key.DownArrow))
            horizontalMove -= flatForward;
        // Left/right reserved for UnisisAirMouseNav (region / Z–B workstation cycling).
        if (UnisisAirMouseNav.Instance == null)
        {
            if (IsKeyPressed("ArrowLeft", Key.LeftArrow))
                horizontalMove -= flatRight;
            if (IsKeyPressed("ArrowRight", Key.RightArrow))
                horizontalMove += flatRight;
        }

        if (horizontalMove.sqrMagnitude > 0.01f)
        {
            horizontalMove.Normalize();
            float lockedY = transform.position.y;
            transform.position += horizontalMove * speed * deltaTime;
            Vector3 pos = transform.position;
            pos.y = lockedY;
            transform.position = pos;
        }
    }

    /// <summary>
    /// Handle camera rotation
    /// </summary>
    void HandleRotation()
    {
        // Check for right mouse button (from Electron or Unity Input System)
        bool electronRightPressed = ElectronEventManager.Instance != null && 
                                    ElectronEventManager.Instance.IsRightMouseButtonDown();
        bool unityRightPressed = Mouse.current != null && Mouse.current.rightButton.isPressed;
        // Do not gate on UnisisAirMouseNav — short click focus is press+release; hold+drag must look.
        bool pressed = electronRightPressed || unityRightPressed;

        // Enter rotation mode only for this viewport (avoids all cameras moving together in multi-view).
        if (pressed && !isRotating)
        {
            Vector2 ptr = GetPointerScreen();
            bool unityStart = unityRightPressed && !electronRightPressed && PointerInsideOurView(ptr);
            bool electronStart = electronRightPressed && electronLookActive;
            if (!unityStart && !electronStart)
                return;

            isRotating = true;
            // CRITICAL: NEVER set Cursor.lockState when using Electron input - it will interfere with Electron window mouse position
            // Only set Cursor.lockState if NOT using Electron input
            if (unityStart && Mouse.current != null)
            {
                Cursor.lockState = cursorModeWhileRotating;
                lastMousePosition = Mouse.current.position.ReadValue();
            }
            Cursor.visible = true; // Always keep cursor visible
            skipLookFrames = 1; // Safety: avoid any abnormal input generated at the moment of pressing
            return;
        }

        // Exit rotation mode
        if (!pressed && isRotating)
        {
            isRotating = false;
            electronLookActive = false;
            // CRITICAL: Only reset Cursor.lockState if NOT using Electron input
            if (!electronRightPressed && Mouse.current != null)
            {
                Cursor.lockState = CursorLockMode.None;
            }
            Cursor.visible = true;
            skipLookFrames = 0;
            electronMouseDelta = Vector2.zero; // Reset delta
            return;
        }

        if (!isRotating)
        {
            electronMouseDelta = Vector2.zero; // Discard any leftover delta to avoid one-frame drift
            return;
        }

        // Handle Electron input rotation (only this view: electronLookActive + delta gated in HandleMouseMove)
        if (electronRightPressed && electronLookActive && electronMouseDelta != Vector2.zero)
        {
            Vector2 delta = electronMouseDelta;
            electronMouseDelta = Vector2.zero; // Reset after use

            // Apply rotations: update angle accumulators
            float electronMouseX = delta.x * mouseSensitivity;
            float electronMouseY = delta.y * mouseSensitivity;

            currentYaw += electronMouseX;
            // Electron delta Y direction is opposite to Unity's native mouse look in current pipeline.
            // Use opposite sign here so dragging up/down matches Unity standalone behavior.
            currentPitch += electronMouseY;
            currentPitch = Mathf.Clamp(currentPitch, minPitch, maxPitch);

            // Apply rotation using world rotation (FPS-style: rotate around camera's own position)
            transform.rotation = Quaternion.Euler(currentPitch, currentYaw, 0);
            return;
        }

        // Fallback: native Unity mouse input (only when NOT using Electron)
        if (Mouse.current != null && !electronRightPressed)
        {
            Vector2 currentPos = Mouse.current.position.ReadValue();
            Vector2 delta = Vector2.zero;

            if (skipLookFrames > 0)
            {
                lastMousePosition = currentPos;
                skipLookFrames--;
                return;
            }

            delta = currentPos - lastMousePosition;
            lastMousePosition = currentPos;

            float mouseX = delta.x * mouseSensitivity;
            float mouseY = delta.y * mouseSensitivity;

            // Apply rotations: update angle accumulators
            currentYaw += mouseX;
            currentPitch -= mouseY;
            currentPitch = Mathf.Clamp(currentPitch, minPitch, maxPitch);

            // Apply rotation using world rotation (FPS-style: rotate around camera's own position)
            transform.rotation = Quaternion.Euler(currentPitch, currentYaw, 0);

            // Recenter when approaching edge: prevent inability to continue rotating after hitting edge in Confined mode
            // NOTE: This ONLY applies to native Unity mouse input, NEVER for Electron input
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
    }

    /// <summary>
    /// Handle right mouse button down event from ElectronEventManager
    /// </summary>
    private void HandleRightMouseDown(Vector2 position)
    {
        if (PointerInsideOurView(position))
            electronLookActive = true;
    }

    /// <summary>
    /// Handle right mouse button up event from ElectronEventManager
    /// </summary>
    private void HandleRightMouseUp(Vector2 position)
    {
        electronLookActive = false;
    }

    /// <summary>
    /// Handle mouse move event from ElectronEventManager
    /// </summary>
    private void HandleMouseMove(Vector2 position, Vector2 delta)
    {
        if (ElectronEventManager.Instance != null &&
            ElectronEventManager.Instance.IsRightMouseButtonDown() &&
            electronLookActive)
        {
            electronMouseDelta += delta;
        }
    }


    /// <summary>Sync yaw/pitch accumulators after an external script moved the camera (fly-to, etc.).</summary>
    public void ApplyLookFromTransform()
    {
        Vector3 euler = transform.eulerAngles;
        currentPitch = euler.x > 180f ? euler.x - 360f : euler.x;
        currentYaw = euler.y;
    }

    private void OnDisable()
    {
        // Prevent cursor from being locked when script is disabled/scene changes
        if (Cursor.lockState != CursorLockMode.None)
            Cursor.lockState = CursorLockMode.None;
        Cursor.visible = true;
        isRotating = false;
        electronLookActive = false;
        skipLookFrames = 0;
        electronMouseDelta = Vector2.zero;
    }
}

