using UnityEngine;
using UnityEngine.InputSystem;

/// <summary>
/// Smoothly moves a viewport camera to a <see cref="Sync"/> observation pose when its scene is clicked.
/// One instance per controllable camera (multi-tile layouts: LeftTop / MiddleTop each get their own).
/// </summary>
[DisallowMultipleComponent]
public class UnisisObservationCameraFly : MonoBehaviour
{
    [Header("Target")]
    [Tooltip("The camera this rig moves. Set by RequestFlyTo.")]
    public Camera rigCamera;

    [Header("Fly-to")]
    [Min(0.05f)]
    public float transitionSeconds = 0.85f;

    [Header("Debug")]
    public bool showDebugLog = true;

    CameraController _cameraController;
    Transform _flyTransform;
    bool _flying;
    float _flyElapsed;
    Vector3 _flyStartPosition;
    Quaternion _flyStartRotation;
    Vector3 _flyEndPosition;
    Quaternion _flyEndRotation;

    /// <summary>Fly the camera the user clicked through (required for multi-viewport layouts).</summary>
    public static void RequestFlyTo(Sync sync, Camera viewCamera, Transform focusRoot = null)
    {
        if (sync == null)
            return;

        UnisisObservationCameraFly rig = ResolveOrCreateForCamera(viewCamera);
        if (rig == null)
        {
            Debug.LogWarning("[UnisisObservationCameraFly] No view camera found — cannot fly.");
            return;
        }

        rig.BeginFlyTo(sync, focusRoot);
    }

    /// <summary>Fly to an explicit world-space pose (e.g. global god view on ESC).</summary>
    public static void RequestFlyToWorldPose(Vector3 worldPosition, Quaternion worldRotation, Camera viewCamera)
    {
        UnisisObservationCameraFly rig = ResolveOrCreateForCamera(viewCamera);
        if (rig == null)
        {
            Debug.LogWarning("[UnisisObservationCameraFly] No view camera found — cannot fly.");
            return;
        }

        rig.BeginFlyToWorld(worldPosition, worldRotation, "god-view");
    }

    static UnisisObservationCameraFly ResolveOrCreateForCamera(Camera viewCamera)
    {
        viewCamera = ResolveFlyTargetCamera(viewCamera);

        if (viewCamera == null)
        {
            CameraController any = Object.FindObjectOfType<CameraController>(true);
            if (any != null)
                viewCamera = any.GetComponent<Camera>() ?? any.GetComponentInChildren<Camera>(true);
        }

        if (viewCamera == null)
            return null;

        CameraController controller = viewCamera.GetComponent<CameraController>();
        if (controller == null)
            controller = viewCamera.GetComponentInParent<CameraController>();

        GameObject host = controller != null ? controller.gameObject : viewCamera.gameObject;

        UnisisObservationCameraFly fly = host.GetComponent<UnisisObservationCameraFly>();
        if (fly == null)
            fly = host.AddComponent<UnisisObservationCameraFly>();

        fly.rigCamera = viewCamera;
        fly.BindRig();
        return fly;
    }

    static Camera ResolveFlyTargetCamera(Camera viewCamera)
    {
        if (viewCamera != null)
        {
            CameraController onView = viewCamera.GetComponent<CameraController>()
                ?? viewCamera.GetComponentInParent<CameraController>();
            if (onView != null)
                return onView.GetComponent<Camera>() ?? viewCamera;
        }

        Vector2 screen = Vector2.zero;
        if (Mouse.current != null)
            screen = Mouse.current.position.ReadValue();

        Camera controllable = UnisisScreenPick.GetControllableViewCamera(screen);
        if (controllable != null)
            return controllable;

        return viewCamera != null ? viewCamera : Camera.main;
    }

    void Awake()
    {
        BindRig();
    }

    public void BindRig()
    {
        if (rigCamera == null)
            rigCamera = GetComponent<Camera>();
        if (rigCamera == null)
            rigCamera = GetComponentInChildren<Camera>(true);

        _cameraController = GetComponent<CameraController>();
        if (_cameraController == null && rigCamera != null)
            _cameraController = rigCamera.GetComponentInParent<CameraController>();

        if (_cameraController != null)
            _flyTransform = _cameraController.transform;
        else if (rigCamera != null)
            _flyTransform = rigCamera.transform;
        else
            _flyTransform = transform;
    }

    void OnDisable()
    {
        EndFlight(restoreController: true);
    }

    void BeginFlyTo(Sync sync, Transform focusRoot)
    {
        if (_flyTransform == null)
            BindRig();
        if (_flyTransform == null || sync == null)
            return;

        if (!sync.TryGetObservationViewPose(focusRoot, out Vector3 targetPos, out Quaternion targetRot))
        {
            if (showDebugLog)
                Debug.Log($"[UnisisObservationCameraFly] Skipped (disabled on Sync): {sync.gameObject.name}");
            return;
        }

        BeginFlyToWorld(targetPos, targetRot, sync.gameObject.name);
    }

    void BeginFlyToWorld(Vector3 targetPos, Quaternion targetRot, string label)
    {
        if (_flyTransform == null)
            BindRig();
        if (_flyTransform == null)
            return;

        float moveDistance = Vector3.Distance(_flyTransform.position, targetPos);
        float angleDelta = Quaternion.Angle(_flyTransform.rotation, targetRot);

        _flyStartPosition = _flyTransform.position;
        _flyStartRotation = _flyTransform.rotation;
        _flyEndPosition = targetPos;
        _flyEndRotation = targetRot;
        _flyElapsed = 0f;
        _flying = true;

        if (_cameraController != null)
            _cameraController.suppressManualControl = true;

        if (showDebugLog)
        {
            string camName = rigCamera != null ? rigCamera.gameObject.name : _flyTransform.name;
            Debug.Log(
                $"[UnisisObservationCameraFly] Fly {camName} -> {label} " +
                $"move={moveDistance:F2}m angle={angleDelta:F1}° " +
                $"from={_flyStartPosition} to={targetPos}");
        }
    }

    void LateUpdate()
    {
        if (!_flying || _flyTransform == null)
            return;

        if (TryInterruptFlight())
        {
            EndFlight(restoreController: true);
            return;
        }

        _flyElapsed += Time.deltaTime;
        float duration = Mathf.Max(0.05f, transitionSeconds);
        float t = Mathf.Clamp01(_flyElapsed / duration);
        float eased = Mathf.SmoothStep(0f, 1f, t);

        _flyTransform.position = Vector3.Lerp(_flyStartPosition, _flyEndPosition, eased);
        _flyTransform.rotation = Quaternion.Slerp(_flyStartRotation, _flyEndRotation, eased);

        if (t >= 1f)
            EndFlight(restoreController: true);
    }

    bool TryInterruptFlight()
    {
        if (_flyElapsed < 0.08f)
            return false;
        if (Mouse.current != null && Mouse.current.rightButton.wasPressedThisFrame)
            return true;
        if (Keyboard.current == null)
            return false;
        return Keyboard.current.upArrowKey.wasPressedThisFrame
            || Keyboard.current.downArrowKey.wasPressedThisFrame
            || Keyboard.current.leftArrowKey.wasPressedThisFrame
            || Keyboard.current.rightArrowKey.wasPressedThisFrame
            || Keyboard.current.wKey.wasPressedThisFrame
            || Keyboard.current.aKey.wasPressedThisFrame
            || Keyboard.current.sKey.wasPressedThisFrame
            || Keyboard.current.dKey.wasPressedThisFrame;
    }

    void EndFlight(bool restoreController)
    {
        if (!_flying && !restoreController)
            return;

        _flying = false;

        if (_cameraController != null)
        {
            if (restoreController)
                _cameraController.ApplyLookFromTransform();
            _cameraController.suppressManualControl = false;
        }
    }
}
