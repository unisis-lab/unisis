using System;
using System.Text;
using UnityEngine;
using UnityEngine.InputSystem;

/// <summary>
/// Genesis MouseInteractionPlugin parity: spring force drag with hover arrow, drag plane, sphere, and link line.
/// Sends spring_drag commands to Unisis (Genesis backend applies forces).
/// </summary>
public class MouseSpringDrag : MonoBehaviour
{
    [Header("References")]
    public Sync genesisSync;
    public InteractionUI interactionUI;

    [Header("Spring (Genesis defaults)")]
    public float springConst = 1000f;
    public Color gizmoColor = new Color(0.1f, 0.6f, 0.8f, 0.6f);
    [Tooltip("Legacy: large Quad used to visualize the spring drag plane. Off by default — fills the Game view when the camera is close.")]
    public bool showDragPlane = false;
    public float planeVisualSize = 0.25f;
    public float scrollRotateRadians = 0.1f;

    [Header("Debug")]
    public bool showDebugLog = false;

    const float Eps = 1e-8f;

    bool _holding;
    int _entityIdx = -1;
    int _linkIdxLocal;
    Vector3 _surfaceNormalGenesis;
    Vector3 _surfaceNormalUnity;
    Vector3 _planeAnchorGenesis;
    Vector3 _planeAnchorWorld;
    Vector3 _planeNormalWorld;
    Vector3 _planeNormalGenesis;
    float _planeRotationAngle;
    Vector3 _heldPointLinkLocal;
    Camera _pickCamera;

    GameObject _hoverArrowRoot;
    GameObject _dragVisualRoot;
    LineRenderer _hoverArrowLine;
    LineRenderer _linkLine;
    MeshRenderer _controlSphere;
    MeshRenderer _dragPlane;

    [Serializable]
    public class SpringDragCommand
    {
        public string command_type = "spring_drag";
        public string phase;
        public int entity_idx;
        public int link_idx_local;
        public float[] hit_point;
        public float[] surface_normal;
        public float[] control_point;
        public float plane_rotation_delta;
        public float spring_const;
    }

    void Awake()
    {
        EnsureVisuals();
        SetDragVisualsActive(false);
        SetHoverArrowActive(false);
    }

    void Update()
    {
        if (RuntimeMaterialPaletteEntry.IsMaterialDragActive)
        {
            if (_holding)
                EndHold();
            SetHoverArrowActive(false);
            return;
        }

        genesisSync = Sync.ResolveCommandSync(genesisSync);

        if (interactionUI == null)
            interactionUI = FindObjectOfType<InteractionUI>();

        if (interactionUI != null &&
            (interactionUI.currentMode != InteractionUI.InteractionMode.DragObject ||
             interactionUI.ikModeActive))
        {
            if (_holding)
                EndHold();
            SetHoverArrowActive(false);
            return;
        }

        Vector2 screenPos = Mouse.current != null
            ? Mouse.current.position.ReadValue()
            : Vector2.zero;
        _pickCamera = UnisisScreenPick.GetCameraForScreenPoint(screenPos);

        if (_holding)
        {
            float scrollY = Mouse.current != null ? Mouse.current.scroll.ReadValue().y : 0f;
            if (Mathf.Abs(scrollY) > 0.01f)
            {
                _planeRotationAngle += scrollY * scrollRotateRadians;
                UpdateDragPlaneNormal();
                SendRotatePlane(scrollY * scrollRotateRadians);
            }

            if (Mouse.current != null && Mouse.current.leftButton.isPressed)
                TickHold();
            else
                EndHold();
        }
        else
        {
            UpdateHover();
        }
    }

    public void Cancel()
    {
        if (_holding)
            EndHold();
        SetHoverArrowActive(false);
    }

    public bool IsHolding => _holding;

    public void OnLeftPress()
    {
        if (RuntimeMaterialPaletteEntry.IsMaterialDragActive)
            return;

        if (_holding)
            return;

        Sync sync = Sync.ResolveCommandSync(genesisSync);
        if (sync == null)
        {
            if (showDebugLog)
                Debug.LogWarning("[MouseSpringDrag] No connected Sync for pick");
            return;
        }

        genesisSync = sync;
        Transform sceneRoot = GetSceneRoot(sync);
        if (sceneRoot == null)
            return;

        Vector2 mousePos = Mouse.current.position.ReadValue();
        if (!UnisisScreenPick.TryScreenPointToRay(mousePos, out Ray ray))
            return;

        if (!Physics.Raycast(ray, out RaycastHit hit))
            return;

        if (hit.collider.gameObject.name.StartsWith("JointSphere_"))
            return;

        if (sync.IsPlaneEntity(hit.collider.gameObject))
            return;

        if (!sync.IsTransformUnderUnisisScene(hit.collider.transform))
            return;

        if (!sync.TryResolveRigidPick(hit, out int entityIdx, out int linkIdxLocal))
        {
            if (showDebugLog)
                Debug.LogWarning($"[MouseSpringDrag] Pick missed entity on {hit.collider.name}");
            return;
        }

        Vector3 hitUnity = hit.point;
        Vector3 normalUnity = hit.normal.sqrMagnitude > Eps ? hit.normal.normalized : Vector3.up;
        Vector3 hitGenesis = UnisisCoordinates.WorldToGenesisPosition(sceneRoot, hitUnity);
        Vector3 normalGenesis = UnisisCoordinates.WorldToGenesisDirection(sceneRoot, normalUnity).normalized;

        _entityIdx = entityIdx;
        _linkIdxLocal = linkIdxLocal;
        _surfaceNormalGenesis = normalGenesis;
        _surfaceNormalUnity = normalUnity;
        _planeAnchorGenesis = hitGenesis;
        _planeAnchorWorld = hitUnity;
        _planeRotationAngle = 0f;
        GameObject linkGo = sync.GetLinkGameObject(entityIdx, linkIdxLocal);
        _heldPointLinkLocal = linkGo != null
            ? linkGo.transform.InverseTransformPoint(hitUnity)
            : hitUnity;
        UpdateDragPlaneNormal();

        _holding = true;
        SetHoverArrowActive(false);
        SetDragVisualsActive(true);

        if (!TrySampleControlPointWorld(out Vector3 controlWorld))
            controlWorld = hitUnity;
        Vector3 controlGenesis = UnisisCoordinates.WorldToGenesisPosition(sceneRoot, controlWorld);
        UpdateDragVisuals(ResolveHeldPointUnityWorld(sync), controlWorld);

        SendPhase("start", hitGenesis, normalGenesis, default);
        SendPhase("update", default, default, controlGenesis);
    }

    void TickHold()
    {
        Sync sync = Sync.ResolveCommandSync(genesisSync);
        Transform sceneRoot = GetSceneRoot(sync);
        if (sync == null || sceneRoot == null)
            return;

        if (!TrySampleControlPointWorld(out Vector3 controlWorld))
            return;

        Vector3 controlGenesis = UnisisCoordinates.WorldToGenesisPosition(sceneRoot, controlWorld);
        if (!float.IsFinite(controlGenesis.x))
            return;

        UpdateDragVisuals(ResolveHeldPointUnityWorld(sync), controlWorld);
        SendPhase("update", default, default, controlGenesis);
    }

    void EndHold()
    {
        _holding = false;
        _entityIdx = -1;
        SetDragVisualsActive(false);
        SendPhase("end", default, default, default);
    }

    /// <summary>
    /// Mouse ray ∩ drag plane in Unity world space (same frame as screen pick and gizmos).
    /// Genesis coords are derived only when sending to Python.
    /// </summary>
    bool TrySampleControlPointWorld(out Vector3 controlWorld)
    {
        controlWorld = _planeAnchorWorld;

        if (_pickCamera == null)
            return false;

        Vector2 mousePos = Mouse.current.position.ReadValue();
        if (!UnisisScreenPick.TryScreenPointToRay(mousePos, out Ray ray))
            return false;

        Vector3 rayDir = ray.direction;
        if (rayDir.sqrMagnitude < Eps)
            return false;
        rayDir.Normalize();

        float denom = Vector3.Dot(_planeNormalWorld, rayDir);
        if (Mathf.Abs(denom) < Eps)
            return false;

        // Plane fixed at initial pick (Genesis MouseInteractionPlugin parity).
        float planeD = -Vector3.Dot(_planeNormalWorld, _planeAnchorWorld);
        float t = -(planeD + Vector3.Dot(_planeNormalWorld, ray.origin)) / denom;
        if (t < 0f)
            return false;

        controlWorld = ray.origin + rayDir * t;
        return float.IsFinite(controlWorld.x);
    }

    Vector3 ResolveHeldPointUnityWorld(Sync sync)
    {
        if (sync == null)
            return Vector3.zero;
        GameObject linkGo = sync.GetLinkGameObject(_entityIdx, _linkIdxLocal);
        if (linkGo != null)
            return linkGo.transform.TransformPoint(_heldPointLinkLocal);
        Transform sceneRoot = GetSceneRoot(sync);
        return sceneRoot != null
            ? UnisisCoordinates.GenesisToWorldPosition(sceneRoot, _planeAnchorGenesis)
            : Vector3.zero;
    }

    void UpdateDragPlaneNormal()
    {
        Sync sync = Sync.ResolveCommandSync(genesisSync);
        Transform sceneRoot = GetSceneRoot(sync);
        if (_pickCamera == null)
            _pickCamera = Camera.main;

        Vector3 camForwardWorld = _pickCamera != null
            ? _pickCamera.transform.forward
            : Vector3.forward;

        Matrix4x4 basis = BuildBasisZUp(_surfaceNormalUnity, camForwardWorld);
        Vector3 col0 = basis.GetColumn(0);
        Vector3 col1 = basis.GetColumn(1);

        Vector3 planeNormal = col0 * Vector3.Dot(col0, camForwardWorld) + col1 * Vector3.Dot(col1, camForwardWorld);
        if (planeNormal.sqrMagnitude < Eps)
            planeNormal = col0;
        planeNormal.Normalize();

        if (Mathf.Abs(_planeRotationAngle) > Eps)
        {
            planeNormal = Quaternion.AngleAxis(
                _planeRotationAngle * Mathf.Rad2Deg,
                _surfaceNormalUnity) * planeNormal;
        }

        _planeNormalWorld = planeNormal.normalized;
        _planeNormalGenesis = sceneRoot != null
            ? UnisisCoordinates.WorldToGenesisDirection(sceneRoot, _planeNormalWorld).normalized
            : UnisisCoordinates.UnityToGenesisDirection(planeNormal).normalized;
    }

    static Matrix4x4 BuildBasisZUp(Vector3 zAxis, Vector3 upHint)
    {
        Vector3 z = zAxis.normalized;
        Vector3 up = upHint.sqrMagnitude > Eps ? upHint.normalized : Vector3.up;
        Vector3 x = Vector3.Cross(up, z);
        if (x.sqrMagnitude < Eps)
            x = Vector3.Cross(Vector3.right, z);
        if (x.sqrMagnitude < Eps)
            x = Vector3.Cross(Vector3.forward, z);
        x.Normalize();
        Vector3 y = Vector3.Cross(z, x).normalized;
        var m = Matrix4x4.identity;
        m.SetColumn(0, new Vector4(x.x, x.y, x.z, 0f));
        m.SetColumn(1, new Vector4(y.x, y.y, y.z, 0f));
        m.SetColumn(2, new Vector4(z.x, z.y, z.z, 0f));
        return m;
    }

    void UpdateHover()
    {
        Sync sync = Sync.ResolveCommandSync(genesisSync);
        if (sync == null)
        {
            SetHoverArrowActive(false);
            return;
        }

        Vector2 mousePos = Mouse.current.position.ReadValue();
        if (!UnisisScreenPick.TryScreenPointToRay(mousePos, out Ray ray))
        {
            SetHoverArrowActive(false);
            return;
        }

        if (!Physics.Raycast(ray, out RaycastHit hit))
        {
            SetHoverArrowActive(false);
            return;
        }

        if (sync.IsPlaneEntity(hit.collider.gameObject))
        {
            SetHoverArrowActive(false);
            return;
        }

        if (!sync.IsTransformUnderUnisisScene(hit.collider.transform))
        {
            SetHoverArrowActive(false);
            return;
        }

        if (!sync.TryResolveRigidPick(hit, out _, out _))
        {
            SetHoverArrowActive(false);
            return;
        }

        Vector3 n = hit.normal.sqrMagnitude > Eps ? hit.normal.normalized : Vector3.up;
        UpdateHoverArrow(hit.point, n, gizmoColor);
        SetHoverArrowActive(true);
    }

    static Transform GetSceneRoot(Sync sync)
    {
        if (sync == null)
            return null;
        GameObject root = sync.GetOrCreateUnisisSceneRoot();
        return root != null ? root.transform : null;
    }

    void SendPhase(string phase, Vector3 hitGenesis, Vector3 normalGenesis, Vector3 controlGenesis)
    {
        var cmd = new SpringDragCommand
        {
            phase = phase,
            entity_idx = _entityIdx,
            link_idx_local = _linkIdxLocal,
            spring_const = springConst,
        };

        if (phase == "start")
        {
            cmd.hit_point = new float[] { hitGenesis.x, hitGenesis.y, hitGenesis.z };
            cmd.surface_normal = new float[] { normalGenesis.x, normalGenesis.y, normalGenesis.z };
        }
        else if (phase == "update")
        {
            cmd.control_point = new float[] { controlGenesis.x, controlGenesis.y, controlGenesis.z };
        }

        SendCommand(cmd);
    }

    void SendRotatePlane(float delta)
    {
        var cmd = new SpringDragCommand
        {
            phase = "rotate_plane",
            entity_idx = _entityIdx,
            link_idx_local = _linkIdxLocal,
            plane_rotation_delta = delta,
        };
        SendCommand(cmd);
    }

    void SendCommand(SpringDragCommand cmd)
    {
        string json = JsonUtility.ToJson(cmd);
        if (!Sync.TrySendJsonCommand(json, out string error, genesisSync))
        {
            if (showDebugLog || cmd.phase == "start")
                Debug.LogWarning($"[MouseSpringDrag] Command not sent ({cmd.phase}): {error}");
        }
        else if (showDebugLog && cmd.phase == "start")
        {
            Sync route = Sync.ResolveCommandSync(genesisSync);
            Debug.Log(
                $"[MouseSpringDrag] spring_drag/{cmd.phase} entity={cmd.entity_idx} via Sync={(route != null ? route.gameObject.name : "?")}");
        }
    }

    #region Visuals

    void EnsureVisuals()
    {
        if (_hoverArrowRoot != null)
            return;

        _hoverArrowRoot = new GameObject("SpringDrag_HoverArrow");
        _hoverArrowRoot.transform.SetParent(transform);

        _hoverArrowLine = _hoverArrowRoot.AddComponent<LineRenderer>();
        SetupLine(_hoverArrowLine, 0.004f);

        _dragVisualRoot = new GameObject("SpringDrag_Active");
        _dragVisualRoot.transform.SetParent(transform);

        var sphereGo = GameObject.CreatePrimitive(PrimitiveType.Sphere);
        sphereGo.name = "ControlSphere";
        sphereGo.transform.SetParent(_dragVisualRoot.transform);
        sphereGo.transform.localScale = Vector3.one * 0.02f;
        Destroy(sphereGo.GetComponent<Collider>());
        _controlSphere = sphereGo.GetComponent<MeshRenderer>();
        SetMaterial(_controlSphere, gizmoColor);

        var lineGo = new GameObject("LinkLine");
        lineGo.transform.SetParent(_dragVisualRoot.transform);
        _linkLine = lineGo.AddComponent<LineRenderer>();
        SetupLine(_linkLine, 0.005f);

        // Optional drag-plane Quad (was a huge cyan/magenta slab in close-up Game view).
        if (showDragPlane)
        {
            var planeGo = GameObject.CreatePrimitive(PrimitiveType.Quad);
            planeGo.name = "DragPlane";
            planeGo.transform.SetParent(_dragVisualRoot.transform);
            planeGo.transform.localScale = new Vector3(planeVisualSize, planeVisualSize, 1f);
            Destroy(planeGo.GetComponent<Collider>());
            _dragPlane = planeGo.GetComponent<MeshRenderer>();
            Color planeColor = gizmoColor;
            planeColor.a *= 0.35f;
            SetMaterial(_dragPlane, planeColor);
        }
    }

    static void SetupLine(LineRenderer lr, float width)
    {
        lr.positionCount = 2;
        lr.useWorldSpace = true;
        lr.startWidth = width;
        lr.endWidth = width;
        lr.material = CreateGizmoMaterial(new Color(0.1f, 0.6f, 0.8f, 0.9f));
    }

    static void SetMaterial(MeshRenderer mr, Color c)
    {
        if (mr == null)
            return;
        mr.sharedMaterial = CreateGizmoMaterial(c);
    }

    /// <summary>
    /// HDRP/URP-safe unlit gizmo material. Old URP Lit / Sprites/Default → magenta error in HDRP.
    /// </summary>
    static Material CreateGizmoMaterial(Color c)
    {
        Shader shader = FindGizmoShader();
        if (shader == null)
        {
            Debug.LogError("[MouseSpringDrag] No usable shader for drag visuals (HDRP/URP Unlit).");
            return null;
        }

        var mat = new Material(shader);
        if (mat.HasProperty("_UnlitColor"))
            mat.SetColor("_UnlitColor", c);
        if (mat.HasProperty("_BaseColor"))
            mat.SetColor("_BaseColor", c);
        if (mat.HasProperty("_Color"))
            mat.SetColor("_Color", c);
        // Soft transparent when the pipeline exposes surface type (HDRP/URP).
        if (mat.HasProperty("_SurfaceType"))
            mat.SetFloat("_SurfaceType", 1f);
        if (mat.HasProperty("_Surface"))
            mat.SetFloat("_Surface", 1f);
        if (mat.HasProperty("_ZWrite"))
            mat.SetFloat("_ZWrite", 0f);
        mat.renderQueue = 3000;
        return mat;
    }

    static Shader FindGizmoShader()
    {
        var rp = UnityEngine.Rendering.GraphicsSettings.currentRenderPipeline;
        if (rp != null)
        {
            string n = rp.GetType().Name;
            if (n.IndexOf("HighDefinition", StringComparison.Ordinal) >= 0
                || n.IndexOf("HDRenderPipeline", StringComparison.Ordinal) >= 0)
            {
                return Shader.Find("HDRP/Unlit") ?? Shader.Find("HDRP/Lit");
            }

            if (n.IndexOf("Universal", StringComparison.Ordinal) >= 0)
            {
                return Shader.Find("Universal Render Pipeline/Unlit")
                    ?? Shader.Find("Universal Render Pipeline/Lit");
            }
        }

        return Shader.Find("Unlit/Color")
            ?? Shader.Find("Sprites/Default")
            ?? Shader.Find("Standard");
    }

    void SetHoverArrowActive(bool on)
    {
        if (_hoverArrowRoot != null)
            _hoverArrowRoot.SetActive(on);
    }

    void SetDragVisualsActive(bool on)
    {
        if (_dragVisualRoot != null)
            _dragVisualRoot.SetActive(on);
    }

    void UpdateHoverArrow(Vector3 origin, Vector3 normal, Color color)
    {
        if (_hoverArrowLine == null)
            return;
        _hoverArrowLine.startColor = color;
        _hoverArrowLine.endColor = color;
        _hoverArrowLine.SetPosition(0, origin);
        _hoverArrowLine.SetPosition(1, origin + normal * 0.25f);
    }

    void UpdateDragVisuals(Vector3 heldWorld, Vector3 controlWorld)
    {
        if (_controlSphere != null)
            _controlSphere.transform.position = controlWorld;

        if (_linkLine != null)
        {
            _linkLine.startColor = gizmoColor;
            _linkLine.endColor = gizmoColor;
            _linkLine.SetPosition(0, heldWorld);
            _linkLine.SetPosition(1, controlWorld);
        }

        if (_dragPlane != null)
        {
            _dragPlane.transform.position = controlWorld;
            if (_planeNormalWorld.sqrMagnitude > Eps)
            {
                Vector3 up = _surfaceNormalUnity.sqrMagnitude > Eps
                    ? _surfaceNormalUnity
                    : Vector3.up;
                _dragPlane.transform.rotation = Quaternion.LookRotation(
                    _planeNormalWorld.normalized,
                    up);
            }
        }
    }

    #endregion
}
