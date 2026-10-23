using System.Collections.Generic;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.InputSystem;
using UnityEngine.Rendering;
using UnityEngine.UI;

/// <summary>
/// Shows all robot entities for this <see cref="Sync"/> instance in a designer-assigned UI slot
/// after the user clicks any object under that instance's UnisisScene.
/// </summary>
public class RobotScenePreviewUi : MonoBehaviour
{
    // Per-Sync layer slots 24..30 (31 reserved for JointVisualizer PiP).
    const int PreviewLayerBase = 24;
    const int PreviewLayerSlotCount = 7;

    [Header("References")]
    [Tooltip("Unisis sync for this prefab/view. Leave empty to follow Sync.DefaultSync (first connected scene).")]
    public Sync sync;

    [Tooltip("When Sync is empty, bind to Sync.DefaultSync and refresh when default changes.")]
    public bool bindToDefaultSync = true;

    [Tooltip("UI slot (Panel, empty RectTransform, etc.). A RawImage child is created when Preview Image is empty.")]
    public RectTransform previewContainer;

    [Tooltip("Optional existing RawImage to display the render. When empty, one is created under Preview Container.")]
    public RawImage previewImage;

    [Header("Preview Render")]
    [Tooltip("Multiplier for RenderTexture resolution vs container size in pixels.")]
    [Min(1f)]
    public float renderTextureScale = 2f;

    [Tooltip("Extra margin when framing robots (fraction of bounds radius).")]
    [Min(0f)]
    public float frameBoundsPadding = 0.05f;

    [Tooltip("Camera field of view when framing with perspective. Lower = closer / larger.")]
    [Range(15f, 90f)]
    public float previewFieldOfView = 32f;

    [Tooltip("Multiplies camera distance after auto-framing. Lower = zoom in (robot looks bigger).")]
    [Range(0.2f, 1.5f)]
    public float cameraDistanceScale = 0.5f;

    [Header("Lighting")]
    public Color keyLightColor = Color.white;
    [Min(0f)]
    public float keyLightIntensity = 1.05f;
    public Color fillLightColor = new Color(0.75f, 0.8f, 0.9f, 1f);
    [Min(0f)]
    public float fillLightIntensity = 0.28f;

    [Tooltip("Hide preview panel when this instance has no robot entities.")]
    public bool hideContainerWhenEmpty = false;

    [Header("Idle UI")]
    [Tooltip("Background color shown before preview renders (no RT / not connected).")]
    public Color idleBackgroundColor = new Color(0f, 0f, 0f, 0f);

    [Tooltip("Shown when robots exist but mesh is not ready yet (avoids solid-black RT).")]
    public Color waitingForMeshColor = new Color(0.42f, 0.36f, 0.28f, 1f);

    [Header("Orbit")]
    [Tooltip("Slow horizontal orbit around framed robots while preview is active.")]
    public bool enableOrbitRotation = true;

    [Tooltip("Horizontal orbit speed (degrees per second). 15°/s ≈ 24s per full turn.")]
    [Min(0.1f)]
    public float orbitYawSpeedDegreesPerSecond = 15f;

    [Tooltip("Fixed downward pitch while orbiting (degrees).")]
    [Range(0f, 45f)]
    public float orbitPitchDegrees = 18f;

    [Header("Debug")]
    [Tooltip("Reserved for extra verbose logs (click/refresh always log).")]
    public bool showDebugLog = true;

    readonly List<int> _robotEntityScratch = new List<int>();
    readonly List<Renderer> _rendererScratch = new List<Renderer>();

    GameObject _previewSceneRoot;
    Vector3 _previewBoundsCenter;
    Camera _previewCamera;
    RenderTexture _renderTexture;
    Light _keyLight;
    Light _fillLight;
    RawImage _runtimePreviewImage;
    GameObject _placeholderRoot;
    Image _placeholderBackground;
    int _mainCameraOriginalCullingMask = -1;
    Camera _mainCamera;
    bool _previewRenderActive;
    int _lastPreviewMeshCount;
    string _lastRefreshLogSummary;
    int _lastHandledClickFrame = -1;
    static int s_lastGlobalClickFrame = -1;
    float _orbitYawDegrees;
    float _orbitDistance;
    Vector3 _orbitCenter;
    int _previewLayer;

    static RobotScenePreviewUi s_activePreviewOwner;
    static readonly Dictionary<int, RobotScenePreviewUi> s_containerOwners =
        new Dictionary<int, RobotScenePreviewUi>();

    const string PreviewImageChildName = "RobotPreviewImage";
    const string PreviewPlaceholderChildName = "RobotPreviewPlaceholder";
    static readonly Color OpaquePreviewClearColor = new Color(0.08f, 0.08f, 0.09f, 1f);

    public bool BelongsToSync(Sync candidate)
    {
        if (candidate == null) return false;
        ResolveSyncReference();
        return sync == candidate;
    }

    /// <summary>Clears per-frame click routing after focus mode changes (ESC / scene select).</summary>
    public static void ResetClickRoutingState()
    {
        s_lastGlobalClickFrame = -1;
    }

    void Awake()
    {
        ResolveSyncReference();
    }

    void OnEnable()
    {
        Sync.DefaultSyncChanged += OnDefaultSyncChanged;
        if (!OwnsSharedPreviewContainer())
            return;
        EnsurePreviewImage();
        DisableContainerOpaqueBackground();
        ShowIdlePlaceholder();
        ResolveSyncReference();
        if (sync != null && sync.IsConnected())
            RefreshRobotPreview();
    }

    void OnDisable()
    {
        Sync.DefaultSyncChanged -= OnDefaultSyncChanged;
        TearDownPreview();
    }

    void OnDefaultSyncChanged(Sync newDefault)
    {
        if (!bindToDefaultSync || sync != null) return;
        sync = newDefault;
        if (sync != null && isActiveAndEnabled)
            RefreshRobotPreview();
    }

    void ResolveSyncReference()
    {
        if (sync != null) return;
        sync = GetComponentInParent<Sync>();
        if (sync == null && bindToDefaultSync)
            sync = Sync.DefaultSync;
    }

    void OnDestroy()
    {
        TearDownPreview();
    }

    void Update()
    {
        if (!TryGetUnityLeftClickScreenPosition(out Vector2 screenPos))
            return;
        TryHandleClick(screenPos);
    }

    void LateUpdate()
    {
        if (s_activePreviewOwner != this) return;
        if (!_previewRenderActive || _previewCamera == null || _renderTexture == null)
            return;

        if (enableOrbitRotation)
        {
            _orbitYawDegrees += orbitYawSpeedDegreesPerSecond * Time.deltaTime;
            if (_orbitYawDegrees >= 360f)
                _orbitYawDegrees -= 360f;
            ApplyOrbitCameraPose();
        }

        ForceRenderPreview();
    }

    /// <summary>Game view left click only (Unity Editor / standalone). Not Electron.</summary>
    static bool TryGetUnityLeftClickScreenPosition(out Vector2 screenPos)
    {
        screenPos = default;
        if (Mouse.current != null && Mouse.current.leftButton.wasPressedThisFrame)
        {
            screenPos = Mouse.current.position.ReadValue();
            return true;
        }
        if (Input.GetMouseButtonDown(0))
        {
            screenPos = Input.mousePosition;
            return true;
        }
        return false;
    }

    void TryHandleClick(Vector2 screenPos)
    {
        if (Time.frameCount == _lastHandledClickFrame)
            return;
        if (Time.frameCount == s_lastGlobalClickFrame)
            return;

        if (!isActiveAndEnabled)
            return;

        if (!ShouldHandleSceneClick())
            return;

        if (IsBlockedByUi(screenPos, out _))
            return;

        UnisisScreenPick.EnsureMeshCollidersForPicking(force: true);

        if (!UnisisScreenPick.TryScreenPointToRay(screenPos, out Ray ray))
        {
            LogVerbose($"Click missed: no ray, pick={UnisisScreenPick.DescribePick(screenPos)}");
            return;
        }

        _lastHandledClickFrame = Time.frameCount;

        RaycastHit[] hits = Physics.RaycastAll(ray, Mathf.Infinity);
        if (hits == null || hits.Length == 0)
        {
            LogVerbose($"Click missed: no physics hit, pick={UnisisScreenPick.DescribePick(screenPos)}");
            return;
        }

        System.Array.Sort(hits, (a, b) => a.distance.CompareTo(b.distance));
        RaycastHit? chosen = null;
        for (int i = 0; i < hits.Length; i++)
        {
            if (ShouldIgnoreHitObject(hits[i].collider.gameObject)) continue;
            Sync hitSync = hits[i].collider.GetComponentInParent<Sync>();
            if (hitSync == null || !hitSync.IsTransformUnderUnisisScene(hits[i].collider.transform))
                continue;
            if (hitSync.IsBackgroundSceneConnection())
                continue;
            chosen = hits[i];
            break;
        }

        if (!chosen.HasValue)
        {
            LogVerbose($"Click missed: no UnisisScene hit among {hits.Length} collider(s)");
            return;
        }

        RaycastHit hit = chosen.Value;
        Sync hitSyncChosen = hit.collider.GetComponentInParent<Sync>();
        bool fromGodView = UnisisFocusModeInput.IsGodView;

        // Scene focus is locked until ESC: no switching scenes, no return to god view via click.
        if (!fromGodView)
            return;

        Camera pickCamera = UnisisScreenPick.GetControllableViewCamera(screenPos);
        if (pickCamera == null)
            pickCamera = UnisisScreenPick.GetCameraForScreenPoint(screenPos) ?? Camera.main;

        if (hitSyncChosen.ShouldClickOpenGodView)
        {
            Sync.SetDefaultSync(hitSyncChosen, forceNotify: true);
            if (pickCamera != null)
                UnisisFocusModeInput.RememberViewCamera(pickCamera);
            s_lastGlobalClickFrame = Time.frameCount;
            string hitKind = MirageRenderClone.IsMiragePick(hit.collider.transform) ? "mirage" : "scene";
            Log($"Click god-view scene (no observation fly): hit={hit.collider.name} ({hitKind}) sync={hitSyncChosen.gameObject.name}");
            return;
        }

        Transform focusRoot = hitSyncChosen.ResolveFocusRootFromPick(hit.collider.transform);
        UnisisMapViewController mapViews = UnisisMapViewController.Instance;
        if (mapViews != null && mapViews.IsGlobalPanoramaView)
        {
            int regionKey = hitSyncChosen.ResolveFocusRegion(focusRoot);
            if (regionKey > 0)
            {
                Sync.SetDefaultSync(hitSyncChosen, forceNotify: true);
                if (pickCamera != null)
                    UnisisFocusModeInput.RememberViewCamera(pickCamera);
                mapViews.RequestRegionView(regionKey, forceFly: true);
                s_lastGlobalClickFrame = Time.frameCount;
                Log(
                    $"Click global panorama -> region {regionKey}: hit={hit.collider.name} sync={hitSyncChosen.gameObject.name}");
            }
            return;
        }

        UnisisFocusModeInput.BeginSceneFocus(pickCamera, focusRoot);
        mapViews?.SetActiveRegionFromFocus(hitSyncChosen.ResolveFocusRegion(focusRoot));
        Sync.SetDefaultSync(hitSyncChosen, forceNotify: true);
        UnisisFocusModeInput.EndSceneFocus();
        UnisisObservationCameraFly.RequestFlyTo(hitSyncChosen, pickCamera, focusRoot);
        hitSyncChosen.RefreshCameraSensorViews();
        hitSyncChosen.RefreshTactileSensorViews();
        hitSyncChosen.RefreshRobotTelemetry();

        RobotScenePreviewUi target = ResolvePreviewUiForSync(hitSyncChosen);
        if (target == null)
            return;

        s_lastGlobalClickFrame = Time.frameCount;
        target.sync = hitSyncChosen;
        string hitLabel = MirageRenderClone.IsMiragePick(hit.collider.transform) ? "mirage" : "scene";
        Log($"Click OK: hit={hit.collider.name} ({hitLabel}) sync={hitSyncChosen.gameObject.name} -> {target.gameObject.name}");
        target.RefreshRobotPreview();
    }

    /// <summary>
    /// Focus a workstation main scene (same path as clicking it from region overview).
    /// </summary>
    public static bool TryFocusWorkstationMain(Sync hitSyncChosen, string reason = "hotkey")
    {
        if (hitSyncChosen == null || hitSyncChosen.ShouldClickOpenGodView || hitSyncChosen.IsBackgroundSceneConnection())
            return false;

        GameObject sceneRootGo = hitSyncChosen.GetOrCreateUnisisSceneRoot();
        if (sceneRootGo == null)
            return false;

        Transform focusRoot = sceneRootGo.transform;
        Camera pickCamera = UnisisFocusModeInput.LastViewCamera;
        if (pickCamera == null)
            pickCamera = UnisisScreenPick.GetControllableViewCamera(Vector2.zero);
        if (pickCamera == null)
            pickCamera = Camera.main;

        UnisisMapViewController mapViews = UnisisMapViewController.Instance;
        UnisisFocusModeInput.BeginSceneFocus(pickCamera, focusRoot);
        mapViews?.SetActiveRegionFromFocus(hitSyncChosen.ResolveFocusRegion(focusRoot));
        Sync.SetDefaultSync(hitSyncChosen, forceNotify: true);
        UnisisFocusModeInput.EndSceneFocus();
        UnisisObservationCameraFly.RequestFlyTo(hitSyncChosen, pickCamera, focusRoot);
        hitSyncChosen.RefreshCameraSensorViews();
        hitSyncChosen.RefreshTactileSensorViews();
        hitSyncChosen.RefreshRobotTelemetry();

        RobotScenePreviewUi target = ResolvePreviewUiForSync(hitSyncChosen);
        if (target != null)
        {
            s_lastGlobalClickFrame = Time.frameCount;
            target.sync = hitSyncChosen;
            target.RefreshRobotPreview();
            if (target.showDebugLog)
                Debug.Log($"[RobotScenePreviewUi] Focus workstation ({reason}): {hitSyncChosen.gameObject.name}");
        }

        return true;
    }

    /// <summary>Skip orphan/global preview UIs so the first miss does not steal the click from the live Sync instance.</summary>
    bool ShouldHandleSceneClick()
    {
        ResolveSyncReference();
        Sync parentSync = GetComponentInParent<Sync>();
        if (parentSync != null)
            return true;
        if (sync != null)
            return sync.GetComponentInChildren<RobotScenePreviewUi>(true) == this;
        return bindToDefaultSync && Sync.DefaultSync != null;
    }

    static RobotScenePreviewUi ResolvePreviewUiForSync(Sync hitSync)
    {
        if (hitSync == null) return null;
        RobotScenePreviewUi onSync = hitSync.GetComponentInChildren<RobotScenePreviewUi>(true);
        if (onSync != null) return onSync;

        RobotScenePreviewUi[] all = Object.FindObjectsOfType<RobotScenePreviewUi>(true);
        RobotScenePreviewUi fallback = null;
        for (int i = 0; i < all.Length; i++)
        {
            RobotScenePreviewUi p = all[i];
            if (p == null) continue;
            if (p.sync == hitSync) return p;
            if (p.bindToDefaultSync && (p.sync == null || p.sync == Sync.DefaultSync))
                fallback = p;
        }
        return fallback;
    }

    /// <summary>Map Game-view screen pixels into <see cref="Camera.pixelRect"/> (multi-viewport layouts).</summary>
    static Vector2 MapScreenPointToCameraPixels(Camera camera, Vector2 screenPos)
    {
        if (camera == null) return screenPos;

        Rect pixelRect = camera.pixelRect;
        if (pixelRect.width <= 0f || pixelRect.height <= 0f || Screen.width <= 0 || Screen.height <= 0)
            return screenPos;

        if (Mathf.Approximately(pixelRect.xMin, 0f) &&
            Mathf.Approximately(pixelRect.yMin, 0f) &&
            Mathf.Approximately(pixelRect.width, Screen.width) &&
            Mathf.Approximately(pixelRect.height, Screen.height))
            return screenPos;

        float normalizedX = Mathf.Clamp01(screenPos.x / Screen.width);
        float normalizedY = Mathf.Clamp01(screenPos.y / Screen.height);
        return new Vector2(
            pixelRect.xMin + normalizedX * pixelRect.width,
            pixelRect.yMin + normalizedY * pixelRect.height);
    }

    void Log(string message)
    {
        Debug.Log($"[RobotScenePreviewUi:{gameObject.name}] {message}", this);
    }

    void LogVerbose(string message)
    {
        if (showDebugLog)
            Log(message);
    }

    static bool ShouldIgnoreHitObject(GameObject go)
    {
        if (go == null) return true;
        string n = go.name;
        if (n.StartsWith("JointSphere_")) return true;
        if (n.Contains("TransformGizmo") || n.StartsWith("IKGizmo_")) return true;
        if (n.Contains("CameraCalibMoveGizmo") || go.GetComponentInParent<CameraSensorCalibMoveGizmo>() != null)
            return true;
        if (go.GetComponentInParent<CameraSensorMarker>() != null)
            return true;
        return false;
    }

    bool IsBlockedByUi(Vector2 screenPos, out string reason)
    {
        reason = null;
        if (EventSystem.current == null) return false;

        var pointer = new PointerEventData(EventSystem.current) { position = screenPos };
        var results = new List<RaycastResult>();
        EventSystem.current.RaycastAll(pointer, results);
        if (results.Count == 0) return false;

        GameObject top = results[0].gameObject;
        if (top == null) return false;

        if (previewContainer != null && top.transform.IsChildOf(previewContainer))
        {
            reason = "pointer over preview slot";
            return true;
        }

        if (top.GetComponentInParent<Button>() != null)
        {
            reason = $"pointer over button ({top.name})";
            return true;
        }

        // InputField / Toggle / Slider etc. — must not steal click for scene focus.
        if (top.GetComponentInParent<Selectable>() != null)
        {
            reason = $"pointer over selectable ui ({top.name})";
            return true;
        }

        if (top.GetComponentInParent<CameraSensorCalibEditUi>() != null ||
            (top.transform.root != null && top.transform.root.name == "CameraSensorCalibEditUi"))
        {
            reason = "pointer over camera calib editor";
            return true;
        }

        return false;
    }

    /// <summary>Rebuild preview from all robot entities on this Sync instance.</summary>
    public void RefreshRobotPreview()
    {
        ClaimActivePreviewOwnership();
        if (previewContainer != null)
            s_containerOwners[previewContainer.GetInstanceID()] = this;
        ResolveSyncReference();
        if (sync == null)
        {
            TearDownPreview();
            ShowIdlePlaceholder();
            Log("Refresh skipped: no Sync assigned and no DefaultSync");
            return;
        }

        sync.CollectRobotEntityIndices(_robotEntityScratch);
        if (_robotEntityScratch.Count == 0)
        {
            TearDownPreview();
            if (hideContainerWhenEmpty)
                SetContainerVisible(false);
            else
                ShowIdlePlaceholder();
            Log($"Refresh: 0 robots on {sync.gameObject.name}");
            return;
        }

        EnsurePreviewImage();
        DisableContainerOpaqueBackground();
        _previewLayer = ComputeInstancePreviewLayer();
        EnsurePreviewScene();
        if (_previewSceneRoot != null)
            _previewSceneRoot.SetActive(true);
        if (_previewCamera != null)
            _previewCamera.enabled = true;
        int meshCount = RebuildPreviewMeshes();
        if (meshCount > 0 && meshCount == _lastPreviewMeshCount && _previewRenderActive)
            return;

        _lastPreviewMeshCount = meshCount;

        if (meshCount == 0)
        {
            _previewRenderActive = false;
            ShowWaitingForMeshPlaceholder();
            Log($"Refresh: {_robotEntityScratch.Count} robot(s) but 0 meshes on {sync.gameObject.name} (still loading?)");
            return;
        }

        FramePreviewCamera();
        AllocateOrResizeRenderTexture();
        BindRenderTextureToUi();
        ShowLivePreview();
        ExcludePreviewLayerFromMainCamera();
        _previewRenderActive = true;
        ForceRenderPreview();

        string summary =
            $"Refresh OK: {_robotEntityScratch.Count} robot(s), {meshCount} mesh(es), layer={_previewLayer}, RT={_renderTexture?.width}x{_renderTexture?.height}";
        if (!string.Equals(summary, _lastRefreshLogSummary, global::System.StringComparison.Ordinal))
        {
            _lastRefreshLogSummary = summary;
            Log(summary);
        }
    }

    int ComputeInstancePreviewLayer()
    {
        if (sync == null)
            return PreviewLayerBase;
        int slot = Mathf.Abs(sync.GetInstanceID()) % PreviewLayerSlotCount;
        return PreviewLayerBase + slot;
    }

    static void ReleaseActivePreviewOwnership(RobotScenePreviewUi owner)
    {
        if (s_activePreviewOwner == owner)
            s_activePreviewOwner = null;
    }

    void ClaimActivePreviewOwnership()
    {
        RobotScenePreviewUi[] all = Object.FindObjectsOfType<RobotScenePreviewUi>(true);
        for (int i = 0; i < all.Length; i++)
        {
            RobotScenePreviewUi p = all[i];
            if (p == null || p == this) continue;
            p.StopPreviewRendering();
        }
        s_activePreviewOwner = this;
    }

    /// <summary>Hide this instance's preview clones and stop writing to shared UI.</summary>
    public void StopPreviewRendering()
    {
        _previewRenderActive = false;
        if (_previewCamera != null)
            _previewCamera.enabled = false;
        if (_previewSceneRoot != null)
            _previewSceneRoot.SetActive(false);
        if (s_activePreviewOwner == this)
        {
            if (_runtimePreviewImage != null)
                _runtimePreviewImage.texture = null;
            ShowIdlePlaceholder();
            ReleaseActivePreviewOwnership(this);
        }
    }

    void DisableContainerOpaqueBackground()
    {
        if (previewContainer == null) return;
        Image containerImage = previewContainer.GetComponent<Image>();
        if (containerImage != null)
        {
            containerImage.enabled = false;
            containerImage.raycastTarget = false;
        }
        Transform t = previewContainer.parent;
        while (t != null)
        {
            Image img = t.GetComponent<Image>();
            if (img != null)
            {
                img.enabled = false;
                img.raycastTarget = false;
            }
            t = t.parent;
        }
    }

    bool OwnsSharedPreviewContainer()
    {
        if (previewContainer == null)
            return true;
        int key = previewContainer.GetInstanceID();
        if (!s_containerOwners.TryGetValue(key, out RobotScenePreviewUi owner) || owner == null)
        {
            s_containerOwners[key] = this;
            return true;
        }
        if (owner == this)
            return true;
        if (!owner.isActiveAndEnabled)
        {
            s_containerOwners[key] = this;
            return true;
        }
        return false;
    }

    static Transform FindNamedChild(Transform parent, string childName)
    {
        if (parent == null)
            return null;
        for (int i = 0; i < parent.childCount; i++)
        {
            Transform child = parent.GetChild(i);
            if (child.name == childName)
                return child;
        }
        return null;
    }

    void PruneDuplicatePreviewChildren(GameObject keepRoot, string childName)
    {
        if (previewContainer == null || keepRoot == null)
            return;
        for (int i = previewContainer.childCount - 1; i >= 0; i--)
        {
            Transform child = previewContainer.GetChild(i);
            if (child.name == childName && child.gameObject != keepRoot)
                Destroy(child.gameObject);
        }
    }

    void EnsurePreviewImage()
    {
        if (previewContainer == null)
        {
            if (showDebugLog)
                Debug.LogWarning("[RobotScenePreviewUi] Preview Container is not assigned.");
            return;
        }

        DisableContainerOpaqueBackground();

        if (previewImage != null)
        {
            _runtimePreviewImage = previewImage;
            PruneDuplicatePreviewChildren(_runtimePreviewImage.gameObject, PreviewImageChildName);
            return;
        }

        if (_runtimePreviewImage == null)
        {
            Transform existing = FindNamedChild(previewContainer, PreviewImageChildName);
            if (existing != null)
                _runtimePreviewImage = existing.GetComponent<RawImage>();
        }

        if (_runtimePreviewImage != null)
        {
            previewImage = _runtimePreviewImage;
            PruneDuplicatePreviewChildren(_runtimePreviewImage.gameObject, PreviewImageChildName);
            return;
        }

        var go = new GameObject(PreviewImageChildName, typeof(RectTransform));
        go.transform.SetParent(previewContainer, false);
        var rt = go.GetComponent<RectTransform>();
        rt.anchorMin = Vector2.zero;
        rt.anchorMax = Vector2.one;
        rt.offsetMin = Vector2.zero;
        rt.offsetMax = Vector2.zero;

        _runtimePreviewImage = go.AddComponent<RawImage>();
        _runtimePreviewImage.color = Color.white;
        _runtimePreviewImage.raycastTarget = true;
        previewImage = _runtimePreviewImage;
    }

    void EnsurePlaceholderBackground()
    {
        if (previewContainer == null) return;

        if (_placeholderRoot == null)
        {
            Transform existing = FindNamedChild(previewContainer, PreviewPlaceholderChildName);
            if (existing != null)
            {
                _placeholderRoot = existing.gameObject;
                _placeholderBackground = _placeholderRoot.GetComponent<Image>();
            }
        }

        if (_placeholderRoot == null)
        {
            _placeholderRoot = new GameObject(PreviewPlaceholderChildName, typeof(RectTransform));
            _placeholderRoot.transform.SetParent(previewContainer, false);
            var prt = _placeholderRoot.GetComponent<RectTransform>();
            prt.anchorMin = Vector2.zero;
            prt.anchorMax = Vector2.one;
            prt.offsetMin = Vector2.zero;
            prt.offsetMax = Vector2.zero;
            _placeholderBackground = _placeholderRoot.AddComponent<Image>();
            _placeholderBackground.raycastTarget = false;
            Texture2D tex = Texture2D.whiteTexture;
            _placeholderBackground.sprite = Sprite.Create(
                tex,
                new Rect(0, 0, tex.width, tex.height),
                new Vector2(0.5f, 0.5f));
            ApplyIdlePlaceholderColor();
        }
        else
        {
            ApplyIdlePlaceholderColor();
        }

        PruneDuplicatePreviewChildren(_placeholderRoot, PreviewPlaceholderChildName);
    }

    void ApplyIdlePlaceholderColor()
    {
        if (_placeholderBackground == null) return;
        Color c = idleBackgroundColor;
        if (c.a < 0.99f)
            c = new Color(0.08f, 0.08f, 0.09f, 1f);
        _placeholderBackground.color = c;
    }

    void ApplyTransparentPlaceholderColor()
    {
        ApplyIdlePlaceholderColor();
    }

    void ShowIdlePlaceholder()
    {
        if (previewContainer == null) return;

        EnsurePreviewImage();
        EnsurePlaceholderBackground();
        previewContainer.gameObject.SetActive(true);

        if (_placeholderRoot != null)
        {
            _placeholderRoot.SetActive(true);
            ApplyTransparentPlaceholderColor();
        }

        if (_runtimePreviewImage != null)
            _runtimePreviewImage.gameObject.SetActive(false);
    }

    void ShowLivePreview()
    {
        if (previewContainer == null) return;
        if (s_activePreviewOwner != null && s_activePreviewOwner != this)
            return;

        previewContainer.gameObject.SetActive(true);
        DisableContainerOpaqueBackground();

        if (_placeholderRoot != null)
            _placeholderRoot.SetActive(false);

        if (_runtimePreviewImage != null)
        {
            _runtimePreviewImage.gameObject.SetActive(true);
            _runtimePreviewImage.enabled = true;
            _runtimePreviewImage.color = Color.white;
            _runtimePreviewImage.material = null;
            _runtimePreviewImage.rectTransform.SetAsLastSibling();
        }
    }

    void ApplyOrbitCameraPose()
    {
        if (_previewCamera == null || _orbitDistance <= 0f)
            return;

        float yawRad = _orbitYawDegrees * Mathf.Deg2Rad;
        float pitchRad = orbitPitchDegrees * Mathf.Deg2Rad;
        float cosPitch = Mathf.Cos(pitchRad);
        Vector3 offset = new Vector3(
            cosPitch * Mathf.Sin(yawRad),
            Mathf.Sin(pitchRad),
            cosPitch * Mathf.Cos(yawRad)) * _orbitDistance;

        _previewCamera.transform.position = _orbitCenter + offset;
        _previewCamera.transform.LookAt(_orbitCenter);
        _previewCamera.backgroundColor = OpaquePreviewClearColor;
    }

    void ShowWaitingForMeshPlaceholder()
    {
        if (previewContainer == null) return;

        EnsurePreviewImage();
        EnsurePlaceholderBackground();
        previewContainer.gameObject.SetActive(true);

        if (_placeholderRoot != null)
        {
            _placeholderRoot.SetActive(true);
            if (_placeholderBackground != null)
                _placeholderBackground.color = waitingForMeshColor;
        }

        if (_runtimePreviewImage != null)
            _runtimePreviewImage.gameObject.SetActive(false);
    }

    void BindRenderTextureToUi()
    {
        if (s_activePreviewOwner != this) return;
        if (_runtimePreviewImage == null || _renderTexture == null) return;
        _runtimePreviewImage.texture = _renderTexture;
        _runtimePreviewImage.uvRect = new Rect(0, 0, 1, 1);
    }

    void EnsurePreviewScene()
    {
        if (_previewSceneRoot == null)
        {
            _previewSceneRoot = new GameObject("RobotPreviewScene");
            _previewSceneRoot.transform.SetParent(transform, false);
            ApplyPreviewLayerToSceneRoot();
        }

        if (_previewCamera == null)
        {
            var camGo = new GameObject("RobotPreviewCamera");
            camGo.transform.SetParent(transform, false);
            _previewCamera = camGo.AddComponent<Camera>();
            _previewCamera.clearFlags = CameraClearFlags.SolidColor;
            _previewCamera.backgroundColor = OpaquePreviewClearColor;
            _previewCamera.fieldOfView = previewFieldOfView;
            _previewCamera.nearClipPlane = 0.01f;
            _previewCamera.farClipPlane = 100f;
            _previewCamera.depth = 0f;
            _previewCamera.allowHDR = false;
            _previewCamera.enabled = true;
            EnsureRenderPipelineCameraData(_previewCamera);
        }

        ApplyPreviewLayerToCamera();
        EnsurePreviewLights();
    }

    void ApplyPreviewLayerToSceneRoot()
    {
        if (_previewSceneRoot == null) return;
        if (_previewLayer <= 0)
            _previewLayer = ComputeInstancePreviewLayer();
        SetLayerRecursively(_previewSceneRoot, _previewLayer);
    }

    void ApplyPreviewLayerToCamera()
    {
        if (_previewCamera == null) return;
        if (_previewLayer <= 0)
            _previewLayer = ComputeInstancePreviewLayer();
        _previewCamera.cullingMask = 1 << _previewLayer;
    }

    void EnsurePreviewLights()
    {
        if (_previewSceneRoot == null) return;

        if (_keyLight == null)
        {
            var keyGo = new GameObject("RobotPreviewKeyLight");
            keyGo.transform.SetParent(_previewSceneRoot.transform, false);
            SetLayerRecursively(keyGo, _previewLayer);
            _keyLight = keyGo.AddComponent<Light>();
            _keyLight.type = LightType.Directional;
            _keyLight.shadows = LightShadows.Soft;
            _keyLight.shadowStrength = 0.65f;
            _keyLight.cullingMask = 1 << _previewLayer;
        }

        if (_fillLight == null)
        {
            var fillGo = new GameObject("RobotPreviewFillLight");
            fillGo.transform.SetParent(_previewSceneRoot.transform, false);
            SetLayerRecursively(fillGo, _previewLayer);
            _fillLight = fillGo.AddComponent<Light>();
            _fillLight.type = LightType.Directional;
            _fillLight.shadows = LightShadows.None;
            _fillLight.cullingMask = 1 << _previewLayer;
        }

        _keyLight.color = keyLightColor;
        _keyLight.intensity = keyLightIntensity;
        _fillLight.color = fillLightColor;
        _fillLight.intensity = fillLightIntensity;
    }

    int RebuildPreviewMeshes()
    {
        if (_previewSceneRoot == null) return 0;

        for (int i = _previewSceneRoot.transform.childCount - 1; i >= 0; i--)
        {
            var child = _previewSceneRoot.transform.GetChild(i);
            if (child.name == "RobotPreviewKeyLight" || child.name == "RobotPreviewFillLight")
                continue;
            Destroy(child.gameObject);
        }

        _rendererScratch.Clear();
        var sources = new List<MeshRenderer>();
        for (int i = 0; i < _robotEntityScratch.Count; i++)
        {
            GameObject entityRoot = sync.GetEntityGameObject(_robotEntityScratch[i]);
            if (entityRoot == null) continue;
            entityRoot.GetComponentsInChildren(true, _rendererScratch);
            for (int r = 0; r < _rendererScratch.Count; r++)
            {
                if (_rendererScratch[r] is MeshRenderer meshRenderer && !ShouldSkipPreviewClone(meshRenderer))
                    sources.Add(meshRenderer);
            }
        }

        _previewBoundsCenter = ComputeSourceBoundsCenter(sources);
        for (int i = 0; i < sources.Count; i++)
            CloneMeshRenderer(sources[i]);

        PositionPreviewLights();
        return sources.Count;
    }

    static Vector3 ComputeSourceBoundsCenter(List<MeshRenderer> sources)
    {
        Bounds bounds = new Bounds();
        bool first = true;
        for (int i = 0; i < sources.Count; i++)
        {
            if (sources[i] == null) continue;
            if (first)
            {
                bounds = sources[i].bounds;
                first = false;
            }
            else
            {
                bounds.Encapsulate(sources[i].bounds);
            }
        }
        return first ? Vector3.zero : bounds.center;
    }

    void CloneMeshRenderer(MeshRenderer source)
    {
        if (ShouldSkipPreviewClone(source))
            return;

        MeshFilter srcFilter = source.GetComponent<MeshFilter>();
        if (srcFilter == null || srcFilter.sharedMesh == null) return;

        var clone = new GameObject("PreviewMesh_" + source.name);
        clone.transform.SetParent(_previewSceneRoot.transform, false);
        clone.layer = _previewLayer;

        Vector3 worldPos = source.transform.position;
        Quaternion worldRot = source.transform.rotation;
        Vector3 worldScale = source.transform.lossyScale;

        clone.transform.position = worldPos - _previewBoundsCenter;
        clone.transform.rotation = worldRot;
        clone.transform.localScale = worldScale;

        var mf = clone.AddComponent<MeshFilter>();
        mf.sharedMesh = srcFilter.sharedMesh;

        var mr = clone.AddComponent<MeshRenderer>();
        mr.shadowCastingMode = ShadowCastingMode.On;
        mr.receiveShadows = true;
        Material mat = CreatePreviewMaterial(source);
        mr.sharedMaterial = mat;
    }

    /// <summary>
    /// Tactile probe-matrix meshes are parented under finger links; never clone them into robot preview.
    /// </summary>
    static bool ShouldSkipPreviewClone(Renderer renderer)
    {
        if (renderer == null)
            return true;

        int layer = renderer.gameObject.layer;
        if (layer == TactileProbeGenesisVisual.ProbeMatrixLayer || layer == 28)
            return true;

        Transform t = renderer.transform;
        while (t != null)
        {
            string n = t.name;
            if (n.StartsWith("UnisisTactileMatrix")
                || n == "ProbeMatrix"
                || n.StartsWith("M_")
                || n.StartsWith("A_")
                || n == "Shaft"
                || n == "Head")
                return true;
            t = t.parent;
        }

        return false;
    }

    Material CreatePreviewMaterial(MeshRenderer source)
    {
        Material mat = source.material != null
            ? new Material(source.material)
            : source.sharedMaterial != null
                ? new Material(source.sharedMaterial)
                : CreateFallbackLitMaterial();
        DisableEmission(mat);
        return mat;
    }

    static Material CreateFallbackLitMaterial()
    {
        Shader s = Shader.Find("Universal Render Pipeline/Lit");
        if (s == null) s = Shader.Find("Standard");
        return s != null ? new Material(s) : null;
    }

    static void DisableEmission(Material mat)
    {
        if (mat == null) return;
        if (mat.IsKeywordEnabled("_EMISSION"))
            mat.DisableKeyword("_EMISSION");
        if (mat.HasProperty("_EmissionColor"))
            mat.SetColor("_EmissionColor", Color.black);
    }

    void PositionPreviewLights()
    {
        Bounds bounds = CalculatePreviewBounds();
        if (bounds.size.sqrMagnitude < 1e-8f)
            return;

        Vector3 center = bounds.center;
        float radius = Mathf.Max(bounds.extents.magnitude, 0.05f);

        if (_keyLight != null)
        {
            Transform t = _keyLight.transform;
            t.position = center + new Vector3(radius * 1.4f, radius * 2.2f, -radius * 1.6f);
            t.rotation = Quaternion.LookRotation((center - t.position).normalized, Vector3.up);
        }

        if (_fillLight != null)
        {
            Transform t = _fillLight.transform;
            t.position = center + new Vector3(-radius * 1.2f, radius * 0.8f, radius * 1.4f);
            t.rotation = Quaternion.LookRotation((center - t.position).normalized, Vector3.up);
        }
    }

    Bounds CalculatePreviewBounds()
    {
        Bounds bounds = new Bounds();
        bool first = true;
        if (_previewSceneRoot == null) return bounds;

        var renderers = _previewSceneRoot.GetComponentsInChildren<Renderer>();
        for (int i = 0; i < renderers.Length; i++)
        {
            Renderer r = renderers[i];
            if (r == null || !(r is MeshRenderer)) continue;
            if (first)
            {
                bounds = r.bounds;
                first = false;
            }
            else
            {
                bounds.Encapsulate(r.bounds);
            }
        }
        return bounds;
    }

    void FramePreviewCamera()
    {
        if (_previewCamera == null || _previewSceneRoot == null) return;

        Bounds bounds = CalculatePreviewBounds();
        if (bounds.size.sqrMagnitude < 1e-8f) return;

        Vector3 center = bounds.center;
        float radius = bounds.extents.magnitude * (1f + frameBoundsPadding);
        radius = Mathf.Max(radius, 0.08f);

        float halfFovRad = previewFieldOfView * 0.5f * Mathf.Deg2Rad;
        float distance = radius / Mathf.Sin(halfFovRad);
        distance = Mathf.Max(distance, radius * 1.05f);
        distance *= Mathf.Max(0.2f, cameraDistanceScale);

        _orbitCenter = center;
        _orbitDistance = distance;
        _orbitYawDegrees = 0f;
        _previewCamera.fieldOfView = previewFieldOfView;
        _previewCamera.backgroundColor = OpaquePreviewClearColor;
        ApplyOrbitCameraPose();
    }

    void ClearRenderTextureToTransparent()
    {
        if (_renderTexture == null || !_renderTexture.IsCreated()) return;
        RenderTexture prev = RenderTexture.active;
        RenderTexture.active = _renderTexture;
        GL.Clear(true, true, OpaquePreviewClearColor);
        RenderTexture.active = prev;
    }

    void ForceRenderPreview()
    {
        if (s_activePreviewOwner != this) return;
        if (_previewCamera == null || _renderTexture == null) return;
        _previewCamera.targetTexture = _renderTexture;
        _previewCamera.backgroundColor = OpaquePreviewClearColor;
        ClearRenderTextureToTransparent();
        _previewCamera.Render();
    }

    static void EnsureRenderPipelineCameraData(Camera camera)
    {
        if (camera == null || GraphicsSettings.currentRenderPipeline == null) return;

        const string urpTypeName = "UnityEngine.Rendering.Universal.UniversalAdditionalCameraData, Unity.RenderPipelines.Universal.Runtime";
        System.Type urpType = System.Type.GetType(urpTypeName);
        if (urpType == null) return;
        if (camera.GetComponent(urpType) != null) return;
        var data = camera.gameObject.AddComponent(urpType);
        TrySetUrpCameraRenderShadows(data, urpType);
    }

    static void TrySetUrpCameraRenderShadows(Component urpCameraData, System.Type urpType)
    {
        if (urpCameraData == null || urpType == null) return;
        var prop = urpType.GetProperty("renderShadows");
        if (prop != null && prop.CanWrite)
            prop.SetValue(urpCameraData, true);
    }

    void AllocateOrResizeRenderTexture()
    {
        if (_previewCamera == null || _runtimePreviewImage == null || previewContainer == null)
            return;

        Vector2 size = previewContainer.rect.size;
        if (size.x < 4f || size.y < 4f)
            size = new Vector2(320f, 240f);

        int w = Mathf.Clamp(Mathf.RoundToInt(size.x * renderTextureScale), 64, 1920);
        int h = Mathf.Clamp(Mathf.RoundToInt(size.y * renderTextureScale), 64, 1080);

        if (_renderTexture != null && _renderTexture.width == w && _renderTexture.height == h)
        {
            _previewCamera.targetTexture = _renderTexture;
            BindRenderTextureToUi();
            ForceRenderPreview();
            return;
        }

        if (_renderTexture != null)
        {
            _renderTexture.Release();
            Destroy(_renderTexture);
        }

        _renderTexture = new RenderTexture(w, h, 24, RenderTextureFormat.ARGB32);
        _renderTexture.name = "RobotScenePreviewRT";
        _renderTexture.Create();
        _previewCamera.targetTexture = _renderTexture;
        BindRenderTextureToUi();
        ForceRenderPreview();
    }

    void ExcludePreviewLayerFromMainCamera()
    {
        if (_mainCamera == null && sync != null)
        {
            Camera[] cams = sync.GetComponentsInChildren<Camera>(true);
            for (int i = 0; i < cams.Length; i++)
            {
                if (cams[i] == null || cams[i] == _previewCamera || cams[i].targetTexture != null)
                    continue;
                _mainCamera = cams[i];
                break;
            }
        }
        if (_mainCamera == null)
            _mainCamera = Camera.main;
        if (_mainCamera == null) return;
        if (_mainCameraOriginalCullingMask < 0)
            _mainCameraOriginalCullingMask = _mainCamera.cullingMask;
        for (int layer = PreviewLayerBase; layer < PreviewLayerBase + PreviewLayerSlotCount; layer++)
            _mainCamera.cullingMask &= ~(1 << layer);
        _mainCamera.cullingMask &= ~(1 << TactileProbeGenesisVisual.ProbeMatrixLayer);
    }

    void RestoreMainCameraCullingMask()
    {
        if (_mainCamera != null && _mainCameraOriginalCullingMask >= 0)
        {
            _mainCamera.cullingMask = _mainCameraOriginalCullingMask;
            _mainCameraOriginalCullingMask = -1;
        }
    }

    void SetContainerVisible(bool visible)
    {
        if (previewContainer == null) return;
        previewContainer.gameObject.SetActive(visible);
    }

    void TearDownPreview()
    {
        _previewRenderActive = false;
        ReleaseActivePreviewOwnership(this);
        RestoreMainCameraCullingMask();
        if (_renderTexture != null)
        {
            if (_previewCamera != null)
                _previewCamera.targetTexture = null;
            if (_runtimePreviewImage != null)
                _runtimePreviewImage.texture = null;
            _renderTexture.Release();
            Destroy(_renderTexture);
            _renderTexture = null;
        }

        if (_previewCamera != null)
        {
            Destroy(_previewCamera.gameObject);
            _previewCamera = null;
        }

        if (_previewSceneRoot != null)
        {
            Destroy(_previewSceneRoot);
            _previewSceneRoot = null;
        }

        _keyLight = null;
        _fillLight = null;

        ShowIdlePlaceholder();
    }

    static void SetLayerRecursively(GameObject go, int layer)
    {
        if (go == null) return;
        go.layer = layer;
        Transform t = go.transform;
        for (int i = 0; i < t.childCount; i++)
            SetLayerRecursively(t.GetChild(i).gameObject, layer);
    }
}
