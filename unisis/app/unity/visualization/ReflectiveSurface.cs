using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;

/// <summary>
/// Planar mirror aligned with Unity URP Mirror.cs (reflection matrix + Terathon oblique clip).
/// Mirror plane = this transform position + transform.up (rotate the object so green Y sticks out of the face).
/// </summary>
[DisallowMultipleComponent]
[RequireComponent(typeof(Renderer))]
[DefaultExecutionOrder(500)]
public sealed class ReflectiveSurface : MonoBehaviour
{
    const string ShaderName = "Unisis/ReflectiveSurfaceURP";
    const string CamChildName = "PlanarReflectionCamera";
    const int DefaultTextureSize = 512;
    const int LegacyDefaultTextureSize = 1024;
    const int PreviousDefaultTextureSize = 256;

    [Header("Mirror blend")]
    [Range(0f, 1f)]
    public float reflectionStrength = 0.85f;

    public bool debugReflectionOnly;

    [Header("Surface look")]
    [Tooltip("Leave empty: uses whatever material is already on Mesh Renderer. Only fill this to override.")]
    public Material surfaceMaterial;

    [Header("Targets")]
    [Tooltip("Sync builds mesh on child Geom_* objects. Enable to apply reflective materials to child MeshRenderers.")]
    public bool includeChildMeshRenderers = true;

    [Header("Mirror plane")]
    [Tooltip("Offset along transform.up from pivot.")]
    public float planeOffset = 0.001f;

    [Header("Capture")]
    [Tooltip("Reflection RT height in pixels. 512 default; higher = sharper but slower.")]
    public int textureSize = DefaultTextureSize;

    public LayerMask reflectionLayers = ~0;
    public bool includeSyncSceneLayers = true;
    public bool hideSelfDuringCapture = true;

    [Header("Performance")]
    [Tooltip("1 = every frame. 2 = every other frame, etc.")]
    [Range(1, 8)]
    public int updateEveryNFrames = 1;

    [Tooltip("Skip reflection capture when off-screen (isVisible). Off by default so god-view / far cameras still get reflections.")]
    public bool pauseWhenNotVisible;

    [Tooltip("0 = no limit.")]
    public float maxReflectionDistance;

    public bool renderShadowsInReflection;

    [Tooltip("Also render in Scene view (doubles work while editing).")]
    public bool renderInSceneView;

    [Header("Camera")]
    public Camera sourceCamera;

    [Header("Timing")]
    public bool reapplyAfterMeshSync = true;
    public float reapplyDelaySeconds = 2f;
    public bool showDebugLog;

    readonly List<Renderer> _targets = new List<Renderer>(4);
    readonly Dictionary<Renderer, Material[]> _originalSharedByRenderer = new Dictionary<Renderer, Material[]>();
    readonly Dictionary<Renderer, Material[]> _appliedByRenderer = new Dictionary<Renderer, Material[]>();

    Renderer _renderer;
    Camera _reflectionCamera;
    UniversalAdditionalCameraData _reflectionUrp;
    RenderTexture _reflectionRT;
    MaterialPropertyBlock _propertyBlock;
    Matrix4x4 _reflectionView;
    Matrix4x4 _reflectionProj;
    int _rtWidth;
    int _rtHeight;
    bool _applied;
    bool _insideRendering;
    int _updateFrameCounter;
    Coroutine _reapplyRoutine;
    Camera _cachedOwningCamera;

    static readonly int ReflectionTexId = Shader.PropertyToID("_ReflectionTex");
    static readonly int ReflectionStrengthId = Shader.PropertyToID("_ReflectionStrength");
    static readonly int DebugReflectionOnlyId = Shader.PropertyToID("_DebugReflectionOnly");
    static readonly int ReflectionViewId = Shader.PropertyToID("_ReflectionView");
    static readonly int ReflectionProjId = Shader.PropertyToID("_ReflectionProj");

    void Awake()
    {
        _propertyBlock = new MaterialPropertyBlock();
    }

    void OnEnable()
    {
        if (textureSize == LegacyDefaultTextureSize || textureSize == PreviousDefaultTextureSize)
            textureSize = DefaultTextureSize;

        RenderPipelineManager.beginCameraRendering += OnBeginCameraRendering;
        UnisisFocusModeInput.SceneFocusEntered += OnViewportLayoutChanged;
        UnisisFocusModeInput.GodViewEntered += OnViewportLayoutChanged;
        ApplyMaterials();
        if (Application.isPlaying)
        {
            // Run once after layout/dimmer/mesh sync; not tied to scene-focus only.
            OnViewportLayoutChanged();
            if (reapplyAfterMeshSync && reapplyDelaySeconds > 0f)
            {
                if (_reapplyRoutine != null)
                    StopCoroutine(_reapplyRoutine);
                _reapplyRoutine = StartCoroutine(ReapplyDelayed());
            }
        }
    }

    void OnDisable()
    {
        RenderPipelineManager.beginCameraRendering -= OnBeginCameraRendering;
        UnisisFocusModeInput.SceneFocusEntered -= OnViewportLayoutChanged;
        UnisisFocusModeInput.GodViewEntered -= OnViewportLayoutChanged;
        if (_reapplyRoutine != null)
        {
            StopCoroutine(_reapplyRoutine);
            _reapplyRoutine = null;
        }
        if (_reapplyAfterViewportChange != null)
        {
            StopCoroutine(_reapplyAfterViewportChange);
            _reapplyAfterViewportChange = null;
        }
        SetTargetsEnabled(true);
        Teardown();
    }

    void OnDestroy() => Teardown();

    /// <summary>Re-apply reflective materials after Sync mesh rebuilds child renderers.</summary>
    public static void RefreshAllInScene()
    {
        ReflectiveSurface[] surfaces = FindObjectsOfType<ReflectiveSurface>(true);
        for (int i = 0; i < surfaces.Length; i++)
        {
            if (surfaces[i] != null && surfaces[i].isActiveAndEnabled)
                surfaces[i].ApplyMaterials();
        }
    }

    void OnBeginCameraRendering(ScriptableRenderContext context, Camera camera)
    {
        if (!_applied || _insideRendering || _reflectionCamera == null || _reflectionRT == null)
            return;
        if (camera == _reflectionCamera)
            return;
        if (camera.cameraType == CameraType.SceneView)
        {
            if (!renderInSceneView)
                return;
        }
        else if (camera.cameraType != CameraType.Game)
        {
            return;
        }

        if (reflectionStrength <= 0.001f && !debugReflectionOnly)
            return;

        if (!IsOurViewportCamera(camera))
            return;

        Camera captureCamera = ResolveOwningViewportCamera();
        if (captureCamera == null)
            return;

        EnsureStillApplied();

        if (ShouldUpdateReflection(captureCamera))
            RenderPlanarReflection(context, captureCamera);

        PushMaterialProperties();
    }

    /// <summary>
    /// Lightweight refresh after god-view / scene-focus layout changes.
    /// Does not rebuild materials or touch shader blend — only re-binds RT + matrices.
    /// </summary>
    public void RefreshAfterViewportChange()
    {
        _cachedOwningCamera = null;
        _updateFrameCounter = 0;
        if (!isActiveAndEnabled)
            return;

        EnsureStillApplied();
        if (_reflectionRT != null)
            PushMaterialProperties();
    }

    void OnViewportLayoutChanged()
    {
        if (!isActiveAndEnabled)
            return;

        if (_reapplyAfterViewportChange != null)
            StopCoroutine(_reapplyAfterViewportChange);
        _reapplyAfterViewportChange = StartCoroutine(ReapplyAfterViewportChange());
    }

    Coroutine _reapplyAfterViewportChange;

    IEnumerator ReapplyAfterViewportChange()
    {
        // Run after UnisisSceneFocusDimmer / camera fly finish the same frame's layout work.
        yield return null;
        RefreshAfterViewportChange();
        _reapplyAfterViewportChange = null;
    }

    bool IsOurViewportCamera(Camera camera)
    {
        if (camera == null || camera == _reflectionCamera)
            return false;

        Camera owner = ResolveOwningViewportCamera();
        return owner != null && camera == owner;
    }

    static bool IsUtilityCamera(Camera camera)
    {
        if (camera == null || !camera.enabled)
            return true;
        if (camera.targetTexture != null)
            return true;
        if (camera.name == CamChildName || camera.name.Contains("PlanarReflection"))
            return true;
        return false;
    }

    Camera ResolveOwningViewportCamera()
    {
        if (sourceCamera != null && sourceCamera.enabled && sourceCamera.gameObject.activeInHierarchy)
            return sourceCamera;

        if (_cachedOwningCamera != null && _cachedOwningCamera.enabled
            && _cachedOwningCamera.gameObject.activeInHierarchy && !IsUtilityCamera(_cachedOwningCamera))
            return _cachedOwningCamera;

        Sync sync = GetComponentInParent<Sync>();
        if (sync != null)
        {
            PiPFullscreenToggle[] pips = sync.GetComponentsInChildren<PiPFullscreenToggle>(true);
            for (int i = 0; i < pips.Length; i++)
            {
                Camera pipCam = pips[i] != null ? pips[i].targetCamera : null;
                if (pipCam != null && !IsUtilityCamera(pipCam))
                {
                    _cachedOwningCamera = pipCam;
                    return pipCam;
                }
            }

            Camera[] cams = sync.GetComponentsInChildren<Camera>(true);
            Camera best = null;
            float bestArea = -1f;
            for (int i = 0; i < cams.Length; i++)
            {
                Camera cam = cams[i];
                if (IsUtilityCamera(cam))
                    continue;

                Rect pr = cam.pixelRect;
                float area = pr.width * pr.height;
                if (area > bestArea)
                {
                    bestArea = area;
                    best = cam;
                }
            }

            if (best != null)
            {
                _cachedOwningCamera = best;
                return best;
            }
        }

        if (UnisisFocusModeInput.LastViewCamera != null && !IsUtilityCamera(UnisisFocusModeInput.LastViewCamera))
            return UnisisFocusModeInput.LastViewCamera;

        return Camera.main;
    }

    bool ShouldUpdateReflection(Camera source)
    {
        if (_renderer == null)
            _renderer = GetComponent<Renderer>();

        if (debugReflectionOnly)
            return true;

        if (pauseWhenNotVisible && source != null && !IsVisibleToCamera(source))
            return false;

        if (maxReflectionDistance > 0f && source != null)
        {
            float dist = Vector3.Distance(source.transform.position, transform.position);
            if (dist > maxReflectionDistance)
                return false;
        }

        _updateFrameCounter++;
        return _updateFrameCounter % Mathf.Max(1, updateEveryNFrames) == 0;
    }

    bool IsVisibleToCamera(Camera camera)
    {
        if (camera == null)
            return AnyTargetVisible();

        RebuildTargetList();
        Plane[] planes = GeometryUtility.CalculateFrustumPlanes(camera);
        for (int i = 0; i < _targets.Count; i++)
        {
            Renderer r = _targets[i];
            if (r == null || !r.enabled)
                continue;
            if (r.isVisible)
                return true;
            if (GeometryUtility.TestPlanesAABB(planes, r.bounds))
                return true;
        }
        return false;
    }

    bool AnyTargetVisible()
    {
        RebuildTargetList();
        for (int i = 0; i < _targets.Count; i++)
        {
            Renderer r = _targets[i];
            if (r != null && r.enabled && r.isVisible)
                return true;
        }
        return false;
    }

    IEnumerator ReapplyDelayed()
    {
        yield return new WaitForSeconds(reapplyDelaySeconds);
        ApplyMaterials();
        yield return new WaitForSeconds(reapplyDelaySeconds);
        ApplyMaterials();
        _reapplyRoutine = null;
    }

    public void ApplyMaterials()
    {
        _renderer = GetComponent<Renderer>();
        Shader shader = Shader.Find(ShaderName);
        if (shader == null)
        {
            Debug.LogError("[ReflectiveSurface] Shader not found: Unisis/ReflectiveSurfaceURP");
            return;
        }

        RebuildTargetList();
        if (_targets.Count == 0)
            return;

        DestroyAppliedMaterialInstances();

        _cachedOwningCamera = null;
        EnsureReflectionResources(ResolveOwningViewportCamera());
        BuildLayerMask();

        for (int t = 0; t < _targets.Count; t++)
        {
            Renderer target = _targets[t];
            if (target == null)
                continue;

            Material[] onRenderer = target.sharedMaterials;
            if (onRenderer == null || onRenderer.Length == 0)
                continue;

            if (!_originalSharedByRenderer.ContainsKey(target) || !UsesAppliedMaterials(target, onRenderer))
                _originalSharedByRenderer[target] = onRenderer;

            Material[] originals = _originalSharedByRenderer[target];
            var applied = new Material[originals.Length];
            for (int i = 0; i < originals.Length; i++)
            {
                Material template = surfaceMaterial != null ? surfaceMaterial : originals[i];
                applied[i] = CreateReflectiveMaterial(shader, template, reflectionStrength);
            }

            target.SetPropertyBlock(null);
            target.sharedMaterials = applied;
            _appliedByRenderer[target] = applied;
        }

        _applied = true;
        PushMaterialProperties();
    }

    void RebuildTargetList()
    {
        _targets.Clear();
        if (_renderer == null)
            _renderer = GetComponent<Renderer>();
        if (_renderer != null)
            _targets.Add(_renderer);

        if (!includeChildMeshRenderers)
            return;

        MeshRenderer[] children = GetComponentsInChildren<MeshRenderer>(true);
        for (int i = 0; i < children.Length; i++)
        {
            MeshRenderer child = children[i];
            if (child != null && child != _renderer && !_targets.Contains(child))
                _targets.Add(child);
        }
    }

    bool UsesAppliedMaterials(Renderer target, Material[] materials)
    {
        if (!_appliedByRenderer.TryGetValue(target, out Material[] applied) || materials == null)
            return false;
        if (materials.Length != applied.Length)
            return false;
        for (int i = 0; i < materials.Length; i++)
        {
            if (materials[i] != applied[i])
                return false;
        }
        return true;
    }

    void EnsureStillApplied()
    {
        RebuildTargetList();
        for (int i = 0; i < _targets.Count; i++)
        {
            Renderer target = _targets[i];
            if (target == null)
                continue;
            Material[] current = target.sharedMaterials;
            if (current == null || current.Length == 0)
                continue;
            if (!_appliedByRenderer.TryGetValue(target, out Material[] applied) || applied == null || applied.Length == 0)
            {
                ApplyMaterials();
                return;
            }
            if (current[0] != applied[0])
            {
                ApplyMaterials();
                return;
            }
        }
    }

    void BuildLayerMask()
    {
        if (!includeSyncSceneLayers)
            return;
        reflectionLayers |= (1 << gameObject.layer);
        Sync sync = GetComponentInParent<Sync>();
        if (sync != null)
            reflectionLayers |= (1 << sync.gameObject.layer);
        reflectionLayers |= 1 << 0;
    }

    void Teardown()
    {
        RenderPipelineManager.beginCameraRendering -= OnBeginCameraRendering;
        RestoreOriginalMaterials();
        DestroyAppliedMaterialInstances();
        if (_reflectionCamera != null)
        {
            DestroyImmediate(_reflectionCamera.gameObject);
            _reflectionCamera = null;
            _reflectionUrp = null;
        }
        if (_reflectionRT != null)
        {
            _reflectionRT.Release();
            DestroyImmediate(_reflectionRT);
            _reflectionRT = null;
        }
    }

    void RestoreOriginalMaterials()
    {
        if (!_applied)
            return;
        foreach (var kv in _originalSharedByRenderer)
        {
            if (kv.Key != null && kv.Value != null)
                kv.Key.sharedMaterials = kv.Value;
        }
    }

    void DestroyAppliedMaterialInstances()
    {
        foreach (var kv in _appliedByRenderer)
        {
            Material[] applied = kv.Value;
            if (applied == null)
                continue;
            for (int i = 0; i < applied.Length; i++)
            {
                if (applied[i] != null)
                    DestroyImmediate(applied[i]);
            }
            if (kv.Key != null)
                kv.Key.SetPropertyBlock(null);
        }
        _appliedByRenderer.Clear();
        _applied = false;
    }

    void EnsureReflectionResources(Camera source)
    {
        int height = Mathf.Clamp(textureSize, 256, 2048);
        if (source != null && source.pixelHeight > 0)
        {
            int screenBased = Mathf.RoundToInt(source.pixelHeight * 0.85f);
            height = Mathf.Clamp(Mathf.Max(height, screenBased), 256, 2048);
        }

        float aspect = 1f;
        if (source != null && source.pixelHeight > 0)
            aspect = (float)source.pixelWidth / source.pixelHeight;
        int width = Mathf.Clamp(Mathf.RoundToInt(height * aspect), 256, 2048);

        if (_reflectionRT == null || _rtWidth != width || _rtHeight != height)
        {
            if (_reflectionRT != null)
            {
                _reflectionRT.Release();
                DestroyImmediate(_reflectionRT);
            }
            _reflectionRT = new RenderTexture(width, height, 16, RenderTextureFormat.ARGB32)
            {
                name = "PlanarReflection_" + name,
                wrapMode = TextureWrapMode.Clamp,
                filterMode = FilterMode.Bilinear,
                anisoLevel = 4,
                useMipMap = false,
                autoGenerateMips = false,
            };
            _reflectionRT.Create();
            _rtWidth = width;
            _rtHeight = height;
        }

        if (_reflectionCamera == null)
        {
            var camGo = new GameObject(CamChildName);
            camGo.hideFlags = HideFlags.HideAndDontSave;
            _reflectionCamera = camGo.AddComponent<Camera>();
            _reflectionUrp = camGo.AddComponent<UniversalAdditionalCameraData>();
        }

        _reflectionUrp.renderType = CameraRenderType.Base;
        _reflectionUrp.requiresColorTexture = false;
        _reflectionUrp.requiresDepthTexture = false;
        _reflectionUrp.renderShadows = renderShadowsInReflection;
        _reflectionUrp.renderPostProcessing = false;

        _reflectionCamera.enabled = false;
        _reflectionCamera.targetTexture = _reflectionRT;
        _reflectionCamera.stereoTargetEye = StereoTargetEyeMask.None;
        _reflectionCamera.allowHDR = false;
        _reflectionCamera.allowMSAA = false;
        _reflectionCamera.forceIntoRenderTexture = true;
    }

    void CopyCameraSettings(Camera src, Camera dst)
    {
        dst.clearFlags = src.clearFlags;
        dst.backgroundColor = src.backgroundColor;
        dst.cullingMask = reflectionLayers;
        dst.nearClipPlane = src.nearClipPlane;
        dst.farClipPlane = src.farClipPlane;
        dst.orthographic = src.orthographic;
        dst.fieldOfView = src.fieldOfView;
        dst.orthographicSize = src.orthographicSize;
        dst.aspect = (float)_rtWidth / _rtHeight;
    }

    void RenderPlanarReflection(ScriptableRenderContext context, Camera source)
    {
        if (source == null || _reflectionCamera == null)
            return;

        EnsureReflectionResources(source);

        Vector3 planePos = transform.position + transform.up * planeOffset;
        Vector3 planeNormal = transform.up.normalized;

        CopyCameraSettings(source, _reflectionCamera);
        _reflectionCamera.targetTexture = _reflectionRT;
        if (_reflectionUrp != null)
            _reflectionUrp.renderShadows = renderShadowsInReflection;

        float d = -Vector3.Dot(planeNormal, planePos) - planeOffset;
        Vector4 reflectionPlane = new Vector4(planeNormal.x, planeNormal.y, planeNormal.z, d);
        Matrix4x4 reflection = Matrix4x4.identity;
        CalculateReflectionMatrix(ref reflection, reflectionPlane);

        Matrix4x4 srcView = source.worldToCameraMatrix;
        Vector3 eyePos = source.transform.position;
        Vector3 reflectedEye = reflection.MultiplyPoint(eyePos);

        _reflectionCamera.transform.position = reflectedEye;
        _reflectionCamera.transform.rotation = source.transform.rotation;
        _reflectionCamera.worldToCameraMatrix = srcView * reflection;

        Vector4 clipPlane = CameraSpacePlane(srcView * reflection, planePos, planeNormal, 1f);
        Matrix4x4 projection = source.projectionMatrix;
        MakeProjectionMatrixOblique(ref projection, clipPlane);
        _reflectionCamera.projectionMatrix = projection;

        _reflectionView = _reflectionCamera.worldToCameraMatrix;
        _reflectionProj = GL.GetGPUProjectionMatrix(projection, true);

        bool[] wasEnabled = null;
        if (hideSelfDuringCapture)
        {
            RebuildTargetList();
            wasEnabled = new bool[_targets.Count];
            for (int i = 0; i < _targets.Count; i++)
            {
                Renderer r = _targets[i];
                wasEnabled[i] = r != null && r.enabled;
                if (r != null)
                    r.enabled = false;
            }
        }

        _insideRendering = true;
        try
        {
            GL.invertCulling = true;
            if (GraphicsSettings.currentRenderPipeline is UniversalRenderPipelineAsset)
                UniversalRenderPipeline.RenderSingleCamera(context, _reflectionCamera);
            else
                _reflectionCamera.Render();
        }
        finally
        {
            GL.invertCulling = false;
            _insideRendering = false;
            if (hideSelfDuringCapture && wasEnabled != null)
            {
                for (int i = 0; i < _targets.Count && i < wasEnabled.Length; i++)
                {
                    Renderer r = _targets[i];
                    if (r != null)
                        r.enabled = wasEnabled[i];
                }
            }
        }

        if (showDebugLog)
            Debug.Log($"[ReflectiveSurface] plane up={planeNormal}, pos={planePos}");
    }

    void PushMaterialProperties()
    {
        if (_reflectionRT == null || _propertyBlock == null)
            return;

        float strength = Mathf.Clamp01(reflectionStrength);
        float debugOnly = debugReflectionOnly ? 1f : 0f;

        RebuildTargetList();
        for (int t = 0; t < _targets.Count; t++)
        {
            Renderer target = _targets[t];
            if (target == null)
                continue;

            Material[] mats = target.sharedMaterials;
            if (mats == null || mats.Length == 0)
                continue;

            bool hasReflective = false;
            for (int i = 0; i < mats.Length; i++)
            {
                if (mats[i] != null && mats[i].shader != null && mats[i].shader.name == ShaderName)
                {
                    hasReflective = true;
                    break;
                }
            }
            if (!hasReflective)
                continue;

            _propertyBlock.Clear();
            _propertyBlock.SetTexture(ReflectionTexId, _reflectionRT);
            _propertyBlock.SetFloat(ReflectionStrengthId, strength);
            _propertyBlock.SetFloat(DebugReflectionOnlyId, debugOnly);
            _propertyBlock.SetMatrix(ReflectionViewId, _reflectionView);
            _propertyBlock.SetMatrix(ReflectionProjId, _reflectionProj);
            target.SetPropertyBlock(_propertyBlock);

            // Also push onto material instances so SRP variants still receive RT + matrices.
            if (_appliedByRenderer.TryGetValue(target, out Material[] appliedMats) && appliedMats != null)
            {
                for (int i = 0; i < appliedMats.Length; i++)
                {
                    Material mat = appliedMats[i];
                    if (mat == null || mat.shader == null || mat.shader.name != ShaderName)
                        continue;
                    mat.SetTexture(ReflectionTexId, _reflectionRT);
                    mat.SetFloat(ReflectionStrengthId, strength);
                    mat.SetFloat(DebugReflectionOnlyId, debugOnly);
                    mat.SetMatrix(ReflectionViewId, _reflectionView);
                    mat.SetMatrix(ReflectionProjId, _reflectionProj);
                }
            }
        }
    }

    void SetTargetsEnabled(bool enabled)
    {
        RebuildTargetList();
        for (int i = 0; i < _targets.Count; i++)
        {
            if (_targets[i] != null)
                _targets[i].enabled = enabled;
        }
    }

    void LateUpdate()
    {
        if (!Application.isPlaying || !_applied)
            return;

        EnsureStillApplied();
        if (_reflectionRT != null)
            PushMaterialProperties();
    }

    Camera ResolveSourceCamera() => ResolveOwningViewportCamera();

    static void CalculateReflectionMatrix(ref Matrix4x4 m, Vector4 plane)
    {
        m.m00 = 1f - 2f * plane.x * plane.x;
        m.m01 = -2f * plane.x * plane.y;
        m.m02 = -2f * plane.x * plane.z;
        m.m03 = -2f * plane.w * plane.x;

        m.m10 = -2f * plane.y * plane.x;
        m.m11 = 1f - 2f * plane.y * plane.y;
        m.m12 = -2f * plane.y * plane.z;
        m.m13 = -2f * plane.w * plane.y;

        m.m20 = -2f * plane.z * plane.x;
        m.m21 = -2f * plane.z * plane.y;
        m.m22 = 1f - 2f * plane.z * plane.z;
        m.m23 = -2f * plane.w * plane.z;

        m.m30 = 0f;
        m.m31 = 0f;
        m.m32 = 0f;
        m.m33 = 1f;
    }

    static Vector4 CameraSpacePlane(Matrix4x4 worldToCamera, Vector3 pos, Vector3 normal, float sideSign)
    {
        Vector3 cpos = worldToCamera.MultiplyPoint(pos);
        Vector3 cnormal = worldToCamera.MultiplyVector(normal).normalized * sideSign;
        return new Vector4(cnormal.x, cnormal.y, cnormal.z, -Vector3.Dot(cpos, cnormal));
    }

    static void MakeProjectionMatrixOblique(ref Matrix4x4 matrix, Vector4 clipPlane)
    {
        Vector4 q;
        q.x = (Sgn(clipPlane.x) + matrix.m02) / matrix.m00;
        q.y = (Sgn(clipPlane.y) + matrix.m12) / matrix.m11;
        q.z = -1f;
        q.w = (1f + matrix.m22) / matrix.m23;

        Vector4 c = clipPlane * (2f / Vector4.Dot(clipPlane, q));
        matrix.m20 = c.x;
        matrix.m21 = c.y;
        matrix.m22 = c.z + 1f;
        matrix.m23 = c.w;
    }

    static float Sgn(float a)
    {
        if (a > 0f) return 1f;
        if (a < 0f) return -1f;
        return 0f;
    }

    static Material CreateReflectiveMaterial(Shader reflectiveShader, Material template, float strength)
    {
        float reflectionBlend = Mathf.Clamp01(strength);
        if (template != null && template.shader != null && template.shader.name == ShaderName)
        {
            var clone = new Material(template);
            clone.name = template.name + " (Reflect)";
            clone.SetFloat("_ReflectionStrength", reflectionBlend);
            clone.SetFloat("_DebugReflectionOnly", 0f);
            return clone;
        }

        var dst = new Material(reflectiveShader);
        if (template != null)
        {
            dst.CopyPropertiesFromMaterial(template);
            CopySurfaceLook(template, dst);
            dst.name = template.name + " (Reflect)";
        }
        else
            dst.name = "ReflectiveSurface";

        if (dst.HasProperty("_Metallic") && (template == null || !template.HasProperty("_Metallic")))
            dst.SetFloat("_Metallic", 0f);
        if (dst.HasProperty("_Smoothness") && (template == null || !template.HasProperty("_Smoothness")))
            dst.SetFloat("_Smoothness", 0.5f);
        dst.SetFloat("_ReflectionStrength", reflectionBlend);
        dst.SetFloat("_DebugReflectionOnly", 0f);

        return dst;
    }

    static void CopySurfaceLook(Material src, Material dst)
    {
        if (src.HasProperty("_MainTex") && dst.HasProperty("_BaseMap"))
        {
            Texture main = src.GetTexture("_MainTex");
            if (main != null)
            {
                dst.SetTexture("_BaseMap", main);
                dst.SetTextureOffset("_BaseMap", src.GetTextureOffset("_MainTex"));
                dst.SetTextureScale("_BaseMap", src.GetTextureScale("_MainTex"));
            }
        }

        if (src.HasProperty("_Color") && dst.HasProperty("_BaseColor"))
        {
            Color c = src.GetColor("_Color");
            c.a = 1f;
            dst.SetColor("_BaseColor", c);
        }
        else if (src.HasProperty("_BaseColor") && dst.HasProperty("_BaseColor"))
        {
            Color c = src.GetColor("_BaseColor");
            c.a = 1f;
            dst.SetColor("_BaseColor", c);
        }

        if (dst.HasProperty("_BumpMap"))
        {
            if (src.HasProperty("_BumpMap") && src.GetTexture("_BumpMap") != null)
            {
                dst.SetTexture("_BumpMap", src.GetTexture("_BumpMap"));
                dst.EnableKeyword("_NORMALMAP");
            }
            else
            {
                dst.DisableKeyword("_NORMALMAP");
            }
        }
    }

#if UNITY_EDITOR
    void Reset()
    {
        textureSize = DefaultTextureSize;
        updateEveryNFrames = 1;
    }

    void OnValidate()
    {
        reflectionStrength = Mathf.Clamp01(reflectionStrength);
        textureSize = Mathf.Clamp(textureSize, 256, 2048);
        updateEveryNFrames = Mathf.Clamp(updateEveryNFrames, 1, 8);
        if (Application.isPlaying && isActiveAndEnabled)
        {
            if (_applied)
                PushMaterialProperties();
            else
                ApplyMaterials();
        }
    }

    void OnDrawGizmosSelected()
    {
        Vector3 pos = transform.position + transform.up * planeOffset;
        Gizmos.color = Color.cyan;
        Gizmos.DrawLine(pos, pos + transform.up * 0.25f);
        Gizmos.DrawWireSphere(pos, 0.05f);
    }
#endif
}
