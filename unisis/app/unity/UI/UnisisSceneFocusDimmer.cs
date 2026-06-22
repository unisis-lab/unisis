using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

/// <summary>
/// When a <see cref="Sync"/> scene is focused, inactive scenes are faded to semi-transparent.
/// ESC / god view restores full opacity on all scenes.
/// </summary>
[DisallowMultipleComponent]
public sealed class UnisisSceneFocusDimmer : MonoBehaviour
{
    public static UnisisSceneFocusDimmer Instance { get; private set; }

    [Header("Dimming")]
    public bool enableDimming = true;

    [Range(0.05f, 1f)]
    [Tooltip("Alpha for renderers on non-selected Sync scenes.")]
    public float inactiveSceneAlpha = 0.05f;

    [Range(0.2f, 1f)]
    [Tooltip("Optional RGB scale on inactive scenes (1 = keep original color).")]
    public float inactiveSceneColorScale = 0.92f;

    readonly Dictionary<int, Material[]> _originalSharedByRendererId = new Dictionary<int, Material[]>();
    readonly Dictionary<int, Material[]> _dimmedSharedByRendererId = new Dictionary<int, Material[]>();
    readonly Dictionary<int, Material> _dimmedMaterialBySourceId = new Dictionary<int, Material>();
    readonly Dictionary<int, ShadowCastingMode> _originalShadowCastingByRendererId = new Dictionary<int, ShadowCastingMode>();

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void EnsureHost()
    {
        if (FindObjectOfType<UnisisSceneFocusDimmer>(true) != null)
            return;
        var go = new GameObject("UnisisSceneFocusDimmer");
        go.AddComponent<UnisisSceneFocusDimmer>();
    }

    void Awake()
    {
        if (Instance != null && Instance != this)
        {
            Destroy(gameObject);
            return;
        }

        Instance = this;
    }

    void OnValidate()
    {
        if (!Application.isPlaying || Instance != this)
            return;
        ClearDimmedMaterialCache();
        ApplyFocusDimming();
    }

    void OnDestroy()
    {
        if (Instance == this)
            Instance = null;
        ClearDimmedMaterialCache();
    }

    void OnEnable()
    {
        Sync.DefaultSyncChanged += OnDefaultSyncChanged;
        UnisisFocusModeInput.SceneFocusEntered += OnSceneFocusEntered;
        UnisisFocusModeInput.GodViewEntered += OnGodViewEntered;
        ApplyFocusDimming();
    }

    void OnDisable()
    {
        Sync.DefaultSyncChanged -= OnDefaultSyncChanged;
        UnisisFocusModeInput.SceneFocusEntered -= OnSceneFocusEntered;
        UnisisFocusModeInput.GodViewEntered -= OnGodViewEntered;
        RestoreAllScenes();
    }

    void OnDefaultSyncChanged(Sync _)
    {
        ApplyFocusDimming();
    }

    void OnSceneFocusEntered()
    {
        ApplyFocusDimming();
    }

    void OnGodViewEntered()
    {
        RestoreAllScenes();
    }

    public void ApplyFocusDimming()
    {
        if (!enableDimming || UnisisFocusModeInput.IsGodView)
        {
            RestoreAllScenes();
            return;
        }

        Sync selected = Sync.DefaultSync;
        if (selected == null || selected.ShouldClickOpenGodView)
        {
            RestoreAllScenes();
            return;
        }

        Sync[] all = FindObjectsOfType<Sync>(true);
        Transform focusedRoot = UnisisFocusModeInput.FocusedSceneRoot;
        for (int i = 0; i < all.Length; i++)
        {
            Sync sync = all[i];
            if (sync == null)
                continue;
            if (sync != selected)
            {
                SetSyncSceneDimmed(sync, dimmed: true);
                continue;
            }

            ApplyWithinSyncFocusDimming(sync, focusedRoot);
        }
    }

    void ApplyWithinSyncFocusDimming(Sync sync, Transform focusedRoot)
    {
        GameObject sceneRootGo = sync.GetOrCreateUnisisSceneRoot();
        Transform mainRoot = sceneRootGo != null ? sceneRootGo.transform : null;
        if (focusedRoot == null)
            focusedRoot = mainRoot;

        if (mainRoot != null)
            SetSubtreeDimmed(mainRoot, dimmed: focusedRoot != mainRoot);

        SyncMirageRenderer.ForEachMountRoot(sync, mount =>
        {
            if (mount == null)
                return;
            SetSubtreeDimmed(mount, dimmed: focusedRoot != mount);
        });
    }

    void SetSubtreeDimmed(Transform root, bool dimmed)
    {
        if (root == null)
            return;
        Renderer[] renderers = root.GetComponentsInChildren<Renderer>(true);
        for (int i = 0; i < renderers.Length; i++)
        {
            Renderer r = renderers[i];
            if (r == null || !r.enabled || !r.gameObject.activeInHierarchy)
                continue;
            if (dimmed)
                DimRenderer(r);
            else
                RestoreRenderer(r);
        }
    }

    void SetSyncSceneDimmed(Sync sync, bool dimmed)
    {
        GameObject root = sync.GetOrCreateUnisisSceneRoot();
        if (root != null)
            SetSubtreeDimmed(root.transform, dimmed);

        SyncMirageRenderer.ForEachMountRoot(sync, mount => SetSubtreeDimmed(mount, dimmed));
    }

    void RestoreAllScenes()
    {
        Sync[] all = FindObjectsOfType<Sync>(true);
        for (int i = 0; i < all.Length; i++)
        {
            if (all[i] == null)
                continue;
            SetSyncSceneDimmed(all[i], dimmed: false);
        }
    }

    static bool ShouldSkipDimming(Renderer renderer)
    {
        if (renderer == null)
            return true;
        return renderer.GetComponent<ReflectiveSurface>() != null
            || renderer.GetComponentInParent<ReflectiveSurface>() != null;
    }

    void DimRenderer(Renderer renderer)
    {
        if (renderer == null || ShouldSkipDimming(renderer))
            return;

        int id = renderer.GetInstanceID();
        if (!_originalSharedByRendererId.ContainsKey(id))
            _originalSharedByRendererId[id] = renderer.sharedMaterials;

        if (!_originalShadowCastingByRendererId.ContainsKey(id))
            _originalShadowCastingByRendererId[id] = renderer.shadowCastingMode;
        renderer.shadowCastingMode = ShadowCastingMode.Off;

        if (!_dimmedSharedByRendererId.TryGetValue(id, out Material[] dimmedMats))
        {
            Material[] source = _originalSharedByRendererId[id];
            dimmedMats = new Material[source.Length];
            for (int i = 0; i < source.Length; i++)
                dimmedMats[i] = source[i] != null ? GetOrCreateDimmedMaterial(source[i]) : null;
            _dimmedSharedByRendererId[id] = dimmedMats;
        }

        renderer.sharedMaterials = dimmedMats;
    }

    void RestoreRenderer(Renderer renderer)
    {
        if (renderer == null)
            return;

        ReflectiveSurface reflective = renderer.GetComponent<ReflectiveSurface>();
        if (reflective == null)
            reflective = renderer.GetComponentInParent<ReflectiveSurface>();
        if (reflective != null)
        {
            reflective.RefreshAfterViewportChange();
            return;
        }

        int id = renderer.GetInstanceID();
        if (!_originalSharedByRendererId.TryGetValue(id, out Material[] original))
            return;

        renderer.sharedMaterials = original;
        if (_originalShadowCastingByRendererId.TryGetValue(id, out ShadowCastingMode shadowMode))
            renderer.shadowCastingMode = shadowMode;
    }

    Material GetOrCreateDimmedMaterial(Material source)
    {
        int sourceId = source.GetInstanceID();
        if (_dimmedMaterialBySourceId.TryGetValue(sourceId, out Material cached) && cached != null)
            return cached;

        Material dimmed = new Material(source) { hideFlags = HideFlags.HideAndDontSave };
        ApplyDimmedMaterialSettings(dimmed, inactiveSceneAlpha, inactiveSceneColorScale);
        _dimmedMaterialBySourceId[sourceId] = dimmed;
        return dimmed;
    }

    static void ApplyDimmedMaterialSettings(Material mat, float alpha, float colorScale)
    {
        if (mat == null)
            return;

        Color c = ReadAlbedo(mat);
        c.r *= colorScale;
        c.g *= colorScale;
        c.b *= colorScale;
        c.a = Mathf.Clamp01(alpha);
        WriteAlbedo(mat, c);
        EnableUrpTransparency(mat);
    }

    static Color ReadAlbedo(Material mat)
    {
        if (mat.HasProperty("_BaseColor"))
            return mat.GetColor("_BaseColor");
        if (mat.HasProperty("_Color"))
            return mat.GetColor("_Color");
        return mat.color;
    }

    static void WriteAlbedo(Material mat, Color c)
    {
        if (mat.HasProperty("_BaseColor"))
            mat.SetColor("_BaseColor", c);
        if (mat.HasProperty("_Color"))
            mat.SetColor("_Color", c);
        mat.color = c;
    }

    static void EnableUrpTransparency(Material mat)
    {
        if (mat.HasProperty("_Surface"))
            mat.SetFloat("_Surface", 1f);
        if (mat.HasProperty("_Blend"))
            mat.SetFloat("_Blend", 0f);
        if (mat.HasProperty("_SrcBlend"))
            mat.SetFloat("_SrcBlend", (float)BlendMode.SrcAlpha);
        if (mat.HasProperty("_DstBlend"))
            mat.SetFloat("_DstBlend", (float)BlendMode.OneMinusSrcAlpha);
        if (mat.HasProperty("_ZWrite"))
            mat.SetFloat("_ZWrite", 0f);

        mat.EnableKeyword("_SURFACE_TYPE_TRANSPARENT");
        mat.EnableKeyword("_ALPHAPREMULTIPLY_ON");
        mat.DisableKeyword("_ALPHATEST_ON");
        mat.renderQueue = 3000;
    }

    void ClearDimmedMaterialCache()
    {
        foreach (KeyValuePair<int, Material> kv in _dimmedMaterialBySourceId)
        {
            if (kv.Value != null)
                Destroy(kv.Value);
        }

        _dimmedMaterialBySourceId.Clear();
        _dimmedSharedByRendererId.Clear();
        _originalSharedByRendererId.Clear();
        _originalShadowCastingByRendererId.Clear();
    }
}
