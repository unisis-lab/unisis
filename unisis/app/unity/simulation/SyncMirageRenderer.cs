using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Render-only copies of <see cref="Sync"/>'s UnisisScene at configured world poses.
/// Shares mesh assets; syncs transforms each frame via a source→clone map.
/// </summary>
[DisallowMultipleComponent]
[DefaultExecutionOrder(100)]
public class SyncMirageRenderer : MonoBehaviour
{
    sealed class MirrorMount
    {
        public UnisisSceneMirrorEntry Config;
        public Transform Root;
        public readonly Dictionary<Transform, Transform> SourceToClone = new Dictionary<Transform, Transform>();
    }

    Sync _sync;
    readonly List<MirrorMount> _mounts = new List<MirrorMount>();
    Transform _mountsRoot;
    List<UnisisSceneMirrorEntry> _configs = new List<UnisisSceneMirrorEntry>();
    bool _dirty = true;
    bool _showDebugLog;

    public void Bind(Sync sync, bool showDebugLog)
    {
        _sync = sync;
        _showDebugLog = showDebugLog;
    }

    public void Configure(IReadOnlyList<UnisisSceneMirrorEntry> mirrors)
    {
        _configs = new List<UnisisSceneMirrorEntry>();
        if (mirrors != null)
        {
            for (int i = 0; i < mirrors.Count; i++)
            {
                if (mirrors[i] != null)
                    _configs.Add(mirrors[i]);
            }
        }

        _dirty = true;
    }

    public void MarkDirty()
    {
        _dirty = true;
    }

    void LateUpdate()
    {
        if (_sync == null)
            return;

        // While the connection load/wake-build is in progress, skip the per-frame mirror rebuild and
        // transform copy: with many instances this recursive GetComponent walk pegs the main thread.
        if (UnisisConnectionLoadGate.IsPresentationSuppressed)
            return;

        if (_sync.WorkstationSceneHiddenByFocus)
            return;

        if (_configs.Count == 0)
        {
            ClearMounts();
            return;
        }

        if (_dirty)
            RebuildMounts();

        SyncMirrorTransforms();
    }

    void ClearMounts()
    {
        _mounts.Clear();
        if (_mountsRoot != null)
        {
            Destroy(_mountsRoot.gameObject);
            _mountsRoot = null;
        }
    }

    void RebuildMounts()
    {
        _dirty = false;
        ClearMounts();

        GameObject sceneRootGo = _sync.GetOrCreateUnisisSceneRoot();
        if (sceneRootGo == null)
            return;

        Transform sceneRoot = sceneRootGo.transform;
        _mountsRoot = new GameObject(MountsRootName).transform;
        _mountsRoot.SetParent(_sync.transform, false);

        for (int i = 0; i < _configs.Count; i++)
        {
            UnisisSceneMirrorEntry cfg = _configs[i];
            string name = string.IsNullOrWhiteSpace(cfg.label)
                ? $"Mirage_{i}"
                : cfg.label.Trim();

            var mountGo = new GameObject(name);
            Transform mountRoot = mountGo.transform;
            mountRoot.SetParent(_mountsRoot, false);
            ResolveMountWorldPose(sceneRoot, cfg, out Vector3 worldPos, out Quaternion worldRot);
            mountRoot.SetPositionAndRotation(worldPos, worldRot);

            var mount = new MirrorMount { Config = cfg, Root = mountRoot };

            for (int c = 0; c < sceneRoot.childCount; c++)
                DuplicateRenderNode(sceneRoot.GetChild(c), mountRoot, mount.SourceToClone);

            _mounts.Add(mount);

            if (_showDebugLog)
            {
                Debug.Log(
                    $"[SyncMirage] Built {name} at world pos {cfg.worldPosition} " +
                    $"euler {cfg.worldEuler} ({mountRoot.childCount} top-level nodes)");
            }
        }

        ReapplyFocusMirageIsolationIfNeeded();
    }

    void ReapplyFocusMirageIsolationIfNeeded()
    {
        if (_sync == null || _sync.WorkstationSceneHiddenByFocus || UnisisFocusModeInput.IsGodView)
            return;
        if (Sync.DefaultSync != _sync)
            return;
        _sync.ApplyWithinSyncFocusIsolation(UnisisFocusModeInput.FocusedSceneRoot);
    }

    void SyncMirrorTransforms()
    {
        GameObject sceneRootGo = _sync.GetOrCreateUnisisSceneRoot();
        if (sceneRootGo == null)
            return;

        Transform sceneRoot = sceneRootGo.transform;
        for (int i = 0; i < _mounts.Count; i++)
        {
            MirrorMount mount = _mounts[i];
            if (mount?.Root == null || mount.Config == null)
                continue;

            mount.Root.SetPositionAndRotation(
                ResolveMountWorldPosition(sceneRoot, mount.Config),
                ResolveMountWorldRotation(sceneRoot, mount.Config));

            foreach (KeyValuePair<Transform, Transform> pair in mount.SourceToClone)
            {
                Transform src = pair.Key;
                Transform dst = pair.Value;
                if (src == null || dst == null)
                {
                    _dirty = true;
                    continue;
                }
                dst.SetLocalPositionAndRotation(src.localPosition, src.localRotation);
                dst.localScale = src.localScale;
            }
        }
    }

    static void DuplicateRenderNode(
        Transform source,
        Transform destParent,
        Dictionary<Transform, Transform> sourceToClone)
    {
        if (source == null || destParent == null)
            return;

        if (!ShouldDuplicateNode(source))
            return;

        var cloneGo = new GameObject(source.name);
        cloneGo.layer = source.gameObject.layer;
        cloneGo.transform.SetParent(destParent, false);
        cloneGo.transform.localPosition = source.localPosition;
        cloneGo.transform.localRotation = source.localRotation;
        cloneGo.transform.localScale = source.localScale;
        cloneGo.AddComponent<MirageRenderClone>();
        sourceToClone[source] = cloneGo.transform;

        MeshFilter srcFilter = source.GetComponent<MeshFilter>();
        if (srcFilter != null && srcFilter.sharedMesh != null)
        {
            MeshFilter dstFilter = cloneGo.AddComponent<MeshFilter>();
            dstFilter.sharedMesh = srcFilter.sharedMesh;
            // Register the mirror clone for pick colliders too; without this the mirage has no
            // MeshCollider, so Physics.RaycastAll can never hit it and clicking a "分身" does nothing
            // (only the real body, whose meshes are registered in Sync, was selectable).
            UnisisScreenPick.RegisterMeshForPicking(dstFilter);
        }

        MeshRenderer srcRenderer = source.GetComponent<MeshRenderer>();
        if (srcRenderer != null)
        {
            MeshRenderer dstRenderer = cloneGo.AddComponent<MeshRenderer>();
            dstRenderer.sharedMaterial = srcRenderer.sharedMaterial;
            dstRenderer.shadowCastingMode = srcRenderer.shadowCastingMode;
            dstRenderer.receiveShadows = srcRenderer.receiveShadows;
            dstRenderer.lightProbeUsage = srcRenderer.lightProbeUsage;
            dstRenderer.reflectionProbeUsage = srcRenderer.reflectionProbeUsage;
            dstRenderer.enabled = srcRenderer.enabled;
        }

        for (int i = 0; i < source.childCount; i++)
            DuplicateRenderNode(source.GetChild(i), cloneGo.transform, sourceToClone);
    }

    static bool ShouldDuplicateNode(Transform node)
    {
        if (node.GetComponent<Camera>() != null)
            return false;
        if (node.GetComponent<Light>() != null)
            return false;
        if (node.GetComponent<AudioListener>() != null)
            return false;
        if (node.GetComponent<Canvas>() != null)
            return false;
        if (node.GetComponent<MirageRenderClone>() != null)
            return false;

        if (node.GetComponent<MeshRenderer>() != null || node.GetComponent<MeshFilter>() != null)
            return true;

        for (int i = 0; i < node.childCount; i++)
        {
            if (ShouldDuplicateNode(node.GetChild(i)))
                return true;
        }

        return node.childCount > 0;
    }

    static Vector3 ResolveMountWorldPosition(Transform sceneRoot, UnisisSceneMirrorEntry cfg)
    {
        if (sceneRoot == null || cfg == null)
            return cfg != null ? cfg.worldPosition : Vector3.zero;
        // World-axis offset from UnisisScene origin (YAML mirrors.position), not rotated with scene root.
        return sceneRoot.position + cfg.worldPosition;
    }

    static Quaternion ResolveMountWorldRotation(Transform sceneRoot, UnisisSceneMirrorEntry cfg)
    {
        if (cfg == null)
            return Quaternion.identity;
        Quaternion localOffset = Quaternion.Euler(cfg.worldEuler);
        return sceneRoot != null ? sceneRoot.rotation * localOffset : localOffset;
    }

    static void ResolveMountWorldPose(
        Transform sceneRoot,
        UnisisSceneMirrorEntry cfg,
        out Vector3 worldPos,
        out Quaternion worldRot)
    {
        worldPos = ResolveMountWorldPosition(sceneRoot, cfg);
        worldRot = ResolveMountWorldRotation(sceneRoot, cfg);
    }

    /// <summary>Region key for the mirror whose mount root contains <paramref name="root"/> (0 when unknown).</summary>
    public bool TryGetMountRegion(Transform root, out int region)
    {
        region = 0;
        if (root == null)
            return false;

        for (int i = 0; i < _mounts.Count; i++)
        {
            MirrorMount mount = _mounts[i];
            if (mount?.Root == null || mount.Config == null)
                continue;
            if (root == mount.Root || root.IsChildOf(mount.Root))
            {
                region = mount.Config.region;
                return true;
            }
        }
        return false;
    }

    /// <summary>Iterate mirage mount roots (siblings of UnisisScene content copies).</summary>
    public static void ForEachMountRoot(Sync sync, System.Action<Transform> visit)
    {
        if (sync == null || visit == null)
            return;
        Transform mountsRoot = Sync.FindDirectChild(sync.transform, MountsRootName);
        if (mountsRoot == null)
            return;
        for (int i = 0; i < mountsRoot.childCount; i++)
        {
            Transform child = mountsRoot.GetChild(i);
            if (child != null)
                visit(child);
        }
    }

    public static Transform ResolveMountRootFromHit(Transform hitTransform)
    {
        if (hitTransform == null)
            return null;

        Transform t = hitTransform;
        while (t != null && t.parent != null)
        {
            if (t.parent.name == MountsRootName)
                return t;
            t = t.parent;
        }

        return null;
    }

    public const string MountsRootName = "MirageMounts";
}

/// <summary>Marks mirage render clones (pickable for focus; no backend physics).</summary>
public sealed class MirageRenderClone : MonoBehaviour
{
    public static bool IsMiragePick(Transform t)
    {
        return t != null && t.GetComponentInParent<MirageRenderClone>() != null;
    }
}
