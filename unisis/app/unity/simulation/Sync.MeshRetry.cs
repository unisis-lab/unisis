using System;
using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Retry mesh HTTP / filesystem loads until success (Build has no editor disk cache warm-up).
/// </summary>
public partial class Sync
{
    const float MeshRetryBaseSeconds = 1.5f;
    const float MeshRetryMaxSeconds = 20f;

    sealed class MeshLoadRetryState
    {
        public MeshDataFileMessage FileMsg;
        public float NextRetryTime;
        public int AttemptCount;
        public bool InFlight;
        public string LastError;
    }

    readonly Dictionary<int, MeshLoadRetryState> _meshLoadRetries = new Dictionary<int, MeshLoadRetryState>();
    /// <summary>Mesh file metadata captured during the initial queue — survives park for wake geometry build.</summary>
    readonly Dictionary<int, MeshDataFileMessage> _cachedMeshFileByEntity = new Dictionary<int, MeshDataFileMessage>();
    readonly HashSet<int> _meshBuildPendingEntities = new HashSet<int>();
    readonly HashSet<int> _meshDependentEntityIndices = new HashSet<int>();
    readonly HashSet<int> _meshAnnouncedEntityIndices = new HashSet<int>();
    int _activeMeshHttpDownloads;

    public bool HasActiveMeshHttpDownloads => _activeMeshHttpDownloads > 0;

    bool HasPendingMeshRetryWork()
    {
        foreach (KeyValuePair<int, MeshLoadRetryState> kv in _meshLoadRetries)
        {
            MeshLoadRetryState state = kv.Value;
            if (state == null)
                continue;
            if (state.InFlight)
                return true;
            if (meshDataReceived.TryGetValue(kv.Key, out bool ready) && ready)
                continue;
            return true;
        }
        return false;
    }

    void ClearMeshLoadRetries()
    {
        _meshLoadRetries.Clear();
        _meshBuildPendingEntities.Clear();
        _meshDependentEntityIndices.Clear();
        lock (stateLock)
            _meshAnnouncedEntityIndices.Clear();
        _activeMeshHttpDownloads = 0;
    }

    void ClearCachedMeshWakeSnapshots()
    {
        _cachedMeshFileByEntity.Clear();
    }

    // _meshAnnouncedEntityIndices is written on the background ReceiveData thread and read on the
    // main thread (settle loop / load gate). HashSet is not thread-safe: concurrent Add during a
    // foreach can corrupt the bucket chain and spin the reader forever. Guard every access here.
    void RegisterMeshAnnouncedEntity(int entityIdx)
    {
        if (entityIdx < 0)
            return;
        lock (stateLock)
            _meshAnnouncedEntityIndices.Add(entityIdx);
    }

    int[] SnapshotAnnouncedMeshEntities()
    {
        lock (stateLock)
        {
            if (_meshAnnouncedEntityIndices.Count == 0)
                return System.Array.Empty<int>();
            int[] snapshot = new int[_meshAnnouncedEntityIndices.Count];
            _meshAnnouncedEntityIndices.CopyTo(snapshot);
            return snapshot;
        }
    }

    static bool IsEntityStateHidden(EntityState entityState)
    {
        if (entityState?.tags == null)
            return false;
        for (int t = 0; t < entityState.tags.Length; t++)
        {
            if (string.Equals(entityState.tags[t], "hidden", StringComparison.OrdinalIgnoreCase))
                return true;
        }
        return false;
    }

    void RebuildMeshDependentEntitiesFromState(SceneState state)
    {
        _meshDependentEntityIndices.Clear();
        if (state?.entities == null)
            return;

        foreach (EntityState entityState in state.entities)
        {
            if (IsEntityStateHidden(entityState))
                continue;
            string shapeType = entityState.shape_type ?? string.Empty;
            if (shapeType == "robot" || shapeType == "mesh")
                _meshDependentEntityIndices.Add(entityState.idx);
        }
    }

    bool IsEntityMeshFullyResolved(int entityIdx)
    {
        if (entityIdx < 0)
            return true;
        if (IsMeshBuildPending(entityIdx) || IsMeshLoadInFlight(entityIdx))
            return false;
        return meshDataReceived.TryGetValue(entityIdx, out bool ready) && ready;
    }

    bool HasUnresolvedMeshEntities()
    {
        foreach (int entityIdx in _meshDependentEntityIndices)
        {
            if (!IsEntityMeshFullyResolved(entityIdx))
                return true;
        }

        foreach (int entityIdx in SnapshotAnnouncedMeshEntities())
        {
            if (!IsEntityMeshFullyResolved(entityIdx))
                return true;
        }

        return false;
    }

    public bool IsQueueLoadSettled(float maxTrafficMbPerSecond)
    {
        if (!HasQueueLoadContent())
            return false;
        if (HasPendingMeshOrAssetWork)
            return false;
        if (CurrentTrafficMbPerSecond > maxTrafficMbPerSecond)
            return false;
        return true;
    }

    /// <summary>Queue READY when SceneState exists (or all announced meshes cached during initial queue) and meshes resolved.</summary>
    bool HasQueueLoadContent()
    {
        if (offlineSceneActive)
        {
            if (_sceneStateSnapshot?.entities == null || _sceneStateSnapshot.entities.Length == 0)
                return false;
            return !HasUnresolvedMeshEntities();
        }

        bool hasSceneSnapshot =
            _sceneStateSnapshot?.entities != null && _sceneStateSnapshot.entities.Length > 0;

        if (hasSceneSnapshot)
            return !HasUnresolvedMeshEntities();

        if (!UnisisConnectionLoadGate.IsInitialQueueActive)
            return false;

        // Python often streams mesh_file before SceneState; don't stall on awaiting_content forever.
        int[] announced = SnapshotAnnouncedMeshEntities();
        if (announced.Length == 0)
            return false;
        for (int i = 0; i < announced.Length; i++)
        {
            if (!IsEntityMeshFullyResolved(announced[i]))
                return false;
        }
        return pendingMeshFileQueue.Count == 0 && !HasPendingMeshJsonReads();
    }

    bool HasQueueLoadHandshake()
    {
        if (HasReceivedAnySceneState)
            return true;
        if (!UnisisConnectionLoadGate.IsInitialQueueActive)
            return false;
        if (pendingMeshFileQueue.Count > 0 || pendingMeshDataToApply.Count > 0 || currentMeshBuildMessage != null)
            return true;
        if (HasActiveMeshHttpDownloads || _meshBuildPendingEntities.Count > 0)
            return true;
        lock (stateLock)
        {
            if (_meshAnnouncedEntityIndices.Count > 0)
                return true;
        }
        return false;
    }

    public string DescribeQueueLoadBlockReason(float maxTrafficMbPerSecond)
    {
        if (!HasQueueLoadHandshake() && !HasQueueLoadContent())
            return "no_scene_state";
        if (!HasQueueLoadContent())
            return "awaiting_content";
        if (pendingMeshFileQueue.Count > 0)
            return $"mesh_file_queue={pendingMeshFileQueue.Count}";
        if (pendingMeshDataToApply.Count > 0)
            return $"mesh_build_queue={pendingMeshDataToApply.Count}";
        if (_meshBuildStagingActive)
            return $"mesh_build_staging entity={_stagedMeshBuildMessage?.entity_idx ?? -1}";
        if (HasPendingMeshJsonReads())
            return $"mesh_json_read pending={_asyncMeshJsonReadsInFlight}";
        if (currentMeshBuildMessage != null)
            return $"mesh_build_active entity={currentMeshBuildMessage.entity_idx}";
        if (HasActiveMeshHttpDownloads)
            return $"http_downloads={_activeMeshHttpDownloads}";
        if (_meshBuildPendingEntities.Count > 0)
            return $"mesh_build_pending={_meshBuildPendingEntities.Count}";
        if (HasUnresolvedMeshEntities())
            return DescribeUnresolvedMeshEntities();
        if (HasPendingMeshRetryWork())
            return "mesh_retry";
        if (CurrentTrafficMbPerSecond > maxTrafficMbPerSecond)
            return $"traffic={CurrentTrafficMbPerSecond:F2}MB/s";
        return "ok";
    }

    string DescribeUnresolvedMeshEntities()
    {
        int unresolved = 0;
        int sampleIdx = -1;
        foreach (int entityIdx in _meshDependentEntityIndices)
        {
            if (IsEntityMeshFullyResolved(entityIdx))
                continue;
            unresolved++;
            if (sampleIdx < 0)
                sampleIdx = entityIdx;
        }

        foreach (int entityIdx in SnapshotAnnouncedMeshEntities())
        {
            if (_meshDependentEntityIndices.Contains(entityIdx))
                continue;
            if (IsEntityMeshFullyResolved(entityIdx))
                continue;
            unresolved++;
            if (sampleIdx < 0)
                sampleIdx = entityIdx;
        }

        return unresolved > 0
            ? $"unresolved_mesh_entities={unresolved} sample={sampleIdx}"
            : "unresolved_mesh_entities=0";
    }

    void BeginMeshHttpDownload()
    {
        _activeMeshHttpDownloads++;
    }

    void EndMeshHttpDownload()
    {
        _activeMeshHttpDownloads = Mathf.Max(0, _activeMeshHttpDownloads - 1);
    }

    bool IsMeshLoadInFlight(int entityIdx)
    {
        return _meshLoadRetries.TryGetValue(entityIdx, out MeshLoadRetryState state) && state.InFlight;
    }

    void TrackMeshFileMessage(MeshDataFileMessage fileMsg)
    {
        if (fileMsg == null || fileMsg.entity_idx < 0)
            return;

        RegisterMeshAnnouncedEntity(fileMsg.entity_idx);

        MeshDataFileMessage snapshot = CloneMeshFileMessage(fileMsg);
        if (!_meshLoadRetries.TryGetValue(fileMsg.entity_idx, out MeshLoadRetryState state))
        {
            state = new MeshLoadRetryState();
            _meshLoadRetries[fileMsg.entity_idx] = state;
        }

        state.FileMsg = snapshot;
        if (!state.InFlight && state.NextRetryTime <= 0f)
            state.NextRetryTime = Time.realtimeSinceStartup;
    }

    void MarkMeshLoadInFlight(int entityIdx, bool inFlight)
    {
        if (!_meshLoadRetries.TryGetValue(entityIdx, out MeshLoadRetryState state))
            return;
        state.InFlight = inFlight;
    }

    void NotifyMeshLoadSucceeded(int entityIdx)
    {
        _meshBuildPendingEntities.Remove(entityIdx);
        _meshLoadRetries.Remove(entityIdx);
    }

    void MarkMeshBuildPending(int entityIdx)
    {
        if (entityIdx >= 0)
            _meshBuildPendingEntities.Add(entityIdx);
    }

    void ClearMeshBuildPending(int entityIdx)
    {
        if (entityIdx >= 0)
            _meshBuildPendingEntities.Remove(entityIdx);
    }

    bool IsMeshBuildPending(int entityIdx)
    {
        if (entityIdx < 0)
            return false;
        if (_meshBuildPendingEntities.Contains(entityIdx))
            return true;
        return currentMeshBuildMessage != null && currentMeshBuildMessage.entity_idx == entityIdx;
    }

    void ScheduleMeshLoadRetry(int entityIdx, string error)
    {
        if (entityIdx < 0)
            return;

        if (!_meshLoadRetries.TryGetValue(entityIdx, out MeshLoadRetryState state) || state.FileMsg == null)
        {
            if (showDebugLog)
                Debug.LogWarning($"{LogTag()} Mesh retry skipped (no file message): entity {entityIdx} ({error})");
            return;
        }

        state.InFlight = false;
        state.AttemptCount++;
        state.LastError = error;
        float delay = Mathf.Min(
            MeshRetryMaxSeconds,
            MeshRetryBaseSeconds * Mathf.Pow(2f, Mathf.Max(0, state.AttemptCount - 1)));
        state.NextRetryTime = Time.realtimeSinceStartup + delay;

        Debug.LogWarning(
            $"{LogTag()} Mesh load failed for entity {entityIdx}; retry #{state.AttemptCount} in {delay:F1}s ({error})");
    }

    void TickMeshLoadRetries()
    {
        if (!UnisisConnectionLoadGate.MayRunHeavyAssetWork(this))
            return;

        if (offlineSceneActive || !IsConnected() || _meshLoadRetries.Count == 0)
            return;

        float now = Time.realtimeSinceStartup;
        var due = new List<int>();
        foreach (KeyValuePair<int, MeshLoadRetryState> kv in _meshLoadRetries)
        {
            MeshLoadRetryState state = kv.Value;
            if (state == null || state.FileMsg == null || state.InFlight)
                continue;
            if (IsMeshBuildPending(kv.Key))
                continue;
            if (meshDataReceived.TryGetValue(kv.Key, out bool ready) && ready)
            {
                due.Add(kv.Key);
                continue;
            }
            if (now < state.NextRetryTime)
                continue;
            due.Add(kv.Key);
        }

        for (int i = 0; i < due.Count; i++)
        {
            int entityIdx = due[i];
            if (!_meshLoadRetries.TryGetValue(entityIdx, out MeshLoadRetryState state) ||
                state == null || state.FileMsg == null)
                continue;
            if (meshDataReceived.TryGetValue(entityIdx, out bool ready) && ready)
            {
                _meshLoadRetries.Remove(entityIdx);
                continue;
            }
            if (IsMeshBuildPending(entityIdx))
                continue;
            if (state.InFlight || now < state.NextRetryTime)
                continue;
            ProcessMeshDataFromFile(state.FileMsg, isRetry: true);
        }
    }

    static MeshDataFileMessage CloneMeshFileMessage(MeshDataFileMessage src)
    {
        if (src == null)
            return null;
        return new MeshDataFileMessage
        {
            type = src.type,
            entity_idx = src.entity_idx,
            entity_uid = src.entity_uid,
            entity_name = src.entity_name,
            file_path = src.file_path,
            file_path_relative = src.file_path_relative,
            project_root = src.project_root,
            mesh_url = src.mesh_url,
            content_hash = src.content_hash,
            total_links = src.total_links,
            total_geoms = src.total_geoms,
        };
    }

    bool TryLoadMeshFromDiskOrLocal(MeshDataFileMessage fileMsg, string meshCacheKey, string sourceLabel)
    {
        if (fileMsg == null)
            return false;

        if (!string.IsNullOrEmpty(meshCacheKey) &&
            UnisisSharedAssetPool.TryAcquireMeshData(meshCacheKey, fileMsg.content_hash, out MeshDataMessage pooledMesh))
        {
            if (showDebugLog)
                Debug.Log($"{LogTag()} Loading mesh from memory pool ({sourceLabel}): {meshCacheKey}");
            UnisisLoadQueueLog.Mesh(gameObject.name,
                $"pool HIT entity={fileMsg.entity_idx} key={meshCacheKey}");
            EnqueueLoadedMeshFile(pooledMesh, fileMsg);
            return true;
        }

        if (TryScheduleAsyncMeshFileRead(fileMsg, meshCacheKey, sourceLabel))
            return true;

        if (!string.IsNullOrEmpty(meshCacheKey) &&
            MeshDataLoader.TryLoadFromDiskCache(meshCacheKey, out MeshDataMessage cachedMesh, fileMsg.content_hash))
        {
            if (showDebugLog)
                Debug.Log($"{LogTag()} Loading mesh from disk cache ({sourceLabel}): {meshCacheKey}");
            UnisisLoadQueueLog.Mesh(gameObject.name,
                $"disk HIT entity={fileMsg.entity_idx} key={meshCacheKey}");
            EnqueueLoadedMeshFile(cachedMesh, fileMsg);
            return true;
        }

        if (UnisisConnectionLoadGate.IsInitialQueueActive)
            return false;

        if (!TryResolveMeshFilePath(fileMsg, out string filePath))
            return false;

        if (!MeshDataLoader.LoadFromPath(filePath, out MeshDataMessage meshData))
            return false;

        if (!string.IsNullOrEmpty(meshCacheKey))
        {
            try
            {
                string json = System.IO.File.ReadAllText(filePath);
                UnisisAssetDiskCache.TryWriteMeshJson(meshCacheKey, json, fileMsg.content_hash);
            }
            catch (Exception ex)
            {
                if (showDebugLog)
                    Debug.LogWarning($"{LogTag()} Mesh disk cache write skipped: {ex.Message}");
            }

            UnisisSharedAssetPool.StoreMeshData(meshCacheKey, fileMsg.content_hash, meshData);
            if (UnisisSharedAssetPool.TryAcquireMeshData(meshCacheKey, fileMsg.content_hash, out MeshDataMessage pooled))
                meshData = pooled;
        }

        if (showDebugLog)
            Debug.Log($"{LogTag()} Loading mesh from local file ({sourceLabel}): {filePath}");
        EnqueueLoadedMeshFile(meshData, fileMsg);
        return true;
    }

    void EnqueueLoadedMeshFile(MeshDataMessage meshData, MeshDataFileMessage fileMsg)
    {
        if (UnisisConnectionLoadGate.IsInitialQueueActive)
        {
            MarkMeshDataReadyInQueue(meshData, fileMsg);
            return;
        }

        ApplyMeshFileEntityIdentity(meshData, fileMsg);
        if (fileMsg != null)
            MarkMeshBuildPending(fileMsg.entity_idx);
        lock (stateLock)
        {
            pendingMeshDataToApply.Enqueue(meshData);
        }
    }

    bool TryResolveMeshFilePath(MeshDataFileMessage fileMsg, out string filePath)
    {
        filePath = null;
        if (fileMsg == null)
            return false;

        if (!string.IsNullOrEmpty(fileMsg.file_path))
        {
            string absPath = fileMsg.file_path.Replace('\\', '/');
            if (System.IO.File.Exists(absPath))
            {
                filePath = absPath;
                return true;
            }
        }

        if (!string.IsNullOrEmpty(fileMsg.file_path_relative) && !string.IsNullOrEmpty(fileMsg.project_root))
        {
            string combinedPath = System.IO.Path.Combine(fileMsg.project_root, fileMsg.file_path_relative)
                .Replace('\\', '/');
            if (System.IO.File.Exists(combinedPath))
            {
                filePath = combinedPath;
                return true;
            }
        }

        if (!string.IsNullOrEmpty(fileMsg.file_path_relative))
        {
            string unityProjectRoot = System.IO.Directory.GetCurrentDirectory();
            string relativePath = System.IO.Path.Combine(unityProjectRoot, fileMsg.file_path_relative)
                .Replace('\\', '/');
            if (System.IO.File.Exists(relativePath))
            {
                filePath = relativePath;
                return true;
            }
        }

        return false;
    }
}
