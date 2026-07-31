using System;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using UnityEngine;

/// <summary>
/// Memory and main-thread scheduling during <see cref="UnisisConnectionManager"/> sequential load.
/// </summary>
public partial class Sync
{
    const int LoadQueueLinksPerFrame = 2;

    struct PendingMeshLoadResult
    {
        public MeshDataMessage MeshData;
        public MeshDataFileMessage FileMsg;
        public string MeshCacheKey;
        public string SourceLabel;
        public string FilePath;
        public string JsonForCache;
    }

    MeshDataMessage _stagedMeshBuildMessage;
    int _stagedNextLinkIndex;
    bool _meshBuildStagingActive;
    int _asyncMeshJsonReadsInFlight;
    readonly Queue<PendingMeshLoadResult> _pendingMeshLoadResults = new Queue<PendingMeshLoadResult>();
    readonly object _pendingMeshLoadResultsLock = new object();
    readonly HashSet<int> _pendingMeshFileEntityIndices = new HashSet<int>();

    public int PendingMeshFileQueueCount
    {
        get
        {
            lock (stateLock)
                return pendingMeshFileQueue.Count;
        }
    }

    public int PendingMeshJsonReadCount => _asyncMeshJsonReadsInFlight;

    public void LogLoadQueueFrameHeartbeat()
    {
        int pendingResults;
        lock (_pendingMeshLoadResultsLock)
            pendingResults = _pendingMeshLoadResults.Count;

        UnisisLoadQueueLog.Heartbeat(
            name,
            $"connected={IsConnected()} connecting={isConnecting} offline={offlineSceneActive} " +
            $"meshQ={PendingMeshFileQueueCount} jsonFlight={_asyncMeshJsonReadsInFlight} jsonDoneQ={pendingResults} " +
            $"meshReady={meshDataReceived.Count} sceneState={_hasReceivedAnySceneState}");
    }

    void EnqueueMeshFileMessage(MeshDataFileMessage fileMsg)
    {
        if (fileMsg == null)
            return;
        int entityIdx = fileMsg.entity_idx;
        if (entityIdx >= 0)
        {
            if (meshDataReceived.TryGetValue(entityIdx, out bool ready) && ready)
                return;
            if (_pendingMeshFileEntityIndices.Contains(entityIdx))
                return;
            _pendingMeshFileEntityIndices.Add(entityIdx);
        }
        pendingMeshFileQueue.Enqueue(fileMsg);
    }

    bool TryTakeNextMeshFileMessage(out MeshDataFileMessage fileMsg)
    {
        fileMsg = null;
        if (pendingMeshFileQueue.Count == 0)
            return false;
        if (UnisisConnectionLoadGate.IsInitialQueueActive && _asyncMeshJsonReadsInFlight > 0)
            return false;
        fileMsg = pendingMeshFileQueue.Dequeue();
        UnisisLoadQueueLog.Mesh(name,
            $"dequeue mesh_file entity={fileMsg?.entity_idx ?? -1} queueLeft={pendingMeshFileQueue.Count}");
        return true;
    }

    void ClearPendingMeshFileQueue()
    {
        pendingMeshFileQueue.Clear();
        _pendingMeshFileEntityIndices.Clear();
    }

    void ReleasePendingMeshFileEntity(int entityIdx)
    {
        if (entityIdx >= 0)
            _pendingMeshFileEntityIndices.Remove(entityIdx);
    }

    /// <summary>During initial queue: cache parsed mesh JSON only — no Unity geom build on main thread.</summary>
    public static bool ShouldDeferMeshGeometryBuild(Sync sync)
    {
        return sync != null && UnisisConnectionLoadGate.IsInitialQueueActive;
    }

    public void MarkMeshDataReadyInQueue(MeshDataMessage meshData, MeshDataFileMessage fileMsg)
    {
        ApplyMeshFileEntityIdentity(meshData, fileMsg);
        int entityIdx = meshData != null ? meshData.entity_idx : (fileMsg != null ? fileMsg.entity_idx : -1);
        if (entityIdx < 0)
            return;

        meshDataReceived[entityIdx] = true;
        ReleasePendingMeshFileEntity(entityIdx);
        NotifyMeshLoadSucceeded(entityIdx);
        ClearMeshBuildPending(entityIdx);
        if (fileMsg != null)
            _cachedMeshFileByEntity[entityIdx] = CloneMeshFileMessage(fileMsg);
        UnisisLoadQueueLog.Mesh(name,
            $"mesh data cached entity={entityIdx} links={meshData?.links?.Length ?? 0}");
    }

    /// <summary>
    /// After the initial queue: build scene geometry from pool snapshots without replaying TCP mesh_file.
    /// Returns false when no queue snapshots exist (caller should fall back to full TCP reload).
    /// </summary>
    public bool TryBeginWakeFromQueuedMeshCache()
    {
        if (_cachedMeshFileByEntity.Count == 0)
            return false;

        ResetMeshBuildPipeline();
        ClearPendingMeshFileQueue();
        meshDataReceived.Clear();
        entityMap.Clear();
        linkMap.Clear();
        entityShapeTypeMap.Clear();
        _meshBuildStagingActive = false;
        _stagedMeshBuildMessage = null;
        _stagedNextLinkIndex = 0;
        offlineSceneActive = false;
        offlineFallbackAttempted = false;

        GameObject root = unisisSceneRoot;
        if (root != null)
        {
            for (int i = root.transform.childCount - 1; i >= 0; i--)
            {
                Transform child = root.transform.GetChild(i);
                if (child != null)
                    Destroy(child.gameObject);
            }
        }

        int enqueued = 0;
        foreach (KeyValuePair<int, MeshDataFileMessage> kv in _cachedMeshFileByEntity)
        {
            int entityIdx = kv.Key;
            MeshDataFileMessage fileMsg = kv.Value;
            if (fileMsg == null)
                continue;
            if (!_entityMeshCacheKeys.TryGetValue(entityIdx, out string cacheKey) ||
                string.IsNullOrEmpty(cacheKey))
                continue;
            _entityMeshContentHashes.TryGetValue(entityIdx, out string contentHash);
            if (!UnisisSharedAssetPool.TryAcquireMeshData(cacheKey, contentHash, out MeshDataMessage meshData) ||
                meshData == null)
                continue;

            EnqueueLoadedMeshFile(meshData, fileMsg);
            enqueued++;
        }

        if (enqueued == 0)
            return false;

        if (_sceneStateSnapshot != null)
            UpdateGameObjects(_sceneStateSnapshot);

        UnisisLoadQueueLog.Phase(name, $"wake from queue cache enqueued={enqueued}");
        return true;
    }

    bool HasLoadQueueMeshStagingWork() => _meshBuildStagingActive;

    bool HasPendingMeshJsonReads()
    {
        if (_asyncMeshJsonReadsInFlight > 0)
            return true;
        lock (_pendingMeshLoadResultsLock)
            return _pendingMeshLoadResults.Count > 0;
    }

    /// <summary>
    /// Park loaded visuals during the initial queue: hide only (no Destroy hitch between workstations).
    /// Disk cache + scene snapshot remain for wake reload.
    /// </summary>
    public void ReleaseParkedSceneVisuals()
    {
        if (!UnisisConnectionLoadGate.IsInitialQueueActive)
            return;

        ResetMeshBuildPipeline();
        ClearPendingMeshFileQueue();
        _meshBuildStagingActive = false;
        _stagedMeshBuildMessage = null;
        _stagedNextLinkIndex = 0;

        // Keep meshDataReceived, _cachedMeshFileByEntity, scene snapshot, and pool keys for wake.
        GameObject root = unisisSceneRoot;
        if (root == null)
            return;

        for (int i = root.transform.childCount - 1; i >= 0; i--)
        {
            Transform child = root.transform.GetChild(i);
            if (child != null)
                Destroy(child.gameObject);
        }
    }

    /// <summary>Clear delivery flags before wake reconnect so geometry rebuilds from cache/TCP.</summary>
    public void ResetMeshDeliveryStateForWake()
    {
        ClearCachedMeshWakeSnapshots();
        ResetMeshBuildPipeline();
        ClearMeshLoadRetries();
        ClearPendingMeshFileQueue();
        meshDataReceived.Clear();
        entityMap.Clear();
        linkMap.Clear();
        entityShapeTypeMap.Clear();
        _meshBuildStagingActive = false;
        _stagedMeshBuildMessage = null;
        _stagedNextLinkIndex = 0;

        // We are about to Destroy all geometry below, so the previously loaded offline scene no
        // longer exists. Clearing these flags lets the wake reconnect attempt fall back to the local
        // scene cache again when Python is unreachable; otherwise IsOfflineSceneActive stays true,
        // the wake wait loop exits immediately, and the background scene ends up empty.
        offlineSceneActive = false;
        offlineFallbackAttempted = false;

        GameObject root = unisisSceneRoot;
        if (root == null)
            return;

        for (int i = root.transform.childCount - 1; i >= 0; i--)
        {
            Transform child = root.transform.GetChild(i);
            if (child != null)
                Destroy(child.gameObject);
        }
    }

    /// <summary>Spread-destroy hidden scene geometry (between queue items or before wake).</summary>
    public System.Collections.IEnumerator ClearParkedSceneGeometryCoroutine(int destroyBudgetPerFrame = 8)
    {
        GameObject root = unisisSceneRoot;
        if (root == null)
            yield break;

        while (root.transform.childCount > 0)
        {
            int budget = destroyBudgetPerFrame;
            for (int i = root.transform.childCount - 1; i >= 0 && budget > 0; i--)
            {
                Transform child = root.transform.GetChild(i);
                if (child != null)
                    Destroy(child.gameObject);
                budget--;
            }
            yield return null;
        }

        meshDataReceived.Clear();
        entityMap.Clear();
        linkMap.Clear();
        entityShapeTypeMap.Clear();
        ResetMeshBuildPipeline();
    }

    /// <summary>One mesh-build step per frame — geometry build disabled entirely during initial queue.</summary>
    void ProcessMeshBuildQueueWithLoadBudget()
    {
        if (UnisisConnectionLoadGate.IsInitialQueueActive)
            return;
        ProcessMeshBuildQueue();
    }

    void StartMeshBuildStaging(MeshDataMessage meshData)
    {
        _stagedMeshBuildMessage = meshData;
        _stagedNextLinkIndex = 0;
        _meshBuildStagingActive = true;
        currentMeshBuildTasks = new List<(int, LinkMeshData, GeomMeshData)>();

        if (meshData == null || meshData.links == null || meshData.links.Length == 0)
        {
            currentMeshBuildMessage = meshData;
            EndMeshBuildJob(meshData);
            currentMeshBuildMessage = null;
            currentMeshBuildTasks = null;
            currentMeshBuildTaskIndex = 0;
            _meshBuildStagingActive = false;
            _stagedMeshBuildMessage = null;
            return;
        }

        int entityIdx = meshData.entity_idx;
        GameObject entityRoot = GetOrCreateEntityRoot(entityIdx, meshData.entity_name);
        if (linkMap.ContainsKey(entityIdx))
            linkMap[entityIdx].Clear();
        else
            linkMap[entityIdx] = new Dictionary<int, GameObject>();

        for (int i = entityRoot.transform.childCount - 1; i >= 0; i--)
            Destroy(entityRoot.transform.GetChild(i).gameObject);

        entityRoot.SetActive(false);
    }

    /// <returns>True when staging still owns this frame (stop further mesh build work).</returns>
    bool AdvanceMeshBuildStaging()
    {
        if (!_meshBuildStagingActive || _stagedMeshBuildMessage == null)
            return false;

        MeshDataMessage meshData = _stagedMeshBuildMessage;
        int entityIdx = meshData.entity_idx;
        if (!entityMap.TryGetValue(entityIdx, out GameObject entityRoot) || entityRoot == null)
        {
            _meshBuildStagingActive = false;
            _stagedMeshBuildMessage = null;
            return false;
        }

        int linksCreated = 0;
        while (_stagedNextLinkIndex < meshData.links.Length && linksCreated < LoadQueueLinksPerFrame)
        {
            LinkMeshData linkData = meshData.links[_stagedNextLinkIndex];
            _stagedNextLinkIndex++;
            if (linkData == null)
                continue;

            bool hasNoGeoms = linkData.geoms == null || linkData.geoms.Length == 0;
            GameObject linkGo = new GameObject($"Link_{linkData.link_idx_local}_{linkData.link_name}");
            SetLayerRecursively(linkGo, gameObject.layer);
            linkGo.transform.SetParent(entityRoot.transform, false);
            linkGo.transform.localPosition = Vector3.zero;
            linkGo.transform.localRotation = Quaternion.identity;
            linkGo.SetActive(true);
            linkMap[entityIdx][linkData.link_idx_local] = linkGo;
            linksCreated++;

            if (hasNoGeoms)
                continue;

            foreach (GeomMeshData geomData in linkData.geoms)
            {
                if (geomData.vertices == null || geomData.faces == null)
                    continue;
                currentMeshBuildTasks.Add((linkData.link_idx_local, linkData, geomData));
            }
        }

        if (_stagedNextLinkIndex < meshData.links.Length)
            return true;

        currentMeshBuildMessage = meshData;
        currentMeshBuildTaskIndex = 0;
        _meshBuildStagingActive = false;
        _stagedMeshBuildMessage = null;

        if (currentMeshBuildTasks.Count == 0)
        {
            EndMeshBuildJob(currentMeshBuildMessage);
            currentMeshBuildMessage = null;
            currentMeshBuildTasks = null;
            currentMeshBuildTaskIndex = 0;
        }

        return false;
    }

    bool TryScheduleAsyncMeshFileRead(MeshDataFileMessage fileMsg, string meshCacheKey, string sourceLabel)
    {
        if (!UnisisConnectionLoadGate.IsInitialQueueActive)
            return false;

        if (_asyncMeshJsonReadsInFlight > 0)
            return false;

        string readPath = null;
        if (!string.IsNullOrEmpty(meshCacheKey) &&
            UnisisAssetDiskCache.TryResolveMeshJsonFilePath(meshCacheKey, out readPath))
        {
            // resolved below
        }
        else if (!TryResolveMeshFilePath(fileMsg, out readPath))
            return false;

        MarkMeshLoadInFlight(fileMsg.entity_idx, true);
        Interlocked.Increment(ref _asyncMeshJsonReadsInFlight);
        UnisisLoadQueueLog.Mesh(name,
            $"async read START entity={fileMsg.entity_idx} path={readPath} key={meshCacheKey}");
        string capturedPath = readPath;
        string capturedCacheKey = meshCacheKey;
        string syncName = gameObject.name;
        ThreadPool.QueueUserWorkItem(_ =>
        {
            PendingMeshLoadResult result = default;
            try
            {
                var sw = System.Diagnostics.Stopwatch.StartNew();
                string json = File.ReadAllText(capturedPath);
                if (string.IsNullOrEmpty(json) ||
                    !MeshDataLoader.TryParseMeshJson(json, out MeshDataMessage meshData))
                {
                    UnisisLoadQueueLog.Mesh(syncName,
                        $"async read PARSE FAIL entity={fileMsg?.entity_idx ?? -1} path={capturedPath}");
                    return;
                }

                sw.Stop();
                UnisisLoadQueueLog.Mesh(syncName,
                    $"async read DONE entity={fileMsg?.entity_idx ?? -1} parseMs={sw.ElapsedMilliseconds} " +
                    $"links={meshData.links?.Length ?? 0} bytes={json.Length}");

                result = new PendingMeshLoadResult
                {
                    MeshData = meshData,
                    FileMsg = fileMsg,
                    MeshCacheKey = capturedCacheKey,
                    SourceLabel = sourceLabel,
                    FilePath = capturedPath,
                    JsonForCache = json,
                };
            }
            catch (Exception ex)
            {
                UnisisLoadQueueLog.Mesh(syncName,
                    $"async read IO FAIL entity={fileMsg?.entity_idx ?? -1} err={ex.Message}");
                return;
            }
            finally
            {
                Interlocked.Decrement(ref _asyncMeshJsonReadsInFlight);
            }

            if (result.MeshData == null)
                return;

            lock (_pendingMeshLoadResultsLock)
                _pendingMeshLoadResults.Enqueue(result);
        });
        return true;
    }

    void TickPendingMeshJsonReads()
    {
        if (!UnisisConnectionLoadGate.IsInitialQueueActive)
            return;

        PendingMeshLoadResult pending;
        lock (_pendingMeshLoadResultsLock)
        {
            if (_pendingMeshLoadResults.Count == 0)
                return;
            pending = _pendingMeshLoadResults.Dequeue();
        }

        MeshDataFileMessage fileMsg = pending.FileMsg;
        if (fileMsg != null)
            MarkMeshLoadInFlight(fileMsg.entity_idx, false);

        MeshDataMessage meshData = pending.MeshData;
        if (meshData == null)
            return;

        if (!string.IsNullOrEmpty(pending.MeshCacheKey))
        {
            try
            {
                if (!string.IsNullOrEmpty(pending.JsonForCache))
                    UnisisAssetDiskCache.TryWriteMeshJson(pending.MeshCacheKey, pending.JsonForCache, fileMsg?.content_hash);
            }
            catch (Exception ex)
            {
                if (showDebugLog)
                    Debug.LogWarning($"{LogTag()} Mesh disk cache write skipped: {ex.Message}");
            }

            UnisisSharedAssetPool.StoreMeshData(pending.MeshCacheKey, fileMsg?.content_hash, meshData);
            if (UnisisSharedAssetPool.TryAcquireMeshData(pending.MeshCacheKey, fileMsg?.content_hash, out MeshDataMessage pooled))
                meshData = pooled;
        }

        if (showDebugLog)
        {
            string label = string.IsNullOrEmpty(pending.SourceLabel) ? "async" : pending.SourceLabel;
            Debug.Log($"{LogTag()} Loading mesh from async read ({label}): {pending.FilePath}");
        }

        UnisisLoadQueueLog.Mesh(name,
            $"apply async read entity={meshData.entity_idx} src={pending.SourceLabel} path={pending.FilePath}");

        EnqueueLoadedMeshFile(meshData, fileMsg);
    }
}
