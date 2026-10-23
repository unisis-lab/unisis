using System;
using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// After an online sync, persist scene layout + mesh cache keys under unity_mesh_cache/scenes/.
/// </summary>
public partial class Sync
{
    string _unityCacheProfile;
    string _configuredCacheProfile;
    int _unitySyncPortFromServer;
    readonly Dictionary<int, string> _entityMeshCacheKeys = new Dictionary<int, string>();
    readonly Dictionary<int, string> _entityMeshContentHashes = new Dictionary<int, string>();
    readonly HashSet<int> _clientCacheMeshEntityIds = new HashSet<int>();
    string _clientSceneCacheSignature;
    SceneState _sceneStateSnapshot;
    string _clientSceneCacheSkipLogKey;
    bool _queuedClientManifestPrimed;

    public void SetClientCacheProfile(string profile)
    {
        _configuredCacheProfile = string.IsNullOrWhiteSpace(profile) ? null : profile.Trim();
        if (!string.IsNullOrEmpty(_configuredCacheProfile))
            _unityCacheProfile = _configuredCacheProfile;
    }

    /// <summary>Active client scene cache profile for offline cache and material overrides.</summary>
    public string GetActiveClientCacheProfile()
    {
        if (!string.IsNullOrEmpty(_unityCacheProfile))
            return _unityCacheProfile;
        return _configuredCacheProfile;
    }

    void ResetClientSceneCacheTracking()
    {
        _unityCacheProfile = _configuredCacheProfile;
        _unitySyncPortFromServer = 0;
        _entityMeshCacheKeys.Clear();
        _entityMeshContentHashes.Clear();
        _clientCacheMeshEntityIds.Clear();
        _clientSceneCacheSignature = null;
        _clientSceneCacheSkipLogKey = null;
        ClearMeshLoadRetries();
    }

    /// <summary>
    /// Python clears mesh_sent_map on connect and resends file paths; Unity must not skip stale meshDataReceived.
    /// </summary>
    void ResetMeshDeliveryStateForResync()
    {
        meshDataReceived.Clear();
        _entityMeshContentHashes.Clear();
        ResetMeshBuildPipeline();
        ClearHttpTextureCache();
        ClearMeshLoadRetries();
    }

    void CaptureSceneStateSnapshot(SceneState state)
    {
        if (state != null && state.entities != null && state.entities.Length > 0)
            _sceneStateSnapshot = state;
    }

    /// <summary>
    /// Initial queue fast path: when a client scene manifest exists and every mesh/robot entity is
    /// already in the shared pool or disk cache, hydrate snapshot + mesh cache without TCP.
    /// </summary>
    public bool TryFastCompleteQueueFromClientCache()
    {
        if (!UnisisConnectionLoadGate.IsInitialQueueActive)
            return false;
        if (IsBackgroundSceneConnection())
            return false;

        int port = GetActivePort();
        if (!UnisisClientSceneCache.TryFindManifestForPort(
                port, out string manifestPath, out UnisisClientSceneCache.ClientSceneManifest manifest))
            return false;
        if (manifest.entities == null || manifest.entities.Length == 0)
            return false;

        for (int i = 0; i < manifest.entities.Length; i++)
        {
            UnisisClientSceneCache.ClientEntityRecord rec = manifest.entities[i];
            if (rec == null)
                continue;
            string shapeType = rec.shape_type ?? string.Empty;
            if (shapeType != "robot" && shapeType != "mesh")
                continue;
            if (string.IsNullOrEmpty(rec.mesh_cache_key) || !IsClientMeshKeyLocal(rec.mesh_cache_key))
                return false;
        }

        if (manifest.scene_origin_active != 0)
        {
            NotePythonVisualSceneOffset(new Vector3(
                manifest.scene_origin_x,
                manifest.scene_origin_y,
                manifest.scene_origin_z));
        }

        SceneState state = BuildSceneStateFromClientManifest(manifest);
        CaptureSceneStateSnapshot(state);
        RebuildMeshDependentEntitiesFromState(state);
        _hasReceivedAnySceneState = true;

        int cached = 0;
        for (int i = 0; i < manifest.entities.Length; i++)
        {
            UnisisClientSceneCache.ClientEntityRecord rec = manifest.entities[i];
            if (rec == null || string.IsNullOrEmpty(rec.mesh_cache_key))
                continue;
            if (meshDataReceived.TryGetValue(rec.idx, out bool ready) && ready)
                continue;

            string cacheKey = rec.mesh_cache_key;
            if (!UnisisSharedAssetPool.TryAcquireMeshData(cacheKey, null, out MeshDataMessage meshData) &&
                !MeshDataLoader.TryLoadFromDiskCache(cacheKey, out meshData))
                return false;

            meshData.entity_idx = rec.idx;
            if (!string.IsNullOrEmpty(rec.name))
                meshData.entity_name = rec.name;

            RememberEntityMeshCacheKey(rec.idx, cacheKey);
            _clientCacheMeshEntityIds.Add(rec.idx);

            var fileMsg = new MeshDataFileMessage
            {
                type = "mesh_data_file",
                entity_idx = rec.idx,
                entity_name = rec.name,
                file_path_relative = cacheKey,
            };
            EnqueueLoadedMeshFile(meshData, fileMsg);
            cached++;
        }

        UnisisLoadQueueLog.Phase(name,
            $"FAST queue client cache port={port} meshes={cached} path={manifestPath}");
        return IsQueueLoadSettled(0.05f);
    }

    static bool IsClientMeshKeyLocal(string cacheKey)
    {
        if (string.IsNullOrEmpty(cacheKey))
            return false;
        if (UnisisSharedAssetPool.TryAcquireMeshData(cacheKey, null, out _))
            return true;
        return UnisisAssetDiskCache.TryResolveMeshJsonFilePath(cacheKey, out _);
    }

    /// <summary>
    /// During the initial load queue, enqueue all manifest meshes immediately so we do not wait for
    /// Python to resend mesh_data_file one entity at a time when a client scene cache exists.
    /// </summary>
    void TryPrimeQueuedMeshesFromClientSceneCache()
    {
        if (_queuedClientManifestPrimed)
            return;
        if (!UnisisConnectionLoadGate.IsInitialQueueActive)
            return;
        if (IsBackgroundSceneConnection())
            return;

        int port = GetActivePort();
        if (!UnisisClientSceneCache.TryFindManifestForPort(
                port, out _, out UnisisClientSceneCache.ClientSceneManifest manifest))
            return;
        if (manifest.entities == null || manifest.entities.Length == 0)
            return;

        _queuedClientManifestPrimed = true;
        int primed = 0;
        for (int i = 0; i < manifest.entities.Length; i++)
        {
            UnisisClientSceneCache.ClientEntityRecord rec = manifest.entities[i];
            if (rec == null || string.IsNullOrEmpty(rec.mesh_cache_key))
                continue;
            if (meshDataReceived.TryGetValue(rec.idx, out bool ready) && ready)
                continue;

            string cacheKey = rec.mesh_cache_key;
            bool hasPool = UnisisSharedAssetPool.TryAcquireMeshData(cacheKey, null, out _);
            bool hasDisk = !hasPool && UnisisAssetDiskCache.TryResolveMeshJsonFilePath(cacheKey, out _);
            if (!hasPool && !hasDisk)
                continue;

            RememberEntityMeshCacheKey(rec.idx, cacheKey);
            _clientCacheMeshEntityIds.Add(rec.idx);

            var fileMsg = new MeshDataFileMessage
            {
                type = "mesh_data_file",
                entity_idx = rec.idx,
                entity_name = rec.name,
                file_path_relative = rec.mesh_cache_key,
            };
            lock (stateLock)
                EnqueueMeshFileMessage(fileMsg);
            primed++;
        }

        if (primed > 0)
        {
            UnisisLoadQueueLog.Phase(name,
                $"primed {primed} mesh(s) from client manifest port={port}");
        }
    }

    void CaptureSceneOriginCacheMeta(SceneOriginMessage origin, string rawJson)
    {
        string prevProfile = _unityCacheProfile;
        if (origin != null)
        {
            if (!string.IsNullOrEmpty(origin.cache_profile))
                _unityCacheProfile = origin.cache_profile;
            if (origin.sync_port > 0)
                _unitySyncPortFromServer = origin.sync_port;
        }

        if (!string.IsNullOrEmpty(rawJson))
        {
            if (TryReadJsonString(rawJson, "cache_profile", out string profile) && !string.IsNullOrEmpty(profile))
                _unityCacheProfile = profile;
            if (TryReadJsonInt(rawJson, "sync_port", out int port) && port > 0)
                _unitySyncPortFromServer = port;
        }

        if (string.IsNullOrEmpty(_unityCacheProfile) && !string.IsNullOrEmpty(_configuredCacheProfile))
            _unityCacheProfile = _configuredCacheProfile;

        if (!string.Equals(prevProfile, _unityCacheProfile, StringComparison.Ordinal) && this == Sync.DefaultSync)
            UnisisMaterialOverrideStore.ReloadForSync(this);
    }

    void RememberEntityMeshCacheKey(int entityIdx, string cacheKey)
    {
        if (entityIdx < 0)
            return;
        _clientCacheMeshEntityIds.Add(entityIdx);
        if (string.IsNullOrEmpty(cacheKey))
            return;
        _entityMeshCacheKeys[entityIdx] = cacheKey;
    }

    void RememberEntityMeshContentHash(int entityIdx, string contentHash)
    {
        if (entityIdx < 0 || string.IsNullOrEmpty(contentHash))
            return;
        _entityMeshContentHashes[entityIdx] = contentHash;
    }

    void TickClientSceneCacheExport()
    {
        if (UnisisConnectionLoadGate.IsInitialQueueActive)
            return;
        TryExportClientSceneCacheIfReady();
    }

    void TryExportClientSceneCacheIfReady()
    {
        if (string.IsNullOrEmpty(_unityCacheProfile))
        {
            if (string.IsNullOrEmpty(_configuredCacheProfile))
            {
                LogClientSceneCacheSkipOnce("no_cache_profile");
                return;
            }
            _unityCacheProfile = _configuredCacheProfile;
        }

        if (pendingMeshFileQueue.Count > 0 || pendingMeshDataToApply.Count > 0 || currentMeshBuildMessage != null)
        {
            LogClientSceneCacheSkipOnce("mesh_work_pending");
            return;
        }

        if (!AllTrackedMeshesReady(out string waitReason))
        {
            LogClientSceneCacheSkipOnce(waitReason);
            return;
        }

        SceneState state = _sceneStateSnapshot ?? BuildSceneStateSnapshotFromEntityMap();
        if (state == null || state.entities == null || state.entities.Length == 0)
        {
            LogClientSceneCacheSkipOnce("no_scene_snapshot");
            return;
        }

        string signature = BuildClientSceneCacheSignature(state);
        if (signature == _clientSceneCacheSignature)
            return;

        var records = new List<UnisisClientSceneCache.ClientEntityRecord>(state.entities.Length);
        for (int i = 0; i < state.entities.Length; i++)
        {
            EntityState es = state.entities[i];
            if (es == null)
                continue;
            var rec = new UnisisClientSceneCache.ClientEntityRecord
            {
                idx = es.idx,
                uid = es.uid,
                name = es.name,
                position = es.position,
                rotation = es.rotation,
                shape_type = es.shape_type,
                shape_params = es.shape_params,
                color = es.color,
                tags = es.tags,
            };
            string cacheKey = ResolveMeshCacheKey(es);
            if (!string.IsNullOrEmpty(cacheKey))
                rec.mesh_cache_key = cacheKey;
            records.Add(rec);
        }

        int syncPort = _unitySyncPortFromServer > 0 ? _unitySyncPortFromServer : GetActivePort();
        var manifest = new UnisisClientSceneCache.ClientSceneManifest
        {
            scene_origin_active = state.scene_origin_active,
            scene_origin_x = state.scene_origin_x,
            scene_origin_y = state.scene_origin_y,
            scene_origin_z = state.scene_origin_z,
            click_god_view = _pythonClickOpensGodView ? 1 : 0,
            entities = records.ToArray(),
        };

        if (UnisisClientSceneCache.TryWriteManifest(_unityCacheProfile, syncPort, manifest))
        {
            _clientSceneCacheSignature = signature;
            _clientSceneCacheSkipLogKey = null;
            string manifestPath = UnisisClientSceneCache.GetSceneManifestPath(_unityCacheProfile);
            UnisisClientFileLog.Cache(
                "CACHE_SAVED",
                $"port={syncPort} profile={_unityCacheProfile} entities={records.Count} " +
                $"meshes={_clientCacheMeshEntityIds.Count} path={manifestPath}");
        }
    }

    bool AllTrackedMeshesReady(out string reason)
    {
        reason = null;
        if (_clientCacheMeshEntityIds.Count == 0)
        {
            reason = "no_mesh_targets";
            return false;
        }

        int pendingMeshes = 0;
        int pendingKeys = 0;
        foreach (int idx in _clientCacheMeshEntityIds)
        {
            if (!meshDataReceived.TryGetValue(idx, out bool ready) || !ready)
                pendingMeshes++;
            else if (string.IsNullOrEmpty(ResolveMeshCacheKeyForIdx(idx)))
                pendingKeys++;
        }

        if (pendingMeshes > 0)
        {
            reason = $"meshes_loading:{pendingMeshes}/{_clientCacheMeshEntityIds.Count}";
            return false;
        }
        if (pendingKeys > 0)
        {
            reason = $"mesh_keys_missing:{pendingKeys}/{_clientCacheMeshEntityIds.Count}";
            return false;
        }
        return true;
    }

    SceneState BuildSceneStateSnapshotFromEntityMap()
    {
        if (entityMap == null || entityMap.Count == 0)
            return null;

        var entities = new List<EntityState>(entityMap.Count);
        foreach (KeyValuePair<int, GameObject> kv in entityMap)
        {
            int idx = kv.Key;
            GameObject go = kv.Value;
            if (go == null)
                continue;

            string shapeType = "unknown";
            if (entityShapeTypeMap != null && entityShapeTypeMap.TryGetValue(idx, out string mapped))
                shapeType = mapped ?? "unknown";

            var es = new EntityState
            {
                idx = idx,
                uid = idx.ToString(),
                name = go.name,
                shape_type = shapeType,
                position = new float[3],
                rotation = new float[4] { 1f, 0f, 0f, 0f },
            };

            Transform t = go.transform;
            Vector3 localPos = t.localPosition;
            es.position[0] = localPos.x;
            es.position[1] = -localPos.z;
            es.position[2] = localPos.y;
            Quaternion localRot = t.localRotation;
            es.rotation[0] = localRot.w;
            es.rotation[1] = localRot.x;
            es.rotation[2] = -localRot.y;
            es.rotation[3] = localRot.z;
            entities.Add(es);
        }

        if (entities.Count == 0)
            return null;

        return new SceneState
        {
            scene_origin_active = _pythonVisualSceneOffsetKnown ? 1 : 0,
            scene_origin_x = _pythonVisualSceneOffset.x,
            scene_origin_y = _pythonVisualSceneOffset.y,
            scene_origin_z = _pythonVisualSceneOffset.z,
            entities = entities.ToArray(),
        };
    }

    string ResolveMeshCacheKey(EntityState es)
    {
        if (es == null)
            return null;
        return ResolveMeshCacheKeyForIdx(es.idx, es.name, es.uid);
    }

    string ResolveMeshCacheKeyForIdx(int idx, string name = null, string uid = null)
    {
        if (_entityMeshCacheKeys.TryGetValue(idx, out string known) && !string.IsNullOrEmpty(known))
            return known;

        string[] idCandidates = { name, uid, idx.ToString() };
        for (int i = 0; i < idCandidates.Length; i++)
        {
            string id = idCandidates[i];
            if (string.IsNullOrEmpty(id))
                continue;
            string key = $"unity_mesh_data/mesh_{id}.json";
            if (MeshDataLoader.TryLoadFromDiskCache(key, out _))
            {
                _entityMeshCacheKeys[idx] = key;
                return key;
            }
        }

        return null;
    }

    void LogClientSceneCacheSkipOnce(string reason)
    {
        if (string.IsNullOrEmpty(reason) || reason == _clientSceneCacheSkipLogKey)
            return;
        _clientSceneCacheSkipLogKey = reason;
        // Expected for connections without a cache profile — not actionable, do not spam Console.
        if (reason == "no_cache_profile")
            return;
        if (showDebugLog)
            Debug.Log($"{LogTag()} Client scene cache not written yet: {reason}");
    }

    static bool IsMeshShape(string shapeType)
    {
        return string.Equals(shapeType, "mesh", System.StringComparison.OrdinalIgnoreCase);
    }

    string BuildClientSceneCacheSignature(SceneState state)
    {
        var parts = new List<string>(state.entities.Length * 2 + 4);
        parts.Add(_unityCacheProfile ?? "");
        parts.Add((_unitySyncPortFromServer > 0 ? _unitySyncPortFromServer : GetActivePort()).ToString());
        parts.Add(state.scene_origin_active.ToString());
        parts.Add($"{state.scene_origin_x},{state.scene_origin_y},{state.scene_origin_z}");
        for (int i = 0; i < state.entities.Length; i++)
        {
            EntityState es = state.entities[i];
            if (es == null)
                continue;
            parts.Add($"{es.idx}:{es.shape_type}");
            string key = ResolveMeshCacheKey(es);
            if (!string.IsNullOrEmpty(key))
                parts.Add(key);
            if (_entityMeshContentHashes.TryGetValue(es.idx, out string hash) && !string.IsNullOrEmpty(hash))
                parts.Add(hash);
        }
        return string.Join("|", parts);
    }
}
