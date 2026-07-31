using System;
using System.IO;
using UnityEngine;

/// <summary>
/// Offline scene load: client cache only (unity_mesh_cache/scenes/).
/// </summary>
public partial class Sync
{
    bool offlineSceneActive;
    bool offlineFallbackAttempted;
    float offlineFallbackAfterTime;

    public bool IsOfflineSceneActive => offlineSceneActive;

    bool TryLoadOfflineSceneCache()
    {
        if (!IsBackgroundSceneConnection())
        {
            if (showDebugLog)
            {
                Debug.Log(
                    $"{LogTag()} Skip offline scene manifest (workstation port {GetActivePort()}); " +
                    "waiting for Python — mesh disk cache still used when connected.");
            }
            return false;
        }

        int port = GetActivePort();
        string profile = GetActiveClientCacheProfile() ?? "";
        string cacheRoot = UnisisAssetDiskCache.CacheRoot.Replace('\\', '/');
        UnisisClientFileLog.Cache(
            "OFFLINE_TRY",
            $"port={port} profile={profile} cacheRoot={cacheRoot}");
        return TryLoadClientSceneCache(port);
    }

    bool TryLoadClientSceneCache(int port)
    {
        if (!UnisisClientSceneCache.TryFindManifestForPort(port, out string manifestPath, out UnisisClientSceneCache.ClientSceneManifest manifest))
        {
            string msg = $"No client scene cache for port {port}";
            if (showDebugLog)
                Debug.Log($"{LogTag()} {msg}");
            UnisisClientFileLog.Cache(
                "OFFLINE_FAIL",
                $"port={port} reason=no_manifest cacheRoot={UnisisAssetDiskCache.CacheRoot.Replace('\\', '/')}/scenes/");
            return false;
        }

        UnisisClientFileLog.Cache(
            "OFFLINE_READ",
            $"port={port} profile={manifest.profile} path={manifestPath}");

        EnsureMeshHttpBaseUrl(null);

        try
        {
            if (manifest.scene_origin_active != 0)
            {
                NotePythonVisualSceneOffset(new Vector3(
                    manifest.scene_origin_x,
                    manifest.scene_origin_y,
                    manifest.scene_origin_z));
            }

            _pythonClickOpensGodView = manifest.click_god_view != 0;
            UpdateGameObjects(BuildSceneStateFromClientManifest(manifest));

            int meshQueued = 0;
            int meshMissing = 0;
            if (manifest.entities != null)
            {
                for (int i = 0; i < manifest.entities.Length; i++)
                {
                    UnisisClientSceneCache.ClientEntityRecord rec = manifest.entities[i];
                    if (rec == null || string.IsNullOrEmpty(rec.mesh_cache_key))
                        continue;

                    RememberEntityMeshCacheKey(rec.idx, rec.mesh_cache_key);
                    _clientCacheMeshEntityIds.Add(rec.idx);

                    if (UnisisConnectionLoadGate.IsInitialQueueActive)
                    {
                        var fileMsg = new MeshDataFileMessage
                        {
                            type = "mesh_data_file",
                            entity_idx = rec.idx,
                            entity_name = rec.name,
                            file_path_relative = rec.mesh_cache_key,
                        };
                        lock (stateLock)
                            EnqueueMeshFileMessage(fileMsg);
                        meshQueued++;
                        continue;
                    }

                    if (!MeshDataLoader.TryLoadFromDiskCache(rec.mesh_cache_key, out MeshDataMessage meshData) || meshData == null)
                    {
                        meshMissing++;
                        Debug.LogWarning($"{LogTag()} Client cache mesh missing: {rec.mesh_cache_key}");
                        continue;
                    }
                    meshData.entity_idx = rec.idx;
                    if (!string.IsNullOrEmpty(rec.name))
                        meshData.entity_name = rec.name;
                    lock (stateLock)
                        pendingMeshDataToApply.Enqueue(meshData);
                    meshQueued++;
                }
            }

            offlineSceneActive = true;
            string summary =
                $"port={port} profile={manifest.profile} entities={manifest.entities?.Length ?? 0} " +
                $"meshesQueued={meshQueued} meshesMissing={meshMissing} path={manifestPath}";
            Debug.LogWarning(
                $"{LogTag()} CLIENT offline scene loaded ({summary}) — will NOT connect to Python");
            UnisisClientFileLog.Cache(
                meshMissing > 0 ? "OFFLINE_PARTIAL" : "OFFLINE_OK",
                summary);
            return true;
        }
        catch (Exception ex)
        {
            string msg = $"Client offline scene load failed: {ex.Message}";
            Debug.LogWarning($"{LogTag()} {msg}");
            UnisisClientFileLog.Cache("OFFLINE_FAIL", $"port={port} reason={ex.Message} path={manifestPath}");
            return false;
        }
    }

    static SceneState BuildSceneStateFromClientManifest(UnisisClientSceneCache.ClientSceneManifest manifest)
    {
        var state = new SceneState();
        state.scene_origin_active = manifest.scene_origin_active;
        state.scene_origin_x = manifest.scene_origin_x;
        state.scene_origin_y = manifest.scene_origin_y;
        state.scene_origin_z = manifest.scene_origin_z;
        int n = manifest.entities?.Length ?? 0;
        state.entities = new EntityState[n];
        for (int i = 0; i < n; i++)
        {
            UnisisClientSceneCache.ClientEntityRecord rec = manifest.entities[i];
            var es = new EntityState();
            if (rec == null)
            {
                state.entities[i] = es;
                continue;
            }
            es.idx = rec.idx;
            es.uid = rec.uid;
            es.name = rec.name;
            es.position = rec.position;
            es.rotation = rec.rotation;
            es.shape_type = rec.shape_type;
            es.shape_params = rec.shape_params;
            es.color = rec.color;
            es.tags = rec.tags;
            state.entities[i] = es;
        }
        return state;
    }
}
