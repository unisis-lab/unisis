using System;
using System.IO;
using UnityEngine;

/// <summary>
/// Auto offline load when <c>unity_mesh_data/scenes/&lt;profile&gt;/manifest.json</c> exists and
/// <c>manifest.sync_port</c> matches this Sync's TCP port (from YAML <c>scene.unity</c>).
/// No Inspector toggles.
/// </summary>
public partial class Sync
{
    bool offlineSceneActive;
    bool offlineFallbackAttempted;
    float offlineFallbackAfterTime;

    public bool IsOfflineSceneActive => offlineSceneActive;

    [Serializable]
    class OfflineSceneManifest
    {
        public int version;
        public string profile;
        public string project_root;
        public int sync_port;
        public int scene_origin_active;
        public float scene_origin_x;
        public float scene_origin_y;
        public float scene_origin_z;
        public int click_god_view;
        public OfflineEntityRecord[] entities;
    }

    [Serializable]
    class OfflineEntityRecord
    {
        public int idx;
        public string uid;
        public string name;
        public float[] position;
        public float[] rotation;
        public string shape_type;
        public ShapeParams shape_params;
        public float[] color;
        public string[] tags;
        public string mesh_json_relative;
    }

    bool TryLoadOfflineSceneCache()
    {
        int port = GetActivePort();
        if (!TryFindManifestForPort(port, out string manifestPath, out string projectRoot, out OfflineSceneManifest manifest))
        {
            if (showDebugLog)
                Debug.Log($"{LogTag()} No offline manifest for port {port}");
            return false;
        }

        try
        {
            if (!string.IsNullOrEmpty(manifest.project_root))
                projectRoot = manifest.project_root.Replace('\\', '/');

            if (manifest.scene_origin_active != 0)
                _pythonVisualSceneOffset = new Vector3(
                    manifest.scene_origin_x,
                    manifest.scene_origin_y,
                    manifest.scene_origin_z);
            else
                _pythonVisualSceneOffset = Vector3.zero;

            _pythonClickOpensGodView = manifest.click_god_view != 0;

            UpdateGameObjects(BuildSceneStateFromOfflineManifest(manifest));

            int meshQueued = 0;
            if (manifest.entities != null)
            {
                for (int i = 0; i < manifest.entities.Length; i++)
                {
                    OfflineEntityRecord rec = manifest.entities[i];
                    if (rec == null || string.IsNullOrEmpty(rec.mesh_json_relative))
                        continue;
                    string meshPath = Path.Combine(projectRoot, rec.mesh_json_relative.Replace('\\', '/'));
                    if (!File.Exists(meshPath))
                    {
                        Debug.LogWarning($"{LogTag()} Offline mesh missing: {meshPath}");
                        continue;
                    }
                    if (!MeshDataLoader.LoadFromPath(meshPath, out MeshDataMessage meshData) || meshData == null)
                        continue;
                    meshData.entity_idx = rec.idx;
                    if (!string.IsNullOrEmpty(rec.name))
                        meshData.entity_name = rec.name;
                    lock (stateLock)
                        pendingMeshDataToApply.Enqueue(meshData);
                    meshQueued++;
                }
            }

            offlineSceneActive = true;
            Debug.LogWarning(
                $"{LogTag()} OFFLINE scene loaded (port {port}, profile={manifest.profile}) — " +
                $"will NOT connect to Python; {manifest.entities?.Length ?? 0} entities, {meshQueued} meshes queued");
            return true;
        }
        catch (Exception ex)
        {
            Debug.LogWarning($"{LogTag()} Offline scene load failed: {ex.Message}");
            return false;
        }
    }

    static SceneState BuildSceneStateFromOfflineManifest(OfflineSceneManifest manifest)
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
            OfflineEntityRecord rec = manifest.entities[i];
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

    static bool TryFindManifestForPort(
        int port,
        out string manifestPath,
        out string projectRoot,
        out OfflineSceneManifest manifest)
    {
        manifestPath = null;
        projectRoot = null;
        manifest = null;

        foreach (string root in ProjectRootCandidates())
        {
            string scenesDir = Path.Combine(root, "unity_mesh_data", "scenes");
            if (!Directory.Exists(scenesDir))
                continue;

            string[] profiles = Directory.GetDirectories(scenesDir);
            for (int i = 0; i < profiles.Length; i++)
            {
                string candidate = Path.Combine(profiles[i], "manifest.json");
                if (!File.Exists(candidate))
                    continue;
                try
                {
                    OfflineSceneManifest m = JsonUtility.FromJson<OfflineSceneManifest>(File.ReadAllText(candidate));
                    if (m == null || m.entities == null || m.entities.Length == 0)
                        continue;
                    if (m.sync_port != port)
                        continue;
                    manifestPath = candidate.Replace('\\', '/');
                    projectRoot = root.Replace('\\', '/');
                    manifest = m;
                    return true;
                }
                catch
                {
                    // try next
                }
            }
        }

        return false;
    }

    static string[] ProjectRootCandidates()
    {
        return new[]
        {
            Directory.GetCurrentDirectory(),
            Application.dataPath,
            Path.GetFullPath(Path.Combine(Application.dataPath, "..")),
            Path.GetFullPath(Path.Combine(Application.dataPath, "../..")),
            Path.GetFullPath(Path.Combine(Application.dataPath, "../../..")),
            Path.GetFullPath(Path.Combine(Application.dataPath, "../../../..")),
        };
    }
}
