using System;
using System.IO;
using System.Text;
using UnityEngine;

/// <summary>
/// Client-side offline scene cache under unity_mesh_cache/scenes/&lt;profile&gt;/manifest.json.
/// Used when Unity and Unisis run on different machines: meshes live in unity_mesh_cache/meshes/.
/// </summary>
public static class UnisisClientSceneCache
{
    const string ScenesFolder = "scenes";
    const string ManifestFileName = "manifest.json";
    const int ManifestVersion = 1;

    [Serializable]
    public class ClientSceneManifest
    {
        public int version;
        public string profile;
        public int sync_port;
        public int scene_origin_active;
        public float scene_origin_x;
        public float scene_origin_y;
        public float scene_origin_z;
        public int click_god_view;
        public string written_at;
        public ClientEntityRecord[] entities;
    }

    [Serializable]
    public class ClientEntityRecord
    {
        public int idx;
        public string uid;
        public string name;
        public float[] position;
        public float[] rotation;
        public string shape_type;
        public Sync.ShapeParams shape_params;
        public float[] color;
        public string[] tags;
        public string mesh_cache_key;
    }

    public static string GetSceneManifestPath(string profile)
    {
        if (string.IsNullOrWhiteSpace(profile))
            return null;
        string safe = SanitizeProfile(profile);
        return Path.Combine(UnisisAssetDiskCache.CacheRoot, ScenesFolder, safe, ManifestFileName);
    }

    public static bool TryWriteManifest(string profile, int syncPort, ClientSceneManifest manifest)
    {
        if (manifest == null || string.IsNullOrWhiteSpace(profile))
            return false;

        string path = GetSceneManifestPath(profile);
        if (string.IsNullOrEmpty(path))
            return false;

        try
        {
            manifest.version = ManifestVersion;
            manifest.profile = SanitizeProfile(profile);
            manifest.sync_port = syncPort;
            manifest.written_at = DateTime.UtcNow.ToString("o");
            string json = JsonUtility.ToJson(manifest, prettyPrint: true);
            string dir = Path.GetDirectoryName(path);
            if (!string.IsNullOrEmpty(dir))
                Directory.CreateDirectory(dir);
            string tmp = path + ".tmp";
            File.WriteAllText(tmp, json, Encoding.UTF8);
            if (File.Exists(path))
                File.Delete(path);
            File.Move(tmp, path);
            Debug.Log($"[UnisisClientSceneCache] Wrote client scene manifest ({manifest.entities?.Length ?? 0} entities): {path}");
            return true;
        }
        catch (Exception ex)
        {
            Debug.LogWarning($"[UnisisClientSceneCache] Manifest write failed: {ex.Message}");
            return false;
        }
    }

    public static bool TryFindManifestForPort(
        int port,
        out string manifestPath,
        out ClientSceneManifest manifest)
    {
        manifestPath = null;
        manifest = null;
        if (port <= 0)
            return false;

        string scenesRoot = Path.Combine(UnisisAssetDiskCache.CacheRoot, ScenesFolder);
        if (!Directory.Exists(scenesRoot))
            return false;

        string[] profiles = Directory.GetDirectories(scenesRoot);
        for (int i = 0; i < profiles.Length; i++)
        {
            string candidate = Path.Combine(profiles[i], ManifestFileName);
            if (!File.Exists(candidate))
                continue;
            try
            {
                ClientSceneManifest m = JsonUtility.FromJson<ClientSceneManifest>(File.ReadAllText(candidate));
                if (m == null || m.entities == null || m.entities.Length == 0)
                    continue;
                if (m.sync_port != port)
                    continue;
                manifestPath = candidate.Replace('\\', '/');
                manifest = m;
                return true;
            }
            catch
            {
                // try next profile
            }
        }

        return false;
    }

    static string SanitizeProfile(string raw)
    {
        if (string.IsNullOrWhiteSpace(raw))
            return "default";
        var sb = new StringBuilder(raw.Length);
        string s = raw.Trim();
        for (int i = 0; i < s.Length; i++)
        {
            char c = s[i];
            if (char.IsLetterOrDigit(c) || c == '.' || c == '_' || c == '-')
                sb.Append(c);
            else
                sb.Append('_');
        }
        string outStr = sb.ToString();
        return string.IsNullOrEmpty(outStr) ? "default" : outStr;
    }
}
