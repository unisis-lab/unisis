using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;
using UnityEngine.SceneManagement;

/// <summary>
/// Persists runtime material palette overrides as JSON under
/// <c>unity_mesh_data/material_overrides/</c> (project root candidates, same as offline mesh cache).
/// </summary>
public static class UnisisMaterialOverrideStore
{
    const string kSubDir = "unity_mesh_data/material_overrides";

    static readonly Dictionary<string, string[]> s_overrides = new Dictionary<string, string[]>(StringComparer.Ordinal);
    static bool s_loadedFromDisk;

    [Serializable]
    public class MaterialOverridesDocument
    {
        public int version = 1;
        public string scene_name;
        public string resources_path;
        public MaterialOverrideEntry[] entries;
    }

    [Serializable]
    public class MaterialOverrideEntry
    {
        public string object_path;
        public string[] materials;
    }

    public static void ClearSessionOverrides()
    {
        s_overrides.Clear();
    }

    public static void LoadFromDiskIntoSession(RuntimeMaterialPalette palette)
    {
        EnsureSessionLoaded();
    }

    static void EnsureSessionLoaded()
    {
        if (s_loadedFromDisk)
            return;

        s_overrides.Clear();
        if (!TryReadDocument(out MaterialOverridesDocument doc) || doc.entries == null)
        {
            s_loadedFromDisk = true;
            return;
        }

        for (int i = 0; i < doc.entries.Length; i++)
        {
            MaterialOverrideEntry e = doc.entries[i];
            if (e == null || string.IsNullOrEmpty(e.object_path) || e.materials == null || e.materials.Length == 0)
                continue;
            s_overrides[e.object_path] = (string[])e.materials.Clone();
        }

        s_loadedFromDisk = true;
        Debug.Log(
            $"[UnisisMaterialOverrideStore] Loaded {s_overrides.Count} override(s) from {ResolveOverrideFilePathForRead()}");
    }

    /// <summary>True if any renderer under <paramref name="root"/> has a saved palette override.</summary>
    public static bool EntityHasMaterialOverride(GameObject root)
    {
        EnsureSessionLoaded();
        if (root == null || s_overrides.Count == 0)
            return false;

        Renderer[] renderers = root.GetComponentsInChildren<Renderer>(true);
        for (int i = 0; i < renderers.Length; i++)
        {
            string path = GetRendererOverridePath(renderers[i]);
            if (!string.IsNullOrEmpty(path) && s_overrides.ContainsKey(path))
                return true;
        }

        return false;
    }

    public static void RecordRenderer(Renderer renderer)
    {
        if (renderer == null)
            return;

        if (RendererOwnedByReflectiveSurface(renderer))
            return;

        string path = GetRendererOverridePath(renderer);
        if (string.IsNullOrEmpty(path))
            return;

        Material[] mats = renderer.materials;
        if (mats == null || mats.Length == 0)
            return;

        var names = new string[mats.Length];
        for (int i = 0; i < mats.Length; i++)
            names[i] = MaterialNameForSave(mats[i]);

        s_overrides[path] = names;
    }

    public static int Save(RuntimeMaterialPalette palette)
    {
        if (palette == null)
            return 0;

        string filePath = ResolveOverrideFilePath(palette, createDir: true);
        var doc = new MaterialOverridesDocument
        {
            scene_name = SceneManager.GetActiveScene().name,
            resources_path = palette.resourcesPath,
            entries = BuildEntriesFromSession()
        };

        string json = JsonUtility.ToJson(doc, prettyPrint: true);
        File.WriteAllText(filePath, json);
        Debug.Log($"[UnisisMaterialOverrideStore] Saved {doc.entries?.Length ?? 0} override(s) → {filePath}");
        return doc.entries?.Length ?? 0;
    }

    /// <summary>
    /// Applies session overrides (from disk + runtime drags). Returns applied renderer count.
    /// </summary>
    public static int TryApply(RuntimeMaterialPalette palette)
    {
        EnsureSessionLoaded();
        if (palette == null || s_overrides.Count == 0)
            return 0;

        int applied = 0;
        foreach (var kv in s_overrides)
        {
            if (TryApplyEntry(palette, kv.Key, kv.Value))
                applied++;
        }

        if (applied > 0)
            Debug.Log($"[UnisisMaterialOverrideStore] Applied {applied} material override(s)");
        return applied;
    }

    public static bool HasOverrideFile(RuntimeMaterialPalette palette)
    {
        EnsureSessionLoaded();
        return s_overrides.Count > 0 || File.Exists(ResolveOverrideFilePathForRead());
    }

    static MaterialOverrideEntry[] BuildEntriesFromSession()
    {
        var list = new List<MaterialOverrideEntry>(s_overrides.Count);
        foreach (var kv in s_overrides)
        {
            list.Add(new MaterialOverrideEntry
            {
                object_path = kv.Key,
                materials = kv.Value
            });
        }

        list.Sort((a, b) => string.Compare(a.object_path, b.object_path, StringComparison.Ordinal));
        return list.ToArray();
    }

    static bool RendererOwnedByReflectiveSurface(Renderer renderer)
    {
        if (renderer == null)
            return false;
        return renderer.GetComponent<ReflectiveSurface>() != null
            || renderer.GetComponentInParent<ReflectiveSurface>() != null;
    }

    static bool TryApplyEntry(RuntimeMaterialPalette palette, string objectPath, string[] materialNames)
    {
        if (string.IsNullOrEmpty(objectPath) || materialNames == null || materialNames.Length == 0)
            return false;

        Renderer renderer = FindRendererByOverridePath(objectPath);
        if (renderer == null)
            return false;

        if (RendererOwnedByReflectiveSurface(renderer))
            return false;

        Material[] mats = renderer.materials;
        if (mats == null || mats.Length == 0)
            return false;

        bool changed = false;
        int n = Mathf.Min(materialNames.Length, mats.Length);
        for (int i = 0; i < n; i++)
        {
            Material resolved = palette.ResolveMaterialBySavedName(materialNames[i]);
            if (resolved == null)
                continue;
            string want = MaterialNameForSave(resolved);
            string have = MaterialNameForSave(mats[i]);
            if (string.Equals(have, want, StringComparison.OrdinalIgnoreCase))
                continue;
            mats[i] = resolved;
            changed = true;
        }

        if (changed)
            renderer.materials = mats;
        return changed;
    }

    static Renderer FindRendererByOverridePath(string objectPath)
    {
        Sync[] syncs = UnityEngine.Object.FindObjectsOfType<Sync>(true);
        for (int s = 0; s < syncs.Length; s++)
        {
            Sync sync = syncs[s];
            if (sync == null)
                continue;
            Transform target = FindTransformByRelativePath(sync.transform, objectPath);
            if (target == null)
                continue;
            Renderer r = target.GetComponent<Renderer>();
            if (r != null)
                return r;
        }

        GameObject[] roots = SceneManager.GetActiveScene().GetRootGameObjects();
        for (int i = 0; i < roots.Length; i++)
        {
            Transform target = FindTransformByRelativePath(roots[i].transform, objectPath);
            if (target == null)
                continue;
            Renderer r = target.GetComponent<Renderer>();
            if (r != null)
                return r;
        }

        return null;
    }

    static Transform FindTransformByRelativePath(Transform root, string objectPath)
    {
        if (root == null || string.IsNullOrEmpty(objectPath))
            return null;

        string[] parts = objectPath.Split('/');
        Transform cur = root;
        for (int p = 0; p < parts.Length; p++)
        {
            string part = parts[p];
            if (string.IsNullOrEmpty(part))
                continue;

            Transform next = null;
            for (int i = 0; i < cur.childCount; i++)
            {
                Transform child = cur.GetChild(i);
                if (child.name == part)
                {
                    next = child;
                    break;
                }
            }

            if (next == null)
                return null;
            cur = next;
        }

        return cur;
    }

    public static string GetRendererOverridePath(Renderer renderer)
    {
        if (renderer == null)
            return null;

        Transform t = renderer.transform;
        Sync sync = t.GetComponentInParent<Sync>(true);
        Transform anchor = sync != null ? sync.transform : FindUnisisSceneRoot(t);
        if (anchor == null)
            return null;

        return BuildRelativePath(anchor, t);
    }

    static Transform FindUnisisSceneRoot(Transform t)
    {
        while (t != null)
        {
            if (t.name == "UnisisScene")
                return t;
            t = t.parent;
        }

        return null;
    }

    static string BuildRelativePath(Transform root, Transform leaf)
    {
        if (root == null || leaf == null || !leaf.IsChildOf(root))
            return null;

        var parts = new List<string>(8);
        Transform cur = leaf;
        while (cur != null && cur != root)
        {
            parts.Add(cur.name);
            cur = cur.parent;
        }

        if (cur != root)
            return null;

        parts.Reverse();
        return string.Join("/", parts);
    }

    static string MaterialNameForSave(Material mat)
    {
        if (mat == null)
            return string.Empty;

        string n = mat.name;
        const string suffix = " (Instance)";
        if (n.EndsWith(suffix, StringComparison.Ordinal))
            n = n.Substring(0, n.Length - suffix.Length);
        return n;
    }

    static bool TryReadDocument(out MaterialOverridesDocument doc)
    {
        doc = null;
        string path = ResolveOverrideFilePathForRead();
        if (!File.Exists(path))
            return false;

        try
        {
            doc = JsonUtility.FromJson<MaterialOverridesDocument>(File.ReadAllText(path));
            return doc != null;
        }
        catch (Exception ex)
        {
            Debug.LogWarning($"[UnisisMaterialOverrideStore] Failed to read {path}: {ex.Message}");
            return false;
        }
    }

    /// <summary>Find existing override JSON (any matching port suffix) or path for a new save.</summary>
    static string ResolveOverrideFilePathForRead()
    {
        string dir = GetOverridesDirectory(createDir: false);
        string sceneName = SanitizeFileToken(SceneManager.GetActiveScene().name);
        if (!Directory.Exists(dir))
            return Path.Combine(dir, $"{sceneName}.json");

        var portCandidates = new HashSet<int>();
        Sync[] syncs = UnityEngine.Object.FindObjectsOfType<Sync>(true);
        for (int i = 0; i < syncs.Length; i++)
        {
            Sync s = syncs[i];
            if (s == null)
                continue;
            if (s.localPort > 0)
                portCandidates.Add(s.localPort);
            if (s.remotePort > 0)
                portCandidates.Add(s.remotePort);
        }

        foreach (int port in portCandidates)
        {
            string exact = Path.Combine(dir, $"{sceneName}_p{port}.json");
            if (File.Exists(exact))
                return exact;
        }

        string[] anyPort = Directory.GetFiles(dir, $"{sceneName}_p*.json");
        if (anyPort.Length > 0)
            return PickNewestFile(anyPort);

        string plain = Path.Combine(dir, $"{sceneName}.json");
        if (File.Exists(plain))
            return plain;

        int savePort = Sync.DefaultSync != null ? Sync.DefaultSync.localPort : 0;
        return Path.Combine(dir, savePort > 0 ? $"{sceneName}_p{savePort}.json" : $"{sceneName}.json");
    }

    static string PickNewestFile(string[] paths)
    {
        string best = paths[0];
        DateTime bestTime = File.GetLastWriteTimeUtc(best);
        for (int i = 1; i < paths.Length; i++)
        {
            DateTime t = File.GetLastWriteTimeUtc(paths[i]);
            if (t > bestTime)
            {
                bestTime = t;
                best = paths[i];
            }
        }

        return best;
    }

    static string ResolveOverrideFilePath(RuntimeMaterialPalette palette, bool createDir)
    {
        string dir = GetOverridesDirectory(createDir);
        string sceneName = SanitizeFileToken(SceneManager.GetActiveScene().name);
        int port = 0;
        Sync sync = Sync.DefaultSync;
        if (sync != null)
            port = sync.localPort;
        if (port <= 0 && syncsFallbackPort(out int fb))
            port = fb;

        string fileName = port > 0 ? $"{sceneName}_p{port}.json" : $"{sceneName}.json";
        return Path.Combine(dir, fileName);
    }

    static bool syncsFallbackPort(out int port)
    {
        port = 0;
        Sync[] syncs = UnityEngine.Object.FindObjectsOfType<Sync>(true);
        for (int i = 0; i < syncs.Length; i++)
        {
            if (syncs[i] != null && syncs[i].localPort > 0)
            {
                port = syncs[i].localPort;
                return true;
            }
        }

        return false;
    }

    static string GetOverridesDirectory(bool createDir)
    {
        string root = FindProjectRoot();
        string dir = Path.Combine(root, kSubDir.Replace('/', Path.DirectorySeparatorChar));
        if (createDir && !Directory.Exists(dir))
            Directory.CreateDirectory(dir);
        return dir;
    }

    static string SanitizeFileToken(string value)
    {
        if (string.IsNullOrEmpty(value))
            return "Scene";
        char[] bad = Path.GetInvalidFileNameChars();
        var chars = value.ToCharArray();
        for (int i = 0; i < chars.Length; i++)
        {
            for (int j = 0; j < bad.Length; j++)
            {
                if (chars[i] == bad[j])
                    chars[i] = '_';
            }
        }

        return new string(chars);
    }

    static string FindProjectRoot()
    {
        string[] candidates =
        {
            Directory.GetCurrentDirectory(),
            Application.dataPath,
            Path.GetFullPath(Path.Combine(Application.dataPath, "..")),
            Path.GetFullPath(Path.Combine(Application.dataPath, "../..")),
        };

        for (int i = 0; i < candidates.Length; i++)
        {
            string root = candidates[i];
            if (string.IsNullOrEmpty(root))
                continue;
            string probe = Path.Combine(root, "unity_mesh_data");
            if (Directory.Exists(probe))
                return root.Replace('\\', '/');
        }

        return Path.GetFullPath(Path.Combine(Application.dataPath, "..")).Replace('\\', '/');
    }
}
