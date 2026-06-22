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
    const string kClientOverridesFileName = "material_overrides.json";
    const float kUnsetTile = -1f;

    static readonly Dictionary<string, OverrideRecord> s_overrides = new Dictionary<string, OverrideRecord>(StringComparer.Ordinal);
    static readonly Dictionary<string, float> s_materialDefaultTiles = new Dictionary<string, float>(StringComparer.OrdinalIgnoreCase);
    static bool s_loadedFromDisk;
    static int s_loadedForPort = -1;
    static string s_loadedForProfile;

    sealed class OverrideRecord
    {
        public string[] materialNames;
        public float[] tiles;
    }

    [Serializable]
    public class MaterialOverridesDocument
    {
        public int version = 2;
        public string scene_name;
        public string resources_path;
        /// <summary>Default tiling per palette material (WorldMat <c>_Tile</c>, or URP BaseMap scale).</summary>
        public MaterialDefaultTile[] material_defaults;
        public MaterialOverrideEntry[] entries;
    }

    [Serializable]
    public class MaterialDefaultTile
    {
        public string name;
        public float tile = 1f;
    }

    [Serializable]
    public class MaterialOverrideEntry
    {
        public string object_path;
        public string[] materials;
        /// <summary>Per-slot tiling; parallel to <see cref="materials"/>. Omit or use -1 to inherit <see cref="MaterialOverridesDocument.material_defaults"/>.</summary>
        public float[] tiles;
    }

    public static void ClearSessionOverrides()
    {
        s_overrides.Clear();
        s_materialDefaultTiles.Clear();
        s_loadedFromDisk = false;
        s_loadedForPort = -1;
        s_loadedForProfile = null;
    }

    public static void LoadFromDiskIntoSession(RuntimeMaterialPalette palette)
    {
        ReloadForSync(Sync.DefaultSync);
    }

    /// <summary>Reload overrides for the active connection (port / cache profile).</summary>
    public static void ReloadForSync(Sync sync)
    {
        s_loadedFromDisk = false;
        s_loadedForPort = -1;
        s_loadedForProfile = null;
        s_materialDefaultTiles.Clear();
        EnsureSessionLoaded(sync);
    }

    static void EnsureSessionLoaded()
    {
        EnsureSessionLoaded(Sync.DefaultSync);
    }

    static void EnsureSessionLoaded(Sync sync)
    {
        int port = sync != null ? sync.localPort : 0;
        string profile = ResolveCacheProfile(sync);
        if (s_loadedFromDisk && s_loadedForPort == port && string.Equals(s_loadedForProfile, profile, StringComparison.Ordinal))
            return;

        s_overrides.Clear();
        s_materialDefaultTiles.Clear();
        s_loadedForPort = port;
        s_loadedForProfile = profile ?? string.Empty;

        if (!TryReadDocument(sync, out MaterialOverridesDocument doc) || doc.entries == null)
        {
            s_loadedFromDisk = true;
            return;
        }

        LoadMaterialDefaults(doc.material_defaults);

        for (int i = 0; i < doc.entries.Length; i++)
        {
            MaterialOverrideEntry e = doc.entries[i];
            if (e == null || string.IsNullOrEmpty(e.object_path) || e.materials == null || e.materials.Length == 0)
                continue;
            s_overrides[e.object_path] = new OverrideRecord
            {
                materialNames = (string[])e.materials.Clone(),
                tiles = e.tiles != null ? (float[])e.tiles.Clone() : null
            };
        }

        s_loadedFromDisk = true;
        Debug.Log(
            $"[UnisisMaterialOverrideStore] Loaded {s_overrides.Count} override(s) from {ResolveOverrideFilePathForRead(sync)}");
    }

    /// <summary>True if any renderer under <paramref name="root"/> has a saved palette override.</summary>
    public static bool EntityHasMaterialOverride(GameObject root, Sync sync)
    {
        EnsureSessionLoaded(sync);
        if (root == null || sync == null || s_overrides.Count == 0)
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
        var tiles = new float[mats.Length];
        for (int i = 0; i < mats.Length; i++)
        {
            names[i] = MaterialNameForSave(mats[i]);
            tiles[i] = ReadTileFromMaterial(mats[i]);
        }

        s_overrides[path] = new OverrideRecord
        {
            materialNames = names,
            tiles = tiles
        };
        Sync sync = renderer.GetComponentInParent<Sync>(true);
        TryAutoSave(sync);
    }

    static void TryAutoSave(Sync sync)
    {
        RuntimeMaterialPalette palette = UnityEngine.Object.FindObjectOfType<RuntimeMaterialPalette>(true);
        if (palette == null)
            return;
        Save(palette, sync);
    }

    public static int Save(RuntimeMaterialPalette palette)
    {
        return Save(palette, Sync.DefaultSync);
    }

    public static int Save(RuntimeMaterialPalette palette, Sync sync)
    {
        if (palette == null)
            return 0;

        string filePath = ResolveOverrideFilePath(palette, sync, createDir: true);
        var doc = new MaterialOverridesDocument
        {
            version = 2,
            scene_name = SceneManager.GetActiveScene().name,
            resources_path = palette.resourcesPath,
            material_defaults = BuildMaterialDefaults(palette, sync),
            entries = BuildEntriesFromSession()
        };

        string json = JsonUtility.ToJson(doc, prettyPrint: true);
        File.WriteAllText(filePath, json);
        Debug.Log($"[UnisisMaterialOverrideStore] Saved {doc.entries?.Length ?? 0} override(s) → {filePath}");
        return doc.entries?.Length ?? 0;
    }

    /// <summary>
    /// Applies session overrides (from disk + runtime drags) for one Sync connection. Returns applied renderer count.
    /// </summary>
    public static int TryApply(RuntimeMaterialPalette palette, Sync sync)
    {
        if (palette == null || sync == null)
            return 0;

        EnsureSessionLoaded(sync);
        if (s_overrides.Count == 0)
            return 0;

        int applied = 0;
        foreach (var kv in s_overrides)
        {
            if (TryApplyEntry(palette, sync, kv.Key, kv.Value))
                applied++;
        }

        if (applied > 0)
            Debug.Log($"[UnisisMaterialOverrideStore] Applied {applied} material override(s) for {sync.gameObject.name}");
        return applied;
    }

    /// <summary>Apply cached palette overrides for every active Sync instance.</summary>
    public static int TryApplyAll(RuntimeMaterialPalette palette)
    {
        if (palette == null)
            return 0;

        int applied = 0;
        Sync[] all = UnityEngine.Object.FindObjectsOfType<Sync>(true);
        for (int i = 0; i < all.Length; i++)
        {
            Sync sync = all[i];
            if (sync == null || !sync.isActiveAndEnabled)
                continue;
            applied += TryApply(palette, sync);
        }

        return applied;
    }

    public static int TryApply(RuntimeMaterialPalette palette)
    {
        return TryApply(palette, Sync.DefaultSync);
    }

    public static bool HasOverrideFile(RuntimeMaterialPalette palette)
    {
        return HasAnyOverrideFile();
    }

    public static bool HasOverrideFileForSync(Sync sync)
    {
        if (sync == null)
            return false;
        EnsureSessionLoaded(sync);
        return s_overrides.Count > 0 || File.Exists(ResolveOverrideFilePathForRead(sync));
    }

    public static bool HasAnyOverrideFile()
    {
        Sync[] all = UnityEngine.Object.FindObjectsOfType<Sync>(true);
        for (int i = 0; i < all.Length; i++)
        {
            Sync sync = all[i];
            if (sync != null && HasOverrideFileForSync(sync))
                return true;
        }

        return false;
    }

    static MaterialOverrideEntry[] BuildEntriesFromSession()
    {
        var list = new List<MaterialOverrideEntry>(s_overrides.Count);
        foreach (var kv in s_overrides)
        {
            OverrideRecord rec = kv.Value;
            if (rec == null || rec.materialNames == null || rec.materialNames.Length == 0)
                continue;
            list.Add(new MaterialOverrideEntry
            {
                object_path = kv.Key,
                materials = rec.materialNames,
                tiles = rec.tiles
            });
        }

        list.Sort((a, b) => string.Compare(a.object_path, b.object_path, StringComparison.Ordinal));
        return list.ToArray();
    }

    static MaterialDefaultTile[] BuildMaterialDefaults(RuntimeMaterialPalette palette, Sync sync)
    {
        var map = new Dictionary<string, float>(StringComparer.OrdinalIgnoreCase);

        if (TryReadDocument(sync, out MaterialOverridesDocument existing) && existing.material_defaults != null)
        {
            for (int i = 0; i < existing.material_defaults.Length; i++)
            {
                MaterialDefaultTile d = existing.material_defaults[i];
                if (d == null || string.IsNullOrEmpty(d.name))
                    continue;
                map[d.name] = SanitizeTile(d.tile);
            }
        }

        foreach (var kv in s_materialDefaultTiles)
        {
            if (!map.ContainsKey(kv.Key))
                map[kv.Key] = kv.Value;
        }

        if (palette != null)
        {
            palette.ForEachPaletteMaterialTemplate(mat =>
            {
                if (mat == null)
                    return;
                string name = MaterialNameForSave(mat);
                if (string.IsNullOrEmpty(name) || map.ContainsKey(name))
                    return;
                map[name] = ReadTileFromMaterial(mat);
            });
        }

        var list = new List<MaterialDefaultTile>(map.Count);
        foreach (var kv in map)
        {
            list.Add(new MaterialDefaultTile
            {
                name = kv.Key,
                tile = kv.Value
            });
        }

        list.Sort((a, b) => string.Compare(a.name, b.name, StringComparison.OrdinalIgnoreCase));
        return list.ToArray();
    }

    static bool RendererOwnedByReflectiveSurface(Renderer renderer)
    {
        if (renderer == null)
            return false;
        return renderer.GetComponent<ReflectiveSurface>() != null
            || renderer.GetComponentInParent<ReflectiveSurface>() != null;
    }

    static bool TryApplyEntry(RuntimeMaterialPalette palette, Sync ownerSync, string objectPath, OverrideRecord record)
    {
        if (string.IsNullOrEmpty(objectPath) || record == null || record.materialNames == null || record.materialNames.Length == 0)
            return false;

        Renderer renderer = FindRendererByOverridePath(ownerSync, objectPath);
        if (renderer == null)
            return false;

        if (RendererOwnedByReflectiveSurface(renderer))
            return false;

        Material[] mats = renderer.materials;
        if (mats == null || mats.Length == 0)
            return false;

        bool changed = false;
        int n = Mathf.Min(record.materialNames.Length, mats.Length);
        for (int i = 0; i < n; i++)
        {
            string savedName = record.materialNames[i];
            Material template = palette.ResolveMaterialBySavedName(savedName);
            if (template == null)
                continue;

            float wantTile = ResolveTileForSlot(record, i, savedName);
            string wantName = MaterialNameForSave(template);
            string haveName = MaterialNameForSave(mats[i]);
            float haveTile = ReadTileFromMaterial(mats[i]);
            if (string.Equals(haveName, wantName, StringComparison.OrdinalIgnoreCase)
                && Mathf.Approximately(haveTile, wantTile))
                continue;

            Material instance = palette.InstantiateMaterialForRenderer(savedName, wantTile);
            if (instance == null)
                continue;
            mats[i] = instance;
            changed = true;
        }

        if (changed)
            renderer.materials = mats;
        return changed;
    }

    static void LoadMaterialDefaults(MaterialDefaultTile[] defaults)
    {
        s_materialDefaultTiles.Clear();
        if (defaults == null)
            return;
        for (int i = 0; i < defaults.Length; i++)
        {
            MaterialDefaultTile d = defaults[i];
            if (d == null || string.IsNullOrEmpty(d.name))
                continue;
            s_materialDefaultTiles[d.name] = SanitizeTile(d.tile);
        }
    }

    static float ResolveTileForSlot(OverrideRecord record, int slotIndex, string materialName)
    {
        if (record?.tiles != null && slotIndex >= 0 && slotIndex < record.tiles.Length)
        {
            float slotTile = record.tiles[slotIndex];
            if (slotTile > kUnsetTile + 0.0001f)
                return SanitizeTile(slotTile);
        }

        if (!string.IsNullOrEmpty(materialName)
            && s_materialDefaultTiles.TryGetValue(materialName, out float fromDefaults))
            return fromDefaults;

        return 1f;
    }

    public static float ReadTileFromMaterial(Material mat)
    {
        if (mat == null)
            return 1f;
        if (mat.HasProperty("_Tile"))
            return SanitizeTile(mat.GetFloat("_Tile"));

        Vector2 scale = ReadPrimaryTextureScale(mat);
        if (scale.x > 0.0001f)
            return SanitizeTile(scale.x);
        return 1f;
    }

    public static void ApplyTileToMaterial(Material mat, float tile)
    {
        if (mat == null)
            return;
        float t = SanitizeTile(tile);
        if (mat.HasProperty("_Tile"))
        {
            mat.SetFloat("_Tile", t);
            return;
        }

        ApplyPrimaryTextureScale(mat, new Vector2(t, t));
    }

    static Vector2 ReadPrimaryTextureScale(Material mat)
    {
        if (mat == null)
            return Vector2.one;
        if (mat.HasProperty("_Albedo"))
            return mat.GetTextureScale("_Albedo");
        if (mat.HasProperty("_BaseMap"))
            return mat.GetTextureScale("_BaseMap");
        if (mat.HasProperty("_MainTex"))
            return mat.GetTextureScale("_MainTex");
        return Vector2.one;
    }

    static void ApplyPrimaryTextureScale(Material mat, Vector2 scale)
    {
        if (mat == null)
            return;
        if (mat.HasProperty("_Albedo"))
            mat.SetTextureScale("_Albedo", scale);
        if (mat.HasProperty("_BaseMap"))
            mat.SetTextureScale("_BaseMap", scale);
        if (mat.HasProperty("_MainTex"))
            mat.SetTextureScale("_MainTex", scale);
    }

    static float SanitizeTile(float tile)
    {
        if (float.IsNaN(tile) || float.IsInfinity(tile) || tile <= kUnsetTile + 0.0001f)
            return 1f;
        return Mathf.Clamp(tile, 0.1f, 100f);
    }

    static Renderer FindRendererByOverridePath(Sync preferredSync, string objectPath)
    {
        if (preferredSync != null)
        {
            Transform target = FindTransformByRelativePath(preferredSync.transform, objectPath);
            if (target != null)
            {
                Renderer r = target.GetComponent<Renderer>();
                if (r != null)
                    return r;
            }
        }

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

    static bool TryReadDocument(Sync sync, out MaterialOverridesDocument doc)
    {
        doc = null;
        string path = ResolveOverrideFilePathForRead(sync);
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

    static string ResolveCacheProfile(Sync sync)
    {
        if (sync != null)
        {
            string fromSync = sync.GetActiveClientCacheProfile();
            if (!string.IsNullOrWhiteSpace(fromSync))
                return fromSync.Trim();
        }

        UnisisConnectionManager mgr = UnityEngine.Object.FindObjectOfType<UnisisConnectionManager>();
        if (mgr != null && sync != null)
        {
            UnisisConnectionEntry entry = mgr.FindEntryByPort(sync.localPort);
            if (entry != null && !string.IsNullOrWhiteSpace(entry.cacheProfile))
                return entry.cacheProfile.Trim();
        }

        return null;
    }

    /// <summary>Find existing override JSON for the active sync, or path for a new save.</summary>
    static string ResolveOverrideFilePathForRead(Sync sync)
    {
        string profile = ResolveCacheProfile(sync);
        if (!string.IsNullOrEmpty(profile))
        {
            string clientPath = GetClientCacheOverridePath(profile, createDir: false);
            if (!string.IsNullOrEmpty(clientPath) && File.Exists(clientPath))
                return clientPath;
        }

        string dir = GetLegacyOverridesDirectory(createDir: false);
        string sceneName = SanitizeFileToken(SceneManager.GetActiveScene().name);
        if (!Directory.Exists(dir))
            return ResolveOverrideFilePath(null, sync, createDir: false);

        int port = sync != null ? sync.localPort : 0;
        if (port > 0)
        {
            string exact = Path.Combine(dir, $"{sceneName}_p{port}.json");
            if (File.Exists(exact))
                return exact;
        }

        var portCandidates = new HashSet<int>();
        if (sync != null && sync.localPort > 0)
            portCandidates.Add(sync.localPort);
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

        foreach (int candidatePort in portCandidates)
        {
            string exact = Path.Combine(dir, $"{sceneName}_p{candidatePort}.json");
            if (File.Exists(exact))
                return exact;
        }

        string[] anyPort = Directory.GetFiles(dir, $"{sceneName}_p*.json");
        if (anyPort.Length > 0)
            return PickNewestFile(anyPort);

        string plain = Path.Combine(dir, $"{sceneName}.json");
        if (File.Exists(plain))
            return plain;

        return ResolveOverrideFilePath(null, sync, createDir: false);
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

    static string ResolveOverrideFilePath(RuntimeMaterialPalette palette, Sync sync, bool createDir)
    {
        string profile = ResolveCacheProfile(sync);
        if (!string.IsNullOrEmpty(profile))
        {
            string clientPath = GetClientCacheOverridePath(profile, createDir);
            if (!string.IsNullOrEmpty(clientPath))
                return clientPath;
        }

        string dir = GetLegacyOverridesDirectory(createDir);
        string sceneName = SanitizeFileToken(SceneManager.GetActiveScene().name);
        int port = 0;
        if (sync != null)
            port = sync.localPort;
        if (port <= 0 && syncsFallbackPort(out int fb))
            port = fb;

        string fileName = port > 0 ? $"{sceneName}_p{port}.json" : $"{sceneName}.json";
        return Path.Combine(dir, fileName);
    }

    static string GetClientCacheOverridePath(string profile, bool createDir)
    {
        if (string.IsNullOrWhiteSpace(profile))
            return null;

        string safe = SanitizeFileToken(profile.Trim());
        string dir = Path.Combine(UnisisAssetDiskCache.CacheRoot, "scenes", safe);
        if (createDir && !Directory.Exists(dir))
            Directory.CreateDirectory(dir);
        return Path.Combine(dir, kClientOverridesFileName);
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

    static string GetLegacyOverridesDirectory(bool createDir)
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
