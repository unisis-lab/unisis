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

    sealed class OverrideSession
    {
        public bool Loaded;
        public readonly Dictionary<string, OverrideRecord> Overrides =
            new Dictionary<string, OverrideRecord>(StringComparer.Ordinal);
        public readonly Dictionary<string, float> MaterialDefaultTiles =
            new Dictionary<string, float>(StringComparer.OrdinalIgnoreCase);
    }

    static readonly Dictionary<string, OverrideSession> s_sessions =
        new Dictionary<string, OverrideSession>(StringComparer.Ordinal);
    static readonly Dictionary<string, MaterialOverridesDocument> s_documentCacheByPath =
        new Dictionary<string, MaterialOverridesDocument>(StringComparer.Ordinal);
    static bool s_initialDiskLoadDone;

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
        s_sessions.Clear();
        s_documentCacheByPath.Clear();
        s_initialDiskLoadDone = false;
    }

    public static bool SessionHasEntries(Sync sync)
    {
        string key = BuildSessionKey(sync);
        if (s_sessions.TryGetValue(key, out OverrideSession cached) && cached.Loaded)
            return cached.Overrides.Count > 0;

        string path = ResolveOverrideFilePathForRead(sync);
        if (string.IsNullOrEmpty(path) || !File.Exists(path))
        {
            MarkSessionLoadedEmpty(key);
            return false;
        }

        return GetSession(sync, forceReload: false).Overrides.Count > 0;
    }

    static void MarkSessionLoadedEmpty(string key)
    {
        if (!s_sessions.TryGetValue(key, out OverrideSession session))
        {
            session = new OverrideSession();
            s_sessions[key] = session;
        }

        session.Overrides.Clear();
        session.MaterialDefaultTiles.Clear();
        session.Loaded = true;
    }

    static string BuildSessionKey(Sync sync)
    {
        string profile = ResolveCacheProfile(sync);
        if (!string.IsNullOrEmpty(profile))
            return "profile:" + profile.Trim();
        int port = sync != null ? sync.localPort : 0;
        return port > 0 ? $"port:{port}" : "default";
    }

    static OverrideSession GetSession(Sync sync, bool forceReload)
    {
        string key = BuildSessionKey(sync);
        if (!forceReload && s_sessions.TryGetValue(key, out OverrideSession cached) && cached.Loaded)
            return cached;

        if (!s_sessions.TryGetValue(key, out OverrideSession session) || forceReload)
        {
            session = new OverrideSession();
            s_sessions[key] = session;
        }
        else
        {
            session.Overrides.Clear();
            session.MaterialDefaultTiles.Clear();
        }

        session.Loaded = true;
        if (!TryReadDocument(sync, out MaterialOverridesDocument doc) || doc.entries == null)
            return session;

        LoadMaterialDefaults(session, doc.material_defaults);
        for (int i = 0; i < doc.entries.Length; i++)
        {
            MaterialOverrideEntry e = doc.entries[i];
            if (e == null || string.IsNullOrEmpty(e.object_path) || e.materials == null || e.materials.Length == 0)
                continue;
            session.Overrides[e.object_path] = new OverrideRecord
            {
                materialNames = (string[])e.materials.Clone(),
                tiles = e.tiles != null ? (float[])e.tiles.Clone() : null
            };
        }

        return session;
    }

    public static void LoadFromDiskIntoSession(RuntimeMaterialPalette palette)
    {
        if (s_initialDiskLoadDone)
            return;
        s_initialDiskLoadDone = true;
        ReloadForSync(Sync.DefaultSync);
    }

    /// <summary>Reload overrides for the active connection (port / cache profile).</summary>
    public static void ReloadForSync(Sync sync)
    {
        EnsureSessionLoaded(sync, forceReload: true);
    }

    static void EnsureSessionLoaded()
    {
        EnsureSessionLoaded(Sync.DefaultSync, forceReload: false);
    }

    static void EnsureSessionLoaded(Sync sync)
    {
        EnsureSessionLoaded(sync, forceReload: false);
    }

    static void EnsureSessionLoaded(Sync sync, bool forceReload)
    {
        GetSession(sync, forceReload);
    }

    /// <summary>True if any renderer under <paramref name="root"/> has a saved palette override.</summary>
    public static bool EntityHasMaterialOverride(GameObject root, Sync sync)
    {
        if (root == null || sync == null)
            return false;

        OverrideSession session = GetSession(sync, forceReload: false);
        if (session.Overrides.Count == 0)
            return false;

        Renderer[] renderers = root.GetComponentsInChildren<Renderer>(true);
        for (int i = 0; i < renderers.Length; i++)
        {
            string path = GetRendererOverridePath(renderers[i]);
            if (!string.IsNullOrEmpty(path) && session.Overrides.ContainsKey(path))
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

        Sync sync = renderer.GetComponentInParent<Sync>(true);
        OverrideSession session = GetSession(sync, forceReload: false);
        session.Overrides[path] = new OverrideRecord
        {
            materialNames = names,
            tiles = tiles
        };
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
            entries = BuildEntriesFromSession(sync)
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

        OverrideSession session = GetSession(sync, forceReload: false);
        if (session.Overrides.Count == 0)
            return 0;

        int applied = 0;
        foreach (var kv in session.Overrides)
        {
            if (TryApplyEntry(palette, sync, session, kv.Key, kv.Value))
                applied++;
        }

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

    /// <summary>Number of saved override entries currently loaded for this sync's session.</summary>
    public static int SessionOverrideCount(Sync sync)
    {
        return GetSession(sync, forceReload: false).Overrides.Count;
    }

    static RuntimeMaterialPalette s_applyPaletteFallback;

    /// <summary>
    /// Returns a palette usable for applying saved overrides. During multi-connection load the PiP
    /// material panel (which normally hosts the palette) is not created yet, so FindObjectOfType
    /// returns null and nothing reapplies materials. In that case create a headless, disabled palette:
    /// Start() never runs (so no UI is built), but ResolveMaterialBySavedName still loads templates
    /// from Resources, which is all apply needs.
    /// </summary>
    public static RuntimeMaterialPalette GetApplyPalette()
    {
        RuntimeMaterialPalette existing = UnityEngine.Object.FindObjectOfType<RuntimeMaterialPalette>(true);
        if (existing != null)
            return existing;

        if (s_applyPaletteFallback != null)
            return s_applyPaletteFallback;

        GameObject go = new GameObject("UnisisMaterialApplyPalette");
        go.hideFlags = HideFlags.HideAndDontSave;
        RuntimeMaterialPalette palette = go.AddComponent<RuntimeMaterialPalette>();
        palette.enabled = false;
        s_applyPaletteFallback = palette;
        Debug.Log("[MatOverride] Created headless apply palette (no PiP material panel in scene yet).");
        return palette;
    }

    public static bool HasOverrideFile(RuntimeMaterialPalette palette)
    {
        return HasAnyOverrideFile();
    }

    public static bool HasOverrideFileForSync(Sync sync)
    {
        if (sync == null)
            return false;

        string key = BuildSessionKey(sync);
        if (s_sessions.TryGetValue(key, out OverrideSession cached) && cached.Loaded)
            return cached.Overrides.Count > 0;

        string path = ResolveOverrideFilePathForRead(sync);
        return !string.IsNullOrEmpty(path) && File.Exists(path);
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

    static MaterialOverrideEntry[] BuildEntriesFromSession(Sync sync)
    {
        OverrideSession session = GetSession(sync, forceReload: false);
        var list = new List<MaterialOverrideEntry>(session.Overrides.Count);
        foreach (var kv in session.Overrides)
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
        OverrideSession session = GetSession(sync, forceReload: false);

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

        foreach (var kv in session.MaterialDefaultTiles)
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

    static bool TryApplyEntry(RuntimeMaterialPalette palette, Sync ownerSync, OverrideSession session, string objectPath, OverrideRecord record)
    {
        if (string.IsNullOrEmpty(objectPath) || record == null || record.materialNames == null || record.materialNames.Length == 0)
            return false;

        Renderer renderer = FindRendererByOverridePath(ownerSync, objectPath);
        if (renderer != null)
        {
            if (RendererOwnedByReflectiveSurface(renderer))
                return false;
            return ApplyRecordToRenderer(palette, session, record, renderer);
        }

        // Saved paths often end in /Plane or /Cube from SceneState placeholders. mesh_data rebuild
        // replaces those with Link_/Geom_ children, so the exact path no longer exists.
        return TryApplyEntryViaEntityFallback(palette, ownerSync, session, objectPath, record);
    }

    static bool TryApplyEntryViaEntityFallback(
        RuntimeMaterialPalette palette,
        Sync ownerSync,
        OverrideSession session,
        string objectPath,
        OverrideRecord record)
    {
        string entityPath = TryGetEntityPrefixPath(objectPath);
        if (string.IsNullOrEmpty(entityPath))
            return false;

        Transform entityRoot = FindTransformByRelativePath(ownerSync != null ? ownerSync.transform : null, entityPath);
        if (entityRoot == null)
            return false;

        Renderer[] renderers = entityRoot.GetComponentsInChildren<Renderer>(true);
        if (renderers == null || renderers.Length == 0)
            return false;

        bool any = false;
        for (int i = 0; i < renderers.Length; i++)
        {
            Renderer r = renderers[i];
            if (r == null || RendererOwnedByReflectiveSurface(r))
                continue;
            if (ApplyRecordToRenderer(palette, session, record, r))
                any = true;
        }

        return any;
    }

    static string TryGetEntityPrefixPath(string objectPath)
    {
        if (string.IsNullOrEmpty(objectPath))
            return null;
        int lastSlash = objectPath.LastIndexOf('/');
        if (lastSlash <= 0)
            return null;
        return objectPath.Substring(0, lastSlash);
    }

    static bool ApplyRecordToRenderer(
        RuntimeMaterialPalette palette,
        OverrideSession session,
        OverrideRecord record,
        Renderer renderer)
    {
        if (palette == null || session == null || record == null || renderer == null)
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

            float wantTile = ResolveTileForSlot(session, record, i, savedName);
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

    static void LoadMaterialDefaults(OverrideSession session, MaterialDefaultTile[] defaults)
    {
        session.MaterialDefaultTiles.Clear();
        if (defaults == null)
            return;
        for (int i = 0; i < defaults.Length; i++)
        {
            MaterialDefaultTile d = defaults[i];
            if (d == null || string.IsNullOrEmpty(d.name))
                continue;
            session.MaterialDefaultTiles[d.name] = SanitizeTile(d.tile);
        }
    }

    static float ResolveTileForSlot(OverrideSession session, OverrideRecord record, int slotIndex, string materialName)
    {
        if (record?.tiles != null && slotIndex >= 0 && slotIndex < record.tiles.Length)
        {
            float slotTile = record.tiles[slotIndex];
            if (slotTile > kUnsetTile + 0.0001f)
                return SanitizeTile(slotTile);
        }

        if (!string.IsNullOrEmpty(materialName)
            && session.MaterialDefaultTiles.TryGetValue(materialName, out float fromDefaults))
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
        if (string.IsNullOrEmpty(path) || !File.Exists(path))
            return false;

        if (s_documentCacheByPath.TryGetValue(path, out doc))
            return doc != null;

        try
        {
            doc = JsonUtility.FromJson<MaterialOverridesDocument>(File.ReadAllText(path));
            s_documentCacheByPath[path] = doc;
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
            return null;

        int port = sync != null ? sync.localPort : 0;
        if (port > 0)
        {
            string exact = Path.Combine(dir, $"{sceneName}_p{port}.json");
            if (File.Exists(exact))
                return exact;
        }

        string plain = Path.Combine(dir, $"{sceneName}.json");
        if (File.Exists(plain))
            return plain;

        return null;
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
