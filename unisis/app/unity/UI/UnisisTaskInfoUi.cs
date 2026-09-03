using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.UI;

/// <summary>
/// Left-panel task summary for the currently selected Sync (zone/scene).
/// Bind Task / Target / Others Text in the Inspector; Target and Others 3D mini previews are created at runtime.
/// Target entities are selected by substring match on connections.yaml <c>target</c> keywords.
/// </summary>
[DisallowMultipleComponent]
[RequireComponent(typeof(RectTransform))]
[AddComponentMenu("Unisis/Task Info UI")]
public sealed class UnisisTaskInfoUi : MonoBehaviour
{
    const int OthersPreviewLayerBase = 16;
    const int OthersPreviewLayerCount = 8;
    const int TargetPreviewLayerBase = 8;
    const int TargetPreviewLayerCount = 8;
    const float OthersPreviewWorldStride = 480f;
    const string TargetPreviewRowName = "TargetPreviewRow";
    const string OthersPreviewRowName = "OthersPreviewRow";

    [Header("Bindable Text Fields")]
    public Text taskText;
    public Text targetText;
    [Tooltip("Optional legacy text row; hidden when 3D Others previews are shown.")]
    public Text othersText;

    [Header("3D Preview (auto-created Target + Others rows)")]
    public Vector2 previewCellSize = new Vector2(72f, 72f);
    public float previewCellSpacing = 8f;
    [Tooltip("Extra anchored-position offset for the auto-created Target preview row.")]
    public float targetPreviewOffsetX = 0f;
    public float targetPreviewOffsetY = 0f;
    [Tooltip("Extra anchored-position offset for the auto-created Others preview row.")]
    public float othersPreviewOffsetX = 0f;
    public float othersPreviewOffsetY = 0f;
    [Min(1f)]
    public float previewRenderScale = 2f;
    [Range(15f, 90f)]
    public float previewFieldOfView = 28f;
    [Min(0.1f)]
    public float orbitYawSpeedDegreesPerSecond = 24f;
    [Range(0.2f, 1.5f)]
    public float cameraDistanceScale = 0.55f;

    [Header("Others Filter")]
    [Tooltip("Entity id substring blacklist (case-insensitive). Matching Others are hidden from 3D previews.")]
    public string[] othersNameBlacklist = new[]
    {
        "table_computer",
        "chair",
        "monitor",
        "keyboard",
        "mouse",
    };

    [Header("Empty Placeholder")]
    public string emptyPlaceholder = "—";

    [Header("Debug")]
    public bool showDebugLog;

    readonly List<OthersPreviewCell> _targetPreviewCells = new List<OthersPreviewCell>();
    readonly List<OthersPreviewCell> _othersPreviewCells = new List<OthersPreviewCell>();
    readonly List<int> _targetEntityScratch = new List<int>();
    readonly List<int> _othersEntityScratch = new List<int>();

    RectTransform _targetPreviewRow;
    RectTransform _othersPreviewRow;
    int _lastEntityCount = -1;
    string _lastTargetKey = string.Empty;
    string _lastOthersKey = string.Empty;
    string _lastBlacklistKey = string.Empty;
    string _lastTargetKeywordKey = string.Empty;
    string _lastEntityNamesSignature = string.Empty;
    Camera _mainCamera;
    int _mainCameraOriginalCullingMask = -1;

    static readonly Color PreviewClearColor = new Color(0.08f, 0.08f, 0.09f, 1f);
    static readonly Color WaitingColor = new Color(0.42f, 0.36f, 0.28f, 1f);

    void OnEnable()
    {
        Sync.DefaultSyncChanged += OnDefaultSyncChanged;
        UnisisFocusModeInput.SceneFocusEntered += OnFocusModeChanged;
        UnisisFocusModeInput.GodViewEntered += OnFocusModeChanged;
        RefreshDisplay();
    }

    void OnDisable()
    {
        Sync.DefaultSyncChanged -= OnDefaultSyncChanged;
        UnisisFocusModeInput.SceneFocusEntered -= OnFocusModeChanged;
        UnisisFocusModeInput.GodViewEntered -= OnFocusModeChanged;
        ClearAllPreviews();
        RestoreMainCameraCullingMask();
    }

    void Update()
    {
        Sync active = Sync.DefaultSync;
        if (active == null)
            return;

        string blacklistKey = BuildBlacklistKey();
        string targetKeywordKey = active.GetConnectionTargetKeyword() ?? string.Empty;
        string namesSignature = BuildEntityNamesSignature(active);
        if (blacklistKey != _lastBlacklistKey ||
            targetKeywordKey != _lastTargetKeywordKey ||
            namesSignature != _lastEntityNamesSignature)
        {
            _lastBlacklistKey = blacklistKey;
            _lastTargetKeywordKey = targetKeywordKey;
            _lastEntityNamesSignature = namesSignature;
            RefreshDisplay();
            return;
        }

        int count = active.SyncedEntityCount;
        if (count != _lastEntityCount)
            RefreshDisplay();
    }

#if UNITY_EDITOR
    void OnValidate()
    {
        if (Application.isPlaying && isActiveAndEnabled)
            RefreshDisplay();
    }
#endif

    void LateUpdate()
    {
        if (!ShouldShowTaskPreviews())
            return;

        float dt = Time.deltaTime;
        for (int i = 0; i < _targetPreviewCells.Count; i++)
            _targetPreviewCells[i].TickOrbitAndRender(dt);
        for (int i = 0; i < _othersPreviewCells.Count; i++)
            _othersPreviewCells[i].TickOrbitAndRender(dt);
    }

    void OnDefaultSyncChanged(Sync newDefault)
    {
        RefreshDisplay();
    }

    void OnFocusModeChanged()
    {
        RefreshDisplay();
    }

    static bool ShouldShowTaskPreviews()
    {
        return !UnisisFocusModeInput.IsGodView && Sync.DefaultSync != null;
    }

    void ClearAllPreviews()
    {
        ClearPreviewCells(_targetPreviewCells);
        ClearPreviewCells(_othersPreviewCells);
        if (_targetPreviewRow != null)
            _targetPreviewRow.gameObject.SetActive(false);
        if (_othersPreviewRow != null)
            _othersPreviewRow.gameObject.SetActive(false);
    }

    public void RefreshDisplay()
    {
        Sync active = Sync.DefaultSync;

        if (!ShouldShowTaskPreviews())
        {
            ClearAllPreviews();
            RestoreMainCameraCullingMask();
            ApplyText(taskText, active != null ? active.GetConnectionTaskDescription() : string.Empty);
            ApplyText(targetText, string.Empty);
            ApplyText(othersText, string.Empty);
            _lastEntityCount = active != null ? active.SyncedEntityCount : 0;
            return;
        }

        string task = active.GetConnectionTaskDescription();
        string targetKeyword = active.GetConnectionTargetKeyword();
        string target = string.Empty;
        string others = string.Empty;

        _targetEntityScratch.Clear();
        _othersEntityScratch.Clear();
        int rawOthersCount = 0;

        CollectTargetEntityIndices(active, targetKeyword, _targetEntityScratch);
        target = BuildEntityLabel(active, _targetEntityScratch);

        var rawOthers = new List<int>();
        active.CollectTaskPanelOthersEntityIndices(rawOthers);
        rawOthersCount = rawOthers.Count;
        FilterOthersEntityIndices(active, rawOthers, _othersEntityScratch, _targetEntityScratch);
        others = BuildEntityLabel(active, _othersEntityScratch);

        ApplyText(taskText, task);
        ApplyText(targetText, target);
        ApplyText(othersText, others);

        string targetKey = BuildEntityKey(_targetEntityScratch) + "|" + (targetKeyword ?? string.Empty);
        bool targetLayoutChanged =
            targetKey != _lastTargetKey || _targetPreviewCells.Count != _targetEntityScratch.Count;
        if (targetLayoutChanged)
        {
            RebuildPreviewRow(
                active,
                _targetEntityScratch,
                _targetPreviewCells,
                ref _targetPreviewRow,
                TargetPreviewRowName,
                targetText,
                TargetPreviewLayerBase,
                TargetPreviewLayerCount,
                worldY: 9000f);
            _lastTargetKey = targetKey;
        }
        else if (active != null)
        {
            for (int i = 0; i < _targetPreviewCells.Count; i++)
                _targetPreviewCells[i].RefreshMeshes(active);
        }

        ExcludePreviewLayersFromMainCamera();

        string othersKey = BuildEntityKey(_othersEntityScratch) + "|" + BuildBlacklistKey();
        bool othersLayoutChanged =
            othersKey != _lastOthersKey || _othersPreviewCells.Count != _othersEntityScratch.Count;
        if (othersLayoutChanged)
        {
            RebuildPreviewRow(
                active,
                _othersEntityScratch,
                _othersPreviewCells,
                ref _othersPreviewRow,
                OthersPreviewRowName,
                othersText,
                OthersPreviewLayerBase,
                OthersPreviewLayerCount,
                worldY: 8000f);
            _lastOthersKey = othersKey;
        }
        else if (active != null)
        {
            for (int i = 0; i < _othersPreviewCells.Count; i++)
                _othersPreviewCells[i].RefreshMeshes(active);
        }

        _lastBlacklistKey = BuildBlacklistKey();
        _lastTargetKeywordKey = targetKeyword ?? string.Empty;
        _lastEntityNamesSignature = BuildEntityNamesSignature(active);

        ApplyPreviewRowLayout(_targetPreviewRow, targetText, targetPreviewOffsetX, targetPreviewOffsetY);
        ApplyPreviewRowLayout(_othersPreviewRow, othersText, othersPreviewOffsetX, othersPreviewOffsetY);

        if (targetText != null)
            targetText.gameObject.SetActive(_targetEntityScratch.Count == 0);
        if (othersText != null)
            othersText.gameObject.SetActive(_othersEntityScratch.Count == 0);

        _lastEntityCount = active != null ? active.SyncedEntityCount : 0;

        if (active != null && (showDebugLog || targetLayoutChanged || othersLayoutChanged))
        {
            Debug.Log(
                $"[UnisisTaskInfoUi] sync={active.gameObject.name} " +
                $"targetKeyword={targetKeyword} target={_targetEntityScratch.Count} " +
                $"rawOthers={rawOthersCount} filteredOthers={_othersEntityScratch.Count} " +
                $"labels={others} host={gameObject.name}",
                this);
        }
    }

    static string BuildEntityNamesSignature(Sync sync)
    {
        if (sync == null)
            return string.Empty;

        var parts = new List<string>();
        for (int i = 0; i < 64; i++)
        {
            GameObject root = sync.GetEntityGameObject(i);
            if (root == null)
                continue;
            parts.Add(root.name);
        }

        parts.Sort(System.StringComparer.Ordinal);
        return string.Join("|", parts);
    }

    static string BuildEntityKey(List<int> entityIndices)
    {
        if (entityIndices == null || entityIndices.Count == 0)
            return string.Empty;
        var parts = new string[entityIndices.Count];
        for (int i = 0; i < entityIndices.Count; i++)
            parts[i] = entityIndices[i].ToString();
        return string.Join(",", parts);
    }

    string BuildBlacklistKey()
    {
        if (othersNameBlacklist == null || othersNameBlacklist.Length == 0)
            return string.Empty;
        return string.Join("|", othersNameBlacklist);
    }

    void CollectTargetEntityIndices(Sync sync, string keywordField, List<int> destination)
    {
        destination.Clear();
        if (sync == null)
            return;

        string[] keywords = SplitKeywords(keywordField);
        if (keywords.Length == 0)
            return;

        for (int i = 0; i < 64; i++)
        {
            GameObject root = sync.GetEntityGameObject(i);
            if (root == null || !root.activeInHierarchy)
                continue;
            if (!Sync.TryExtractEntityIdFromRootName(root.name, out string entityId))
                entityId = root.name;
            if (!MatchesAnyKeyword(entityId, root.name, keywords))
                continue;
            if (!destination.Contains(i))
                destination.Add(i);
        }
    }

    static string[] SplitKeywords(string keywordField)
    {
        if (string.IsNullOrWhiteSpace(keywordField))
            return System.Array.Empty<string>();

        string[] raw = keywordField.Split(new[] { ',', ';', '|' }, System.StringSplitOptions.RemoveEmptyEntries);
        var list = new List<string>(raw.Length);
        for (int i = 0; i < raw.Length; i++)
        {
            string token = raw[i].Trim();
            if (token.Length > 0)
                list.Add(token);
        }
        return list.ToArray();
    }

    static bool MatchesAnyKeyword(string entityId, string rootName, string[] keywords)
    {
        for (int i = 0; i < keywords.Length; i++)
        {
            string token = keywords[i];
            if (entityId.IndexOf(token, System.StringComparison.OrdinalIgnoreCase) >= 0)
                return true;
            if (!string.IsNullOrEmpty(rootName) &&
                rootName.IndexOf(token, System.StringComparison.OrdinalIgnoreCase) >= 0)
                return true;
        }
        return false;
    }

    void FilterOthersEntityIndices(
        Sync sync,
        List<int> source,
        List<int> destination,
        List<int> targetIndices)
    {
        destination.Clear();
        if (sync == null || source == null)
            return;

        for (int i = 0; i < source.Count; i++)
        {
            int entityIdx = source[i];
            if (targetIndices != null && targetIndices.Contains(entityIdx))
                continue;
            if (IsOthersNameBlacklisted(sync, entityIdx))
                continue;
            if (!destination.Contains(entityIdx))
                destination.Add(entityIdx);
        }
    }

    static string BuildEntityLabel(Sync sync, List<int> entityIndices)
    {
        if (sync == null || entityIndices == null || entityIndices.Count == 0)
            return string.Empty;

        var names = new List<string>();
        for (int i = 0; i < entityIndices.Count; i++)
        {
            GameObject root = sync.GetEntityGameObject(entityIndices[i]);
            if (root == null)
                continue;
            if (!Sync.TryExtractEntityIdFromRootName(root.name, out string entityId))
                continue;
            if (!names.Contains(entityId))
                names.Add(entityId);
        }

        return names.Count > 0 ? string.Join(", ", names) : string.Empty;
    }

    bool IsOthersNameBlacklisted(Sync sync, int entityIdx)
    {
        if (othersNameBlacklist == null || othersNameBlacklist.Length == 0)
            return false;

        GameObject root = sync?.GetEntityGameObject(entityIdx);
        if (root == null)
            return false;
        if (!Sync.TryExtractEntityIdFromRootName(root.name, out string entityId))
            entityId = root.name;

        for (int i = 0; i < othersNameBlacklist.Length; i++)
        {
            string token = othersNameBlacklist[i];
            if (string.IsNullOrWhiteSpace(token))
                continue;
            token = token.Trim();
            if (entityId.IndexOf(token, System.StringComparison.OrdinalIgnoreCase) >= 0)
                return true;
            if (root.name.IndexOf(token, System.StringComparison.OrdinalIgnoreCase) >= 0)
                return true;
        }

        return false;
    }

    void RebuildPreviewRow(
        Sync sync,
        List<int> entityIndices,
        List<OthersPreviewCell> cells,
        ref RectTransform row,
        string rowName,
        Text anchorText,
        int layerBase,
        int layerCount,
        float worldY)
    {
        ClearPreviewCells(cells);
        EnsurePreviewRow(ref row, rowName, anchorText);

        if (sync == null || entityIndices == null || entityIndices.Count == 0)
        {
            if (row != null)
                row.gameObject.SetActive(false);
            return;
        }

        row.gameObject.SetActive(true);

        for (int i = 0; i < entityIndices.Count; i++)
        {
            if (i >= layerCount)
                break;

            int previewLayer = layerBase + i;
            var cell = OthersPreviewCell.Create(
                row,
                i,
                previewCellSize,
                previewRenderScale,
                previewFieldOfView,
                cameraDistanceScale,
                orbitYawSpeedDegreesPerSecond,
                previewLayer,
                PreviewClearColor,
                WaitingColor,
                worldY);
            cell.Rebuild(sync, entityIndices[i]);
            cells.Add(cell);
        }
    }

    static void ClearPreviewCells(List<OthersPreviewCell> cells)
    {
        for (int i = 0; i < cells.Count; i++)
            cells[i].DestroySelf();
        cells.Clear();
    }

    void EnsurePreviewRow(ref RectTransform row, string rowName, Text anchorText)
    {
        if (row != null)
            return;

        var rowGo = new GameObject(rowName, typeof(RectTransform));
        Transform parent = transform;
        if (anchorText != null && anchorText.transform.parent != null)
            parent = anchorText.transform.parent;

        rowGo.transform.SetParent(parent, false);
        row = rowGo.GetComponent<RectTransform>();

        var layout = rowGo.AddComponent<HorizontalLayoutGroup>();
        layout.spacing = previewCellSpacing;
        layout.childAlignment = TextAnchor.MiddleLeft;
        layout.childControlWidth = false;
        layout.childControlHeight = false;
        layout.childForceExpandWidth = false;
        layout.childForceExpandHeight = false;
    }

    void ApplyPreviewRowLayout(RectTransform row, Text anchorText, float offsetX, float offsetY)
    {
        if (row == null)
            return;

        Vector2 offset = new Vector2(offsetX, offsetY);
        if (anchorText != null)
        {
            RectTransform labelRect = anchorText.rectTransform;
            row.anchorMin = labelRect.anchorMin;
            row.anchorMax = labelRect.anchorMax;
            row.pivot = labelRect.pivot;
            row.sizeDelta = new Vector2(0f, previewCellSize.y + 4f);
            row.anchoredPosition =
                labelRect.anchoredPosition + new Vector2(0f, -labelRect.rect.height - 6f) + offset;
        }
        else
        {
            row.anchorMin = new Vector2(0f, 1f);
            row.anchorMax = new Vector2(1f, 1f);
            row.pivot = new Vector2(0.5f, 1f);
            row.sizeDelta = new Vector2(0f, previewCellSize.y + 4f);
            row.anchoredPosition = new Vector2(0f, -80f) + offset;
        }
    }

    void ExcludePreviewLayersFromMainCamera()
    {
        if (_mainCamera == null)
            _mainCamera = Camera.main;
        if (_mainCamera == null)
            return;
        if (_mainCameraOriginalCullingMask < 0)
            _mainCameraOriginalCullingMask = _mainCamera.cullingMask;
        for (int layer = OthersPreviewLayerBase; layer < OthersPreviewLayerBase + OthersPreviewLayerCount; layer++)
            _mainCamera.cullingMask &= ~(1 << layer);
        for (int layer = TargetPreviewLayerBase; layer < TargetPreviewLayerBase + TargetPreviewLayerCount; layer++)
            _mainCamera.cullingMask &= ~(1 << layer);
    }

    void RestoreMainCameraCullingMask()
    {
        if (_mainCamera != null && _mainCameraOriginalCullingMask >= 0)
        {
            _mainCamera.cullingMask = _mainCameraOriginalCullingMask;
            _mainCameraOriginalCullingMask = -1;
        }
    }

    void ApplyText(Text label, string value)
    {
        if (label == null)
            return;
        label.text = string.IsNullOrWhiteSpace(value) ? emptyPlaceholder : value.Trim();
    }

    sealed class OthersPreviewCell
    {
        readonly int _slotIndex;
        readonly int _layer;
        readonly float _renderScale;
        readonly float _fieldOfView;
        readonly float _distanceScale;
        readonly float _worldY;
        readonly Color _clearColor;
        readonly Color _waitingColor;
        readonly RectTransform _root;
        readonly RawImage _image;
        readonly Image _placeholder;

        GameObject _sceneRoot;
        Camera _camera;
        RenderTexture _rt;
        Light _keyLight;
        Light _fillLight;
        readonly float _orbitSpeed;
        float _orbitYaw;
        float _orbitDistance;
        Vector3 _orbitCenter;
        int _entityIdx = -1;

        OthersPreviewCell(
            int slotIndex,
            int layer,
            float renderScale,
            float fieldOfView,
            float distanceScale,
            float orbitSpeed,
            float worldY,
            Color clearColor,
            Color waitingColor,
            RectTransform root,
            RawImage image,
            Image placeholder)
        {
            _slotIndex = slotIndex;
            _layer = layer;
            _renderScale = renderScale;
            _fieldOfView = fieldOfView;
            _distanceScale = distanceScale;
            _orbitSpeed = orbitSpeed;
            _worldY = worldY;
            _clearColor = clearColor;
            _waitingColor = waitingColor;
            _root = root;
            _image = image;
            _placeholder = placeholder;
        }

        public static OthersPreviewCell Create(
            RectTransform row,
            int slotIndex,
            Vector2 cellSize,
            float renderScale,
            float fieldOfView,
            float distanceScale,
            float orbitSpeed,
            int layer,
            Color clearColor,
            Color waitingColor,
            float worldY)
        {
            var cellGo = new GameObject($"EntityPreview_{slotIndex}", typeof(RectTransform));
            cellGo.transform.SetParent(row, false);
            var cellRect = cellGo.GetComponent<RectTransform>();
            cellRect.sizeDelta = cellSize;

            var layoutElement = cellGo.AddComponent<LayoutElement>();
            layoutElement.preferredWidth = cellSize.x;
            layoutElement.preferredHeight = cellSize.y;

            var placeholderGo = new GameObject("Placeholder", typeof(RectTransform));
            placeholderGo.transform.SetParent(cellGo.transform, false);
            var phRect = placeholderGo.GetComponent<RectTransform>();
            phRect.anchorMin = Vector2.zero;
            phRect.anchorMax = Vector2.one;
            phRect.offsetMin = Vector2.zero;
            phRect.offsetMax = Vector2.zero;
            var placeholder = placeholderGo.AddComponent<Image>();
            placeholder.color = waitingColor;
            placeholder.raycastTarget = false;

            var imageGo = new GameObject("PreviewImage", typeof(RectTransform));
            imageGo.transform.SetParent(cellGo.transform, false);
            var imgRect = imageGo.GetComponent<RectTransform>();
            imgRect.anchorMin = Vector2.zero;
            imgRect.anchorMax = Vector2.one;
            imgRect.offsetMin = Vector2.zero;
            imgRect.offsetMax = Vector2.zero;
            var rawImage = imageGo.AddComponent<RawImage>();
            rawImage.color = Color.white;
            rawImage.raycastTarget = false;

            return new OthersPreviewCell(
                slotIndex,
                layer,
                renderScale,
                fieldOfView,
                distanceScale,
                orbitSpeed,
                worldY,
                clearColor,
                waitingColor,
                cellRect,
                rawImage,
                placeholder);
        }

        public void Rebuild(Sync sync, int entityIdx)
        {
            _entityIdx = entityIdx;
            EnsureSceneInfrastructure();
            RefreshMeshes(sync);
        }

        public void RefreshMeshes(Sync sync)
        {
            if (sync == null || _entityIdx < 0 || _sceneRoot == null)
            {
                ShowWaiting();
                return;
            }

            ClearMeshClones();
            GameObject entityRoot = sync.GetEntityGameObject(_entityIdx);
            if (entityRoot == null)
            {
                ShowWaiting();
                return;
            }

            var renderers = new List<MeshRenderer>();
            var scratch = new List<Renderer>();
            entityRoot.GetComponentsInChildren(true, scratch);
            for (int i = 0; i < scratch.Count; i++)
            {
                if (scratch[i] is MeshRenderer mr && !ShouldSkipClone(mr))
                    renderers.Add(mr);
            }

            if (renderers.Count == 0)
            {
                ShowWaiting();
                return;
            }

            Vector3 boundsCenter = ComputeBoundsCenter(renderers);
            for (int i = 0; i < renderers.Count; i++)
                CloneMesh(renderers[i], boundsCenter);

            PositionLights();
            FrameCamera();
            AllocateRenderTexture();
            ShowPreview();
            ForceRender();
        }

        public void TickOrbitAndRender(float dt)
        {
            if (_camera == null || _rt == null || _image == null || !_image.enabled)
                return;

            _orbitYaw += _orbitSpeed * dt;
            if (_orbitYaw >= 360f)
                _orbitYaw -= 360f;
            ApplyOrbitPose();
            ForceRender();
        }

        public void DestroySelf()
        {
            if (_rt != null)
            {
                if (_camera != null)
                    _camera.targetTexture = null;
                if (_image != null)
                    _image.texture = null;
                _rt.Release();
                Object.Destroy(_rt);
                _rt = null;
            }

            if (_camera != null)
            {
                Object.Destroy(_camera.gameObject);
                _camera = null;
            }

            if (_sceneRoot != null)
            {
                Object.Destroy(_sceneRoot);
                _sceneRoot = null;
            }

            if (_root != null)
                Object.Destroy(_root.gameObject);
        }

        void EnsureSceneInfrastructure()
        {
            if (_sceneRoot != null)
                return;

            Vector3 worldOrigin = new Vector3(_slotIndex * OthersPreviewWorldStride, _worldY, 0f);
            _sceneRoot = new GameObject($"EntityPreviewScene_{_slotIndex}");
            _sceneRoot.transform.SetPositionAndRotation(worldOrigin, Quaternion.identity);

            var camGo = new GameObject("Camera");
            camGo.transform.SetParent(_sceneRoot.transform, false);
            camGo.layer = _layer;
            _camera = camGo.AddComponent<Camera>();
            _camera.clearFlags = CameraClearFlags.SolidColor;
            _camera.backgroundColor = _clearColor;
            _camera.fieldOfView = _fieldOfView;
            _camera.nearClipPlane = 0.01f;
            _camera.farClipPlane = 200f;
            _camera.cullingMask = 1 << _layer;
            _camera.allowHDR = false;
            _camera.enabled = false;
            EnsureUrpCameraData(_camera);

            var keyGo = new GameObject("KeyLight");
            keyGo.transform.SetParent(_sceneRoot.transform, false);
            keyGo.layer = _layer;
            _keyLight = keyGo.AddComponent<Light>();
            _keyLight.type = LightType.Directional;
            _keyLight.intensity = 1.05f;
            _keyLight.cullingMask = 1 << _layer;

            var fillGo = new GameObject("FillLight");
            fillGo.transform.SetParent(_sceneRoot.transform, false);
            fillGo.layer = _layer;
            _fillLight = fillGo.AddComponent<Light>();
            _fillLight.type = LightType.Directional;
            _fillLight.intensity = 0.28f;
            _fillLight.color = new Color(0.75f, 0.8f, 0.9f, 1f);
            _fillLight.cullingMask = 1 << _layer;
        }

        void ClearMeshClones()
        {
            if (_sceneRoot == null)
                return;
            for (int i = _sceneRoot.transform.childCount - 1; i >= 0; i--)
            {
                Transform child = _sceneRoot.transform.GetChild(i);
                if (child.name == "Camera" || child.name == "KeyLight" || child.name == "FillLight")
                    continue;
                Object.Destroy(child.gameObject);
            }
        }

        void CloneMesh(MeshRenderer source, Vector3 boundsCenter)
        {
            MeshFilter srcFilter = source.GetComponent<MeshFilter>();
            if (srcFilter == null || srcFilter.sharedMesh == null)
                return;

            var clone = new GameObject("PreviewMesh_" + source.name);
            clone.transform.SetParent(_sceneRoot.transform, false);
            clone.layer = _layer;

            // Local space under isolated preview island — one entity per camera/layer.
            clone.transform.localPosition = source.transform.position - boundsCenter;
            clone.transform.localRotation = source.transform.rotation;
            clone.transform.localScale = source.transform.lossyScale;

            var mf = clone.AddComponent<MeshFilter>();
            mf.sharedMesh = srcFilter.sharedMesh;

            var mr = clone.AddComponent<MeshRenderer>();
            mr.sharedMaterial = CreatePreviewMaterial(source);
        }

        static Material CreatePreviewMaterial(MeshRenderer source)
        {
            Material mat = source.material != null
                ? new Material(source.material)
                : source.sharedMaterial != null
                    ? new Material(source.sharedMaterial)
                    : null;
            if (mat == null)
            {
                Shader s = Shader.Find("Universal Render Pipeline/Lit") ?? Shader.Find("Standard");
                if (s != null)
                    mat = new Material(s);
            }
            return mat;
        }

        static Vector3 ComputeBoundsCenter(List<MeshRenderer> sources)
        {
            Bounds bounds = new Bounds();
            bool first = true;
            for (int i = 0; i < sources.Count; i++)
            {
                if (sources[i] == null)
                    continue;
                if (first)
                {
                    bounds = sources[i].bounds;
                    first = false;
                }
                else
                {
                    bounds.Encapsulate(sources[i].bounds);
                }
            }
            return first ? Vector3.zero : bounds.center;
        }

        void PositionLights()
        {
            Bounds bounds = CalculateCloneBounds();
            if (bounds.size.sqrMagnitude < 1e-8f)
                return;

            Vector3 center = bounds.center;
            float radius = Mathf.Max(bounds.extents.magnitude, 0.05f);

            if (_keyLight != null)
            {
                Transform t = _keyLight.transform;
                t.position = center + new Vector3(radius * 1.4f, radius * 2.2f, -radius * 1.6f);
                t.rotation = Quaternion.LookRotation((center - t.position).normalized, Vector3.up);
            }

            if (_fillLight != null)
            {
                Transform t = _fillLight.transform;
                t.position = center + new Vector3(-radius * 1.2f, radius * 0.8f, radius * 1.4f);
                t.rotation = Quaternion.LookRotation((center - t.position).normalized, Vector3.up);
            }
        }

        Bounds CalculateCloneBounds()
        {
            Bounds bounds = new Bounds();
            bool first = true;
            if (_sceneRoot == null)
                return bounds;

            var renderers = _sceneRoot.GetComponentsInChildren<MeshRenderer>();
            for (int i = 0; i < renderers.Length; i++)
            {
                if (renderers[i] == null)
                    continue;
                if (first)
                {
                    bounds = renderers[i].bounds;
                    first = false;
                }
                else
                {
                    bounds.Encapsulate(renderers[i].bounds);
                }
            }
            return bounds;
        }

        void FrameCamera()
        {
            if (_camera == null || _sceneRoot == null)
                return;

            Bounds bounds = CalculateCloneBounds();
            if (bounds.size.sqrMagnitude < 1e-8f)
                return;

            _orbitCenter = bounds.center;
            float radius = Mathf.Max(bounds.extents.magnitude * 1.05f, 0.08f);
            float halfFovRad = _fieldOfView * 0.5f * Mathf.Deg2Rad;
            _orbitDistance = Mathf.Max(radius / Mathf.Sin(halfFovRad), radius * 1.05f) * _distanceScale;
            _orbitDistance = Mathf.Min(_orbitDistance, OthersPreviewWorldStride * 0.35f);
            _orbitYaw = 0f;
            ApplyOrbitPose();
        }

        void ApplyOrbitPose()
        {
            if (_camera == null)
                return;

            float pitchRad = 18f * Mathf.Deg2Rad;
            float yawRad = _orbitYaw * Mathf.Deg2Rad;
            Vector3 offset = new Vector3(
                Mathf.Sin(yawRad) * Mathf.Cos(pitchRad),
                Mathf.Sin(pitchRad),
                Mathf.Cos(yawRad) * Mathf.Cos(pitchRad)) * _orbitDistance;
            _camera.transform.position = _orbitCenter + offset;
            _camera.transform.LookAt(_orbitCenter);
        }

        void AllocateRenderTexture()
        {
            if (_camera == null || _root == null || _image == null)
                return;

            int w = Mathf.Clamp(Mathf.RoundToInt(_root.rect.width * _renderScale), 64, 512);
            int h = Mathf.Clamp(Mathf.RoundToInt(_root.rect.height * _renderScale), 64, 512);
            if (w < 8 || h < 8)
            {
                w = 128;
                h = 128;
            }

            if (_rt != null && _rt.width == w && _rt.height == h)
            {
                _camera.targetTexture = _rt;
                _image.texture = _rt;
                return;
            }

            if (_rt != null)
            {
                _rt.Release();
                Object.Destroy(_rt);
            }

            _rt = new RenderTexture(w, h, 16, RenderTextureFormat.ARGB32);
            _rt.name = $"OthersPreviewRT_{_slotIndex}";
            _rt.Create();
            _camera.targetTexture = _rt;
            _image.texture = _rt;
        }

        void ForceRender()
        {
            if (_camera == null || _rt == null)
                return;
            _camera.targetTexture = _rt;
            _camera.Render();
        }

        void ShowWaiting()
        {
            if (_placeholder != null)
            {
                _placeholder.enabled = true;
                _placeholder.color = _waitingColor;
            }
            if (_image != null)
                _image.enabled = false;
        }

        void ShowPreview()
        {
            if (_placeholder != null)
                _placeholder.enabled = false;
            if (_image != null)
                _image.enabled = true;
        }

        static bool ShouldSkipClone(Renderer renderer)
        {
            if (renderer == null)
                return true;
            if (renderer.gameObject.layer == TactileProbeGenesisVisual.ProbeMatrixLayer)
                return true;

            Transform t = renderer.transform;
            while (t != null)
            {
                string n = t.name;
                if (n.StartsWith("UnisisTactileMatrix") || n == "ProbeMatrix" || n.StartsWith("M_") ||
                    n.StartsWith("A_") || n == "Shaft" || n == "Head")
                    return true;
                t = t.parent;
            }
            return false;
        }

        static void SetLayerRecursively(GameObject go, int layer)
        {
            if (go == null)
                return;
            go.layer = layer;
            Transform tr = go.transform;
            for (int i = 0; i < tr.childCount; i++)
                SetLayerRecursively(tr.GetChild(i).gameObject, layer);
        }

        static void EnsureUrpCameraData(Camera camera)
        {
            if (camera == null || GraphicsSettings.currentRenderPipeline == null)
                return;

            const string urpTypeName =
                "UnityEngine.Rendering.Universal.UniversalAdditionalCameraData, Unity.RenderPipelines.Universal.Runtime";
            System.Type urpType = System.Type.GetType(urpTypeName);
            if (urpType == null || camera.GetComponent(urpType) != null)
                return;
            camera.gameObject.AddComponent(urpType);
        }
    }
}
