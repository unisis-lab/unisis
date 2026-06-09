using System;
using UnityEngine;
using UnityEngine.UI;

/// <summary>
/// Light-source group picker: single-select (ToggleGroup) + Apply/Cancel.
/// Apply enables one bound group and disables the others; both buttons close the panel.
/// </summary>
[DisallowMultipleComponent]
[AddComponentMenu("Unisis/Light Source Picker UI")]
public sealed class UnisisLightSourcePickerUi : MonoBehaviour
{
    public enum LightSourceKind
    {
        Directional,
        Point,
        Spot,
        Area,
    }

    [Serializable]
    public sealed class LightSourceGroup
    {
        [Tooltip("Matches the row label in the picker (Directional / Point / Spot / Area).")]
        public LightSourceKind kind = LightSourceKind.Directional;

        [Tooltip("Radio toggle for this row. Must share the same ToggleGroup.")]
        public Toggle optionToggle;

        [Tooltip("Optional roots: SetActive(true/false) when this group is selected.")]
        public GameObject[] groupRoots;

        [Tooltip("Optional explicit lights: Light.enabled when this group is selected.")]
        public Light[] lights;
    }

    [Header("Open")]
    [Tooltip("Toolbar button that shows the picker panel (e.g. after Apply/Cancel closed it).")]
    public Button openButton;

    [Header("Panel")]
    [Tooltip("Root object to show/hide (the picker popup).")]
    public GameObject panelRoot;

    [Header("Actions")]
    public Button applyButton;
    public Button cancelButton;

    [Header("Selection")]
    [Tooltip("Assign the ToggleGroup on the options container.")]
    public ToggleGroup toggleGroup;

    [Tooltip("Four rows in UI order: Directional, Point, Spot, Area.")]
    public LightSourceGroup[] groups = Array.Empty<LightSourceGroup>();

    [Header("Behavior")]
    [Tooltip("When switching to Directional, assign RenderSettings.sun to the first active directional in that group.")]
    public bool updateRenderSettingsSun = true;

    [Tooltip("Apply the saved group once on Start (uses selection toggles or index 0).")]
    public bool applySavedGroupOnStart;

    int _appliedGroupIndex = -1;

    void Awake()
    {
        WireToggleGroup();
    }

    void OnEnable()
    {
        if (openButton != null)
            openButton.onClick.AddListener(OpenPanel);
        if (applyButton != null)
            applyButton.onClick.AddListener(OnApplyClicked);
        if (cancelButton != null)
            cancelButton.onClick.AddListener(OnCancelClicked);
    }

    void OnDisable()
    {
        if (openButton != null)
            openButton.onClick.RemoveListener(OpenPanel);
        if (applyButton != null)
            applyButton.onClick.RemoveListener(OnApplyClicked);
        if (cancelButton != null)
            cancelButton.onClick.RemoveListener(OnCancelClicked);
    }

    void Start()
    {
        if (applySavedGroupOnStart)
        {
            int idx = _appliedGroupIndex >= 0 ? _appliedGroupIndex : FindFirstSelectedIndex();
            if (idx < 0 && groups != null && groups.Length > 0)
                idx = 0;
            if (idx >= 0)
                ApplyGroupIndex(idx, syncToggles: false);
        }
        else if (_appliedGroupIndex >= 0)
        {
            SyncSelectionToggles(_appliedGroupIndex);
        }
    }

    void WireToggleGroup()
    {
        if (groups == null)
            return;

        for (int i = 0; i < groups.Length; i++)
        {
            Toggle t = groups[i].optionToggle;
            if (t == null)
                continue;
            if (toggleGroup != null)
                t.group = toggleGroup;
        }
    }

    public void OpenPanel()
    {
        if (_appliedGroupIndex >= 0)
            SyncSelectionToggles(_appliedGroupIndex);
        SetPanelVisible(true);
    }

    public void ClosePanel()
    {
        SetPanelVisible(false);
    }

    void OnApplyClicked()
    {
        int selected = FindFirstSelectedIndex();
        if (selected < 0)
        {
            Debug.LogWarning("[UnisisLightSourcePickerUi] No option selected.");
            ClosePanel();
            return;
        }

        ApplyGroupIndex(selected, syncToggles: false);
        ClosePanel();
    }

    void OnCancelClicked()
    {
        if (_appliedGroupIndex >= 0)
            SyncSelectionToggles(_appliedGroupIndex);
        ClosePanel();
    }

    public void ApplyGroupIndex(int selectedIndex, bool syncToggles)
    {
        if (groups == null || groups.Length == 0)
        {
            Debug.LogWarning("[UnisisLightSourcePickerUi] No light groups configured.");
            return;
        }

        if (selectedIndex < 0 || selectedIndex >= groups.Length)
        {
            Debug.LogWarning($"[UnisisLightSourcePickerUi] Invalid group index {selectedIndex}.");
            return;
        }

        for (int i = 0; i < groups.Length; i++)
            SetGroupActive(groups[i], i == selectedIndex);

        _appliedGroupIndex = selectedIndex;

        if (updateRenderSettingsSun && groups[selectedIndex].kind == LightSourceKind.Directional)
            TryAssignRenderSettingsSun(groups[selectedIndex]);

        if (syncToggles)
            SyncSelectionToggles(selectedIndex);
    }

    static void SetGroupActive(LightSourceGroup group, bool active)
    {
        if (group == null)
            return;

        if (group.groupRoots != null)
        {
            for (int i = 0; i < group.groupRoots.Length; i++)
            {
                GameObject root = group.groupRoots[i];
                if (root != null)
                    root.SetActive(active);
            }
        }

        if (group.lights != null)
        {
            for (int i = 0; i < group.lights.Length; i++)
            {
                Light light = group.lights[i];
                if (light != null)
                    light.enabled = active;
            }
        }
    }

    static void TryAssignRenderSettingsSun(LightSourceGroup group)
    {
        Light sun = FindFirstDirectional(group);
        if (sun != null)
            RenderSettings.sun = sun;
    }

    static Light FindFirstDirectional(LightSourceGroup group)
    {
        if (group.lights != null)
        {
            for (int i = 0; i < group.lights.Length; i++)
            {
                Light l = group.lights[i];
                if (l != null && l.type == LightType.Directional)
                    return l;
            }
        }

        if (group.groupRoots != null)
        {
            for (int i = 0; i < group.groupRoots.Length; i++)
            {
                GameObject root = group.groupRoots[i];
                if (root == null || !root.activeInHierarchy)
                    continue;
                Light[] found = root.GetComponentsInChildren<Light>(true);
                for (int j = 0; j < found.Length; j++)
                {
                    if (found[j] != null && found[j].type == LightType.Directional)
                        return found[j];
                }
            }
        }

        return null;
    }

    int FindFirstSelectedIndex()
    {
        if (groups == null)
            return -1;

        for (int i = 0; i < groups.Length; i++)
        {
            Toggle t = groups[i].optionToggle;
            if (t != null && t.isOn)
                return i;
        }

        return -1;
    }

    void SyncSelectionToggles(int index)
    {
        if (groups == null)
            return;

        for (int i = 0; i < groups.Length; i++)
        {
            Toggle t = groups[i].optionToggle;
            if (t == null)
                continue;
            t.SetIsOnWithoutNotify(i == index);
        }
    }

    void SetPanelVisible(bool visible)
    {
        if (panelRoot != null)
            panelRoot.SetActive(visible);
    }

#if UNITY_EDITOR
    void OnValidate()
    {
        WireToggleGroup();
    }
#endif
}
