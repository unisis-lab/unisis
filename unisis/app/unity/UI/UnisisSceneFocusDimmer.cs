using UnityEngine;

/// <summary>
/// When a workstation <see cref="Sync"/> scene is focused, other workstation scenes are
/// instantly hidden (not rendered). The background scene (e.g. LabEnvironment) stays fully
/// visible. ESC / god view restores all workstation scenes.
/// </summary>
[DisallowMultipleComponent]
public sealed class UnisisSceneFocusDimmer : MonoBehaviour
{
    public static UnisisSceneFocusDimmer Instance { get; private set; }

    [Header("Focus isolation")]
    public bool enableFocusIsolation = true;

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void EnsureHost()
    {
        if (FindObjectOfType<UnisisSceneFocusDimmer>(true) != null)
            return;
        var go = new GameObject("UnisisSceneFocusDimmer");
        go.AddComponent<UnisisSceneFocusDimmer>();
    }

    void Awake()
    {
        if (Instance != null && Instance != this)
        {
            Destroy(gameObject);
            return;
        }

        Instance = this;
    }

    void OnValidate()
    {
        if (!Application.isPlaying || Instance != this)
            return;
        ApplyFocusDimming();
    }

    void OnDestroy()
    {
        if (Instance == this)
            Instance = null;
    }

    void OnEnable()
    {
        Sync.DefaultSyncChanged += OnDefaultSyncChanged;
        UnisisFocusModeInput.SceneFocusEntered += OnSceneFocusEntered;
        UnisisFocusModeInput.GodViewEntered += OnGodViewEntered;
        ApplyFocusDimming();
    }

    void OnDisable()
    {
        Sync.DefaultSyncChanged -= OnDefaultSyncChanged;
        UnisisFocusModeInput.SceneFocusEntered -= OnSceneFocusEntered;
        UnisisFocusModeInput.GodViewEntered -= OnGodViewEntered;
        RestoreAllScenes();
    }

    void OnDefaultSyncChanged(Sync _)
    {
        if (!UnisisFocusModeInput.IsGodView)
            ApplyFocusDimming();
    }

    void OnSceneFocusEntered()
    {
        ApplyFocusDimming();
    }

    void OnGodViewEntered()
    {
        RestoreAllScenes();
    }

    void LateUpdate()
    {
        if (!enableFocusIsolation || UnisisFocusModeInput.IsGodView)
            return;

        Sync selected = Sync.DefaultSync;
        if (selected == null || selected.IsBackgroundSceneConnection() || selected.ShouldClickOpenGodView)
            return;

        EnforceIsolation(selected);
    }

    public void ApplyFocusDimming()
    {
        if (!enableFocusIsolation || UnisisFocusModeInput.IsGodView)
        {
            RestoreAllScenes();
            return;
        }

        Sync selected = Sync.DefaultSync;
        if (selected == null || selected.ShouldClickOpenGodView)
        {
            RestoreAllScenes();
            return;
        }

        EnforceIsolation(selected);
    }

    static void EnforceIsolation(Sync selected)
    {
        Transform focusedRoot = UnisisFocusModeInput.FocusedSceneRoot;
        Sync[] all = FindObjectsOfType<Sync>(true);
        for (int i = 0; i < all.Length; i++)
        {
            Sync sync = all[i];
            if (sync == null || sync.IsBackgroundSceneConnection())
                continue;

            bool isSelected = sync == selected;
            sync.SetWorkstationSceneHiddenByFocus(!isSelected, forceApply: true);
            if (isSelected)
                sync.ApplyWithinSyncFocusIsolation(focusedRoot);
        }
    }

    static void RestoreAllScenes()
    {
        Sync[] all = FindObjectsOfType<Sync>(true);
        for (int i = 0; i < all.Length; i++)
        {
            if (all[i] == null || all[i].IsBackgroundSceneConnection())
                continue;
            all[i].SetWorkstationSceneHiddenByFocus(false, forceApply: true);
            all[i].ClearWithinSyncFocusIsolation();
        }
    }
}
