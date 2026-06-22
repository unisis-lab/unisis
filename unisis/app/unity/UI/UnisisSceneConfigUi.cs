using UnityEngine;
using UnityEngine.UI;

/// <summary>
/// Binds scene-configuration toolbar buttons (lighting, materials, …) to their panels.
/// Add more <see cref="Button"/> fields here as new config surfaces are introduced.
/// </summary>
[DisallowMultipleComponent]
[AddComponentMenu("Unisis/Scene Config UI")]
public sealed class UnisisSceneConfigUi : MonoBehaviour
{
    [Header("Lighting")]
    public Button lightButton;

    [Header("Materials")]
    public Button materialButton;
    public Button saveMaterialsButton;
    public Button resetSceneButton;

    static PiPLightDirectionGizmo s_lightPanel;

    Vector2 lightPanelSize = new Vector2(440f, 664f);

    void OnEnable()
    {
        if (lightButton != null)
            lightButton.onClick.AddListener(ToggleLightPanel);
        if (materialButton != null)
            materialButton.onClick.AddListener(ToggleMaterialPanel);
        if (saveMaterialsButton != null)
            saveMaterialsButton.onClick.AddListener(SaveMaterialOverrides);
        if (resetSceneButton != null)
            resetSceneButton.onClick.AddListener(ResetScene);
    }

    void OnDisable()
    {
        if (lightButton != null)
            lightButton.onClick.RemoveListener(ToggleLightPanel);
        if (materialButton != null)
            materialButton.onClick.RemoveListener(ToggleMaterialPanel);
        if (saveMaterialsButton != null)
            saveMaterialsButton.onClick.RemoveListener(SaveMaterialOverrides);
        if (resetSceneButton != null)
            resetSceneButton.onClick.RemoveListener(ResetScene);
    }

    void ToggleLightPanel()
    {
        Light sun = PiPLightDirectionGizmo.ResolveSceneSunLight();
        if (sun == null)
        {
            Debug.LogWarning("[UnisisSceneConfigUi] No scene Directional Light (RenderSettings.sun).");
            return;
        }

        Canvas canvas = PiPFullscreenManager.GetOrCreateSharedOverlayCanvas();
        if (s_lightPanel == null)
        {
            s_lightPanel = PiPLightDirectionGizmo.Create(canvas, sun, lightPanelSize);
            PlaceTopRight(s_lightPanel.PanelRect);
        }
        else
            s_lightPanel.BindLight(sun);

        s_lightPanel.SetVisible(!s_lightPanel.IsVisible);
    }

    void ToggleMaterialPanel()
    {
        RuntimeMaterialPalette palette = FindMaterialPalette();
        if (palette == null)
        {
            Debug.LogWarning("[UnisisSceneConfigUi] No RuntimeMaterialPalette in scene.");
            return;
        }

        palette.EnsureUIReady();
        palette.SetVisible(!palette.IsPanelVisible);
    }

    void SaveMaterialOverrides()
    {
        RuntimeMaterialPalette palette = FindMaterialPalette();
        if (palette == null)
        {
            Debug.LogWarning("[UnisisSceneConfigUi] No RuntimeMaterialPalette in scene.");
            return;
        }

        int count = UnisisMaterialOverrideStore.Save(palette, Sync.DefaultSync);
        if (count == 0)
            Debug.LogWarning("[UnisisSceneConfigUi] Nothing to save — drag materials onto meshes first.");
    }

    void ResetScene()
    {
        Sync sync = Sync.DefaultSync;
        if (sync == null)
            sync = Object.FindObjectOfType<Sync>(true);

        ResetSceneCommand cmd = ResetSceneCommand.CreateDefault();
        string json = JsonUtility.ToJson(cmd);
        if (!Sync.TrySendJsonCommand(json, out string error, sync))
            Debug.LogWarning($"[UnisisSceneConfigUi] reset_scene not sent: {error}");
    }

    [System.Serializable]
    struct ResetSceneCommand
    {
        public string command_type;
        public bool reset_step_count;

        public static ResetSceneCommand CreateDefault()
        {
            return new ResetSceneCommand
            {
                command_type = "reset_scene",
                reset_step_count = true
            };
        }
    }

    static RuntimeMaterialPalette FindMaterialPalette()
    {
        RuntimeMaterialPalette[] all = Object.FindObjectsOfType<RuntimeMaterialPalette>(true);
        for (int i = 0; i < all.Length; i++)
        {
            if (all[i] != null && all[i].gameObject.scene.IsValid())
                return all[i];
        }
        return null;
    }

    static void PlaceTopRight(RectTransform rt)
    {
        if (rt == null)
            return;
        rt.anchorMin = rt.anchorMax = new Vector2(1f, 1f);
        rt.pivot = new Vector2(1f, 1f);
        rt.anchoredPosition = new Vector2(-16f, -16f);
    }
}
