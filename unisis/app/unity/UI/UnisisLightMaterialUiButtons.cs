using UnityEngine;
using UnityEngine.UI;

/// <summary>
/// Two buttons → light panel + material list. Drag buttons only.
/// </summary>
[DisallowMultipleComponent]
public sealed class UnisisLightMaterialUiButtons : MonoBehaviour
{
    public Button lightButton;
    public Button materialButton;

    static PiPLightDirectionGizmo s_lightPanel;
    static bool s_lightOpen;
    static bool s_materialOpen;

    Vector2 lightPanelSize = new Vector2(220f, 332f);

    void OnEnable()
    {
        if (lightButton != null)
            lightButton.onClick.AddListener(ToggleLightPanel);
        if (materialButton != null)
            materialButton.onClick.AddListener(ToggleMaterialPanel);
    }

    void OnDisable()
    {
        if (lightButton != null)
            lightButton.onClick.RemoveListener(ToggleLightPanel);
        if (materialButton != null)
            materialButton.onClick.RemoveListener(ToggleMaterialPanel);
    }

    void ToggleLightPanel()
    {
        Light sun = FindDirectionalLight();
        if (sun == null)
        {
            Debug.LogWarning("[UnisisLightMaterialUiButtons] No Directional Light in scene.");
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

        s_lightOpen = !s_lightOpen;
        s_lightPanel.SetVisible(s_lightOpen);
    }

    void ToggleMaterialPanel()
    {
        RuntimeMaterialPalette palette = FindMaterialPalette();
        if (palette == null)
        {
            Debug.LogWarning("[UnisisLightMaterialUiButtons] No RuntimeMaterialPalette in scene.");
            return;
        }

        palette.EnsureUIReady();
        s_materialOpen = !s_materialOpen;
        palette.SetVisible(s_materialOpen);
    }

    static Light FindDirectionalLight()
    {
        Light[] lights = Object.FindObjectsOfType<Light>(true);
        for (int i = 0; i < lights.Length; i++)
        {
            if (lights[i] != null && lights[i].type == LightType.Directional)
                return lights[i];
        }
        return null;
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
