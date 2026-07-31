using System.Collections.Generic;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.UI;

/// <summary>
/// Full-screen god-view region shortcuts: bottom-center buttons from map_views.regions labels.
/// Hidden while a scene is focused; click flies the camera like digit keys 1–9.
/// </summary>
[DisallowMultipleComponent]
public sealed class UnisisRegionNavBarUi : MonoBehaviour
{
    const float BottomPadding = 28f;
    const float ButtonHeight = 44f;
    const float ButtonMinWidth = 148f;
    const float ButtonSpacing = 14f;
    const int FontSize = 18;

    static UnisisRegionNavBarUi s_instance;

    Canvas _canvas;
    RectTransform _barRoot;
    HorizontalLayoutGroup _layout;
    Font _font;
    readonly List<Button> _buttons = new List<Button>();
    readonly List<UnisisMapViewPose> _regions = new List<UnisisMapViewPose>();

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void EnsureHost()
    {
        if (FindObjectOfType<UnisisRegionNavBarUi>(true) != null)
            return;
        var go = new GameObject("UnisisRegionNavBar");
        go.AddComponent<UnisisRegionNavBarUi>();
    }

    void Awake()
    {
        if (s_instance != null && s_instance != this)
        {
            Destroy(gameObject);
            return;
        }

        s_instance = this;
        DontDestroyOnLoad(gameObject);
        EnsureCanvas();
        EnsureEventSystem();

        UnisisFocusModeInput.SceneFocusEntered += OnSceneFocusEntered;
        UnisisFocusModeInput.GodViewEntered += OnGodViewEntered;
        UnisisMapViewController.SettingsApplied += RebuildButtons;
    }

    void OnDestroy()
    {
        UnisisFocusModeInput.SceneFocusEntered -= OnSceneFocusEntered;
        UnisisFocusModeInput.GodViewEntered -= OnGodViewEntered;
        UnisisMapViewController.SettingsApplied -= RebuildButtons;
        if (s_instance == this)
            s_instance = null;
    }

    void Start()
    {
        RebuildButtons();
        RefreshVisibility();
    }

    void OnSceneFocusEntered()
    {
        RefreshVisibility();
    }

    void OnGodViewEntered()
    {
        RefreshVisibility();
    }

    void EnsureCanvas()
    {
        _canvas = gameObject.AddComponent<Canvas>();
        _canvas.renderMode = RenderMode.ScreenSpaceOverlay;
        _canvas.sortingOrder = 58;
        var scaler = gameObject.AddComponent<CanvasScaler>();
        scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
        scaler.referenceResolution = new Vector2(1920f, 1080f);
        scaler.matchWidthOrHeight = 0.5f;
        gameObject.AddComponent<GraphicRaycaster>();

        var rootGo = new GameObject("BarRoot", typeof(RectTransform));
        rootGo.transform.SetParent(transform, false);
        _barRoot = rootGo.GetComponent<RectTransform>();
        _barRoot.anchorMin = new Vector2(0.5f, 0f);
        _barRoot.anchorMax = new Vector2(0.5f, 0f);
        _barRoot.pivot = new Vector2(0.5f, 0f);
        _barRoot.anchoredPosition = new Vector2(0f, BottomPadding);

        _layout = rootGo.AddComponent<HorizontalLayoutGroup>();
        _layout.childAlignment = TextAnchor.MiddleCenter;
        _layout.spacing = ButtonSpacing;
        _layout.childControlWidth = true;
        _layout.childControlHeight = true;
        _layout.childForceExpandWidth = true;
        _layout.childForceExpandHeight = false;
        _layout.padding = new RectOffset(0, 0, 0, 0);

        var fitter = rootGo.AddComponent<ContentSizeFitter>();
        fitter.horizontalFit = ContentSizeFitter.FitMode.PreferredSize;
        fitter.verticalFit = ContentSizeFitter.FitMode.PreferredSize;
    }

    static void EnsureEventSystem()
    {
        if (FindObjectOfType<EventSystem>(true) != null)
            return;
        var esGo = new GameObject("EventSystem");
        esGo.AddComponent<EventSystem>();
        esGo.AddComponent<StandaloneInputModule>();
    }

    void RebuildButtons()
    {
        ClearButtons();
        if (!IsEligible())
        {
            RefreshVisibility();
            return;
        }

        UnisisMapViewController map = UnisisMapViewController.Instance;
        if (map == null)
        {
            RefreshVisibility();
            return;
        }

        map.CollectNavigableRegions(_regions);
        if (_regions.Count == 0 && !map.HasGlobalPanorama)
        {
            RefreshVisibility();
            return;
        }

        if (_font == null)
            _font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");

        if (map.HasGlobalPanorama)
            _buttons.Add(CreateRegionButton("大全景", 0));

        for (int i = 0; i < _regions.Count; i++)
        {
            UnisisMapViewPose region = _regions[i];
            string label = string.IsNullOrWhiteSpace(region.label)
                ? $"Region {region.key}"
                : region.label.Trim();
            int regionKey = region.key;
            _buttons.Add(CreateRegionButton(label, regionKey));
        }

        RefreshVisibility();
    }

    Button CreateRegionButton(string label, int regionKey)
    {
        var buttonGo = new GameObject($"Region_{regionKey}", typeof(RectTransform));
        buttonGo.transform.SetParent(_barRoot, false);

        var layoutElement = buttonGo.AddComponent<LayoutElement>();
        layoutElement.minWidth = ButtonMinWidth;
        layoutElement.preferredWidth = ButtonMinWidth;
        layoutElement.flexibleWidth = 1f;
        layoutElement.minHeight = ButtonHeight;
        layoutElement.preferredHeight = ButtonHeight;

        var fillImage = buttonGo.AddComponent<Image>();
        fillImage.sprite = UnisisUiRoundedSprite.GetFillSprite();
        fillImage.type = Image.Type.Sliced;
        fillImage.color = Color.white;
        fillImage.raycastTarget = true;

        var borderGo = new GameObject("Border", typeof(RectTransform));
        borderGo.transform.SetParent(buttonGo.transform, false);
        var borderRect = borderGo.GetComponent<RectTransform>();
        borderRect.anchorMin = Vector2.zero;
        borderRect.anchorMax = Vector2.one;
        borderRect.offsetMin = Vector2.zero;
        borderRect.offsetMax = Vector2.zero;
        var borderImage = borderGo.AddComponent<Image>();
        borderImage.sprite = UnisisUiRoundedSprite.GetBorderSprite();
        borderImage.type = Image.Type.Sliced;
        borderImage.color = Color.white;
        borderImage.raycastTarget = false;

        var textGo = new GameObject("Label", typeof(RectTransform));
        textGo.transform.SetParent(buttonGo.transform, false);
        var textRect = textGo.GetComponent<RectTransform>();
        textRect.anchorMin = Vector2.zero;
        textRect.anchorMax = Vector2.one;
        textRect.offsetMin = new Vector2(12f, 4f);
        textRect.offsetMax = new Vector2(-12f, -4f);
        var text = textGo.AddComponent<Text>();
        text.font = _font;
        text.fontSize = FontSize;
        text.color = Color.white;
        text.alignment = TextAnchor.MiddleCenter;
        text.horizontalOverflow = HorizontalWrapMode.Wrap;
        text.verticalOverflow = VerticalWrapMode.Truncate;
        text.raycastTarget = false;
        text.text = label;

        var button = buttonGo.AddComponent<Button>();
        var colors = button.colors;
        colors.normalColor = Color.white;
        colors.highlightedColor = new Color(0.92f, 0.92f, 0.92f, 1f);
        colors.pressedColor = new Color(0.78f, 0.78f, 0.78f, 1f);
        colors.selectedColor = colors.highlightedColor;
        colors.disabledColor = new Color(1f, 1f, 1f, 0.45f);
        button.colors = colors;
        button.targetGraphic = fillImage;
        button.onClick.AddListener(() => OnRegionClicked(regionKey));
        return button;
    }

    void OnRegionClicked(int regionKey)
    {
        UnisisMapViewController map = UnisisMapViewController.Instance;
        if (map == null)
            return;
        map.RequestRegionView(regionKey, forceFly: true);
    }

    void ClearButtons()
    {
        for (int i = 0; i < _buttons.Count; i++)
        {
            if (_buttons[i] != null)
                Destroy(_buttons[i].gameObject);
        }
        _buttons.Clear();
        _regions.Clear();
    }

    static bool IsEligible()
    {
        UnisisConnectionManager mgr = UnisisConnectionManager.Instance;
        if (mgr == null || mgr.autoLayoutViewports || !mgr.useFullScreenViewport)
            return false;
        UnisisMapViewController map = UnisisMapViewController.Instance;
        return map != null && (map.HasNavigableRegions || map.HasGlobalPanorama);
    }

    void RefreshVisibility()
    {
        bool show = IsEligible() && UnisisFocusModeInput.IsGodView && _buttons.Count > 0;
        if (_canvas != null)
            _canvas.enabled = show;
        if (_barRoot != null)
            _barRoot.gameObject.SetActive(show);
    }
}
