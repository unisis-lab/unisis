using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.UI;

/// <summary>
/// Temporary coordinate probe overlay for debugging Electron vs Unity click mapping.
/// Draws 5 fixed 50x50 markers (4 corners + center) in screen space.
/// </summary>
public class CoordinateProbeOverlay : MonoBehaviour
{
    [Header("Probe Settings")]
    public bool enableProbe = true;
    public float boxSize = 50f;
    public int canvasSortingOrder = 1000;
    public bool showDebugLog = true;

    private Canvas probeCanvas;
    private RectTransform canvasRect;

    private Rect bottomLeftRect;
    private Rect bottomRightRect;
    private Rect topLeftRect;
    private Rect topRightRect;
    private Rect centerRect;

    private enum ProbeHit
    {
        None,
        BottomLeft,
        BottomRight,
        TopLeft,
        TopRight,
        Center
    }

    private void Start()
    {
        if (!enableProbe)
        {
            return;
        }

        BuildCanvas();
        RebuildRects();

        ElectronEventManager.OnLeftMouseDown += HandleElectronLeftMouseDown;
    }

    private void OnDestroy()
    {
        ElectronEventManager.OnLeftMouseDown -= HandleElectronLeftMouseDown;
    }

    private void Update()
    {
        if (!enableProbe)
        {
            return;
        }

        if (ScreenSizeChanged())
        {
            RebuildRects();
            RepositionUI();
        }

        if (Mouse.current != null && Mouse.current.leftButton.wasPressedThisFrame)
        {
            Vector2 unityPos = Mouse.current.position.ReadValue();
            ProbeHit hit = GetProbeHit(unityPos);
            if (showDebugLog)
            {
                Debug.Log($"[CoordinateProbe][Unity] click=({unityPos.x:F2},{unityPos.y:F2}) hit={hit} Screen={Screen.width}x{Screen.height}");
            }
        }
    }

    private int cachedScreenWidth = -1;
    private int cachedScreenHeight = -1;

    private bool ScreenSizeChanged()
    {
        return cachedScreenWidth != Screen.width || cachedScreenHeight != Screen.height;
    }

    private void RebuildRects()
    {
        cachedScreenWidth = Screen.width;
        cachedScreenHeight = Screen.height;

        float half = boxSize * 0.5f;

        bottomLeftRect = RectFromCenter(new Vector2(half, half));
        bottomRightRect = RectFromCenter(new Vector2(Screen.width - half, half));
        topLeftRect = RectFromCenter(new Vector2(half, Screen.height - half));
        topRightRect = RectFromCenter(new Vector2(Screen.width - half, Screen.height - half));
        centerRect = RectFromCenter(new Vector2(Screen.width * 0.5f, Screen.height * 0.5f));
    }

    private Rect RectFromCenter(Vector2 center)
    {
        return new Rect(center.x - boxSize * 0.5f, center.y - boxSize * 0.5f, boxSize, boxSize);
    }

    private ProbeHit GetProbeHit(Vector2 pos)
    {
        if (bottomLeftRect.Contains(pos)) return ProbeHit.BottomLeft;
        if (bottomRightRect.Contains(pos)) return ProbeHit.BottomRight;
        if (topLeftRect.Contains(pos)) return ProbeHit.TopLeft;
        if (topRightRect.Contains(pos)) return ProbeHit.TopRight;
        if (centerRect.Contains(pos)) return ProbeHit.Center;
        return ProbeHit.None;
    }

    private void HandleElectronLeftMouseDown(Vector2 unityPos)
    {
        if (!enableProbe)
        {
            return;
        }

        ProbeHit hit = GetProbeHit(unityPos);
        if (showDebugLog)
        {
            Camera mainCamera = Camera.main;
            Rect camRect = mainCamera != null ? mainCamera.pixelRect : new Rect();
            Debug.Log($"[CoordinateProbe][Electron] click=({unityPos.x:F2},{unityPos.y:F2}) hit={hit} Screen={Screen.width}x{Screen.height} CameraPixelRect={camRect}");
        }
    }

    private void BuildCanvas()
    {
        GameObject canvasGo = new GameObject("CoordinateProbeCanvas");
        canvasGo.transform.SetParent(transform, false);

        probeCanvas = canvasGo.AddComponent<Canvas>();
        probeCanvas.renderMode = RenderMode.ScreenSpaceOverlay;
        probeCanvas.sortingOrder = canvasSortingOrder;

        canvasGo.AddComponent<CanvasScaler>();
        canvasGo.AddComponent<GraphicRaycaster>();

        canvasRect = probeCanvas.GetComponent<RectTransform>();

        CreateProbeBox(canvasGo.transform, "BL", new Color(1f, 0f, 0f, 0.35f));
        CreateProbeBox(canvasGo.transform, "BR", new Color(0f, 1f, 0f, 0.35f));
        CreateProbeBox(canvasGo.transform, "TL", new Color(0f, 0f, 1f, 0.35f));
        CreateProbeBox(canvasGo.transform, "TR", new Color(1f, 1f, 0f, 0.35f));
        CreateProbeBox(canvasGo.transform, "C", new Color(1f, 0f, 1f, 0.35f));

        RepositionUI();
    }

    private RectTransform blUI;
    private RectTransform brUI;
    private RectTransform tlUI;
    private RectTransform trUI;
    private RectTransform cUI;
    private int createIndex = 0;

    private void CreateProbeBox(Transform parent, string labelText, Color color)
    {
        GameObject box = new GameObject($"Probe_{labelText}");
        box.transform.SetParent(parent, false);

        RectTransform rt = box.AddComponent<RectTransform>();
        rt.sizeDelta = new Vector2(boxSize, boxSize);

        Image image = box.AddComponent<Image>();
        image.color = color;
        image.raycastTarget = false;

        GameObject textGo = new GameObject("Label");
        textGo.transform.SetParent(box.transform, false);
        RectTransform textRt = textGo.AddComponent<RectTransform>();
        textRt.anchorMin = Vector2.zero;
        textRt.anchorMax = Vector2.one;
        textRt.offsetMin = Vector2.zero;
        textRt.offsetMax = Vector2.zero;

        Text text = textGo.AddComponent<Text>();
        text.text = labelText;
        text.alignment = TextAnchor.MiddleCenter;
        text.color = Color.white;
        text.fontSize = 18;
        text.raycastTarget = false;
        text.font = Resources.GetBuiltinResource<Font>("Arial.ttf");

        if (createIndex == 0) blUI = rt;
        if (createIndex == 1) brUI = rt;
        if (createIndex == 2) tlUI = rt;
        if (createIndex == 3) trUI = rt;
        if (createIndex == 4) cUI = rt;
        createIndex++;
    }

    private void RepositionUI()
    {
        if (blUI == null || brUI == null || tlUI == null || trUI == null || cUI == null)
        {
            return;
        }

        SetUIRectCenter(blUI, bottomLeftRect.center);
        SetUIRectCenter(brUI, bottomRightRect.center);
        SetUIRectCenter(tlUI, topLeftRect.center);
        SetUIRectCenter(trUI, topRightRect.center);
        SetUIRectCenter(cUI, centerRect.center);
    }

    private void SetUIRectCenter(RectTransform rt, Vector2 screenCenter)
    {
        // Screen space (bottom-left origin) -> RectTransform anchored center offset.
        float x = screenCenter.x - Screen.width * 0.5f;
        float y = screenCenter.y - Screen.height * 0.5f;
        rt.anchorMin = new Vector2(0.5f, 0.5f);
        rt.anchorMax = new Vector2(0.5f, 0.5f);
        rt.pivot = new Vector2(0.5f, 0.5f);
        rt.anchoredPosition = new Vector2(x, y);
    }
}
