using System;
using System.Net.Sockets;
using System.Text;
using UnityEngine;
using UnityEngine.UI;

/// <summary>
/// Entity Creator UI - Display buttons in bottom-left corner for creating new entities
/// </summary>
public class EntityCreator : MonoBehaviour
{
    [Header("Connection Settings")]
    public Sync genesisSync;  // Reference to Sync for connection

    [Header("UI Settings")]
    public Canvas canvas;  // UI Canvas (auto-created if null)
    public Vector2 buttonSize = new Vector2(100, 40);  // Button size
    public Vector2 buttonSpacing = new Vector2(10, 10);  // Button spacing
    public Vector2 startPosition = new Vector2(20, 20);  // Start position (bottom-left corner)

    [Header("Entity Settings")]
    public float defaultSize = 0.5f;  // Default entity size
    public Vector3 defaultPosition = new Vector3(0, 2, 0);  // Default spawn position (Unity coordinate system)

    [Header("Debug")]
    public bool showDebugLog = true;

    private GameObject buttonPanel;

    void Start()
    {
        // If Sync is not specified, try to find it
        if (genesisSync == null)
        {
            genesisSync = FindObjectOfType<Sync>();
        }

        // Create UI
        CreateUI();
    }

    void CreateUI()
    {
        // Create Canvas if not specified
        if (canvas == null)
        {
            GameObject canvasObj = new GameObject("EntityCreatorCanvas");
            canvas = canvasObj.AddComponent<Canvas>();
            canvas.renderMode = RenderMode.ScreenSpaceOverlay;
            canvasObj.AddComponent<CanvasScaler>();
            canvasObj.AddComponent<GraphicRaycaster>();
        }

        // Create button panel
        buttonPanel = new GameObject("EntityCreatorPanel");
        buttonPanel.transform.SetParent(canvas.transform, false);
        RectTransform panelRect = buttonPanel.AddComponent<RectTransform>();
        panelRect.anchorMin = new Vector2(0, 0);
        panelRect.anchorMax = new Vector2(0, 0);
        panelRect.pivot = new Vector2(0, 0);
        panelRect.anchoredPosition = startPosition;

        // Create buttons
        CreateButton("Box", "Cube", 0, () => CreateEntity("box"));
        CreateButton("Sphere", "Sphere", 1, () => CreateEntity("sphere"));
        CreateButton("Cylinder", "Cylinder", 2, () => CreateEntity("cylinder"));
    }

    void CreateButton(string name, string text, int index, UnityEngine.Events.UnityAction onClick)
    {
        // Create button GameObject
        GameObject buttonObj = new GameObject(name + "Button");
        buttonObj.transform.SetParent(buttonPanel.transform, false);

        // Setup RectTransform
        RectTransform rect = buttonObj.AddComponent<RectTransform>();
        rect.sizeDelta = buttonSize;
        rect.anchoredPosition = new Vector2(
            startPosition.x + index * (buttonSize.x + buttonSpacing.x),
            startPosition.y
        );

        // Add Image component (background)
        Image image = buttonObj.AddComponent<Image>();
        image.color = new Color(0.2f, 0.2f, 0.2f, 0.8f);

        // Add Button component
        Button button = buttonObj.AddComponent<Button>();
        button.onClick.AddListener(onClick);

        // Create text
        GameObject textObj = new GameObject("Text");
        textObj.transform.SetParent(buttonObj.transform, false);
        RectTransform textRect = textObj.AddComponent<RectTransform>();
        textRect.anchorMin = Vector2.zero;
        textRect.anchorMax = Vector2.one;
        textRect.sizeDelta = Vector2.zero;
        textRect.anchoredPosition = Vector2.zero;

        Text textComponent = textObj.AddComponent<Text>();
        textComponent.text = text;  // Use the passed text parameter
        textComponent.font = Resources.GetBuiltinResource<Font>("Arial.ttf");
        textComponent.fontSize = 14;
        textComponent.color = Color.white;
        textComponent.alignment = TextAnchor.MiddleCenter;
    }

    void CreateEntity(string shapeType)
    {
        if (genesisSync == null || !genesisSync.IsConnected())
        {
            if (showDebugLog)
            {
                Debug.LogWarning("[EntityCreator] Sync not connected, cannot create entity");
            }
            return;
        }

        NetworkStream stream = genesisSync.GetStream();
        if (stream == null)
        {
            if (showDebugLog)
            {
                Debug.LogWarning("[EntityCreator] Cannot get network stream");
            }
            return;
        }

        try
        {
            float[] genesisPosition = new float[]
            {
                defaultPosition.x, 
                -defaultPosition.z, 
                defaultPosition.y
            };

            // Build create entity command
            CreateEntityCommand cmd = new CreateEntityCommand
            {
                shape_type = shapeType,
                position = genesisPosition,
                size = defaultSize
            };

            // Serialize to JSON
            string json = JsonUtility.ToJson(cmd);
            byte[] data = Encoding.UTF8.GetBytes(json + "\n");

            // Send data
            stream.Write(data, 0, data.Length);
            stream.Flush();

            if (showDebugLog)
            {
                Debug.Log($"[EntityCreator] Entity creation command sent: {json}");
            }
        }
        catch (Exception e)
        {
            Debug.LogError($"[EntityCreator] Failed to send entity creation command: {e.Message}");
        }
    }

    // Create entity command data structure
    [System.Serializable]
    public class CreateEntityCommand
    {
        public string shape_type;
        public float[] position;
        public float size;
    }
}
