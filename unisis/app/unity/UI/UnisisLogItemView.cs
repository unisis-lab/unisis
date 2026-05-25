using UnityEngine;
using UnityEngine.UI;

/// <summary>
/// One row in the log ScrollView. Attach to the LogItem prefab root.
/// Child objects should be named "Time" and "Text" (or assign in Inspector).
/// </summary>
[DisallowMultipleComponent]
public sealed class UnisisLogItemView : MonoBehaviour
{
    [SerializeField] Text timeLabel;
    [SerializeField] Text messageLabel;

    public void SetContent(string time, string message, Color color)
    {
        if (timeLabel != null)
        {
            timeLabel.text = time ?? string.Empty;
            timeLabel.color = color;
        }
        if (messageLabel != null)
        {
            messageLabel.text = message ?? string.Empty;
            messageLabel.color = color;
        }
    }

    void Reset()
    {
        AutoBindChildTexts();
    }

    void Awake()
    {
        if (timeLabel == null || messageLabel == null)
            AutoBindChildTexts();
    }

    void AutoBindChildTexts()
    {
        if (timeLabel == null)
        {
            Transform t = transform.Find("Time");
            if (t != null)
                timeLabel = t.GetComponent<Text>();
        }
        if (messageLabel == null)
        {
            Transform t = transform.Find("Text");
            if (t != null)
                messageLabel = t.GetComponent<Text>();
        }
    }
}
