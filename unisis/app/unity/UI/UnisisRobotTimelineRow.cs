using System.Globalization;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.UI;

/// <summary>
/// One timeline row: checkbox + dimension label + live value + waveform plot area.
/// </summary>
public sealed class UnisisRobotTimelineRow : MonoBehaviour
{
    [SerializeField] UnisisRobotTimelineUi.TimelineCheckboxGraphic visibilityCheckbox;
    [SerializeField] Text label;
    [SerializeField] Text valueText;
    [SerializeField] GameObject plotRoot;
    [SerializeField] UnisisRobotTimelineWaveform waveform;

    public Text Label => label;
    public Text ValueText => valueText;
    public UnisisRobotTimelineWaveform Waveform => waveform;

    public void Bind(UnisisRobotTimelineUi.TimelineCheckboxGraphic checkbox, Text labelText, Text valueLabel, GameObject plot, UnisisRobotTimelineWaveform waveformGraphic)
    {
        visibilityCheckbox = checkbox;
        label = labelText;
        valueText = valueLabel;
        plotRoot = plot;
        waveform = waveformGraphic;

        if (visibilityCheckbox != null)
        {
            visibilityCheckbox.CheckedChanged -= OnVisibilityChanged;
            visibilityCheckbox.IsChecked = true;
            visibilityCheckbox.CheckedChanged += OnVisibilityChanged;
        }
        SetPlotVisible(true);
    }

    public void Configure(string dimensionName, Color waveColor, float historySeconds, int labelFontSize, int valueFontSize)
    {
        if (label != null)
        {
            label.text = dimensionName ?? string.Empty;
            label.color = Color.white;
            label.alignment = TextAnchor.MiddleLeft;
            label.fontSize = labelFontSize;
        }
        if (valueText != null)
        {
            valueText.text = "--";
            valueText.color = Color.white;
            valueText.alignment = TextAnchor.MiddleRight;
            valueText.fontSize = valueFontSize;
        }
        if (waveform != null)
        {
            waveform.HistorySeconds = historySeconds;
            waveform.SetWaveColor(waveColor);
            waveform.ClearSamples();
        }
    }

    public void AppendSample(float time, float value)
    {
        if (valueText != null)
            valueText.text = value.ToString("F2", CultureInfo.InvariantCulture);

        if (visibilityCheckbox != null && !visibilityCheckbox.IsChecked)
            return;

        if (waveform != null)
            waveform.AppendSample(time, value);
    }

    public void RefreshScroll(float now)
    {
        if (waveform != null)
            waveform.RefreshScroll(now);
    }

    public void SetLabelWidth(float width)
    {
        if (label == null)
            return;
        var labelLe = label.GetComponent<LayoutElement>();
        if (labelLe != null)
        {
            labelLe.minWidth = width;
            labelLe.preferredWidth = width;
        }
    }

    public void SetValueColumnWidth(float width)
    {
        if (valueText == null)
            return;
        var valueLe = valueText.GetComponent<LayoutElement>();
        if (valueLe != null)
        {
            valueLe.minWidth = width;
            valueLe.preferredWidth = width;
        }
    }

    public void SetCheckboxSize(float size)
    {
        if (visibilityCheckbox == null)
            return;
        size = Mathf.Max(16f, size);
        var le = visibilityCheckbox.GetComponent<LayoutElement>();
        if (le != null)
        {
            le.minWidth = size;
            le.preferredWidth = size;
            le.minHeight = size;
            le.preferredHeight = size;
        }
    }

    public void SetRowHeight(float height, float checkboxGap, float plotGap)
    {
        height = Mathf.Max(8f, height);
        var rowLe = GetComponent<LayoutElement>();
        if (rowLe != null)
        {
            rowLe.minHeight = height;
            rowLe.preferredHeight = height;
        }

        SyncChildSpacerHeight("Spacer_CheckboxGap", height, checkboxGap);
        SyncChildSpacerHeight("Spacer_PlotGap", height, plotGap);
        SyncChildDividerHeight("PlotDivider", height);

        if (plotRoot != null)
        {
            var plotLe = plotRoot.GetComponent<LayoutElement>();
            if (plotLe != null)
            {
                plotLe.minHeight = Mathf.Max(4f, height - 2f);
                plotLe.preferredHeight = Mathf.Max(4f, height - 2f);
            }
        }
    }

    void SyncChildSpacerHeight(string childName, float height, float width)
    {
        Transform t = transform.Find(childName);
        if (t == null)
            return;
        var le = t.GetComponent<LayoutElement>();
        if (le == null)
            return;
        le.minWidth = width;
        le.preferredWidth = width;
        le.minHeight = height;
        le.preferredHeight = height;
    }

    void SyncChildDividerHeight(string childName, float height)
    {
        Transform t = transform.Find(childName);
        if (t == null)
            return;
        var le = t.GetComponent<LayoutElement>();
        if (le != null)
        {
            le.minHeight = height;
            le.preferredHeight = height;
        }
        var divider = t.GetComponent<UnisisRobotTimelineUi.TimelineVerticalDividerGraphic>();
        if (divider != null)
            divider.SetAllDirty();
    }

    void OnVisibilityChanged(bool visible)
    {
        SetPlotVisible(visible);
    }

    void SetPlotVisible(bool visible)
    {
        if (plotRoot != null)
            plotRoot.SetActive(visible);
    }
}
