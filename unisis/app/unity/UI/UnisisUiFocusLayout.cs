using System.Collections;
using UnityEngine;

/// <summary>
/// Animate a UI panel between its startup layout (scene focus) and a configured god-view layout (ESC).
/// Attach to each UI root that should move. Rest pose is captured automatically on Start.
/// </summary>
[DisallowMultipleComponent]
public sealed class UnisisUiFocusLayout : MonoBehaviour
{
    [Header("Target")]
    [Tooltip("Leave empty to use this object's RectTransform.")]
    public RectTransform target;

    [Header("God View Layout (ESC)")]
    [Tooltip("anchoredPosition while god view / ESC is active.")]
    public Vector2 godViewAnchoredPosition;

    [Tooltip("Optional anchoredPosition3D Z; only applied when Animate Z is enabled.")]
    public float godViewAnchoredPositionZ;

    [Tooltip("Also animate RectTransform anchoredPosition3D.z.")]
    public bool animateAnchoredPositionZ;

    [Header("Motion")]
    [Min(0.05f)]
    public float transitionSeconds = 0.85f;

    Vector2 _restAnchoredPosition;
    float _restAnchoredPositionZ;
    bool _restCaptured;
    Coroutine _motion;

    void Awake()
    {
        if (target == null)
            target = transform as RectTransform;
    }

    void Start()
    {
        CaptureRestPose();
        _restCaptured = true;
        ApplyLayoutForCurrentMode(immediate: true);
    }

    void OnEnable()
    {
        UnisisFocusModeInput.SceneFocusEntered += OnSceneFocusEntered;
        UnisisFocusModeInput.GodViewEntered += OnGodViewEntered;

        if (_restCaptured)
            ApplyLayoutForCurrentMode(immediate: true);
    }

    void OnDisable()
    {
        UnisisFocusModeInput.SceneFocusEntered -= OnSceneFocusEntered;
        UnisisFocusModeInput.GodViewEntered -= OnGodViewEntered;
    }

    /// <summary>Re-read current RectTransform as the scene-focus rest pose.</summary>
    public void CaptureRestPose()
    {
        if (target == null)
            return;

        Canvas.ForceUpdateCanvases();
        _restAnchoredPosition = target.anchoredPosition;
        _restAnchoredPositionZ = target.anchoredPosition3D.z;
    }

    void OnSceneFocusEntered()
    {
        AnimateTo(_restAnchoredPosition, _restAnchoredPositionZ);
    }

    void OnGodViewEntered()
    {
        AnimateTo(godViewAnchoredPosition, godViewAnchoredPositionZ);
    }

    void ApplyLayoutForCurrentMode(bool immediate)
    {
        if (UnisisFocusModeInput.IsGodView)
        {
            if (immediate)
                ApplyPoseImmediate(godViewAnchoredPosition, godViewAnchoredPositionZ);
            else
                AnimateTo(godViewAnchoredPosition, godViewAnchoredPositionZ);
        }
        else
        {
            if (immediate)
                ApplyPoseImmediate(_restAnchoredPosition, _restAnchoredPositionZ);
            else
                AnimateTo(_restAnchoredPosition, _restAnchoredPositionZ);
        }
    }

    void ApplyPoseImmediate(Vector2 anchoredPos, float z)
    {
        if (target == null)
            return;
        target.anchoredPosition = anchoredPos;
        if (animateAnchoredPositionZ)
        {
            Vector3 p = target.anchoredPosition3D;
            p.z = z;
            target.anchoredPosition3D = p;
        }
    }

    void AnimateTo(Vector2 endAnchored, float endZ)
    {
        if (target == null)
            return;

        if (_motion != null)
            StopCoroutine(_motion);
        _motion = StartCoroutine(AnimateRoutine(endAnchored, endZ));
    }

    IEnumerator AnimateRoutine(Vector2 endAnchored, float endZ)
    {
        Vector2 startAnchored = target.anchoredPosition;
        float startZ = target.anchoredPosition3D.z;
        float duration = Mathf.Max(0.05f, transitionSeconds);
        float elapsed = 0f;

        while (elapsed < duration)
        {
            elapsed += Time.unscaledDeltaTime;
            float t = Mathf.SmoothStep(0f, 1f, Mathf.Clamp01(elapsed / duration));
            target.anchoredPosition = Vector2.Lerp(startAnchored, endAnchored, t);
            if (animateAnchoredPositionZ)
            {
                Vector3 p = target.anchoredPosition3D;
                p.z = Mathf.Lerp(startZ, endZ, t);
                target.anchoredPosition3D = p;
            }
            yield return null;
        }

        ApplyPoseImmediate(endAnchored, endZ);
        _motion = null;
    }
}
