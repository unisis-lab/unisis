using System;
using System.Collections;
using UnityEngine;

/// <summary>
/// Animate a UI panel between its startup layout (scene focus) and a configured god-view layout (ESC).
/// Attach to each UI root that should move. Rest pose is captured automatically on Start.
/// Optional god-view-only title mode: global = visible at startup layout; scene focus = fly +Y and hide.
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

    [Header("God-view-only title (optional)")]
    [Tooltip("Top banner: visible in global view at the startup layout; on scene focus flies up on screen and hides.")]
    public bool godViewOnlyTitle;

    [Tooltip("Extra anchoredPosition.y when hiding (Unity UI +Y = screen up).")]
    public float sceneFocusHideOffsetY = 230f;

    [Header("Motion")]
    [Min(0.05f)]
    public float transitionSeconds = 0.85f;

    Vector2 _restAnchoredPosition;
    float _restAnchoredPositionZ;
    bool _restCaptured;
    Coroutine _motion;
    CanvasGroup _titleCanvasGroup;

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
        if (godViewOnlyTitle)
        {
            Vector2 hidePos = _restAnchoredPosition + new Vector2(0f, sceneFocusHideOffsetY);
            AnimateTo(hidePos, _restAnchoredPositionZ, () => SetGodViewTitleVisible(false));
            return;
        }

        AnimateTo(_restAnchoredPosition, _restAnchoredPositionZ);
    }

    void OnGodViewEntered()
    {
        if (godViewOnlyTitle)
        {
            SetGodViewTitleVisible(true);
            AnimateTo(_restAnchoredPosition, _restAnchoredPositionZ);
            return;
        }

        AnimateTo(godViewAnchoredPosition, godViewAnchoredPositionZ);
    }

    void SetGodViewTitleVisible(bool visible)
    {
        if (!godViewOnlyTitle || target == null)
            return;

        CanvasGroup group = GetOrAddTitleCanvasGroup();
        group.alpha = visible ? 1f : 0f;
        group.interactable = visible;
        group.blocksRaycasts = visible;
    }

    CanvasGroup GetOrAddTitleCanvasGroup()
    {
        if (_titleCanvasGroup == null && target != null)
        {
            _titleCanvasGroup = target.GetComponent<CanvasGroup>();
            if (_titleCanvasGroup == null)
                _titleCanvasGroup = target.gameObject.AddComponent<CanvasGroup>();
        }

        return _titleCanvasGroup;
    }

    void ApplyLayoutForCurrentMode(bool immediate)
    {
        if (godViewOnlyTitle)
        {
            if (UnisisFocusModeInput.IsGodView)
            {
                SetGodViewTitleVisible(true);
                if (immediate)
                    ApplyPoseImmediate(_restAnchoredPosition, _restAnchoredPositionZ);
                else
                    AnimateTo(_restAnchoredPosition, _restAnchoredPositionZ);
            }
            else
            {
                Vector2 hidePos = _restAnchoredPosition + new Vector2(0f, sceneFocusHideOffsetY);
                if (immediate)
                    ApplyPoseImmediate(hidePos, _restAnchoredPositionZ);
                else
                    AnimateTo(hidePos, _restAnchoredPositionZ, () => SetGodViewTitleVisible(false));
                if (immediate)
                    SetGodViewTitleVisible(false);
            }

            return;
        }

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

    void AnimateTo(Vector2 endAnchored, float endZ, Action onComplete = null)
    {
        if (target == null)
            return;

        if (_motion != null)
            StopCoroutine(_motion);
        _motion = StartCoroutine(AnimateRoutine(endAnchored, endZ, onComplete));
    }

    IEnumerator AnimateRoutine(Vector2 endAnchored, float endZ, Action onComplete)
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
        onComplete?.Invoke();
    }
}
