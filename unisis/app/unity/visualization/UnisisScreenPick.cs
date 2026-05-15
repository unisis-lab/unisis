using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.UI;

/// <summary>
/// Screen picking helpers for multi-camera layouts (tiled / PiP fullscreen via Camera.rect).
/// Chooses the camera whose <see cref="Camera.pixelRect"/> contains the click, not <see cref="Camera.main"/>.
/// </summary>
public static class UnisisScreenPick
{
    private static float s_lastColliderScanTime = -999f;
    private const float ColliderScanIntervalSeconds = 0.25f;

    /// <summary>
    /// Sync can create meshes after UI scripts start, so picking cannot rely on colliders existing at Start().
    /// This adds MeshCollider to newly created MeshFilter objects, throttled for drag/hover usage.
    /// </summary>
    public static int EnsureMeshCollidersForPicking(bool force = false)
    {
        if (!force && Time.realtimeSinceStartup - s_lastColliderScanTime < ColliderScanIntervalSeconds)
            return 0;

        s_lastColliderScanTime = Time.realtimeSinceStartup;
        int added = 0;
        MeshFilter[] meshFilters = Object.FindObjectsOfType<MeshFilter>();
        for (int i = 0; i < meshFilters.Length; i++)
        {
            MeshFilter mf = meshFilters[i];
            if (mf == null || mf.sharedMesh == null) continue;
            if (mf.GetComponentInParent<Canvas>() != null) continue;

            MeshCollider mc = mf.GetComponent<MeshCollider>();
            if (mc != null && mc.sharedMesh != null) continue;

            try
            {
                if (mc == null) mc = mf.gameObject.AddComponent<MeshCollider>();
                mc.sharedMesh = mf.sharedMesh;
                added++;
            }
            catch
            {
                // Some generated meshes may not accept a collider; skip them.
            }
        }
        return added;
    }

    /// <summary>
    /// If the mouse is over a RawImage backed by a RenderTexture, map screen point into RawImage UV
    /// and shoot through the camera that owns that RenderTexture. This is the critical path for
    /// PiP/fullscreen sub-views implemented as UI RenderTexture previews.
    /// </summary>
    public static bool TryRenderTextureRawImageRay(Vector2 screenPixel, out Ray ray, out Camera camera, out RawImage rawImage)
    {
        ray = default;
        camera = null;
        rawImage = null;

        EventSystem eventSystem = EventSystem.current;
        if (eventSystem == null) return false;

        PointerEventData pointerData = new PointerEventData(eventSystem);
        pointerData.position = screenPixel;

        GraphicRaycaster[] raycasters = Object.FindObjectsOfType<GraphicRaycaster>();
        for (int i = 0; i < raycasters.Length; i++)
        {
            GraphicRaycaster gr = raycasters[i];
            if (gr == null || !gr.isActiveAndEnabled) continue;

            var results = new System.Collections.Generic.List<RaycastResult>();
            gr.Raycast(pointerData, results);
            for (int j = 0; j < results.Count; j++)
            {
                RawImage ri = results[j].gameObject != null
                    ? results[j].gameObject.GetComponentInParent<RawImage>()
                    : null;
                if (ri == null || ri.texture == null) continue;

                RenderTexture rt = ri.texture as RenderTexture;
                if (rt == null) continue;

                Camera owner = FindCameraForRenderTexture(rt);
                if (owner == null) continue;

                RectTransform rawRt = ri.rectTransform;
                Camera eventCamera = gr.eventCamera;
                if (!RectTransformUtility.ScreenPointToLocalPointInRectangle(rawRt, screenPixel, eventCamera, out Vector2 local))
                    continue;

                Rect rect = rawRt.rect;
                if (rect.width <= 0f || rect.height <= 0f || !rect.Contains(local))
                    continue;

                Vector2 uv = new Vector2(
                    Mathf.InverseLerp(rect.xMin, rect.xMax, local.x),
                    Mathf.InverseLerp(rect.yMin, rect.yMax, local.y)
                );

                uv.x = Mathf.Clamp01(uv.x);
                uv.y = Mathf.Clamp01(uv.y);

                ray = owner.ViewportPointToRay(uv);
                camera = owner;
                rawImage = ri;
                return true;
            }
        }

        return false;
    }

    private static Camera FindCameraForRenderTexture(RenderTexture rt)
    {
        Camera best = null;
        float bestDepth = float.NegativeInfinity;
        Camera[] cams = Camera.allCameras;
        for (int i = 0; i < cams.Length; i++)
        {
            Camera c = cams[i];
            if (c == null || !c.enabled || c.targetTexture != rt) continue;
            if (c.depth > bestDepth)
            {
                bestDepth = c.depth;
                best = c;
            }
        }
        return best;
    }

    /// <summary>
    /// Prefer cameras that render directly to the display (no RenderTexture), then highest depth.
    /// Falls back to cameras with <see cref="Camera.targetTexture"/> if none match.
    /// </summary>
    public static Camera GetCameraForScreenPoint(Vector2 screenPixel)
    {
        Camera bestDirect = null;
        float bestDirectDepth = float.NegativeInfinity;
        Camera bestRt = null;
        float bestRtDepth = float.NegativeInfinity;

        var cams = Camera.allCameras;
        for (int i = 0; i < cams.Length; i++)
        {
            Camera c = cams[i];
            if (c == null || !c.enabled) continue;

            Rect pr = c.pixelRect;
            if (pr.width < 1f || pr.height < 1f) continue;
            if (!PixelInsideHalfOpen(pr, screenPixel)) continue;

            if (c.targetTexture == null)
            {
                if (c.depth > bestDirectDepth)
                {
                    bestDirectDepth = c.depth;
                    bestDirect = c;
                }
            }
            else
            {
                if (c.depth > bestRtDepth)
                {
                    bestRtDepth = c.depth;
                    bestRt = c;
                }
            }
        }

        if (bestDirect != null) return bestDirect;
        if (bestRt != null) return bestRt;
        return Camera.main;
    }

    /// <summary>Half-open rect test so abutting viewports do not double-count one pixel.</summary>
    public static bool PixelInsideHalfOpen(Rect pr, Vector2 p)
    {
        return p.x >= pr.xMin && p.x < pr.xMax && p.y >= pr.yMin && p.y < pr.yMax;
    }

    public static bool TryScreenPointToRay(Vector2 screenPixel, out Ray ray)
    {
        EnsureMeshCollidersForPicking();

        if (TryRenderTextureRawImageRay(screenPixel, out ray, out _, out _))
            return true;

        Camera c = GetCameraForScreenPoint(screenPixel);
        if (c == null)
        {
            ray = default;
            return false;
        }
        ray = c.ScreenPointToRay(screenPixel);
        return true;
    }

    public static string DescribePick(Vector2 screenPixel)
    {
        bool rawOk = TryRenderTextureRawImageRay(screenPixel, out _, out Camera rawCam, out RawImage rawImage);
        if (rawOk)
        {
            return $"rawImage={rawImage.name} rawCam={rawCam.name}";
        }

        Camera c = GetCameraForScreenPoint(screenPixel);
        return c != null ? $"pixelRectCam={c.name} rect={c.pixelRect}" : "no-camera";
    }
}
