using System.Collections.Generic;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.UI;

/// <summary>
/// Screen picking helpers for multi-camera layouts (tiled / PiP fullscreen via Camera.rect).
/// Chooses the camera whose <see cref="Camera.pixelRect"/> contains the click, not <see cref="Camera.main"/>.
/// </summary>
public static class UnisisScreenPick
{
    const int ColliderBudgetPerTick = 8;
    const int ColliderBudgetForcePerTick = 32;
    const float SceneQueryCacheSeconds = 1.5f;

    static readonly Queue<MeshFilter> s_pendingColliderMeshes = new Queue<MeshFilter>();
    static int s_lastColliderProcessFrame = -1;
    static float s_lastSceneQueryCacheTime = -999f;
    static CameraController[] s_cachedControllers = System.Array.Empty<CameraController>();
    static GraphicRaycaster[] s_cachedRaycasters = System.Array.Empty<GraphicRaycaster>();

    /// <summary>Register when Sync creates a geom mesh; avoids full-scene MeshFilter scans on mouse move.</summary>
    public static void RegisterMeshForPicking(MeshFilter meshFilter)
    {
        if (meshFilter == null || meshFilter.sharedMesh == null)
            return;
        if (meshFilter.GetComponentInParent<Canvas>() != null)
            return;
        s_pendingColliderMeshes.Enqueue(meshFilter);
    }

    static void RefreshSceneQueryCachesIfStale()
    {
        float now = Time.realtimeSinceStartup;
        if (now - s_lastSceneQueryCacheTime < SceneQueryCacheSeconds)
            return;

        s_lastSceneQueryCacheTime = now;
        s_cachedControllers = Object.FindObjectsOfType<CameraController>(true);
        s_cachedRaycasters = Object.FindObjectsOfType<GraphicRaycaster>(true);
    }

    /// <summary>
    /// Adds MeshCollider incrementally from registered meshes only (budget per call).
    /// </summary>
    public static int EnsureMeshCollidersForPicking(bool force = false)
    {
        if (!force && Time.frameCount == s_lastColliderProcessFrame)
            return 0;

        s_lastColliderProcessFrame = Time.frameCount;
        int budget = force ? ColliderBudgetForcePerTick : ColliderBudgetPerTick;
        int added = 0;
        int attempts = s_pendingColliderMeshes.Count;
        while (added < budget && attempts-- > 0 && s_pendingColliderMeshes.Count > 0)
        {
            MeshFilter mf = s_pendingColliderMeshes.Dequeue();
            if (mf == null || mf.sharedMesh == null)
                continue;
            if (mf.GetComponentInParent<Canvas>() != null)
                continue;

            MeshCollider mc = mf.GetComponent<MeshCollider>();
            if (mc != null && mc.sharedMesh != null)
                continue;

            try
            {
                if (mc == null)
                    mc = mf.gameObject.AddComponent<MeshCollider>();
                mc.sharedMesh = mf.sharedMesh;
                added++;
            }
            catch
            {
                // Some generated meshes may not accept a collider; skip them.
            }
        }

        if (added > 0)
            Physics.SyncTransforms();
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
        if (eventSystem == null)
            return false;

        RefreshSceneQueryCachesIfStale();

        PointerEventData pointerData = new PointerEventData(eventSystem);
        pointerData.position = screenPixel;

        GraphicRaycaster[] raycasters = s_cachedRaycasters;
        for (int i = 0; i < raycasters.Length; i++)
        {
            GraphicRaycaster gr = raycasters[i];
            if (gr == null || !gr.isActiveAndEnabled)
                continue;

            var results = new List<RaycastResult>();
            gr.Raycast(pointerData, results);
            for (int j = 0; j < results.Count; j++)
            {
                RawImage ri = results[j].gameObject != null
                    ? results[j].gameObject.GetComponentInParent<RawImage>()
                    : null;
                if (ri == null || ri.texture == null)
                    continue;

                RenderTexture rt = ri.texture as RenderTexture;
                if (rt == null)
                    continue;

                Camera owner = FindCameraForRenderTexture(rt);
                if (owner == null)
                    continue;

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

    static Camera FindCameraForRenderTexture(RenderTexture rt)
    {
        Camera best = null;
        float bestDepth = float.NegativeInfinity;
        Camera[] cams = Camera.allCameras;
        for (int i = 0; i < cams.Length; i++)
        {
            Camera c = cams[i];
            if (c == null || !c.enabled || c.targetTexture != rt)
                continue;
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
            if (c == null || !c.enabled)
                continue;

            Rect pr = c.pixelRect;
            if (pr.width < 1f || pr.height < 1f)
                continue;
            if (!PixelInsideHalfOpen(pr, screenPixel))
                continue;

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

        if (bestDirect != null)
            return bestDirect;
        if (bestRt != null)
            return bestRt;
        return Camera.main;
    }

    /// <summary>
    /// WASD / fly-to camera: the <see cref="CameraController"/> viewport, not per-Sync utility cameras.
    /// Use for observation fly and ESC god-view restore.
    /// </summary>
    public static Camera GetControllableViewCamera(Vector2 screenPixel)
    {
        RefreshSceneQueryCachesIfStale();

        Camera bestAtPoint = null;
        float bestAtPointDepth = float.NegativeInfinity;
        Camera bestAny = null;
        float bestAnyArea = -1f;

        CameraController[] controllers = s_cachedControllers;
        for (int i = 0; i < controllers.Length; i++)
        {
            CameraController cc = controllers[i];
            if (cc == null || !cc.isActiveAndEnabled)
                continue;

            Camera c = cc.GetComponent<Camera>();
            if (c == null || !c.enabled || !c.gameObject.activeInHierarchy || c.targetTexture != null)
                continue;

            Rect pr = c.pixelRect;
            if (pr.width < 1f || pr.height < 1f)
                continue;

            float area = pr.width * pr.height;
            if (area > bestAnyArea)
            {
                bestAnyArea = area;
                bestAny = c;
            }

            if (!PixelInsideHalfOpen(pr, screenPixel))
                continue;

            if (c.depth > bestAtPointDepth)
            {
                bestAtPointDepth = c.depth;
                bestAtPoint = c;
            }
        }

        if (bestAtPoint != null)
            return bestAtPoint;

        if (UnisisFocusModeInput.LastViewCamera != null
            && UnisisFocusModeInput.LastViewCamera.enabled
            && UnisisFocusModeInput.LastViewCamera.gameObject.activeInHierarchy
            && UnisisFocusModeInput.LastViewCamera.GetComponentInParent<CameraController>() != null
            && PixelInsideHalfOpen(UnisisFocusModeInput.LastViewCamera.pixelRect, screenPixel))
            return UnisisFocusModeInput.LastViewCamera;

        return null;
    }

    /// <summary>Half-open rect test so abutting viewports do not double-count one pixel.</summary>
    public static bool PixelInsideHalfOpen(Rect pr, Vector2 p)
    {
        return p.x >= pr.xMin && p.x < pr.xMax && p.y >= pr.yMin && p.y < pr.yMax;
    }

    public static bool TryScreenPointToRay(Vector2 screenPixel, out Ray ray)
    {
        if (TryRenderTextureRawImageRay(screenPixel, out ray, out _, out _))
            return true;

        Camera c = GetControllableViewCamera(screenPixel);
        if (c == null)
            c = GetCameraForScreenPoint(screenPixel);
        if (c == null)
        {
            ray = default;
            return false;
        }

        Rect pr = c.pixelRect;
        if (!PixelInsideHalfOpen(pr, screenPixel))
        {
            ray = default;
            return false;
        }

        Vector3 viewport = new Vector3(
            (screenPixel.x - pr.x) / pr.width,
            (screenPixel.y - pr.y) / pr.height,
            0f);
        ray = c.ViewportPointToRay(viewport);
        return true;
    }

    public static string DescribePick(Vector2 screenPixel)
    {
        bool rawOk = TryRenderTextureRawImageRay(screenPixel, out _, out Camera rawCam, out RawImage rawImage);
        if (rawOk)
            return $"rawImage={rawImage.name} rawCam={rawCam.name}";

        Camera c = GetCameraForScreenPoint(screenPixel);
        return c != null ? $"pixelRectCam={c.name} rect={c.pixelRect}" : "no-camera";
    }
}
