using UnityEngine;

/// <summary>
/// While <see cref="UnisisConnectionManager"/> runs the initial workstation queue,
/// only the current scene (+ background scenes) may build meshes / load assets on the main thread.
/// Pose sync is deferred until the queue finishes and each Sync has no pending mesh work.
/// </summary>
public static class UnisisConnectionLoadGate
{
    static bool s_initialQueueActive;
    static bool s_backgroundLoadComplete;
    static Sync s_heavyLoadOwner;
    static bool s_presentationSuppressed;

    public static bool IsInitialQueueActive => s_initialQueueActive;

    /// <summary>
    /// True from the start of the initial queue until the wake "build" phase finishes building all
    /// instances. While set, runtime-added heavy per-frame components (e.g. <c>SyncMirageRenderer</c>)
    /// must skip their per-frame hierarchy scans — running 13 of them during the build pegs the main
    /// thread. The manager clears this right before enabling presentation/UI on every instance.
    /// </summary>
    public static bool IsPresentationSuppressed => s_presentationSuppressed;

    public static void BeginInitialQueue()
    {
        s_initialQueueActive = true;
        s_backgroundLoadComplete = false;
        s_heavyLoadOwner = null;
        s_presentationSuppressed = true;
    }

    public static void MarkInitialQueueComplete()
    {
        s_initialQueueActive = false;
        s_backgroundLoadComplete = true;
        s_heavyLoadOwner = null;
    }

    /// <summary>Wake build finished — allow heavy per-frame presentation components to run again.</summary>
    public static void AllowPresentation()
    {
        s_presentationSuppressed = false;
    }

    public static void MarkBackgroundLoadComplete()
    {
        s_backgroundLoadComplete = true;
    }

    public static void SetHeavyLoadOwner(Sync sync)
    {
        s_heavyLoadOwner = sync;
    }

    public static void ClearHeavyLoadOwner(Sync sync)
    {
        if (s_heavyLoadOwner == sync)
            s_heavyLoadOwner = null;
    }

    public static bool MayRunHeavyAssetWork(Sync sync) => MayProcessSceneState(sync);

    /// <summary>
    /// During the initial load queue, only the active loader (or background before workstations)
    /// may consume SceneState on the main thread. Others keep receiving TCP data but skip UpdateGameObjects.
    /// </summary>
    public static bool MayProcessSceneState(Sync sync)
    {
        if (sync == null)
            return false;
        if (!s_initialQueueActive)
            return true;
        if (!s_backgroundLoadComplete)
            return sync.IsBackgroundSceneConnection();
        return s_heavyLoadOwner == sync;
    }

    /// <summary>
    /// During mesh load defer poses; once this Sync's meshes are ready, apply poses even in the queue.
    /// </summary>
    public static bool MayApplyPoseUpdates(Sync sync)
    {
        if (sync == null)
            return false;
        if (!sync.HasReceivedAnySceneState)
            return false;
        if (sync.HasPendingMeshOrAssetWork)
            return false;
        if (s_initialQueueActive)
            return s_heavyLoadOwner == sync;
        return true;
    }
}
