using UnityEngine;

/// <summary>
/// Batches presentation-only work during the initial connection load queue.
/// Mesh completion flags and entity activation are unchanged; UI/material/reflect refresh is deferred.
/// </summary>
public partial class Sync
{
    bool _presentationSideEffectsPending;
    RuntimeMaterialPalette _cachedMaterialPalette;

    static bool ShouldDeferPresentationSideEffects()
    {
        return UnisisConnectionLoadGate.IsInitialQueueActive;
    }

    /// <summary>Per-sync UI/material refresh (no global scene scans or disk export).</summary>
    public void FlushDeferredPresentationSideEffects()
    {
        // Always resnap poses after wake — presentation flag may be false on cache wake path,
        // which previously left entities at identity until a rare later SceneState.
        EnsurePosesAppliedAfterGeometryReady();

        if (!_presentationSideEffectsPending)
            return;

        _presentationSideEffectsPending = false;

        UnisisMaterialOverrideStore.ReloadForSync(this);
        if (this == DefaultSync)
            RefreshRobotTelemetry();

        TryApplyStoredMaterialOverrides();
        CameraSensorMarker.RebuildAll(this, storedCameraSensorsForReapply);
        ReapplyStoredCameraSensors("presentation flush");
        ReapplyStoredTactileSensors("presentation flush");
        NotifyRobotPreviewUiRefresh();
        TryEnsureHdrpPlanarReflections();
        EnsureRuntimeInteractionStack();
        MarkMirageDirty();
    }

    public void ExportClientSceneCacheIfReady()
    {
        TryExportClientSceneCacheIfReady();
    }

    void RunEndMeshBuildPresentationSideEffects(int entityIdx)
    {
        SnapPosesFromCachedSceneState();
        ReapplyStoredCameraSensors($"after mesh load for entity {entityIdx}");
        ReapplyStoredTactileSensors($"after mesh load for entity {entityIdx}");
        NotifyRobotPreviewUiRefresh();
        TryApplyStoredMaterialOverrides();
        ReflectiveSurface.RefreshAllInScene();
        TryEnsureHdrpPlanarReflections();
        MarkMirageDirty();
        TryExportClientSceneCacheIfReady();
    }

    void QueueEndMeshBuildPresentationSideEffects()
    {
        _presentationSideEffectsPending = true;
    }

    /// <summary>Reload disk overrides and apply after the full load/wake pipeline (all meshes built).</summary>
    public void RefreshMaterialOverridesFromDisk()
    {
        UnisisMaterialOverrideStore.ReloadForSync(this);
        if (_cachedMaterialPalette == null)
            _cachedMaterialPalette = UnisisMaterialOverrideStore.GetApplyPalette();
        if (_cachedMaterialPalette == null)
        {
            Debug.LogWarning($"[MatOverride] {gameObject.name}: no RuntimeMaterialPalette available — cannot apply saved materials.");
            return;
        }
        int applied = UnisisMaterialOverrideStore.TryApply(_cachedMaterialPalette, this);
        int total = UnisisMaterialOverrideStore.SessionOverrideCount(this);
        Debug.Log($"[MatOverride] {gameObject.name}: applied={applied}/{total} saved override(s).");
    }

    int ResolveMeshGeomBudgetPerFrame()
    {
        int budget = maxGeomsPerFrame <= 0 ? int.MaxValue : maxGeomsPerFrame;
        if (UnisisConnectionLoadGate.IsInitialQueueActive)
            budget = 1;
        return budget;
    }
}
