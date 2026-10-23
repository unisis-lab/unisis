using UnityEngine;

public partial class Sync
{
    [Header("Pose Smoothing")]
    [Tooltip("Interpolate entity/link poses instead of snapping on each SceneState packet.")]
    public bool enablePoseSmoothing = true;

    [Tooltip("Seconds to blend from the current pose to each new target (e.g. 0.2 for 5 Hz sync).")]
    [Min(0.01f)]
    public float poseSmoothDurationSeconds = 0.2f;

    UnisisPoseSmoother _poseSmoother;
    bool _poseSyncDeferred;
    bool _sceneStateDeferred;

    void InitPoseSmoothing()
    {
        if (_poseSmoother == null)
            _poseSmoother = new UnisisPoseSmoother();
    }

    void TickPoseSmoothing()
    {
        if (_poseSmoother == null)
            return;
        _poseSmoother.Enabled = enablePoseSmoothing;
        _poseSmoother.SmoothDurationSeconds = poseSmoothDurationSeconds;
        _poseSmoother.Tick();
    }

    void TickDeferredSceneSync()
    {
        bool allowSceneState = UnisisConnectionLoadGate.MayProcessSceneState(this);
        if (!allowSceneState)
            _sceneStateDeferred = true;

        if (allowSceneState && _sceneStateDeferred && _sceneStateSnapshot != null)
        {
            _sceneStateDeferred = false;
            UpdateGameObjects(_sceneStateSnapshot);
        }

        bool allowPoseUpdates = UnisisConnectionLoadGate.MayApplyPoseUpdates(this);
        if (allowPoseUpdates)
        {
            if (_poseSyncDeferred)
            {
                _poseSyncDeferred = false;
                if (_sceneStateSnapshot != null)
                    SnapPosesFromCachedSceneState();
            }

            TickPoseSmoothing();
            return;
        }

        _poseSyncDeferred = true;
    }

    public void SnapPosesFromCachedSceneState()
    {
        if (_sceneStateSnapshot == null)
            return;

        bool prevSmooth = enablePoseSmoothing;
        enablePoseSmoothing = false;
        ApplyPosesFromSceneState(_sceneStateSnapshot);
        enablePoseSmoothing = prevSmooth;
        _poseSyncDeferred = false;
    }

    /// <summary>
    /// After load-queue wake / mesh settle: apply cached poses now, or on the next gate open.
    /// </summary>
    public void EnsurePosesAppliedAfterGeometryReady()
    {
        _poseSyncDeferred = true;
        if (_sceneStateSnapshot == null)
            return;
        if (!UnisisConnectionLoadGate.MayApplyPoseUpdates(this))
            return;
        SnapPosesFromCachedSceneState();
    }

    void ApplyPosesFromSceneState(SceneState state)
    {
        if (state == null || state.entities == null)
            return;

        foreach (EntityState entityState in state.entities)
        {
            if (!entityMap.TryGetValue(entityState.idx, out GameObject go) || go == null)
                continue;

            if (entityState.position == null || entityState.position.Length < 3)
                continue;

            Vector3 pos = GenesisPositionToUnityLocal(entityState.position);
            Quaternion rot = entityState.rotation != null && entityState.rotation.Length >= 4
                ? GenesisRotationToUnityLocal(entityState.rotation)
                : go.transform.localRotation;

            ApplySmoothLocalPose(go.transform, pos, rot);

            // Articulated props (e.g. folding cardboard) also carry independently posed links.
            // Keep ordinary single-link meshes on the existing entity-only path.
            if (entityState.links == null ||
                (entityState.shape_type != "robot" && entityState.links.Length <= 1) ||
                !linkMap.ContainsKey(entityState.idx))
                continue;

            Vector3 entityLocalPos = pos;
            Quaternion entityLocalRot = rot;

            foreach (LinkState linkState in entityState.links)
            {
                if (!linkMap[entityState.idx].ContainsKey(linkState.idx_local))
                    continue;

                GameObject linkGo = linkMap[entityState.idx][linkState.idx_local];

                if (linkState.position != null && linkState.position.Length >= 3)
                {
                    Vector3 linkScenePos = GenesisPositionToUnityLocal(linkState.position);
                    Vector3 localPos = Quaternion.Inverse(entityLocalRot) * (linkScenePos - entityLocalPos);
                    Quaternion localRot = linkGo.transform.localRotation;

                    if (linkState.rotation != null && linkState.rotation.Length >= 4)
                    {
                        Quaternion linkSceneRot = GenesisRotationToUnityLocal(linkState.rotation);
                        localRot = Quaternion.Inverse(entityLocalRot) * linkSceneRot;
                    }

                    ApplySmoothLocalPose(linkGo.transform, localPos, localRot);
                }
                else if (linkState.rotation != null && linkState.rotation.Length >= 4)
                {
                    Quaternion linkSceneRot = GenesisRotationToUnityLocal(linkState.rotation);
                    Quaternion localRot = Quaternion.Inverse(entityLocalRot) * linkSceneRot;
                    ApplySmoothLocalPose(linkGo.transform, linkGo.transform.localPosition, localRot);
                }
            }
        }
    }

    void ApplySmoothLocalPose(Transform transform, Vector3 localPos, Quaternion localRot)
    {
        if (transform == null)
            return;

        InitPoseSmoothing();
        _poseSmoother.Enabled = enablePoseSmoothing;
        _poseSmoother.SmoothDurationSeconds = poseSmoothDurationSeconds;
        if (!enablePoseSmoothing)
        {
            transform.localPosition = localPos;
            transform.localRotation = localRot;
            return;
        }

        _poseSmoother.SetLocalPose(transform, localPos, localRot);
    }

    static Vector3 GenesisPositionToUnityLocal(float[] position)
    {
        return new Vector3(
            position[0],
            position[2],
            -position[1]);
    }

    static Quaternion GenesisRotationToUnityLocal(float[] rotation)
    {
        return new Quaternion(
            rotation[1],
            rotation[3],
            -rotation[2],
            rotation[0]);
    }
}
