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
