using System;
using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Camera poses for numbered map regions (keys 1–9) from connections.yaml.
/// Global panorama (key 0) is unused; keep <see cref="UnisisMapViewSettings.global"/> only for optional shuffle flag parsing.
/// Valid when camera_position is set and either rotation or look_at is set.
/// </summary>
[Serializable]
public sealed class UnisisMapViewPose
{
    public int key;
    public string label = "";
    public Vector3 cameraPosition;
    public Vector3 lookAt;
    public Vector3 cameraRotationEuler;
    public bool hasCameraPosition;
    public bool hasLookAt;
    public bool hasExplicitRotation;

    public bool IsValid => hasCameraPosition && (hasExplicitRotation || hasLookAt);
}

[Serializable]
public sealed class UnisisMapViewSettings
{
    public UnisisMapViewPose global = new UnisisMapViewPose { key = 0, label = "Global" };
    public List<UnisisMapViewPose> regions = new List<UnisisMapViewPose>();

    [Tooltip("When true (map_views.global.shuffle_connections), randomly permute connection placements (scene_offset, region, focus pose, mirrors) at startup. Identity (label/task/host/port) travels with each scene to its new slot.")]
    public bool shuffleConnections = false;

    public bool HasGlobalPose => global != null && global.IsValid;

    public bool HasAnyRegion
    {
        get
        {
            if (regions == null)
                return false;
            for (int i = 0; i < regions.Count; i++)
            {
                if (regions[i] != null && regions[i].IsValid)
                    return true;
            }
            return false;
        }
    }

    public bool HasAnyPose => HasAnyRegion;

    public bool TryGetPose(int key, out Vector3 cameraPosition, out Quaternion cameraRotation)
    {
        cameraPosition = Vector3.zero;
        cameraRotation = Quaternion.identity;

        if (key == 0)
        {
            if (global == null || !HasGlobalPose)
                return false;
            return TryPoseToWorld(global, out cameraPosition, out cameraRotation);
        }

        if (regions == null)
            return false;

        for (int i = 0; i < regions.Count; i++)
        {
            UnisisMapViewPose region = regions[i];
            if (region == null || !region.IsValid || region.key != key)
                continue;
            return TryPoseToWorld(region, out cameraPosition, out cameraRotation);
        }

        return false;
    }

    public static bool TryPoseToWorld(
        UnisisMapViewPose pose,
        out Vector3 cameraPosition,
        out Quaternion cameraRotation)
    {
        cameraPosition = Vector3.zero;
        cameraRotation = Quaternion.identity;
        if (pose == null || !pose.IsValid)
            return false;

        cameraPosition = pose.cameraPosition;
        if (pose.hasExplicitRotation)
        {
            cameraRotation = Quaternion.Euler(pose.cameraRotationEuler);
        }
        else
        {
            Vector3 forward = pose.lookAt - cameraPosition;
            if (forward.sqrMagnitude < 1e-8f)
                cameraRotation = Quaternion.identity;
            else
                cameraRotation = Quaternion.LookRotation(forward.normalized, Vector3.up);
        }
        return true;
    }
}
