using UnityEngine;

/// <summary>
/// Genesis simulation frame ↔ Unity scene frame (UnisisScene local).
/// Genesis (x, y, z) → Unity (x, z, -y).
/// </summary>
public static class UnisisCoordinates
{
    public static Vector3 GenesisToUnityPosition(Vector3 genesis)
    {
        return new Vector3(genesis.x, genesis.z, -genesis.y);
    }

    public static Vector3 GenesisToUnityPosition(float gx, float gy, float gz)
    {
        return new Vector3(gx, gz, -gy);
    }

    public static Vector3 UnityToGenesisPosition(Vector3 unity)
    {
        return new Vector3(unity.x, -unity.z, unity.y);
    }

    public static Vector3 GenesisToUnityDirection(Vector3 genesis)
    {
        return GenesisToUnityPosition(genesis);
    }

    public static Vector3 UnityToGenesisDirection(Vector3 unity)
    {
        return UnityToGenesisPosition(unity);
    }

    /// <summary>
    /// World directions for mouse ray and camera forward in spring-drag plane math.
    /// Matches legacy <c>drag_entity</c> / gizmo sign on Genesis X (positions still use
    /// <see cref="UnityToGenesisPosition"/>).
    /// </summary>
    public static Vector3 UnityToGenesisDragDirection(Vector3 unity)
    {
        Vector3 g = UnityToGenesisPosition(unity);
        g.x = -g.x;
        return g;
    }

    /// <summary>Inverse of <see cref="UnityToGenesisDragDirection"/> for gizmo/plane visuals only.</summary>
    public static Vector3 GenesisToUnityDragDirection(Vector3 genesis)
    {
        return new Vector3(-genesis.x, genesis.z, -genesis.y);
    }

    public static float[] UnityToGenesisFloat3(Vector3 unity)
    {
        Vector3 g = UnityToGenesisPosition(unity);
        return new float[] { g.x, g.y, g.z };
    }

    /// <summary>World point → Genesis via UnisisScene-local frame (handles root scale/offset).</summary>
    public static Vector3 WorldToGenesisPosition(Transform sceneRoot, Vector3 world)
    {
        Vector3 sceneLocal = sceneRoot != null ? sceneRoot.InverseTransformPoint(world) : world;
        return UnityToGenesisPosition(sceneLocal);
    }

    /// <summary>Genesis → world point for gizmos and debug visuals.</summary>
    public static Vector3 GenesisToWorldPosition(Transform sceneRoot, Vector3 genesis)
    {
        Vector3 sceneLocal = GenesisToUnityPosition(genesis);
        return sceneRoot != null ? sceneRoot.TransformPoint(sceneLocal) : sceneLocal;
    }

    /// <summary>World direction → Genesis via UnisisScene-local frame.</summary>
    public static Vector3 WorldToGenesisDirection(Transform sceneRoot, Vector3 worldDir)
    {
        Vector3 sceneLocal = sceneRoot != null
            ? sceneRoot.InverseTransformDirection(worldDir)
            : worldDir;
        return UnityToGenesisDirection(sceneLocal);
    }

    /// <summary>Genesis direction → world for gizmo orientation.</summary>
    public static Vector3 GenesisToWorldDirection(Transform sceneRoot, Vector3 genesisDir)
    {
        Vector3 sceneLocal = GenesisToUnityDirection(genesisDir);
        return sceneRoot != null ? sceneRoot.TransformDirection(sceneLocal) : sceneLocal;
    }
}
