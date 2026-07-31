using UnityEngine;
using UnityEngine.Rendering;

/// <summary>
/// Isolated tactile probe-matrix visuals (link-local 3D markers + displacement arrows).
/// Colors follow Genesis / tactile_plot plasma colormap by magnitude.
/// </summary>
public static class TactileProbeGenesisVisual
{
    // Isolated from robot preview (24–30) and JointVisualizer PiP (31).
    public const int ProbeMatrixLayer = 22;
    public const float ContactEpsilon = 1e-9f;

    public static Vector3 GenesisLinkLocalToUnity(Vector3 genesisLocal)
    {
        return new Vector3(genesisLocal.x, genesisLocal.z, -genesisLocal.y);
    }

    public static void SetLayerRecursive(GameObject go, int layer)
    {
        if (go == null)
            return;
        go.layer = layer;
        Transform t = go.transform;
        for (int i = 0; i < t.childCount; i++)
            SetLayerRecursive(t.GetChild(i).gameObject, layer);
    }

    public static Material CreateMarkerMaterial(Color color)
    {
        Shader shader = null;
        if (GraphicsSettings.currentRenderPipeline != null)
            shader = Shader.Find("Universal Render Pipeline/Unlit");
        if (shader == null)
            shader = Shader.Find("Unlit/Color");
        if (shader == null)
            shader = Shader.Find("Sprites/Default");

        var mat = new Material(shader);
        if (mat.HasProperty("_BaseColor"))
            mat.SetColor("_BaseColor", color);
        if (mat.HasProperty("_Color"))
            mat.SetColor("_Color", color);
        mat.color = color;
        return mat;
    }

    public static Material CreateLineMaterial(Color color)
    {
        Material mat = CreateMarkerMaterial(color);
        mat.renderQueue = (int)RenderQueue.Transparent;
        return mat;
    }

    public static void SetMaterialColor(Material mat, Color color)
    {
        if (mat == null)
            return;
        if (mat.HasProperty("_BaseColor"))
            mat.SetColor("_BaseColor", color);
        if (mat.HasProperty("_Color"))
            mat.SetColor("_Color", color);
        mat.color = color;
    }

    /// <summary>Matplotlib plasma, same as unisis/sensors/tactile_plot.py.</summary>
    public static Color PlasmaColor(float t)
    {
        t = Mathf.Clamp01(t);
        if (t <= 0.25f)
        {
            float s = t / 0.25f;
            return Color.Lerp(new Color(0.05f, 0.03f, 0.53f), new Color(0.28f, 0.02f, 0.72f), s);
        }
        if (t <= 0.5f)
        {
            float s = (t - 0.25f) / 0.25f;
            return Color.Lerp(new Color(0.28f, 0.02f, 0.72f), new Color(0.77f, 0.11f, 0.49f), s);
        }
        if (t <= 0.75f)
        {
            float s = (t - 0.5f) / 0.25f;
            return Color.Lerp(new Color(0.77f, 0.11f, 0.49f), new Color(0.98f, 0.44f, 0.17f), s);
        }
        float u = (t - 0.75f) / 0.25f;
        return Color.Lerp(new Color(0.98f, 0.44f, 0.17f), new Color(0.94f, 0.98f, 0.13f), u);
    }

    public static Color ColorForMagnitude(float magnitude, float maxMagnitude)
    {
        float t = maxMagnitude > 1e-12f ? Mathf.Clamp01(magnitude / maxMagnitude) : 0f;
        return PlasmaColor(t);
    }

    /// <summary>
    /// Color by tilt of the displacement against the surface normal:
    /// aligned with normal (upright / not tilted) -> purple, 45deg -> red, in-plane (fully tilted) -> yellow.
    /// Uses direction only (not magnitude) so weak signals still show hue variation.
    /// </summary>
    public static Color ColorForTilt(Vector3 displacementLocal, Vector3 normalLocal)
    {
        float magSq = displacementLocal.sqrMagnitude;
        if (magSq < 1e-20f)
            return PlasmaColor(0f);
        Vector3 dir = displacementLocal / Mathf.Sqrt(magSq);
        Vector3 n = normalLocal.sqrMagnitude > 1e-12f ? normalLocal.normalized : Vector3.up;
        float cos = Mathf.Abs(Vector3.Dot(dir, n));
        float t = Mathf.Acos(Mathf.Clamp01(cos)) / (Mathf.PI * 0.5f);
        return PlasmaColor(t);
    }

    public static void PlaneAxes(Vector3 normalLocal, out Vector3 tangent, out Vector3 bitangent)
    {
        Vector3 n = normalLocal.normalized;
        if (Mathf.Abs(n.y) < 0.5f)
            tangent = new Vector3(-n.x * n.y, 1f - n.y * n.y, -n.z * n.y);
        else
            tangent = new Vector3(-n.x * n.z, -n.y * n.z, 1f - n.z * n.z);
        tangent = tangent.normalized;
        bitangent = Vector3.Cross(n, tangent);
    }

    public static void ProjectOnPlane(Vector3 p, Vector3 tangent, Vector3 bitangent, out float u, out float v)
    {
        u = Vector3.Dot(p, tangent);
        v = Vector3.Dot(p, bitangent);
    }

    static Mesh s_cylinderMesh;
    static Mesh s_coneMesh;

    /// <summary>Unit cylinder along +Y (2 tall, radius 0.5, centered at origin).</summary>
    public static Mesh SharedCylinderMesh()
    {
        if (s_cylinderMesh != null)
            return s_cylinderMesh;
        GameObject tmp = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
        MeshFilter mf = tmp.GetComponent<MeshFilter>();
        s_cylinderMesh = mf != null ? mf.sharedMesh : null;
        if (Application.isPlaying)
            Object.Destroy(tmp);
        else
            Object.DestroyImmediate(tmp);
        return s_cylinderMesh;
    }

    /// <summary>Cone pointing +Y: base circle at y=0 (radius 0.5), tip at y=1.</summary>
    public static Mesh SharedConeMesh(int segments = 20)
    {
        if (s_coneMesh != null)
            return s_coneMesh;

        var mesh = new Mesh { name = "TactileArrowCone" };
        int ringStart = 2; // 0 = tip, 1 = base center
        var verts = new Vector3[ringStart + segments];
        verts[0] = new Vector3(0f, 1f, 0f);
        verts[1] = Vector3.zero;
        for (int i = 0; i < segments; i++)
        {
            float a = (i / (float)segments) * Mathf.PI * 2f;
            verts[ringStart + i] = new Vector3(0.5f * Mathf.Cos(a), 0f, 0.5f * Mathf.Sin(a));
        }

        var tris = new int[segments * 3 * 2];
        int t = 0;
        for (int i = 0; i < segments; i++)
        {
            int a = ringStart + i;
            int b = ringStart + (i + 1) % segments;
            // Side face (tip, a, b).
            tris[t++] = 0;
            tris[t++] = a;
            tris[t++] = b;
            // Base cap (center, b, a).
            tris[t++] = 1;
            tris[t++] = b;
            tris[t++] = a;
        }

        mesh.vertices = verts;
        mesh.triangles = tris;
        mesh.RecalculateNormals();
        mesh.RecalculateBounds();
        s_coneMesh = mesh;
        return s_coneMesh;
    }

    /// <summary>Build a 3D arrow (shaft cylinder + cone head) parented under root, pointing +Y.</summary>
    public static void BuildArrow(
        GameObject root, Material material,
        out Transform shaft, out Transform head)
    {
        var shaftGo = new GameObject("Shaft");
        shaftGo.transform.SetParent(root.transform, false);
        var shaftMf = shaftGo.AddComponent<MeshFilter>();
        shaftMf.sharedMesh = SharedCylinderMesh();
        var shaftMr = shaftGo.AddComponent<MeshRenderer>();
        shaftMr.sharedMaterial = material;
        shaftMr.shadowCastingMode = ShadowCastingMode.Off;
        shaftMr.receiveShadows = false;
        shaft = shaftGo.transform;

        var headGo = new GameObject("Head");
        headGo.transform.SetParent(root.transform, false);
        var headMf = headGo.AddComponent<MeshFilter>();
        headMf.sharedMesh = SharedConeMesh();
        var headMr = headGo.AddComponent<MeshRenderer>();
        headMr.sharedMaterial = material;
        headMr.shadowCastingMode = ShadowCastingMode.Off;
        headMr.receiveShadows = false;
        head = headGo.transform;
    }

    /// <summary>Orient/scale an arrow to span from origin along dirLocal for length L.</summary>
    public static void OrientArrow(
        Transform root, Transform shaft, Transform head,
        Vector3 dirLocal, float length, float shaftRadius)
    {
        Vector3 dir = dirLocal.sqrMagnitude > 1e-20f ? dirLocal.normalized : Vector3.up;
        root.localRotation = Quaternion.FromToRotation(Vector3.up, dir);

        float headLen = Mathf.Min(length * 0.38f, shaftRadius * 6f);
        float shaftLen = Mathf.Max(length - headLen, length * 0.05f);
        float headRadius = shaftRadius * 2.4f;

        // Cylinder mesh is 2 units tall, so Y scale = shaftLen / 2.
        shaft.localScale = new Vector3(shaftRadius * 2f, shaftLen * 0.5f, shaftRadius * 2f);
        shaft.localPosition = new Vector3(0f, shaftLen * 0.5f, 0f);

        // Cone mesh is 1 unit tall (base y=0, tip y=1).
        head.localScale = new Vector3(headRadius * 2f, headLen, headRadius * 2f);
        head.localPosition = new Vector3(0f, shaftLen, 0f);
    }
}
