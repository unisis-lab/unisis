using UnityEngine;

/// <summary>Floor at y=0 with grid when Sync.showDefaultFloor is true. Uses Lit so plane receives shadows.</summary>
public class DefaultGridFloor : MonoBehaviour
{
    public float floorSize = 500f;
    public Color baseColor = new Color(0f, 0.66f, 0.88f, 1f); // Zima Blue
    public Color gridLineColor = Color.white;
    public float gridCellSize = 1f;

    private GameObject floorRoot;
    private Material floorMat;
    private Texture2D gridTex;

    void OnEnable() { Build(); }
    void OnDisable()
    {
        if (floorRoot != null) { if (Application.isPlaying) Destroy(floorRoot); else DestroyImmediate(floorRoot); floorRoot = null; }
        if (floorMat != null) { if (Application.isPlaying) Destroy(floorMat); else DestroyImmediate(floorMat); floorMat = null; }
        if (gridTex != null) { if (Application.isPlaying) Destroy(gridTex); else DestroyImmediate(gridTex); gridTex = null; }
    }
    void LateUpdate()
    {
        if (floorRoot != null) floorRoot.transform.position = new Vector3(transform.position.x, 0f, transform.position.z);
    }

    void Build()
    {
        if (floorRoot != null) return;
        floorRoot = new GameObject("GridPlane");
        floorRoot.transform.SetParent(transform, false);
        floorRoot.transform.position = new Vector3(transform.position.x, 0f, transform.position.z);
        float s = floorSize * 2f / 10f;
        floorRoot.transform.localScale = new Vector3(s, 1f, s);

        var plane = GameObject.CreatePrimitive(PrimitiveType.Plane);
        plane.name = "Plane";
        plane.transform.SetParent(floorRoot.transform, false);
        plane.transform.localPosition = Vector3.zero;
        plane.transform.localRotation = Quaternion.identity;
        plane.transform.localScale = Vector3.one;
        if (plane.TryGetComponent<Collider>(out var col)) DestroyImmediate(col);

        var rend = plane.GetComponent<MeshRenderer>();
        if (rend == null) return;

        const int texSize = 2048;
        const int step = 64;
        gridTex = new Texture2D(texSize, texSize);
        gridTex.wrapMode = TextureWrapMode.Repeat;
        gridTex.filterMode = FilterMode.Bilinear;
        for (int y = 0; y < texSize; y++)
            for (int x = 0; x < texSize; x++)
                gridTex.SetPixel(x, y, (x % step == 0 || y % step == 0) ? gridLineColor : baseColor);
        gridTex.Apply();

        // Use Lit shader so the plane receives shadows; fallback to Unlit if Lit not found
        var lit = Shader.Find("Universal Render Pipeline/Lit") ?? Shader.Find("Standard");
        if (lit == null) lit = Shader.Find("Universal Render Pipeline/Unlit") ?? Shader.Find("Unlit/Texture") ?? Shader.Find("Unlit/Color");
        if (lit == null) return;
        floorMat = new Material(lit);
        if (floorMat.HasProperty("_BaseMap")) { floorMat.SetTexture("_BaseMap", gridTex); floorMat.SetColor("_BaseColor", Color.white); }
        else if (floorMat.HasProperty("_MainTex")) floorMat.SetTexture("_MainTex", gridTex);
        else { floorMat.SetColor("_Color", baseColor); rend.sharedMaterial = floorMat; return; }
        if (floorMat.HasProperty("_Smoothness")) floorMat.SetFloat("_Smoothness", 0.2f);
        if (floorMat.HasProperty("_Metallic")) floorMat.SetFloat("_Metallic", 0f);
        float tiling = (floorSize * 2f) / (gridCellSize * (texSize / step));
        floorMat.mainTextureScale = new Vector2(tiling, tiling);
        rend.sharedMaterial = floorMat;
        rend.receiveShadows = true;
        rend.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
    }
}
