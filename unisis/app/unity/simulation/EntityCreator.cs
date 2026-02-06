using System;
using System.Net.Sockets;
using System.Text;
using UnityEngine;

/// <summary>
/// Entity Creator - create entities via Sync (no UI panel).
/// </summary>
public class EntityCreator : MonoBehaviour
{
    [Header("Connection Settings")]
    public Sync genesisSync;  // Reference to Sync for connection

    [Header("Entity Settings")]
    public float defaultSize = 0.5f;  // Default entity size
    public Vector3 defaultPosition = new Vector3(0, 2, 0);  // Default spawn position (Unity coordinate system)

    [Header("Material Settings")]
    public Material boxMaterial;  // Material for box entities
    public Material sphereMaterial;  // Material for sphere entities
    public Material cylinderMaterial;  // Material for cylinder entities

    [Header("Debug")]
    public bool showDebugLog = true;

    void Start()
    {
        if (genesisSync == null)
            genesisSync = FindObjectOfType<Sync>();
    }

    public void CreateEntity(string shapeType)
    {
        if (genesisSync == null || !genesisSync.IsConnected())
        {
            if (showDebugLog)
            {
                Debug.LogWarning("[EntityCreator] Sync not connected, cannot create entity");
            }
            return;
        }

        NetworkStream stream = genesisSync.GetStream();
        if (stream == null)
        {
            if (showDebugLog)
            {
                Debug.LogWarning("[EntityCreator] Cannot get network stream");
            }
            return;
        }

        try
        {
            float[] genesisPosition = new float[]
            {
                defaultPosition.x,
                -defaultPosition.z,
                defaultPosition.y
            };

            // Get material for the shape type
            Material selectedMaterial = GetMaterialForShape(shapeType);

            // Build create entity command
            CreateEntityCommand cmd = new CreateEntityCommand
            {
                shape_type = shapeType,
                position = genesisPosition,
                size = defaultSize,
                material = selectedMaterial != null ? ExtractMaterialData(selectedMaterial) : null
            };

            // Serialize to JSON
            string json = JsonUtility.ToJson(cmd);
            byte[] data = Encoding.UTF8.GetBytes(json + "\n");

            // Send data
            stream.Write(data, 0, data.Length);
            stream.Flush();

            if (showDebugLog)
            {
                Debug.Log($"[EntityCreator] Entity creation command sent: {json}");
            }
        }
        catch (Exception e)
        {
            Debug.LogError($"[EntityCreator] Failed to send entity creation command: {e.Message}");
        }
    }

    Material GetMaterialForShape(string shapeType)
    {
        switch (shapeType.ToLower())
        {
            case "box":
            case "cube":
                return boxMaterial;
            case "sphere":
                return sphereMaterial;
            case "cylinder":
                return cylinderMaterial;
            default:
                return null;
        }
    }

    MaterialData ExtractMaterialData(Material material)
    {
        if (material == null) return null;

        MaterialData data = new MaterialData();
        data.name = material.name;

        // Extract color
        Color color = material.color;
        data.color = new float[] { color.r, color.g, color.b, color.a };

        // Extract metallic and smoothness
        if (material.HasProperty("_Metallic"))
        {
            data.metallic = material.GetFloat("_Metallic");
        }
        else
        {
            data.metallic = 0.0f;
        }

        if (material.HasProperty("_Glossiness"))
        {
            data.smoothness = material.GetFloat("_Glossiness");
        }
        else if (material.HasProperty("_Smoothness"))
        {
            data.smoothness = material.GetFloat("_Smoothness");
        }
        else
        {
            data.smoothness = 0.5f;
        }

        return data;
    }

    // Create entity command data structure
    [System.Serializable]
    public class CreateEntityCommand
    {
        public string shape_type;
        public float[] position;
        public float size;
        public MaterialData material;
    }

    // Material data structure
    [System.Serializable]
    public class MaterialData
    {
        public string name;
        public float[] color;  // RGBA color values
        public float metallic;  // Metallic value (0-1)
        public float smoothness;  // Smoothness value (0-1)
    }
}
