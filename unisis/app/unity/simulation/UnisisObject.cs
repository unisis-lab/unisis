using UnityEngine;

/// <summary>
/// Attached to Unisis-synced entity roots. Holds tags from Python (register_entity_tags).
/// Name is from the host GameObject (gameObject.name), not duplicated here.
/// </summary>
public class UnisisObject : MonoBehaviour
{
    /// <summary>
    /// Tags sent from unisis (plugin.register_entity_tags). Can be multiple labels, e.g. ["robot", "g1"].
    /// </summary>
    public string[] tags = new string[0];

    /// <summary>
    /// Display name of this entity; same as gameObject.name.
    /// </summary>
    public string Name => gameObject.name;
}
