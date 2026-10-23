using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Interpolates local poses toward the latest targets from Python SceneState updates.
/// </summary>
public sealed class UnisisPoseSmoother
{
    sealed class Entry
    {
        public Transform Transform;
        public Vector3 StartLocalPos;
        public Quaternion StartLocalRot;
        public Vector3 TargetLocalPos;
        public Quaternion TargetLocalRot;
        public float StartTime;
    }

    readonly Dictionary<int, Entry> _entries = new Dictionary<int, Entry>();
    readonly List<int> _staleIds = new List<int>();

    public bool Enabled { get; set; } = true;
    public float SmoothDurationSeconds { get; set; } = 0.2f;

    public void SetLocalPose(Transform transform, Vector3 targetLocalPos, Quaternion targetLocalRot)
    {
        if (transform == null)
            return;

        int id = transform.GetInstanceID();
        // A settled/static streamed object must not dirty the render hierarchy every frame.
        if (transform.localPosition.Equals(targetLocalPos) && transform.localRotation.Equals(targetLocalRot))
        {
            _entries.Remove(id);
            return;
        }
        if (!Enabled || SmoothDurationSeconds <= 0f)
        {
            if (!transform.localPosition.Equals(targetLocalPos)) transform.localPosition = targetLocalPos;
            if (!transform.localRotation.Equals(targetLocalRot)) transform.localRotation = targetLocalRot;
            _entries.Remove(id);
            return;
        }
        bool existing = _entries.TryGetValue(id, out Entry entry) && entry.Transform == transform;
        if (!existing)
        {
            entry = new Entry { Transform = transform };
            _entries[id] = entry;
        }

        // Identical packets keep the existing deadline instead of restarting SmoothStep.
        if (existing && entry.TargetLocalPos.Equals(targetLocalPos) && entry.TargetLocalRot.Equals(targetLocalRot))
            return;
        entry.StartLocalPos = transform.localPosition;
        entry.StartLocalRot = transform.localRotation;
        entry.TargetLocalPos = targetLocalPos;
        entry.TargetLocalRot = targetLocalRot;
        entry.StartTime = Time.time;
    }

    public void SnapLocalPose(Transform transform, Vector3 targetLocalPos, Quaternion targetLocalRot)
    {
        if (transform == null)
            return;
        transform.localPosition = targetLocalPos;
        transform.localRotation = targetLocalRot;
        _entries.Remove(transform.GetInstanceID());
    }

    public void Tick()
    {
        if (!Enabled || _entries.Count == 0)
            return;

        float now = Time.time;
        float duration = Mathf.Max(SmoothDurationSeconds, 1e-4f);
        _staleIds.Clear();

        foreach (KeyValuePair<int, Entry> kv in _entries)
        {
            Entry entry = kv.Value;
            if (entry.Transform == null)
            {
                _staleIds.Add(kv.Key);
                continue;
            }

            float t = Mathf.Clamp01((now - entry.StartTime) / duration);
            float u = Mathf.SmoothStep(0f, 1f, t);
            var position = Vector3.Lerp(entry.StartLocalPos, entry.TargetLocalPos, u);
            var rotation = Quaternion.Slerp(entry.StartLocalRot, entry.TargetLocalRot, u);
            if (!entry.Transform.localPosition.Equals(position)) entry.Transform.localPosition = position;
            if (!entry.Transform.localRotation.Equals(rotation)) entry.Transform.localRotation = rotation;
            if (t >= 1f) _staleIds.Add(kv.Key);
        }

        for (int i = 0; i < _staleIds.Count; i++)
            _entries.Remove(_staleIds[i]);
    }

    public void Clear()
    {
        _entries.Clear();
    }
}
