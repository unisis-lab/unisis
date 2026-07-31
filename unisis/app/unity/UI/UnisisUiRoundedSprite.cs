using UnityEngine;

/// <summary>Runtime 9-slice rounded-rect sprites for overlay UI (no asset required).</summary>
public static class UnisisUiRoundedSprite
{
    const int TexWidth = 128;
    const int TexHeight = 64;
    const int CornerRadius = 14;
    const int BorderPixels = 2;

    static Sprite s_fillSprite;
    static Sprite s_borderSprite;

    public static Sprite GetFillSprite()
    {
        if (s_fillSprite == null)
        {
            s_fillSprite = CreateSprite(
                new Color(0f, 0f, 0f, 0.62f),
                Color.clear,
                includeBorder: false);
        }
        return s_fillSprite;
    }

    public static Sprite GetBorderSprite()
    {
        if (s_borderSprite == null)
        {
            s_borderSprite = CreateSprite(
                Color.clear,
                new Color(1f, 1f, 1f, 0.95f),
                includeBorder: true);
        }
        return s_borderSprite;
    }

    static Sprite CreateSprite(Color fill, Color border, bool includeBorder)
    {
        var tex = new Texture2D(TexWidth, TexHeight, TextureFormat.RGBA32, false)
        {
            wrapMode = TextureWrapMode.Clamp,
            filterMode = FilterMode.Bilinear,
            hideFlags = HideFlags.HideAndDontSave,
        };

        for (int y = 0; y < TexHeight; y++)
        {
            for (int x = 0; x < TexWidth; x++)
            {
                bool inside = IsInsideRoundedRect(x, y, TexWidth, TexHeight, CornerRadius);
                if (!inside)
                {
                    tex.SetPixel(x, y, Color.clear);
                    continue;
                }

                bool onBorder = includeBorder && IsOnBorder(x, y, TexWidth, TexHeight, CornerRadius, BorderPixels);
                tex.SetPixel(x, y, onBorder ? border : fill);
            }
        }

        tex.Apply(false, true);
        var sliceBorder = new Vector4(CornerRadius, CornerRadius, CornerRadius, CornerRadius);
        return Sprite.Create(
            tex,
            new Rect(0f, 0f, TexWidth, TexHeight),
            new Vector2(0.5f, 0.5f),
            100f,
            0,
            SpriteMeshType.FullRect,
            sliceBorder);
    }

    static bool IsInsideRoundedRect(int x, int y, int width, int height, int radius)
    {
        if (x < radius && y < radius)
            return (x - radius) * (x - radius) + (y - radius) * (y - radius) <= radius * radius;
        if (x >= width - radius && y < radius)
        {
            int dx = x - (width - radius - 1);
            return dx * dx + (y - radius) * (y - radius) <= radius * radius;
        }
        if (x < radius && y >= height - radius)
        {
            int dy = y - (height - radius - 1);
            return (x - radius) * (x - radius) + dy * dy <= radius * radius;
        }
        if (x >= width - radius && y >= height - radius)
        {
            int dx = x - (width - radius - 1);
            int dy = y - (height - radius - 1);
            return dx * dx + dy * dy <= radius * radius;
        }
        return true;
    }

    static bool IsOnBorder(int x, int y, int width, int height, int radius, int border)
    {
        if (!IsInsideRoundedRect(x, y, width, height, radius))
            return false;

        int innerW = width - border * 2;
        int innerH = height - border * 2;
        if (innerW <= 0 || innerH <= 0)
            return true;

        int ix = x - border;
        int iy = y - border;
        if (ix < 0 || iy < 0 || ix >= innerW || iy >= innerH)
            return true;

        return !IsInsideRoundedRect(ix, iy, innerW, innerH, Mathf.Max(1, radius - border));
    }
}
