Shader "Unisis/DepthReplacement"
{
    // Used by CameraSensorDepthBlit: second camera pass writes linear eye-depth grayscale to a color RT.
    SubShader
    {
        Tags { "RenderType"="Opaque" "Queue"="Geometry" }
        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"

            float _VisNear;
            float _VisFar;

            struct appdata
            {
                float4 vertex : POSITION;
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                float eyeDepth : TEXCOORD0;
            };

            v2f vert(appdata v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                float3 viewPos = mul(UNITY_MATRIX_MV, v.vertex).xyz;
                o.eyeDepth = -viewPos.z;
                return o;
            }

            float4 frag(v2f i) : SV_Target
            {
                float t = saturate((i.eyeDepth - _VisNear) / max(_VisFar - _VisNear, 1e-4));
                float vis = 1.0 - t;
                return float4(vis, vis, vis, 1);
            }
            ENDCG
        }
    }

    SubShader
    {
        Tags { "RenderType"="TransparentCutout" "Queue"="AlphaTest" }
        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"

            float _VisNear;
            float _VisFar;

            struct appdata
            {
                float4 vertex : POSITION;
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                float eyeDepth : TEXCOORD0;
            };

            v2f vert(appdata v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                float3 viewPos = mul(UNITY_MATRIX_MV, v.vertex).xyz;
                o.eyeDepth = -viewPos.z;
                return o;
            }

            float4 frag(v2f i) : SV_Target
            {
                float t = saturate((i.eyeDepth - _VisNear) / max(_VisFar - _VisNear, 1e-4));
                float vis = 1.0 - t;
                return float4(vis, vis, vis, 1);
            }
            ENDCG
        }
    }

    Fallback Off
}
