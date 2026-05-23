Shader "Unisis/DepthVisualize"
{
    SubShader
    {
        Tags { "RenderType"="Opaque" }
        ZTest Always
        Cull Off
        ZWrite Off
        Pass
        {
            CGPROGRAM
            #pragma vertex vert_img
            #pragma fragment frag
            #pragma multi_compile __ BLIT_SOURCE
            #include "UnityCG.cginc"

            sampler2D _MainTex;
            sampler2D _CameraDepthTexture;
            float _Near;
            float _Far;

            float SampleRawZ(float2 uv)
            {
                #ifdef BLIT_SOURCE
                return tex2D(_MainTex, uv).r;
                #else
                return SAMPLE_DEPTH_TEXTURE(_CameraDepthTexture, uv);
                #endif
            }

            float4 frag(v2f_img i) : SV_Target
            {
                float z = SampleRawZ(i.uv);

                #if defined(UNITY_REVERSED_Z)
                if (z <= 1e-4)
                    return float4(0, 0, 0, 1);
                #else
                if (z >= 1.0 - 1e-4)
                    return float4(0, 0, 0, 1);
                #endif

                float eye = LinearEyeDepth(z);
                float range = max(_Far - _Near, 1e-4);
                float t = saturate((eye - _Near) / range);
                float vis = 1.0 - t;
                return float4(vis, vis, vis, 1);
            }
            ENDCG
        }
    }
    Fallback Off
}
