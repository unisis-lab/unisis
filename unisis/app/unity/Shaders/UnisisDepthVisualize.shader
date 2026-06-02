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
            float _ClipNear;
            float _ClipFar;
            float _VisNear;
            float _VisFar;

            float SampleRawZ(float2 uv)
            {
                #ifdef BLIT_SOURCE
                return tex2D(_MainTex, uv).r;
                #else
                return SAMPLE_DEPTH_TEXTURE(_CameraDepthTexture, uv);
                #endif
            }

            float EyeDepthFromHardwareZ(float z)
            {
                #if defined(UNITY_REVERSED_Z)
                return _ClipNear * _ClipFar / (_ClipFar - z * (_ClipFar - _ClipNear));
                #else
                return _ClipNear * _ClipFar / (_ClipNear + z * (_ClipFar - _ClipNear));
                #endif
            }

            float4 frag(v2f_img i) : SV_Target
            {
                float z = SampleRawZ(i.uv);

                #if defined(UNITY_REVERSED_Z)
                if (z <= 0.00001)
                    return float4(0, 0, 0, 1);
                #else
                if (z >= 0.99999)
                    return float4(0, 0, 0, 1);
                #endif

                float eye = EyeDepthFromHardwareZ(z);
                float range = max(_VisFar - _VisNear, 1e-4);
                float t = saturate((eye - _VisNear) / range);
                float vis = 1.0 - t;
                return float4(vis, vis, vis, 1);
            }
            ENDCG
        }
    }
    Fallback Off
}
