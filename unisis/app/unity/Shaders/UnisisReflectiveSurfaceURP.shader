Shader "Unisis/ReflectiveSurfaceURP"
{
    Properties
    {
        [MainTexture] _BaseMap("Albedo", 2D) = "white" {}
        [MainColor] _BaseColor("Color", Color) = (1, 1, 1, 1)
        [Normal] _BumpMap("Normal Map", 2D) = "bump" {}
        _BumpScale("Normal Scale", Float) = 1.0
        _Metallic("Metallic", Range(0, 1)) = 0.0
        _Smoothness("Smoothness", Range(0, 1)) = 0.5
        [HDR] _EmissionColor("Emission", Color) = (0, 0, 0, 0)
        [NoScaleOffset] _EmissionMap("Emission Map", 2D) = "white" {}
        _ReflectionTex("Planar Reflection", 2D) = "black" {}
        _ReflectionStrength("Reflection Strength", Range(0, 1)) = 0.85
        _DebugReflectionOnly("Debug Reflection Only", Float) = 0
    }
    SubShader
    {
        Tags
        {
            "RenderType" = "Opaque"
            "RenderPipeline" = "UniversalPipeline"
            "Queue" = "Geometry"
        }

        Pass
        {
            Name "ForwardLit"
            Tags { "LightMode" = "UniversalForward" }
            ZWrite On
            ZTest LEqual
            Cull Back

            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma shader_feature_local _NORMALMAP
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE
            #pragma multi_compile_fragment _ _SHADOWS_SOFT
            #pragma multi_compile _ _ADDITIONAL_LIGHTS_VERTEX _ADDITIONAL_LIGHTS
            #pragma multi_compile_fragment _ _ADDITIONAL_LIGHT_SHADOWS

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"

            TEXTURE2D(_BaseMap);
            SAMPLER(sampler_BaseMap);
            TEXTURE2D(_BumpMap);
            SAMPLER(sampler_BumpMap);
            TEXTURE2D(_EmissionMap);
            SAMPLER(sampler_EmissionMap);
            TEXTURE2D(_ReflectionTex);
            SAMPLER(sampler_ReflectionTex);

            CBUFFER_START(UnityPerMaterial)
                float4 _BaseMap_ST;
                half4 _BaseColor;
                half _BumpScale;
                half _Metallic;
                half _Smoothness;
                half4 _EmissionColor;
            CBUFFER_END

            // Per-frame overrides via MaterialPropertyBlock (must stay outside UnityPerMaterial).
            float _ReflectionStrength;
            float _DebugReflectionOnly;
            float4x4 _ReflectionView;
            float4x4 _ReflectionProj;

            struct Attributes
            {
                float4 positionOS : POSITION;
                float3 normalOS : NORMAL;
                float4 tangentOS : TANGENT;
                float2 uv : TEXCOORD0;
            };

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float2 uv : TEXCOORD0;
                float3 positionWS : TEXCOORD1;
                float3 normalWS : TEXCOORD2;
                float4 tangentWS : TEXCOORD3;
                float4 shadowCoord : TEXCOORD4;
            };

            Varyings Vert(Attributes input)
            {
                Varyings o;
                VertexPositionInputs posInputs = GetVertexPositionInputs(input.positionOS.xyz);
                VertexNormalInputs normInputs = GetVertexNormalInputs(input.normalOS, input.tangentOS);

                o.positionCS = posInputs.positionCS;
                o.positionWS = posInputs.positionWS;
                o.uv = TRANSFORM_TEX(input.uv, _BaseMap);
                o.normalWS = normInputs.normalWS;
                o.tangentWS = float4(normInputs.tangentWS, input.tangentOS.w);
                o.shadowCoord = GetShadowCoord(posInputs);
                return o;
            }

            half3 SampleNormalWS(Varyings input, half2 uv)
            {
                half3 normalWS = normalize(input.normalWS);
                #if defined(_NORMALMAP)
                half3 tangentWS = input.tangentWS.xyz;
                if (dot(tangentWS, tangentWS) >= 1e-4)
                {
                    tangentWS = normalize(tangentWS);
                    half3 bitangentWS = cross(normalWS, tangentWS) * input.tangentWS.w;
                    half3 normalTS = UnpackNormalScale(SAMPLE_TEXTURE2D(_BumpMap, sampler_BumpMap, uv), _BumpScale);
                    return normalize(TransformTangentToWorld(normalTS, half3x3(tangentWS, bitangentWS, normalWS)));
                }
                #endif
                return normalWS;
            }

            // Per-pixel projective UV reduces triangle banding when the camera pulls back.
            half3 SampleReflection(float3 positionWS, out half coverage)
            {
                float4 viewPos = mul(_ReflectionView, float4(positionWS, 1.0));
                float4 reflectionProj = mul(_ReflectionProj, viewPos);
                float w = max(reflectionProj.w, 1e-5);
                float2 uv = reflectionProj.xy / w * 0.5 + 0.5;
                #if UNITY_UV_STARTS_AT_TOP
                uv.y = 1.0 - uv.y;
                #endif

                half2 edge = saturate((uv - 0.002h) / 0.04h) * saturate((0.998h - uv) / 0.04h);
                coverage = edge.x * edge.y;
                uv = saturate(uv);
                return SAMPLE_TEXTURE2D(_ReflectionTex, sampler_ReflectionTex, uv).rgb;
            }

            void AccumulateLight(
                Light light,
                half3 albedo,
                half3 specColor,
                half3 normalWS,
                half3 viewDirWS,
                half specPow,
                inout half3 diffuse,
                inout half3 specular,
                inout half shadowWeighted,
                inout half shadowWeight)
            {
                half atten = light.distanceAttenuation * light.shadowAttenuation;
                half NdotL = saturate(dot(normalWS, light.direction));
                half weight = NdotL * atten;
                if (weight <= 1e-5h)
                    return;

                diffuse += albedo * light.color * weight;
                half3 halfDir = normalize(light.direction + viewDirWS);
                half NdotH = saturate(dot(normalWS, halfDir));
                half spec = pow(NdotH, specPow) * _Smoothness;
                specular += specColor * light.color * spec * atten;

                shadowWeighted += light.shadowAttenuation * NdotL * light.distanceAttenuation;
                shadowWeight += NdotL * light.distanceAttenuation;
            }

            half4 Frag(Varyings input) : SV_Target
            {
                half reflCoverage;
                half3 reflection = SampleReflection(input.positionWS, reflCoverage);
                if (_DebugReflectionOnly > 0.5h)
                    return half4(reflection, 1.0h);

                half4 albedo = SAMPLE_TEXTURE2D(_BaseMap, sampler_BaseMap, input.uv) * _BaseColor;
                half3 normalWS = SampleNormalWS(input, input.uv);
                float3 positionWS = input.positionWS;
                half3 viewDirWS = normalize(GetWorldSpaceViewDir(positionWS));
                half specPow = exp2(10 * _Smoothness + 1);
                half3 specColor = lerp(half3(0.04h, 0.04h, 0.04h), albedo.rgb, _Metallic);

                half3 ambient = SampleSH(normalWS);
                half3 diffuse = albedo.rgb * ambient;
                half3 specular = half3(0.0h, 0.0h, 0.0h);
                half shadowWeighted = 0.0h;
                half shadowWeight = 0.0h;

                Light mainLight = GetMainLight(input.shadowCoord);
                AccumulateLight(
                    mainLight, albedo.rgb, specColor, normalWS, viewDirWS, specPow,
                    diffuse, specular, shadowWeighted, shadowWeight);

                #if defined(_ADDITIONAL_LIGHTS)
                uint additionalLightCount = GetAdditionalLightsCount();
                LIGHT_LOOP_BEGIN(additionalLightCount)
                    Light light = GetAdditionalLight(lightIndex, positionWS);
                    AccumulateLight(
                        light, albedo.rgb, specColor, normalWS, viewDirWS, specPow,
                        diffuse, specular, shadowWeighted, shadowWeight);
                LIGHT_LOOP_END
                #endif

                half3 emission = SAMPLE_TEXTURE2D(_EmissionMap, sampler_EmissionMap, input.uv).rgb * _EmissionColor.rgb;
                half3 lit = diffuse + specular + emission;

                half shadow = shadowWeight > 1e-4h ? (shadowWeighted / shadowWeight) : 1.0h;
                half reflShade = lerp(0.38h, 1.0h, shadow);
                half strength = saturate(_ReflectionStrength);
                half3 color = lerp(lit, reflection * reflShade, strength * reflCoverage);
                return half4(color, 1.0h);
            }
            ENDHLSL
        }
    }
    Fallback Off
}
