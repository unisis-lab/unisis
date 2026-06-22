using UnityEngine;
using UnityEngine.Rendering;
using System.Collections;
using System.Runtime.InteropServices;
using System;

/// <summary>
/// Syncs Unity camera rendering to Electron via IOSurface
/// </summary>
public class ElectronTextureSync : MonoBehaviour
{
    [Header("Logging")]
    [Tooltip("If true, prints detailed errors. Keep this off unless debugging Electron texture sync.")]
    public bool verboseErrors = false;

    private int _lastExceptionFrame = -999999;
    private string _lastExceptionMessage = null;
    private bool _disabledDueToException = false;
    private bool _nativePluginReady = false;
    private static bool _globalDisabledLogged = false;
    [Header("Camera Settings")]
    [SerializeField] private Camera targetCamera;
    [SerializeField] private int textureWidth = 1370;
    [SerializeField] private int textureHeight = 980;
    [SerializeField] private bool forceFixedOutputResolution = true;
    [SerializeField] private Vector2Int fixedOutputResolution = new Vector2Int(1920, 1080);
    
    [Header("Sync Settings")]
    [SerializeField] private bool syncOnUpdate = false; // Disabled by default - we sync in OnEndCameraRendering
    [SerializeField] private int targetFPS = 60;
    
    private RenderTexture renderTexture;
    private uint iosurfaceID = 0;
    private float lastSyncTime = 0f;
    private float syncInterval;
    private int renderCount = 0; // For OnRenderImage verification logging
    private bool isCopying = false; // Prevent multiple coroutines from running
    
    // Native Plugin functions
    // On macOS, Unity looks for .bundle files
    // Plugin name should match the bundle name without extension
    #if UNITY_STANDALONE_OSX || UNITY_EDITOR_OSX
        private const string PluginName = "ElectronTextureSync";
    #else
        private const string PluginName = "__Internal";
    #endif
    
    [DllImport(PluginName)]
    private static extern int InitIOSurface(int width, int height);
    
    [DllImport(PluginName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "GetIOSurfaceID")]
    private static extern uint GetIOSurfaceID();

    [DllImport(PluginName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "GetIOSurfaceMachPort")]
    private static extern uint GetIOSurfaceMachPort(); // mach_port_t is uint32_t
    
    [DllImport(PluginName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "GetReceivePort")]
    private static extern uint GetReceivePort(); // Get Unity's receive port for mach_msg
    
    [DllImport(PluginName)]
    private static extern int UpdateIOSurfaceFromTexture(IntPtr texturePtr);
    
    [DllImport(PluginName)]
    private static extern void CleanupIOSurface();
    
    void Start()
    {
        // Get or create camera
        if (targetCamera == null)
        {
            targetCamera = Camera.main;
            if (targetCamera == null)
            {
                targetCamera = FindObjectOfType<Camera>();
            }
        }
        
        if (targetCamera == null)
        {
            Debug.LogError("[ElectronTextureSync] No camera found!");
            enabled = false;
            return;
        }
        
        int outputWidth = textureWidth;
        int outputHeight = textureHeight;
        if (forceFixedOutputResolution)
        {
            outputWidth = Mathf.Max(1, fixedOutputResolution.x);
            outputHeight = Mathf.Max(1, fixedOutputResolution.y);
        }
        else
        {
            // Fallback to game screen size if serialized values are invalid
            if (outputWidth <= 0 || outputHeight <= 0)
            {
                outputWidth = Mathf.Max(1, Screen.width);
                outputHeight = Mathf.Max(1, Screen.height);
            }
        }

        Debug.Log($"[ElectronTextureSync] Output resolution: {outputWidth}x{outputHeight} | Screen={Screen.width}x{Screen.height} | forceFixedOutputResolution={forceFixedOutputResolution}");

        // Create render texture (must match IOSurface format: BGRA8)
        // Use ARGB32 format which maps to BGRA8 in Metal
        renderTexture = new RenderTexture(outputWidth, outputHeight, 24, RenderTextureFormat.ARGB32);
        renderTexture.name = "ElectronSyncRT";
        renderTexture.enableRandomWrite = false;
        renderTexture.autoGenerateMips = false;
        renderTexture.useMipMap = false;
        renderTexture.Create();
        
        // Verify render texture is created and has valid native texture
        if (renderTexture.IsCreated())
        {
            IntPtr nativePtr = renderTexture.GetNativeTexturePtr();
            Debug.Log($"[ElectronTextureSync] RenderTexture created: {outputWidth}x{outputHeight}, NativePtr: {nativePtr}");
        }
        else
        {
            Debug.LogError("[ElectronTextureSync] Failed to create RenderTexture!");
        }
        
        if (!renderTexture.IsCreated())
        {
            Debug.LogError("[ElectronTextureSync] Failed to create RenderTexture!");
            enabled = false;
            return;
        }
        
        // DON'T set camera.targetTexture - we'll use RenderPipelineManager callback (URP) or OnRenderImage (Built-in)
        // This allows camera to still render to screen
        
        // Check if using URP (only on macOS where IOSurface is supported)
#if UNITY_EDITOR || UNITY_STANDALONE_OSX
        bool isURP = GraphicsSettings.currentRenderPipeline != null;
        if (isURP)
        {
            Debug.Log($"[ElectronTextureSync] Using URP - will use RenderPipelineManager.endCameraRendering callback");
            RenderPipelineManager.endCameraRendering += OnEndCameraRendering;
        }
        else
        {
            Debug.Log($"[ElectronTextureSync] Using Built-in Pipeline - will use OnRenderImage");
            // CRITICAL: OnRenderImage only works if this script is attached to the Camera!
            if (this.gameObject != targetCamera.gameObject)
            {
                Debug.LogWarning($"[ElectronTextureSync] Script is not attached to Camera! OnRenderImage will not be called. " +
                               $"Script is on: {this.gameObject.name}, Camera is on: {targetCamera.gameObject.name}. " +
                               $"Please attach ElectronTextureSync to the Camera GameObject.");
            }
            else
            {
                Debug.Log($"[ElectronTextureSync] Script correctly attached to Camera: {targetCamera.gameObject.name}");
            }
        }
#else
        // On non-macOS platforms, just log that this feature is not supported
        Debug.LogWarning($"[ElectronTextureSync] IOSurface sharing is only supported on macOS platforms");
#endif
        
        // Calculate sync interval
        syncInterval = 1f / targetFPS;
        
        // Initialize IOSurface (native plugin). In Editor / some setups this DLL may not exist.
        int result = 0;
        try
        {
            result = InitIOSurface(outputWidth, outputHeight);
        }
        catch (DllNotFoundException e)
        {
            LogNativePluginUnavailableOnce();
            enabled = false;
            return;
        }
        catch (Exception e)
        {
            if (!_globalDisabledLogged)
            {
                if (verboseErrors)
                    Debug.LogWarning($"[ElectronTextureSync] InitIOSurface failed (disabling): {e.GetType().Name}: {e.Message}");
                _globalDisabledLogged = true;
            }
            enabled = false;
            return;
        }
        if (result == 1)
        {
            _nativePluginReady = true;
            iosurfaceID = GetIOSurfaceID();
            uint machPort = GetIOSurfaceMachPort();
            uint receivePort = GetReceivePort();
            
            // Get Unity process ID for debugging
            int processId = System.Diagnostics.Process.GetCurrentProcess().Id;
            string serviceName = $"com.genesis.unity.iosurface.{processId}";
            
            if (machPort == 0)
            {
                Debug.LogError($"[ElectronTextureSync] CRITICAL: Mach Port is 0! Cross-process sharing will fail!");
                Debug.LogError($"[ElectronTextureSync] IOSurface ID: {iosurfaceID}, but Mach Port creation failed!");
                Debug.LogError($"[ElectronTextureSync] Unity PID: {processId}, Bootstrap service name: {serviceName}");
            }
            else
            {
                Debug.Log($"[ElectronTextureSync] Success: {outputWidth}x{outputHeight}, IOSurface ID: {iosurfaceID}, Mach Port: {machPort}");
                Debug.Log($"[ElectronTextureSync] Unity PID: {processId}, Bootstrap service name: {serviceName}");
                Debug.Log($"[ElectronTextureSync] Receive Port (for mach_msg): {receivePort}");
                if (receivePort == 0)
                {
                    Debug.LogError($"[ElectronTextureSync] ERROR: Receive Port is 0! mach_msg server not started!");
                }
                else
                {
                    Debug.Log($"[ElectronTextureSync] mach_msg server should be running. Electron should lookup service: {serviceName}");
                }
            }
            
            // Always write to file (even if mach port is 0, for debugging)
            WriteIOSurfaceIDToFile(iosurfaceID, machPort);
            
            // Check bootstrap registration status
            CheckBootstrapRegistration(processId, serviceName);
        }
        else
        {
            Debug.LogError("[ElectronTextureSync] Failed to initialize IOSurface!");
            enabled = false;
        }
    }
    
    void Update()
    {
        if (!syncOnUpdate) return;
        
        // Sync at target FPS
        if (Time.time - lastSyncTime >= syncInterval)
        {
            SyncTexture();
            lastSyncTime = Time.time;
        }
    }
    
#if UNITY_EDITOR || UNITY_STANDALONE_OSX
    // URP callback - called after camera finishes rendering
    void OnEndCameraRendering(ScriptableRenderContext context, Camera camera)
    {
        // Only process our target camera
        if (camera != targetCamera) return;

        if (renderTexture != null && renderTexture.IsCreated() && !isCopying)
        {
            // In URP, after camera rendering, we need to copy from the camera's output
            // Use coroutine but limit to one at a time to prevent performance issues
            isCopying = true;
            StartCoroutine(CopyCameraOutputAfterFrame());
        }
    }
#endif
    
    System.Collections.IEnumerator CopyCameraOutputAfterFrame()
    {
        // Wait for end of frame to ensure camera rendering is complete
        yield return new WaitForEndOfFrame();
        
        // Now copy from the camera's active render target to our texture
        // In URP, we can use Graphics.Blit from BuiltinRenderTextureType.CameraTarget
        // But this might not work if camera is rendering to screen
        // So we'll try a different approach: render camera again to our texture
        if (targetCamera != null && renderTexture != null && renderTexture.IsCreated())
        {
            RenderTexture originalTarget = targetCamera.targetTexture;
            
            // Temporarily set our texture as target
            targetCamera.targetTexture = renderTexture;
            
            // Render camera to our texture (this is a second render, but necessary for URP)
            targetCamera.Render();
            
            // Restore original target
            targetCamera.targetTexture = originalTarget;
            
            // Sync to IOSurface
            SyncTexture();
        }
        
        // Allow next copy
        isCopying = false;
    }
    
    // Built-in Pipeline callback - called during camera rendering
    void OnRenderImage(RenderTexture source, RenderTexture destination)
    {
        // Copy to destination (screen)
        Graphics.Blit(source, destination);
        
        // Also copy to our render texture for Electron sync
        if (renderTexture != null && renderTexture.IsCreated())
        {
            Graphics.Blit(source, renderTexture);
            
            // Verify source has content (log first few times)
            if (renderCount < 3)
            {
                RenderTexture.active = renderTexture;
                Texture2D tempTex = new Texture2D(1, 1, TextureFormat.RGBA32, false);
                tempTex.ReadPixels(new Rect(0, 0, 1, 1), 0, 0);
                tempTex.Apply();
                Color pixel = tempTex.GetPixel(0, 0);
                Debug.Log($"[ElectronTextureSync] OnRenderImage (Built-in) #{renderCount}: Source copied to renderTexture, sample pixel: R={pixel.r:F3} G={pixel.g:F3} B={pixel.b:F3} A={pixel.a:F3}");
                RenderTexture.active = null;
                Destroy(tempTex);
                renderCount++;
            }
            
            SyncTexture();
        }
        else
        {
            if (Time.frameCount <= 5)
            {
                Debug.LogWarning($"[ElectronTextureSync] OnRenderImage: renderTexture is null or not created!");
            }
        }
    }
    
    
    /// <summary>
    /// Sync RenderTexture to IOSurface
    /// </summary>
    public void SyncTexture()
    {
        if (renderTexture == null || !renderTexture.IsCreated())
        {
            return;
        }

        if (_disabledDueToException)
        {
            return;
        }
        
        // Get native texture pointer
        try
        {
            IntPtr texturePtr = renderTexture.GetNativeTexturePtr();
            if (texturePtr == IntPtr.Zero)
            {
                return;
            }
            
            // Update IOSurface from Unity texture
            int result = UpdateIOSurfaceFromTexture(texturePtr);
            // Only log errors occasionally (not every frame)
            if (result != 1 && Time.frameCount % 300 == 0) // Log error every 5 seconds max
            {
                Debug.LogWarning($"[ElectronTextureSync] Failed to update IOSurface: {result} (frame {Time.frameCount})");
            }
        }
        catch (System.Exception e)
        {
            // Hard stop: if this starts throwing, it will spam the console and make the app unusable.
            // Default behavior: log once then disable this component.
            string msg = e.Message ?? e.GetType().Name;

            if (!verboseErrors)
            {
                if (!_disabledDueToException)
                {
                    // Multiple cameras may have this component; only print one global disable log.
                    if (!_globalDisabledLogged)
                    {
                        Debug.LogError($"[ElectronTextureSync] Exception during sync (disabling ElectronTextureSync): {msg}");
                        _globalDisabledLogged = true;
                    }
                    _disabledDueToException = true;
                    enabled = false;
                }
                return;
            }

            // Verbose mode: still rate-limit.
            bool shouldLog =
                _lastExceptionMessage == null ||
                _lastExceptionMessage != msg ||
                (Time.frameCount - _lastExceptionFrame) >= 300;

            if (shouldLog)
            {
                Debug.LogError($"[ElectronTextureSync] Exception during sync: {msg}");
                _lastExceptionFrame = Time.frameCount;
                _lastExceptionMessage = msg;
            }
        }
    }
    
    /// <summary>
    /// Write IOSurface ID and Mach Port to file for Electron IPC
    /// </summary>
    private void WriteIOSurfaceIDToFile(uint surfaceID, uint machPort)
    {
        try
        {
            // Get Unity process ID
            int processId = System.Diagnostics.Process.GetCurrentProcess().Id;
            
            // Write to system temp directory (more reliable for cross-process access)
            string systemTemp = System.IO.Path.GetTempPath();
            string filePath = System.IO.Path.Combine(systemTemp, "unity_iosurface_id.txt");
            // Format: "SurfaceID:MachPort:ProcessID"
            System.IO.File.WriteAllText(filePath, $"{surfaceID}:{machPort}:{processId}");
            Debug.Log($"[ElectronTextureSync] IOSurface ID, Mach Port, and PID written to: {filePath} (PID: {processId})");
            
            // Also write to Unity temp cache (backup)
            string unityCachePath = System.IO.Path.Combine(Application.temporaryCachePath, "unity_iosurface_id.txt");
            System.IO.File.WriteAllText(unityCachePath, $"{surfaceID}:{machPort}:{processId}");
        }
        catch (System.Exception e)
        {
            Debug.LogError($"[ElectronTextureSync] Failed to write IOSurface ID: {e.Message}");
        }
    }
    
    /// <summary>
    /// Check bootstrap registration status by reading status files
    /// </summary>
    private void CheckBootstrapRegistration(int processId, string serviceName)
    {
        try
        {
            string systemTemp = System.IO.Path.GetTempPath();
            string successFile = System.IO.Path.Combine(systemTemp, "unity_bootstrap_success.txt");
            string errorFile = System.IO.Path.Combine(systemTemp, "unity_bootstrap_error.txt");
            
            // Check for success file
            if (System.IO.File.Exists(successFile))
            {
                string content = System.IO.File.ReadAllText(successFile);
                Debug.Log($"[ElectronTextureSync] Bootstrap registration SUCCESS: {content}");
            }
            // Check for error file
            else if (System.IO.File.Exists(errorFile))
            {
                string content = System.IO.File.ReadAllText(errorFile);
                Debug.LogError($"[ElectronTextureSync] Bootstrap registration FAILED: {content}");
                Debug.LogError($"[ElectronTextureSync] This may be due to macOS permissions or Unity Editor limitations.");
                Debug.LogError($"[ElectronTextureSync] Service name: {serviceName}, PID: {processId}");
            }
            else
            {
                Debug.LogWarning($"[ElectronTextureSync] Bootstrap registration status unknown (no status file found)");
                Debug.LogWarning($"[ElectronTextureSync] Service name: {serviceName}, PID: {processId}");
            }
        }
        catch (System.Exception e)
        {
            Debug.LogWarning($"[ElectronTextureSync] Failed to check bootstrap registration status: {e.Message}");
        }
    }
    
    static void LogNativePluginUnavailableOnce()
    {
        if (_globalDisabledLogged)
            return;
        _globalDisabledLogged = true;
        Debug.Log("[ElectronTextureSync] Electron native plugin not loaded — texture sync skipped (normal outside Electron shell).");
    }

    void SafeCleanupIOSurface()
    {
        if (!_nativePluginReady)
            return;
        try
        {
            CleanupIOSurface();
        }
        catch (DllNotFoundException)
        {
            _nativePluginReady = false;
        }
        catch (Exception e)
        {
            if (verboseErrors)
                Debug.LogWarning($"[ElectronTextureSync] CleanupIOSurface failed: {e.Message}");
            _nativePluginReady = false;
        }
    }

    void OnDestroy()
    {
        // Unsubscribe from URP callbacks
#if UNITY_EDITOR || UNITY_STANDALONE_OSX
        RenderPipelineManager.endCameraRendering -= OnEndCameraRendering;
#endif
        
        // Don't need to clear targetTexture since we never set it
        // if (targetCamera != null)
        // {
        //     targetCamera.targetTexture = null;
        // }
        
        if (renderTexture != null)
        {
            renderTexture.Release();
            Destroy(renderTexture);
        }
        
        SafeCleanupIOSurface();
    }
    
    void OnApplicationQuit()
    {
        SafeCleanupIOSurface();
    }
}
