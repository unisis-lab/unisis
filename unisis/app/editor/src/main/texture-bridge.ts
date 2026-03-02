import * as path from 'path';
import * as fs from 'fs';

// Native Module type definition for texture renderer
interface TextureRendererNative {
  initTextureRenderer(width: number, height: number): number;
  getIOSurfaceID(): number;
  cleanupTextureRenderer(): void;
}

/**
 * Texture Renderer Bridge
 * 
 * Handles texture rendering for Unity view area
 */
export class TextureBridge {
  private initialized = false;
  private nativeRenderer: TextureRendererNative | null = null;
  private iosurfaceID: number = 0;

  constructor() {
    this.loadNativeModule();
  }

  /**
   * Load Native Module
   */
  private loadNativeModule(): void {
    try {
      if (process.platform === 'darwin') {
        const possiblePaths = [
          path.join(__dirname, '../../native/darwin/build/Release/texture_renderer.node'),
          path.join(__dirname, '../../../native/darwin/build/Release/texture_renderer.node'),
          path.join(process.cwd(), 'native/darwin/build/Release/texture_renderer.node'),
        ];
        
        let nativePath = '';
        for (const p of possiblePaths) {
          if (fs.existsSync(p)) {
            nativePath = p;
            break;
          }
        }
        
        if (nativePath) {
          this.nativeRenderer = require(nativePath) as TextureRendererNative;
          console.log('Texture renderer native module loaded successfully');
        } else {
          console.warn('Texture renderer native module not found, please compile first');
          console.warn('Run: cd native/darwin && npx node-gyp rebuild --binding=texture-binding.gyp');
        }
      } else {
        console.warn('Current platform does not support texture rendering:', process.platform);
      }
    } catch (error) {
      console.error('Failed to load texture renderer native module:', error);
    }
  }

  /**
   * Initialize texture renderer
   * @param width Texture width
   * @param height Texture height
   */
  init(width: number, height: number): boolean {
    if (this.initialized) {
      console.log('Texture renderer already initialized');
      return true;
    }

    if (!this.nativeRenderer) {
      console.error('Native module not loaded, cannot initialize texture renderer');
      return false;
    }

    const result = this.nativeRenderer.initTextureRenderer(width, height);
    if (result === 1) {
      this.initialized = true;
      this.iosurfaceID = this.nativeRenderer.getIOSurfaceID();
      console.log('Texture renderer initialized:', width, 'x', height, 'IOSurface ID:', this.iosurfaceID);
      return true;
    } else {
      console.error('Texture renderer initialization failed');
      return false;
    }
  }

  /**
   * Get IOSurface ID for Electron sharedTexture API
   */
  getIOSurfaceID(): number {
    if (this.nativeRenderer && this.initialized) {
      this.iosurfaceID = this.nativeRenderer.getIOSurfaceID();
    }
    return this.iosurfaceID;
  }

  /**
   * Read IOSurface ID and Mach Port from Unity's temp file
   */
  readUnityIOSurfaceID(): Promise<{ surfaceID: number; machPort: number }> {
    return new Promise((resolve, reject) => {
      const possiblePaths = [
        path.join(require('os').tmpdir(), 'unity_iosurface_id.txt'),
        path.join(process.env.HOME || '', 'Library', 'Caches', 'unity_iosurface_id.txt'),
      ];
      
      let checked = 0;
      let resolved = false;
      for (const tempPath of possiblePaths) {
        fs.readFile(tempPath, 'utf8', (err, data) => {
          if (resolved) return;
          checked++;
          if (!err && data) {
            const trimmed = data.trim();
            // Format: "ID:MachPort:ProcessID" (preferred), "ID:MachPort", or just "ID"
            const parts = trimmed.split(':');
            const surfaceID = parseInt(parts[0], 10);
            const machPort = parts.length > 1 ? parseInt(parts[1], 10) : 0;
            const unityPid = parts.length > 2 ? parseInt(parts[2], 10) : 0;

            if (!isNaN(surfaceID) && surfaceID > 0) {
              // If file carries PID, ignore stale records from dead Unity processes.
              if (!isNaN(unityPid) && unityPid > 0) {
                try {
                  process.kill(unityPid, 0);
                } catch {
                  // Stale iosurface_id record; keep checking other paths.
                  if (checked >= possiblePaths.length) {
                    resolved = true;
                    resolve({ surfaceID: 0, machPort: 0 });
                  }
                  return;
                }
              }
              resolved = true;
              resolve({ surfaceID, machPort });
              return;
            }
          }
          
          // If all paths checked and none found
          if (checked >= possiblePaths.length) {
            resolved = true;
            resolve({ surfaceID: 0, machPort: 0 });
          }
        });
      }
    });
  }

  /**
   * Cleanup only IOSurface display (so it can be re-initialized with a new surface after Unity reload).
   * Does not touch the texture renderer.
   */
  cleanupIOSurfaceDisplayOnly(): void {
    if (this.iosurfaceDisplay && typeof this.iosurfaceDisplay.cleanupIOSurfaceDisplay === 'function') {
      try {
        this.iosurfaceDisplay.cleanupIOSurfaceDisplay();
        console.log('IOSurface display cleaned up (for reload)');
      } catch (error) {
        console.error('Error cleaning up IOSurface display:', error);
      }
    }
  }

  /**
   * Cleanup texture renderer
   */
  cleanup(): void {
    // Cleanup IOSurface display (native layer and timer) FIRST
    if (this.iosurfaceDisplay && this.iosurfaceDisplay.cleanupIOSurfaceDisplay) {
      try {
        this.iosurfaceDisplay.cleanupIOSurfaceDisplay();
        console.log('IOSurface display cleaned up');
      } catch (error) {
        console.error('Error cleaning up IOSurface display:', error);
      }
    }

    // Then cleanup texture renderer
    if (this.initialized && this.nativeRenderer) {
      this.nativeRenderer.cleanupTextureRenderer();
      this.initialized = false;
      this.iosurfaceID = 0;
      console.log('Texture renderer cleaned up');
    }
  }

  /**
   * Check if texture renderer is ready
   */
  isReady(): boolean {
    return this.initialized;
  }

  private iosurfaceDisplay: any = null;

  /**
   * Initialize IOSurface display from Unity's IOSurface ID or Mach Port
   */
  async initIOSurfaceDisplay(surfaceID: number, machPort: number, width: number, height: number): Promise<boolean> {
    try {
      // Load IOSurface display native module
      const possiblePaths = [
        path.join(__dirname, '../../native/darwin/build/Release/iosurface_display.node'),
        path.join(__dirname, '../../../native/darwin/build/Release/iosurface_display.node'),
        path.join(process.cwd(), 'native/darwin/build/Release/iosurface_display.node'),
      ];
      
      let iosurfaceDisplayPath = '';
      for (const p of possiblePaths) {
        if (fs.existsSync(p)) {
          iosurfaceDisplayPath = p;
          break;
        }
      }
      
      if (!iosurfaceDisplayPath) {
        console.error('IOSurface display native module not found');
        return false;
      }

      this.iosurfaceDisplay = require(iosurfaceDisplayPath) as {
        initIOSurfaceDisplay: (surfaceID: number, width: number, height: number) => number;
        initIOSurfaceDisplayFromMachPort: (machPort: number, width: number, height: number) => number;
        getIOSurfacePixelData: () => { buffer: Buffer; width: number; height: number; bytesPerRow: number } | null;
        unlockIOSurface: () => void;
        createNativeIOSurfaceLayer: (windowId: number, x: number, y: number, width: number, height: number) => any;
        updateNativeIOSurfaceLayerFrame: (layerPtr: any, x: number, y: number, width: number, height: number) => void;
        cleanupIOSurfaceDisplay: () => void;
      };

      // Always use bootstrap_look_up method (native code reads ProcessID from file)
      // The machPort parameter is ignored - native code will lookup from bootstrap server
      const result = this.iosurfaceDisplay.initIOSurfaceDisplayFromMachPort(0, width, height);
      if (result === 1) {
        console.log('IOSurface display initialized for Unity via bootstrap server lookup');
        return true;
      }
      console.error('Failed to initialize IOSurface display via bootstrap server');
      return false;
    } catch (error) {
      console.error('Failed to initialize IOSurface display:', error);
      return false;
    }
  }

  /**
   * Get IOSurface pixel data for display
   */
  getIOSurfacePixelData(): { buffer: Buffer; width: number; height: number; bytesPerRow: number } | null {
    if (!this.iosurfaceDisplay) {
      console.error('iosurfaceDisplay module not loaded!');
      return null;
    }
    try {
      const result = this.iosurfaceDisplay.getIOSurfacePixelData();
      if (!result) {
        console.warn('getIOSurfacePixelData returned null');
      }
      return result;
    } catch (error) {
      console.error('Error calling getIOSurfacePixelData:', error);
      return null;
    }
  }

  /**
   * Create native IOSurface layer for direct rendering (bypasses JS completely)
   */
  createNativeIOSurfaceLayer(windowId: number, x: number, y: number, width: number, height: number): any {
    if (!this.iosurfaceDisplay) {
      console.error('iosurfaceDisplay module not loaded!');
      return null;
    }
    try {
      const layerPtr = this.iosurfaceDisplay.createNativeIOSurfaceLayer(windowId, x, y, width, height);
      if (layerPtr) {
        console.log(`Native IOSurface layer created at (${x}, ${y}) size ${width}x${height}`);
      }
      return layerPtr;
    } catch (error) {
      console.error('Error creating native IOSurface layer:', error);
      return null;
    }
  }

  /**
   * Update native layer frame
   */
  updateNativeIOSurfaceLayerFrame(layerPtr: any, x: number, y: number, width: number, height: number): void {
    if (!this.iosurfaceDisplay || !layerPtr) {
      return;
    }
    try {
      this.iosurfaceDisplay.updateNativeIOSurfaceLayerFrame(layerPtr, x, y, width, height);
    } catch (error) {
      console.error('Error updating native layer frame:', error);
    }
  }

  /**
   * Update native layer zPosition (for menu overlay handling)
   */
  updateNativeIOSurfaceLayerZPosition(zPosition: number): void {
    if (!this.iosurfaceDisplay) {
      return;
    }
    try {
      this.iosurfaceDisplay.updateNativeIOSurfaceLayerZPosition(zPosition);
    } catch (error) {
      console.error('Error updating native layer zPosition:', error);
    }
  }
}

// Native UI Module type definition
interface NativeUINative {
  createNativeUIWindow(windowHandle: Buffer | number, width: number, height: number): any;
  getCenterViewBounds(): { x: number; y: number; width: number; height: number };
  updateNativeUILayout(width: number, height: number): void;
  getLayout(): { leftPanelWidth: number; rightPanelWidth: number; bottomPanelHeight: number };
  setPanelContentURLs(leftPath: string, rightPath: string, resourcesPath: string, consolePath: string): void;
  setIOSurfaceLayerPtr(layerPtr: number | object | null): void;  // object = Napi::External
  setLayerHidden(hidden: boolean): void;
  setLayoutChangeCallback(cb: ((left: number, right: number, bottom: number) => void) | null): void;
  setInputEventCallback(cb: ((jsonMessage: string) => void) | null): void;
  setWebViewMessageCallback(cb: ((jsonMessage: string) => void) | null): void;
  getBottomTabIndex(): number;
  executeJavaScriptInConsole(script: string): void;
  executeJavaScriptInResources(script: string): void;
  executeJavaScriptInLeft(script: string): void;
  openFileWithSystemDefaultApp(filePath: string): void;
  setUnityGameResolution(width: number, height: number): void;
}

/**
 * Native UI Bridge
 * 
 * Handles native UI layout and controls
 */
export class NativeUIBridge {
  private nativeUI: NativeUINative | null = null;

  constructor() {
    this.loadNativeModule();
  }

  /**
   * Load Native Module
   */
  private loadNativeModule(): void {
    try {
      if (process.platform === 'darwin') {
        const possiblePaths = [
          path.join(__dirname, '../../native/darwin/build/Release/native_ui.node'),
          path.join(__dirname, '../../../native/darwin/build/Release/native_ui.node'),
          path.join(process.cwd(), 'native/darwin/build/Release/native_ui.node'),
          path.join(process.cwd(), 'unisis/app/editor/native/darwin/build/Release/native_ui.node'),
          path.join(process.cwd(), 'app/editor/native/darwin/build/Release/native_ui.node'),
        ];
        
        let nativePath = '';
        for (const p of possiblePaths) {
          if (fs.existsSync(p)) {
            nativePath = p;
            break;
          }
        }
        
        if (nativePath) {
          try {
            this.nativeUI = require(nativePath) as NativeUINative;
            console.log('Native UI module loaded successfully from:', nativePath);
          } catch (requireError: any) {
            console.error('Error requiring native UI module:', requireError);
            console.error('Error details:', requireError.message);
            if (requireError.stack) {
              console.error('Stack:', requireError.stack);
            }
          }
        } else {
          console.warn('Native UI module not found. Searched paths:');
          possiblePaths.forEach(p => {
            const exists = fs.existsSync(p);
            console.warn(`  - ${p} ${exists ? '(EXISTS)' : '(NOT FOUND)'}`);
          });
        }
      }
    } catch (error) {
      console.error('Error loading native UI module:', error);
    }
  }

  /**
   * Create native UI window layout
   */
  createNativeUIWindow(windowHandle: Buffer | number, width: number, height: number): any {
    if (!this.nativeUI) {
      console.error('Native UI module not loaded!');
      return null;
    }
    try {
      // Pass the window handle (Buffer or number) directly to native code
      const centerView = this.nativeUI.createNativeUIWindow(windowHandle, width, height);
      if (centerView !== null && centerView !== undefined) {
        console.log(`Native UI window created - Center view pointer: ${centerView}`);
        return centerView; // This is now a number (pointer value), not an object
      }
      return null;
    } catch (error) {
      console.error('Error creating native UI window:', error);
      return null;
    }
  }

  /**
   * Get center view bounds for Unity layer placement
   */
  getCenterViewBounds(): { x: number; y: number; width: number; height: number } | null {
    if (!this.nativeUI) {
      console.warn('Native UI module not loaded, cannot get center view bounds');
      return null;
    }
    try {
      return this.nativeUI.getCenterViewBounds();
    } catch (error) {
      console.error('Error getting center view bounds:', error);
      return null;
    }
  }

  /**
   * Update native UI layout on window resize
   */
  updateNativeUILayout(width: number, height: number): void {
    if (!this.nativeUI) {
      return;
    }
    try {
      this.nativeUI.updateNativeUILayout(width, height);
    } catch (error) {
      console.error('Error updating native UI layout:', error);
    }
  }

  /**
   * Get current layout (from splitters)
   */
  getLayout(): { leftPanelWidth: number; rightPanelWidth: number; bottomPanelHeight: number } | null {
    if (!this.nativeUI) return null;
    try {
      return this.nativeUI.getLayout();
    } catch (error) {
      console.error('Error getting layout:', error);
      return null;
    }
  }

  /**
   * Set panel HTML file paths and create WKWebViews as subviews (left, right, resources, console).
   * Uses native WKWebView so layout follows panel on splitter drag.
   */
  setPanelContentURLs(leftPath: string, rightPath: string, resourcesPath: string, consolePath: string): void {
    if (!this.nativeUI) return;
    try {
      this.nativeUI.setPanelContentURLs(leftPath, rightPath, resourcesPath, consolePath);
    } catch (error) {
      console.error('Error setting panel content URLs:', error);
    }
  }

  /**
   * 设置 3D 层指针，拖拽时在原生侧直接 setFrame，同步更新无延迟
   */
  setIOSurfaceLayerPtr(layerPtr: number | null): void {
    if (!this.nativeUI) return;
    try {
      this.nativeUI.setIOSurfaceLayerPtr(layerPtr ?? null);
    } catch (error) {
      console.error('Error setting IOSurface layer ptr:', error);
    }
  }

  /**
   * Hide or show the 3D layer (e.g. during reload to avoid showing stale frame)
   */
  setLayerHidden(hidden: boolean): void {
    if (!this.nativeUI) return;
    try {
      if (typeof (this.nativeUI as any).setLayerHidden === 'function') {
        (this.nativeUI as any).setLayerHidden(hidden);
      }
    } catch (error) {
      // Silently fail
    }
  }

  /**
   * Register callback when user drags a splitter (left, right, bottomPanelHeight)
   */
  setLayoutChangeCallback(cb: ((left: number, right: number, bottom: number) => void) | null): void {
    if (!this.nativeUI) return;
    try {
      this.nativeUI.setLayoutChangeCallback(cb);
    } catch (error) {
      console.error('Error setting layout change callback:', error);
    }
  }

  getBottomTabIndex(): number {
    if (!this.nativeUI) return 0;
    try {
      return this.nativeUI.getBottomTabIndex();
    } catch (error) {
      console.error('Error getting bottom tab index:', error);
      return 0;
    }
  }

  /**
   * Register callback for input events from native code
   */
  setInputEventCallback(cb: ((jsonMessage: string) => void) | null): void {
    if (!this.nativeUI) return;
    try {
      this.nativeUI.setInputEventCallback(cb);
    } catch (error) {
      console.error('Error setting input event callback:', error);
    }
  }

  setWebViewMessageCallback(cb: ((jsonMessage: string) => void) | null): void {
    if (!this.nativeUI) return;
    try {
      this.nativeUI.setWebViewMessageCallback(cb);
    } catch (error) {
      console.error('Error setting WebView message callback:', error);
    }
  }

  /**
   * Execute JavaScript in console WebView
   */
  executeJavaScriptInConsole(script: string): void {
    if (!this.nativeUI) return;
    try {
      // Check if method exists before calling (native module might not be recompiled)
      if (typeof (this.nativeUI as any).executeJavaScriptInConsole === 'function') {
        this.nativeUI.executeJavaScriptInConsole(script);
      }
      // Silently fail if method doesn't exist
    } catch (error) {
      // Silently fail - don't log to avoid infinite recursion
    }
  }

  /**
   * Execute JavaScript in Resources WebView
   */
  executeJavaScriptInResources(script: string): void {
    if (!this.nativeUI) return;
    try {
      // Check if method exists before calling (native module might not be recompiled)
      if (typeof (this.nativeUI as any).executeJavaScriptInResources === 'function') {
        this.nativeUI.executeJavaScriptInResources(script);
      }
      // Silently fail if method doesn't exist
    } catch (error) {
      // Silently fail - don't log to avoid infinite recursion
    }
  }

  /**
   * Execute JavaScript in left panel (Scene Hierarchy) WebView
   */
  executeJavaScriptInLeft(script: string): void {
    if (!this.nativeUI) return;
    try {
      if (typeof (this.nativeUI as any).executeJavaScriptInLeft === 'function') {
        this.nativeUI.executeJavaScriptInLeft(script);
      }
    } catch (error) {
      // Silently fail
    }
  }

  /**
   * Open file with system default application
   */
  openFileWithSystemDefaultApp(filePath: string): void {
    if (!this.nativeUI) return;
    try {
      // Check if method exists before calling (native module might not be recompiled)
      if (typeof (this.nativeUI as any).openFileWithSystemDefaultApp === 'function') {
        this.nativeUI.openFileWithSystemDefaultApp(filePath);
      }
      // Silently fail if method doesn't exist
    } catch (error) {
      console.error('Error opening file with system default app:', error);
    }
  }

  /**
   * Set Unity game resolution for mouse coordinate conversion (e.g. 1920x1080).
   * Call after Unity IOSurface is connected so clicks map to [0,width] x [0,height].
   */
  setUnityGameResolution(width: number, height: number): void {
    if (!this.nativeUI) return;
    try {
      if (typeof (this.nativeUI as any).setUnityGameResolution === 'function') {
        (this.nativeUI as any).setUnityGameResolution(width, height);
      }
    } catch (error) {
      console.error('Error setting Unity game resolution:', error);
    }
  }
}
