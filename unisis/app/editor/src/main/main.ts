import { app, BrowserWindow, BrowserView, ipcMain, Menu } from 'electron';
import * as path from 'path';
import * as fs from 'fs';
import { UnityBridge } from './unity-bridge';
import { TextureBridge, NativeUIBridge } from './texture-bridge';

let mainWindow: BrowserWindow | null = null;
let unityBridge: UnityBridge | null = null;
let textureBridge: TextureBridge | null = null;
let nativeUIBridge: NativeUIBridge | null = null as NativeUIBridge | null;
let nativeLayerPtr: any = null; // Store native layer pointer for resize updates
let leftPanelBrowserView: BrowserView | null = null; // BrowserView for left panel (Scene Hierarchy)
let rightPanelBrowserView: BrowserView | null = null; // BrowserView for right panel (Inspector)
let resourcesBrowserView: BrowserView | null = null; // BrowserView for Resources tab (contains Scene, Learning, Validation)
let consoleBrowserView: BrowserView | null = null; // BrowserView for Console tab
let textureUpdateInterval: NodeJS.Timeout | null = null; // Store texture update interval timer
let unityPollInterval: NodeJS.Timeout | null = null; // Store Unity polling interval timer
let resizeTimeout: NodeJS.Timeout | null = null; // Store resize debounce timer

const DEFAULT_LEFT_PANEL_WIDTH = 250;
const DEFAULT_RIGHT_PANEL_WIDTH = 300;
const DEFAULT_BOTTOM_PANEL_HEIGHT = 200;
const PANEL_HEADER_HEIGHT = 30;
const SPLITTER_WIDTH = 5;

type Layout = { leftPanelWidth: number; rightPanelWidth: number; bottomPanelHeight: number };

function getLayoutFromNative(): Layout {
  if (nativeUIBridge) {
    const L = nativeUIBridge.getLayout();
    if (L) return L;
  }
  return {
    leftPanelWidth: DEFAULT_LEFT_PANEL_WIDTH,
    rightPanelWidth: DEFAULT_RIGHT_PANEL_WIDTH,
    bottomPanelHeight: DEFAULT_BOTTOM_PANEL_HEIGHT
  };
}

function getBottomPanelBounds(windowWidth: number, windowHeight: number, layout?: Layout) {
  const L = layout ?? getLayoutFromNative();
  const centerWidth = Math.max(0, windowWidth - L.leftPanelWidth - L.rightPanelWidth - SPLITTER_WIDTH * 2);
  const y = windowHeight - L.bottomPanelHeight + PANEL_HEADER_HEIGHT;
  return {
    x: L.leftPanelWidth + SPLITTER_WIDTH,
    y,
    width: centerWidth,
    height: Math.max(0, L.bottomPanelHeight - PANEL_HEADER_HEIGHT)
  };
}

function getBottomPanelHiddenBounds(windowWidth: number, windowHeight: number, layout?: Layout) {
  const b = getBottomPanelBounds(windowWidth, windowHeight, layout);
  return { ...b, x: -10000 };
}

function ensureNumber(v: unknown, def: number): number {
  const n = Number(v);
  return isFinite(n) ? n : def;
}

function updatePanelBrowserViews(windowWidth: number, windowHeight: number, layout?: Layout) {
  if (!mainWindow) return;
  const L = layout ?? getLayoutFromNative();
  const w = ensureNumber(windowWidth, 800);
  const h = ensureNumber(windowHeight, 600);
  const leftW = ensureNumber(L.leftPanelWidth, DEFAULT_LEFT_PANEL_WIDTH);
  const rightW = ensureNumber(L.rightPanelWidth, DEFAULT_RIGHT_PANEL_WIDTH);
  const bottomH = ensureNumber(L.bottomPanelHeight, DEFAULT_BOTTOM_PANEL_HEIGHT);
  const centerWidth = Math.max(0, w - leftW - rightW - SPLITTER_WIDTH * 2);
  const titleBarHeight = 30;
  const contentHeight = h - titleBarHeight;
  const leftRightContentHeight = Math.max(0, contentHeight - PANEL_HEADER_HEIGHT);

  if (leftPanelBrowserView) {
    leftPanelBrowserView.setBounds({
      x: 0,
      y: titleBarHeight + PANEL_HEADER_HEIGHT,
      width: leftW,
      height: leftRightContentHeight
    });
  }
  if (rightPanelBrowserView) {
    rightPanelBrowserView.setBounds({
      x: Math.max(0, w - rightW),
      y: titleBarHeight + PANEL_HEADER_HEIGHT,
      width: rightW,
      height: leftRightContentHeight
    });
  }
  const bottomPanelBounds = getBottomPanelBounds(w, h, { leftPanelWidth: leftW, rightPanelWidth: rightW, bottomPanelHeight: bottomH });
  const hiddenBounds = getBottomPanelHiddenBounds(w, h, { leftPanelWidth: leftW, rightPanelWidth: rightW, bottomPanelHeight: bottomH });
  if (nativeUIBridge) {
    try {
      const currentTabIndex = nativeUIBridge.getBottomTabIndex();
      if (resourcesBrowserView) resourcesBrowserView.setBounds(currentTabIndex === 0 ? bottomPanelBounds : hiddenBounds);
      if (consoleBrowserView) consoleBrowserView.setBounds(currentTabIndex === 1 ? bottomPanelBounds : hiddenBounds);
    } catch (e) {
      if (resourcesBrowserView) resourcesBrowserView.setBounds(bottomPanelBounds);
      if (consoleBrowserView) consoleBrowserView.setBounds(bottomPanelBounds);
    }
  } else {
    if (resourcesBrowserView) resourcesBrowserView.setBounds(bottomPanelBounds);
    if (consoleBrowserView) consoleBrowserView.setBounds(bottomPanelBounds);
  }
}

// Create native macOS menu bar
function createNativeMenu() {
  const template: Electron.MenuItemConstructorOptions[] = [
    {
      label: 'File',
      submenu: [
        {
          label: 'New Scene',
          accelerator: 'CmdOrCtrl+N',
          click: () => { mainWindow?.webContents.send('menu-action', 'new'); }
        },
        {
          label: 'Open Scene',
          accelerator: 'CmdOrCtrl+O',
          click: () => { mainWindow?.webContents.send('menu-action', 'open'); }
        },
        {
          label: 'Save Scene',
          accelerator: 'CmdOrCtrl+S',
          click: () => { mainWindow?.webContents.send('menu-action', 'save'); }
        },
        {
          label: 'Save As...',
          accelerator: 'CmdOrCtrl+Shift+S',
          click: () => { mainWindow?.webContents.send('menu-action', 'save-as'); }
        },
        { type: 'separator' },
        {
          label: 'Import Asset...',
          click: () => { mainWindow?.webContents.send('menu-action', 'import'); }
        },
        {
          label: 'Export Scene...',
          click: () => { mainWindow?.webContents.send('menu-action', 'export'); }
        },
        { type: 'separator' },
        {
          label: 'Quit',
          accelerator: process.platform === 'darwin' ? 'Cmd+Q' : 'Ctrl+Q',
          click: () => { app.quit(); }
        }
      ]
    },
    {
      label: 'Edit',
      submenu: [
        {
          label: 'Undo',
          accelerator: 'CmdOrCtrl+Z',
          click: () => { mainWindow?.webContents.send('menu-action', 'undo'); }
        },
        {
          label: 'Redo',
          accelerator: 'CmdOrCtrl+Shift+Z',
          click: () => { mainWindow?.webContents.send('menu-action', 'redo'); }
        },
        { type: 'separator' },
        {
          label: 'Cut',
          accelerator: 'CmdOrCtrl+X',
          click: () => { mainWindow?.webContents.send('menu-action', 'cut'); }
        },
        {
          label: 'Copy',
          accelerator: 'CmdOrCtrl+C',
          click: () => { mainWindow?.webContents.send('menu-action', 'copy'); }
        },
        {
          label: 'Paste',
          accelerator: 'CmdOrCtrl+V',
          click: () => { mainWindow?.webContents.send('menu-action', 'paste'); }
        },
        {
          label: 'Duplicate',
          accelerator: 'CmdOrCtrl+D',
          click: () => { mainWindow?.webContents.send('menu-action', 'duplicate'); }
        },
        {
          label: 'Delete',
          accelerator: 'Delete',
          click: () => { mainWindow?.webContents.send('menu-action', 'delete'); }
        },
        { type: 'separator' },
        {
          label: 'Select All',
          accelerator: 'CmdOrCtrl+A',
          click: () => { mainWindow?.webContents.send('menu-action', 'select-all'); }
        },
        {
          label: 'Deselect',
          click: () => { mainWindow?.webContents.send('menu-action', 'deselect'); }
        }
      ]
    },
    {
      label: 'View',
      submenu: [
        {
          label: 'Scene Hierarchy',
          click: () => { mainWindow?.webContents.send('menu-action', 'scene-hierarchy'); }
        },
        {
          label: 'Inspector',
          click: () => { mainWindow?.webContents.send('menu-action', 'inspector'); }
        },
        {
          label: 'Console',
          click: () => { mainWindow?.webContents.send('menu-action', 'console'); }
        },
        { type: 'separator' },
        {
          label: 'Wireframe',
          click: () => { mainWindow?.webContents.send('menu-action', 'wireframe'); }
        },
        {
          label: 'Show Gizmos',
          click: () => { mainWindow?.webContents.send('menu-action', 'gizmos'); }
        },
        {
          label: 'Show Grid',
          click: () => { mainWindow?.webContents.send('menu-action', 'grid'); }
        },
        { type: 'separator' },
        {
          label: 'Fullscreen',
          accelerator: 'Ctrl+Cmd+F',
          click: () => { mainWindow?.webContents.send('menu-action', 'fullscreen'); }
        }
      ]
    },
    {
      label: 'Tools',
      submenu: [
        {
          label: 'Preferences...',
          click: () => { mainWindow?.webContents.send('menu-action', 'preferences'); }
        },
        {
          label: 'Project Settings...',
          click: () => { mainWindow?.webContents.send('menu-action', 'project-settings'); }
        },
        { type: 'separator' },
        {
          label: 'Build Project...',
          click: () => { mainWindow?.webContents.send('menu-action', 'build'); }
        },
        {
          label: 'Package Manager',
          click: () => { mainWindow?.webContents.send('menu-action', 'package-manager'); }
        },
        { type: 'separator' },
        {
          label: 'Clear Cache',
          click: () => { mainWindow?.webContents.send('menu-action', 'clear-cache'); }
        },
        {
          label: 'About',
          click: () => { mainWindow?.webContents.send('menu-action', 'about'); }
        }
      ]
    }
  ];

  // macOS specific: Add app menu
  if (process.platform === 'darwin') {
    template.unshift({
      label: 'Unisis', // Use hardcoded name instead of app.getName() to ensure it's correct
      submenu: [
        { role: 'about' as const },
        { type: 'separator' },
        { role: 'services' as const },
        { type: 'separator' },
        { role: 'hide' as const },
        { role: 'hideOthers' as const },
        { role: 'unhide' as const },
        { type: 'separator' },
        { role: 'quit' as const }
      ]
    });
  }

  const menu = Menu.buildFromTemplate(template);
  Menu.setApplicationMenu(menu);
}

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1920,
    height: 1080,
    minWidth: 800,
    minHeight: 600,
    titleBarStyle: 'hiddenInset', // macOS 风格
    webPreferences: {
      nodeIntegration: false,
      contextIsolation: true,
      preload: path.join(__dirname, 'preload.js')
    }
  });

  // 加载渲染进程页面
  if (process.env.NODE_ENV === 'development') {
    mainWindow.loadFile(path.join(__dirname, '../renderer/index.html'));
    mainWindow.webContents.openDevTools();
  } else {
    mainWindow.loadFile(path.join(__dirname, '../renderer/index.html'));
  }

  // Set app name again before creating menu (just to be absolutely sure)
  if (process.platform === 'darwin') {
    app.setName('Unisis');
  }
  
  // 创建原生菜单栏
  createNativeMenu();
  
  // 初始化 Unity 桥接
  unityBridge = new UnityBridge();
  
  // 初始化 Texture 桥接（用于测试渲染）
  textureBridge = new TextureBridge();
  
  // 初始化 Native UI 桥接
  nativeUIBridge = new NativeUIBridge();
  console.log('NativeUIBridge initialized:', nativeUIBridge ? 'OK' : 'FAILED');
  
  // 等待窗口准备好后初始化 Native UI 和 Texture Renderer
  mainWindow.once('ready-to-show', async () => {
    try {
      // Create native UI layout first
      // getNativeWindowHandle() returns a Buffer containing the NSWindow* pointer
      const windowHandle = mainWindow!.getNativeWindowHandle();
      // On 64-bit macOS, we need to read as BigInt or use readUInt32LE(0) for lower 32 bits
      // But actually, we should pass the pointer directly
      const windowId = windowHandle.readUInt32LE(0); // This might not work for 64-bit pointers
      const windowBounds = mainWindow!.getBounds();
      
      console.log('Creating native UI - Window handle:', windowHandle, 'Window ID:', windowId, 'Bounds:', windowBounds);
      
      if (nativeUIBridge) {
        const centerView = nativeUIBridge.createNativeUIWindow(windowId, windowBounds.width, windowBounds.height);
        if (centerView) {
          console.log('Native UI layout created successfully');
          
          createPanelBrowserViews(windowBounds.width, windowBounds.height);
          // 拖拽 splitter 时只用来同步 3D 层 frame（中心区大小由 updateNativeUILayout 已算好）
          nativeUIBridge.setLayoutChangeCallback(() => {
            if (mainWindow?.isDestroyed() || !nativeLayerPtr || !textureBridge || !nativeUIBridge) return;
            const centerBounds = nativeUIBridge.getCenterViewBounds();
            if (centerBounds) {
              textureBridge.updateNativeIOSurfaceLayerFrame(
                nativeLayerPtr,
                Math.round(centerBounds.x),
                Math.round(centerBounds.y),
                Math.round(centerBounds.width),
                Math.round(centerBounds.height)
              );
            }
          });

          // Get center view bounds for Unity layer
          const centerBounds = nativeUIBridge.getCenterViewBounds();
          if (centerBounds) {
            console.log(`Center view bounds: (${centerBounds.x}, ${centerBounds.y}) size ${centerBounds.width}x${centerBounds.height}`);
            
            // Initialize texture renderer with center view size (excluding header)
            const width = Math.round(centerBounds.width);
            const height = Math.round(centerBounds.height);
            
            if (textureBridge!.init(width, height)) {
              // Try to read Unity's IOSurface ID and Mach Port from temp file
              const unityInfo = await textureBridge!.readUnityIOSurfaceID();
              if (unityInfo.surfaceID > 0) {
                console.log('Unity IOSurface found - ID:', unityInfo.surfaceID, 'Mach Port:', unityInfo.machPort);
                // Use Unity's IOSurface instead of test renderer
                mainWindow!.webContents.send('texture:ready', { 
                  surfaceID: unityInfo.surfaceID, 
                  machPort: unityInfo.machPort,
                  fromUnity: true 
                });
              } else {
                // Use test renderer
                const surfaceID = textureBridge!.getIOSurfaceID();
                console.log('Texture renderer initialized (test mode), IOSurface ID:', surfaceID);
                mainWindow!.webContents.send('texture:ready', { surfaceID, fromUnity: false });
              }
            }
            
            // Poll for Unity IOSurface ID (in case Unity starts later) - but only for limited time
            let pollCount = 0;
            const maxPolls = 50; // Poll for max 10 seconds (50 * 200ms)
            const pollInterval = setInterval(async () => {
              pollCount++;
              if (pollCount > maxPolls) {
                clearInterval(pollInterval);
                return;
              }
              
              if (textureBridge && mainWindow) {
                const unityInfo = await textureBridge.readUnityIOSurfaceID();
                if (unityInfo.surfaceID > 0) {
                  console.log('Found Unity IOSurface - ID:', unityInfo.surfaceID, 'Mach Port:', unityInfo.machPort);
                  mainWindow.webContents.send('texture:ready', { 
                    surfaceID: unityInfo.surfaceID, 
                    machPort: unityInfo.machPort,
                    fromUnity: true 
                  });
                  // Stop polling once found
                  clearInterval(pollInterval);
                }
              }
            }, 500); // Check every 500ms (less frequent)
          } else {
            console.warn('Failed to get center view bounds from native UI');
          }
        } else {
          console.warn('Failed to create native UI window');
        }
      } else {
        console.warn('Native UI bridge not initialized');
      }
    } catch (error) {
      console.error('Native UI and texture renderer initialization failed:', error);
    }
  });

  function createPanelBrowserViews(_windowWidth: number, _windowHeight: number) {
    if (!mainWindow || !nativeUIBridge) return;
    const leftPath = path.resolve(__dirname, '../renderer/scene-hierarchy.html');
    const rightPath = path.resolve(__dirname, '../renderer/inspector.html');
    const resourcesPath = path.resolve(__dirname, '../renderer/bottom-panel.html');
    const consolePath = path.resolve(__dirname, '../renderer/console.html');
    nativeUIBridge.setPanelContentURLs(leftPath, rightPath, resourcesPath, consolePath);
    console.log('Panel WKWebViews created (left, right, resources, console)');
  }
  // Use 'close' event instead of 'closed' to clean up BEFORE window is destroyed
  mainWindow.on('close', (event) => {
    console.log('Window close event triggered, cleaning up...');
    
    // Stop all intervals and timeouts FIRST (synchronously, before any async cleanup)
    if (textureUpdateInterval) {
      clearInterval(textureUpdateInterval);
      textureUpdateInterval = null;
      console.log('Stopped texture update interval');
    }
    if (unityPollInterval) {
      clearInterval(unityPollInterval);
      unityPollInterval = null;
      console.log('Stopped Unity polling interval');
    }
    if (resizeTimeout) {
      clearTimeout(resizeTimeout);
      resizeTimeout = null;
      console.log('Stopped resize timeout');
    }
    
    // Clean up BrowserViews before window is destroyed
    if (leftPanelBrowserView && mainWindow && !mainWindow.isDestroyed()) {
      try {
        mainWindow.removeBrowserView(leftPanelBrowserView);
      } catch (error) {
        console.error('Error removing left BrowserView:', error);
      }
      leftPanelBrowserView = null;
    }
    if (rightPanelBrowserView && mainWindow && !mainWindow.isDestroyed()) {
      try {
        mainWindow.removeBrowserView(rightPanelBrowserView);
      } catch (error) {
        console.error('Error removing right BrowserView:', error);
      }
      rightPanelBrowserView = null;
    }
    if (resourcesBrowserView && mainWindow && !mainWindow.isDestroyed()) {
      try {
        mainWindow.removeBrowserView(resourcesBrowserView);
      } catch (error) {
        console.error('Error removing resources BrowserView:', error);
      }
      resourcesBrowserView = null;
    }
    if (consoleBrowserView && mainWindow && !mainWindow.isDestroyed()) {
      try {
        mainWindow.removeBrowserView(consoleBrowserView);
      } catch (error) {
        console.error('Error removing console BrowserView:', error);
      }
      consoleBrowserView = null;
    }
    // Clean up other resources
    if (unityBridge) {
      try {
        unityBridge.quit();
      } catch (error) {
        console.error('Error quitting Unity bridge:', error);
      }
      unityBridge = null;
    }
    if (textureBridge) {
      try {
        textureBridge.cleanup();
      } catch (error) {
        console.error('Error cleaning up texture bridge:', error);
      }
      textureBridge = null;
    }
    
    nativeLayerPtr = null;
    if (nativeUIBridge) {
      nativeUIBridge.setIOSurfaceLayerPtr(null);
      nativeUIBridge.setLayoutChangeCallback(null);
    }
    
    // IMPORTANT: Don't call event.preventDefault() - allow window to close
    console.log('Cleanup complete, allowing window to close');
  });
  
  // Use 'closed' event only to clear the reference (window is already destroyed)
  mainWindow.on('closed', () => {
    // Ensure all intervals are cleared (safety check)
    if (textureUpdateInterval) {
      clearInterval(textureUpdateInterval);
      textureUpdateInterval = null;
    }
    if (unityPollInterval) {
      clearInterval(unityPollInterval);
      unityPollInterval = null;
    }
    mainWindow = null;
  });
}

// IPC 通信处理
ipcMain.handle('unity:init', async () => {
  if (unityBridge && mainWindow) {
    try {
      await unityBridge.init(mainWindow);
      return { success: true, message: 'Unity 初始化成功' };
    } catch (error: any) {
      return { success: false, message: error.message || 'Unity 初始化失败' };
    }
  }
  return { success: false, message: 'Unity 桥接未就绪' };
});

ipcMain.handle('unity:send-message', async (event, data: { gameObject: string; method: string; args: any }) => {
  if (unityBridge) {
    unityBridge.sendMessage(data.gameObject, data.method, data.args);
    return { success: true };
  }
  return { success: false, message: 'Unity 桥接未就绪' };
});

ipcMain.handle('unity:is-ready', async () => {
  return { ready: unityBridge ? unityBridge.isReady() : false };
});

// Texture renderer IPC handlers
ipcMain.handle('texture:init', async (event, data: { width: number; height: number }) => {
  if (textureBridge) {
    const success = textureBridge.init(data.width, data.height);
    if (success) {
      return { success: true, surfaceID: textureBridge.getIOSurfaceID() };
    }
    return { success: false, message: 'Texture renderer initialization failed' };
  }
  return { success: false, message: 'Texture bridge not available' };
});

ipcMain.handle('texture:get-surface-id', async () => {
  if (textureBridge) {
    return { surfaceID: textureBridge.getIOSurfaceID() };
  }
  return { surfaceID: 0 };
});

ipcMain.handle('texture:display-unity', async (event, data: { surfaceID: number; machPort?: number }) => {
  if (textureBridge && data.surfaceID > 0 && mainWindow) {
    try {
      // Get center view bounds from native UI (if available)
      let width = 1370;
      let height = 980;
      
      if (nativeUIBridge) {
        const centerBounds = nativeUIBridge.getCenterViewBounds();
        if (centerBounds) {
          width = Math.round(centerBounds.width);
          height = Math.round(centerBounds.height);
        }
      }
      
      const success = await textureBridge.initIOSurfaceDisplay(data.surfaceID, data.machPort || 0, width, height);
      if (success) {
        // Use native rendering with native UI layout
        try {
          const windowId = mainWindow.getNativeWindowHandle().readUInt32LE(0);
          console.log(`Attempting native rendering with native UI layout, window ID: ${windowId}`);
          
          // getCenterViewBounds() 返回的是原生左下角原点：y=0 在窗口底部，y=200 是 3D 区域底边（在 Resources 栏上方）
          // Metal 层在 contentView.layer 上也是左下原点，直接传原生 x,y，不要做 y 转换
          if (nativeUIBridge !== null) {
            const centerBounds = nativeUIBridge.getCenterViewBounds();
            if (centerBounds) {
              const layerX = Math.round(centerBounds.x);
              const layerY = Math.round(centerBounds.y);
              const layerWidth = Math.round(centerBounds.width);
              const layerHeight = Math.round(centerBounds.height);
              console.log(`Creating Unity layer (native bottom-left y=${layerY}): (${layerX}, ${layerY}) ${layerWidth}x${layerHeight}`);
              const layerPtr = textureBridge.createNativeIOSurfaceLayer(
                windowId, 
                layerX, 
                layerY, 
                layerWidth, 
                layerHeight
              );
            
              if (layerPtr) {
                nativeLayerPtr = layerPtr; // Store layer pointer for resize updates
                if (nativeUIBridge) nativeUIBridge.setIOSurfaceLayerPtr(layerPtr);
                console.log('Native IOSurface layer created in native UI center view - JS rendering DISABLED');
                
                // Setup window resize listener to update layer frame
                setupLayerResizeListener();
                
                // CRITICAL: Do NOT start JS rendering when native layer is created
                return { success: true, nativeLayer: true };
              } else {
                console.warn('Failed to create native layer in center view');
              }
            } else {
              console.warn('Failed to get center view bounds from native UI');
            }
          } else {
            console.warn('Native UI bridge not initialized');
          }
          
          // Fallback to JS rendering if native layer creation failed
          console.warn('Falling back to JS rendering');
          startUnityTextureUpdate(mainWindow, textureBridge);
          return { success: true, nativeLayer: false };
        } catch (error: any) {
          console.error('Error creating native layer:', error);
          console.warn('Falling back to JS rendering');
          startUnityTextureUpdate(mainWindow, textureBridge);
          return { success: true, nativeLayer: false };
        }
      }
      return { success: false, message: 'Failed to initialize IOSurface display' };
    } catch (error: any) {
      return { success: false, message: error.message || 'Failed to initialize IOSurface display' };
    }
  }
  return { success: false, message: 'Invalid surface ID' };
});

// Handle menu state change (for zPosition adjustment)
ipcMain.handle('texture:set-layer-zposition', async (event, zPosition: number) => {
  try {
    if (textureBridge) {
      textureBridge.updateNativeIOSurfaceLayerZPosition(zPosition);
      return { success: true };
    }
    return { success: false, message: 'Texture bridge not initialized' };
  } catch (error: any) {
    return { success: false, message: error.message || 'Failed to update zPosition' };
  }
});

// Assets tree for Resources panel: project root is 5 levels up from dist/main (editor -> app -> unisis -> repo root)
interface AssetNode {
  name: string;
  path: string;
  isDirectory: boolean;
  children?: AssetNode[];
}
async function readDirRecursive(dirPath: string, basePath: string): Promise<AssetNode[]> {
  const entries = await fs.promises.readdir(dirPath, { withFileTypes: true });
  const nodes: AssetNode[] = [];
  for (const e of entries) {
    const fullPath = path.join(dirPath, e.name);
    const relativePath = path.relative(basePath, fullPath);
    if (e.isDirectory()) {
      try {
        const children = await readDirRecursive(fullPath, basePath);
        nodes.push({ name: e.name, path: relativePath, isDirectory: true, children });
      } catch {
        nodes.push({ name: e.name, path: relativePath, isDirectory: true, children: [] });
      }
    } else {
      nodes.push({ name: e.name, path: relativePath, isDirectory: false });
    }
  }
  nodes.sort((a, b) => (a.isDirectory === b.isDirectory ? a.name.localeCompare(b.name) : (a.isDirectory ? -1 : 1)));
  return nodes;
}
ipcMain.handle('get-assets-tree', async () => {
  try {
    const assetsDir = path.resolve(path.join(__dirname, '../../../../..', 'assets'));
    const stat = await fs.promises.stat(assetsDir);
    if (!stat.isDirectory()) {
      return { success: false, tree: null, error: 'assets is not a directory' };
    }
    const children = await readDirRecursive(assetsDir, assetsDir);
    const tree: AssetNode = { name: 'assets', path: 'assets', isDirectory: true, children };
    return { success: true, tree };
  } catch (err: any) {
    return { success: false, tree: null, error: err?.message || String(err) };
  }
});

// Function to update Unity texture display periodically
function startUnityTextureUpdate(window: BrowserWindow, bridge: any) {
  console.log('Starting Unity texture update loop...');
  
  // Clear any existing interval first
  if (textureUpdateInterval) {
    clearInterval(textureUpdateInterval);
    textureUpdateInterval = null;
  }
  
  let frameCount = 0;
  textureUpdateInterval = setInterval(() => {
    // Check if window is destroyed
    if (window.isDestroyed()) {
      console.log('Window is destroyed, stopping texture update loop');
      clearInterval(textureUpdateInterval!);
      textureUpdateInterval = null;
      return;
    }
    
    // Check if bridge is null
    if (!bridge) {
      console.log('Bridge is null, stopping update loop');
      clearInterval(textureUpdateInterval!);
      textureUpdateInterval = null;
      return;
    }
    
    const pixelData = bridge.getIOSurfacePixelData();
    if (pixelData) {
      frameCount++;
      
      // Check if buffer has valid data (not all zeros)
      const buffer = pixelData.buffer;
      let hasNonZeroData = false;
      if (buffer && buffer.length > 0) {
        // Sample first 1 byte to check if data is valid (reduced from 100 for performance)
        for (let i = 0; i < Math.min(1, buffer.length); i++) {
          if (buffer[i] !== 0) {
            hasNonZeroData = true;
            break;
          }
        }
      }
      
      if (frameCount === 1 || frameCount % 60 === 0) {
        console.log(`Unity texture update: frame ${frameCount}, size: ${pixelData.width}x${pixelData.height}, buffer length: ${buffer?.length || 0}, hasNonZeroData: ${hasNonZeroData}`);
        if (frameCount === 1 && buffer && buffer.length > 0) {
          // Log first few pixels
          console.log(`First pixel sample: R=${buffer[2]}, G=${buffer[1]}, B=${buffer[0]}, A=${buffer[3]}`);
        }
      }
      
      // Send pixel data to renderer (check if window is still valid)
      try {
        if (!window.isDestroyed() && !window.webContents.isDestroyed()) {
          window.webContents.send('texture:unity-update', {
            buffer: pixelData.buffer,
            width: pixelData.width,
            height: pixelData.height,
            bytesPerRow: pixelData.bytesPerRow
          });
          if (frameCount === 1) {
            console.log('Sent first texture:unity-update event to renderer');
          }
        } else {
          // Window is destroyed, stop the interval
          clearInterval(textureUpdateInterval!);
          textureUpdateInterval = null;
        }
      } catch (error) {
        // If error is "Object has been destroyed", stop the interval
        if (error instanceof Error && error.message.includes('destroyed')) {
          console.log('Window destroyed, stopping texture update loop');
          clearInterval(textureUpdateInterval!);
          textureUpdateInterval = null;
        } else {
          console.error('Failed to send texture:unity-update event:', error);
        }
      }
    } else {
      if (frameCount === 0 || frameCount % 60 === 0) {
        console.log(`Unity texture update: pixelData is null (frame ${frameCount})`);
      }
    }
  }, 16); // ~60fps (match Unity rendering frequency for real-time sync)
}

// Set application name BEFORE app.whenReady() to ensure it's set before menu creation
// This must be called as early as possible, before any window or menu creation
if (process.platform === 'darwin') {
  // Force set the name multiple times to ensure it sticks
  app.setName('Unisis');
  // Also set the product name (if available)
  if (app.setAboutPanelOptions) {
    app.setAboutPanelOptions({ applicationName: 'Unisis' });
  }
}

app.whenReady().then(() => {
  // Set name again after app is ready, just to be sure
  if (process.platform === 'darwin') {
    app.setName('Unisis');
  }
  createWindow();

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createWindow();
    }
  });
});

app.on('window-all-closed', () => {
  // On macOS, apps typically stay active even when all windows are closed
  // But we want to quit when the window is closed
  app.quit();
});

app.on('before-quit', () => {
  if (unityBridge) {
    unityBridge.quit();
  }
  if (textureBridge) {
    textureBridge.cleanup();
  }
  nativeLayerPtr = null; // Clear layer pointer
});

// Setup window resize listener to update native layer frame and BrowserViews
function setupLayerResizeListener() {
  if (!mainWindow) {
    return;
  }
  
  // Debounce resize events to avoid too frequent updates
  // Note: resizeTimeout is now a global variable to allow cleanup on window close
  
  // Listen to resize and move events to update BrowserViews and Unity layer
  mainWindow.on('resize', () => {
    if (!mainWindow) return;
    
    if (resizeTimeout) {
      clearTimeout(resizeTimeout);
    }
    
    const windowBounds = mainWindow.getBounds();
    if (nativeUIBridge) nativeUIBridge.updateNativeUILayout(windowBounds.width, windowBounds.height);
    
    // Update Unity layer with debounce
    resizeTimeout = setTimeout(async () => {
      if (!mainWindow || !nativeLayerPtr || !textureBridge) {
        return;
      }
      
      try {
        // Update native UI layout first
        const windowBounds = mainWindow.getBounds();
        if (nativeUIBridge) {
          nativeUIBridge.updateNativeUILayout(windowBounds.width, windowBounds.height);
          
          // Get updated center view bounds
          const centerBounds = nativeUIBridge.getCenterViewBounds();
          if (centerBounds) {
            const layerX = Math.round(centerBounds.x);
            const layerY = Math.round(centerBounds.y);
            const layerWidth = Math.round(centerBounds.width);
            const layerHeight = Math.round(centerBounds.height);
            textureBridge.updateNativeIOSurfaceLayerFrame(
              nativeLayerPtr,
              layerX,
              layerY,
              layerWidth,
              layerHeight
            );
          }
        }
      } catch (error) {
        console.error('Error updating layer frame on resize:', error);
      }
    }, 16); // Debounce: wait 16ms (~60fps) for smoother resize updates
  });
  
  mainWindow.on('move', () => {
    if (!mainWindow || !nativeUIBridge) return;
    const windowBounds = mainWindow.getBounds();
    nativeUIBridge.updateNativeUILayout(windowBounds.width, windowBounds.height);
  });
}
