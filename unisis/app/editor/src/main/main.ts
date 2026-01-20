import { app, BrowserWindow, BrowserView, ipcMain, Menu } from 'electron';
import * as path from 'path';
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
let bottomTabCheckInterval: NodeJS.Timeout | null = null; // Interval to check bottom tab selection
let textureUpdateInterval: NodeJS.Timeout | null = null; // Store texture update interval timer
let unityPollInterval: NodeJS.Timeout | null = null; // Store Unity polling interval timer
let resizeTimeout: NodeJS.Timeout | null = null; // Store resize debounce timer

// Function to update BrowserView bounds on window resize (global scope for access from setupLayerResizeListener)
  function updatePanelBrowserViews(windowWidth: number, windowHeight: number) {
    if (!mainWindow) return;
    
    const leftPanelWidth = 250;
    const rightPanelWidth = 300;
    const titleBarHeight = 30;
    const bottomPanelHeight = 200; // Height for bottom panel
    const panelHeaderHeight = 30;
    const contentHeight = windowHeight - titleBarHeight;
    const panelHeight = contentHeight - bottomPanelHeight; // Height for left/right panels (exclude bottom panel)
    const panelContentHeight = panelHeight - panelHeaderHeight; // Content area below header
  
  console.log(`Updating BrowserViews - Window: ${windowWidth}x${windowHeight}, Right panel X: ${windowWidth - rightPanelWidth}`);
  
  if (leftPanelBrowserView) {
    const bounds = {
      x: 0,
      y: titleBarHeight + panelHeaderHeight,
      width: leftPanelWidth,
      height: Math.max(0, panelContentHeight) // Ensure height is never negative
    };
    // CRITICAL: setBounds must be called to update BrowserView position
    leftPanelBrowserView.setBounds(bounds);
    console.log(`Left BrowserView updated - bounds:`, bounds);
  }
  
    if (rightPanelBrowserView) {
      // CRITICAL: Calculate X position from right edge of window
      // This ensures the panel stays at the right edge when window resizes
      const rightPanelX = Math.max(0, windowWidth - rightPanelWidth);
      const bounds = {
        x: rightPanelX,
        y: bottomPanelHeight + panelHeaderHeight, // Y starts at bottomPanelHeight (native) + panelHeaderHeight
        width: rightPanelWidth,
        height: Math.max(0, panelContentHeight) // Ensure height is never negative
      };
    // CRITICAL: setBounds must be called to update BrowserView position
    rightPanelBrowserView.setBounds(bounds);
    console.log(`Right BrowserView updated - bounds:`, bounds, `windowWidth: ${windowWidth}, rightPanelWidth: ${rightPanelWidth}`);
  }
  
  // Update bottom panel BrowserViews (Resources and Console)
  const bottomPanelY = windowHeight - bottomPanelHeight + panelHeaderHeight; // Start after header
  const bottomPanelBounds = {
    x: 0,
    y: bottomPanelY,
    width: windowWidth,
    height: Math.max(0, bottomPanelHeight - panelHeaderHeight) // Content area height
  };
  const hiddenBounds = {
    x: -10000, // Move off-screen to hide
    y: bottomPanelY,
    width: windowWidth,
    height: Math.max(0, bottomPanelHeight - panelHeaderHeight)
  };
  
  // Update bounds for both BrowserViews, but only show the active one
  // We need to check which tab is currently active
  if (nativeUIBridge) {
    try {
      const currentTabIndex = nativeUIBridge.getBottomTabIndex();
      if (resourcesBrowserView) {
        resourcesBrowserView.setBounds(currentTabIndex === 0 ? bottomPanelBounds : hiddenBounds);
      }
      if (consoleBrowserView) {
        consoleBrowserView.setBounds(currentTabIndex === 1 ? bottomPanelBounds : hiddenBounds);
      }
    } catch (e) {
      // Fallback: update both to visible position if we can't get tab index
      if (resourcesBrowserView) {
        resourcesBrowserView.setBounds(bottomPanelBounds);
      }
      if (consoleBrowserView) {
        consoleBrowserView.setBounds(bottomPanelBounds);
      }
    }
  } else {
    // Fallback if nativeUIBridge is not available
    if (resourcesBrowserView) {
      resourcesBrowserView.setBounds(bottomPanelBounds);
    }
    if (consoleBrowserView) {
      consoleBrowserView.setBounds(bottomPanelBounds);
    }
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
          
          // Create BrowserViews for left and right panels
          createPanelBrowserViews(windowBounds.width, windowBounds.height);
          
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

  // Function to create BrowserViews for left and right panels
  function createPanelBrowserViews(windowWidth: number, windowHeight: number) {
    if (!mainWindow) return;
    
    const leftPanelWidth = 250;
    const rightPanelWidth = 300;
    const titleBarHeight = 30;
    const bottomPanelHeight = 200; // Height for bottom panel
    const panelHeaderHeight = 30;
    const contentHeight = windowHeight - titleBarHeight;
    const panelHeight = contentHeight - bottomPanelHeight; // Height for left/right panels (exclude bottom panel)
    const panelContentHeight = panelHeight - panelHeaderHeight; // Content area below header
    
    // Create left panel BrowserView (Scene Hierarchy)
    // IMPORTANT: BrowserView should NOT cover the title bar (y starts at titleBarHeight + panelHeaderHeight)
    leftPanelBrowserView = new BrowserView({
      webPreferences: {
        nodeIntegration: false,
        contextIsolation: true
      }
    });
    
    const leftPanelHtmlPath = path.join(__dirname, '../renderer/scene-hierarchy.html');
    // Set bounds BEFORE adding to window (important for proper positioning)
    // y starts at bottomPanelHeight (native) + panelHeaderHeight
    leftPanelBrowserView.setBounds({
      x: 0,
      y: panelHeaderHeight + 30,
      width: leftPanelWidth,
      height: panelContentHeight
    });
    mainWindow.addBrowserView(leftPanelBrowserView);
    leftPanelBrowserView.webContents.loadFile(leftPanelHtmlPath);
    
    // Create right panel BrowserView (Inspector)
    // IMPORTANT: BrowserView should NOT cover the title bar (y starts at titleBarHeight + panelHeaderHeight)
    rightPanelBrowserView = new BrowserView({
      webPreferences: {
        nodeIntegration: false,
        contextIsolation: true
      }
    });
    
    const rightPanelHtmlPath = path.join(__dirname, '../renderer/inspector.html');
    // Set bounds BEFORE adding to window (important for proper positioning)
    // x is calculated from right edge: windowWidth - rightPanelWidth
    // y starts at bottomPanelHeight (native) + panelHeaderHeight
    rightPanelBrowserView.setBounds({
      x: windowWidth - rightPanelWidth,
      y: panelHeaderHeight + 30,
      width: rightPanelWidth,
      height: panelContentHeight
    });
    mainWindow.addBrowserView(rightPanelBrowserView);
    rightPanelBrowserView.webContents.loadFile(rightPanelHtmlPath);
    
    // Create Resources BrowserView (contains Scene, Learning, Validation tabs)
    resourcesBrowserView = new BrowserView({
      webPreferences: {
        nodeIntegration: false,
        contextIsolation: true
      }
    });
    
    const resourcesHtmlPath = path.join(__dirname, '../renderer/bottom-panel.html');
    const bottomPanelY = windowHeight - bottomPanelHeight + panelHeaderHeight; // Start after header
    resourcesBrowserView.setBounds({
      x: 0,
      y: bottomPanelY,
      width: windowWidth,
      height: bottomPanelHeight - panelHeaderHeight // Content area height
    });
    mainWindow.addBrowserView(resourcesBrowserView);
    resourcesBrowserView.webContents.loadFile(resourcesHtmlPath);
    
    // Create Console BrowserView
    consoleBrowserView = new BrowserView({
      webPreferences: {
        nodeIntegration: false,
        contextIsolation: true
      }
    });
    
    const consoleHtmlPath = path.join(__dirname, '../renderer/console.html');
    consoleBrowserView.setBounds({
      x: 0,
      y: bottomPanelY,
      width: windowWidth,
      height: bottomPanelHeight - panelHeaderHeight // Content area height
    });
    mainWindow.addBrowserView(consoleBrowserView);
    consoleBrowserView.webContents.loadFile(consoleHtmlPath);
    
    // Initially show Resources tab (index 0), hide Console tab (index 1)
    // Both BrowserViews are added, we'll control visibility via bounds
    // Hide Console by moving it off-screen
    if (consoleBrowserView) {
      const hiddenBounds = {
        x: -10000, // Move off-screen
        y: bottomPanelY,
        width: windowWidth,
        height: bottomPanelHeight - panelHeaderHeight
      };
      consoleBrowserView.setBounds(hiddenBounds);
    }
    
    // Start checking for tab changes
    startBottomTabChecker();
    
    console.log(`Created BrowserViews - Left: (0, ${titleBarHeight + panelHeaderHeight}) ${leftPanelWidth}x${panelContentHeight}, Right: (${windowWidth - rightPanelWidth}, ${titleBarHeight + panelHeaderHeight}) ${rightPanelWidth}x${panelContentHeight}, Resources: (0, ${bottomPanelY}) ${windowWidth}x${bottomPanelHeight - panelHeaderHeight}`);
    
    console.log('Created BrowserViews for left, right, and bottom panels');
  }
  
  // Function to check and update bottom tab visibility
  function startBottomTabChecker() {
    if (bottomTabCheckInterval) {
      clearInterval(bottomTabCheckInterval);
    }
    
    let lastTabIndex = -1; // Track last tab index to avoid unnecessary updates
    
    bottomTabCheckInterval = setInterval(() => {
      if (!nativeUIBridge || !mainWindow) return;
      
      try {
        const currentTabIndex = nativeUIBridge.getBottomTabIndex();
        
        // Only update if tab index changed
        if (currentTabIndex === lastTabIndex) return;
        lastTabIndex = currentTabIndex;
        
        // Get current window bounds for proper positioning
        const windowBounds = mainWindow.getBounds();
        const bottomPanelHeight = 200;
        const panelHeaderHeight = 30;
        const bottomPanelY = windowBounds.height - bottomPanelHeight + panelHeaderHeight;
        const bottomPanelBounds = {
          x: 0,
          y: bottomPanelY,
          width: windowBounds.width,
          height: bottomPanelHeight - panelHeaderHeight
        };
        const hiddenBounds = {
          x: -10000, // Move off-screen to hide
          y: bottomPanelY,
          width: windowBounds.width,
          height: bottomPanelHeight - panelHeaderHeight
        };
        
        // Show/hide BrowserViews based on tab selection by moving bounds
        // Show Resources (index 0), hide Console (index 1)
        if (resourcesBrowserView) {
          if (currentTabIndex === 0) {
            // Show Resources - move to visible position
            resourcesBrowserView.setBounds(bottomPanelBounds);
          } else {
            // Hide Resources - move off-screen
            resourcesBrowserView.setBounds(hiddenBounds);
          }
        }
        
        if (consoleBrowserView) {
          if (currentTabIndex === 1) {
            // Show Console - move to visible position
            consoleBrowserView.setBounds(bottomPanelBounds);
          } else {
            // Hide Console - move off-screen
            consoleBrowserView.setBounds(hiddenBounds);
          }
        }
      } catch (error) {
        console.error('Error checking bottom tab index:', error);
      }
    }, 100); // Check every 100ms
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
    if (bottomTabCheckInterval) {
      clearInterval(bottomTabCheckInterval);
      bottomTabCheckInterval = null;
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
          
          // Get center view bounds from native UI
          if (nativeUIBridge !== null) {
            const centerBounds = nativeUIBridge.getCenterViewBounds();
            if (centerBounds) {
              // centerBounds already excludes header (30px) and gives us the Unity rendering area
              // Unity layer should be placed directly at centerBounds coordinates
              const layerX = Math.round(centerBounds.x);
              const layerY = Math.round(centerBounds.y); // Unity area starts at centerView.y (header is at top)
              const layerWidth = Math.round(centerBounds.width);
              const layerHeight = Math.round(centerBounds.height);
              
              console.log(`Creating Unity layer in center view: (${layerX}, ${layerY}) size ${layerWidth}x${layerHeight}`);
              
              const layerPtr = textureBridge.createNativeIOSurfaceLayer(
                windowId, 
                layerX, 
                layerY, 
                layerWidth, 
                layerHeight
              );
            
              if (layerPtr) {
                nativeLayerPtr = layerPtr; // Store layer pointer for resize updates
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
    
    // CRITICAL: Update BrowserViews immediately (no debounce for responsiveness)
    const windowBounds = mainWindow.getBounds();
    updatePanelBrowserViews(windowBounds.width, windowBounds.height);
    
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
            // centerBounds already excludes header (30px) and gives us the Unity rendering area
            // Unity layer should be placed directly at centerBounds coordinates
            const layerX = Math.round(centerBounds.x);
            const layerY = Math.round(centerBounds.y); // Unity area starts at centerView.y (header is at top)
            const layerWidth = Math.round(centerBounds.width);
            const layerHeight = Math.round(centerBounds.height);
            
            console.log(`Window resized - Updating layer frame: (${layerX}, ${layerY}) size ${layerWidth}x${layerHeight}`);
            
            // Update native layer frame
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
  
  // Also listen to move events to update BrowserViews
  mainWindow.on('move', () => {
    if (!mainWindow) return;
    const windowBounds = mainWindow.getBounds();
    updatePanelBrowserViews(windowBounds.width, windowBounds.height);
  });
}
