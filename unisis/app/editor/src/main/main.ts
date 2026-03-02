import { app, BrowserWindow, BrowserView, ipcMain, Menu, dialog, shell } from 'electron';
import * as path from 'path';
import * as fs from 'fs';
import { spawn, exec, execSync, ChildProcess } from 'child_process';
import * as net from 'net';
import Store from 'electron-store';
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
let isSendingLog = false; // Flag to prevent infinite recursion

// Function to send log to console.html
function sendLogToConsoleHTML(message: string, level: 'log' | 'info' | 'warn' | 'error' = 'log') {
  // Prevent infinite recursion
  if (isSendingLog) {
    return;
  }

  if (nativeUIBridge) {
    try {
      // Check if the method exists (native module might not be recompiled yet)
      if (typeof (nativeUIBridge as any).executeJavaScriptInConsole !== 'function') {
        return; // Silently return if method doesn't exist
      }

      isSendingLog = true;
      
      // Escape message for JavaScript string
      const escapedMessage = message
        .replace(/\\/g, '\\\\')
        .replace(/'/g, "\\'")
        .replace(/"/g, '\\"')
        .replace(/\n/g, '\\n')
        .replace(/\r/g, '\\r');
      
      const script = `
        (function() {
          try {
            const event = new CustomEvent('console-log', {
              detail: { message: "${escapedMessage}", level: "${level}" }
            });
            window.dispatchEvent(event);
          } catch(e) {
            // Silently fail if console.html is not ready
          }
        })();
      `;
      
      nativeUIBridge.executeJavaScriptInConsole(script);
      isSendingLog = false;
    } catch (error) {
      isSendingLog = false;
      // Silently fail if sending fails - don't log to avoid recursion
    }
  }
}

// Save original console methods
const originalConsole = {
  log: console.log.bind(console),
  info: console.info.bind(console),
  warn: console.warn.bind(console),
  error: console.error.bind(console)
};

// Override console methods to also send to console.html
console.log = (...args: any[]) => {
  originalConsole.log(...args);
  const message = args.map(arg => {
    if (typeof arg === 'object') {
      try {
        return JSON.stringify(arg);
      } catch {
        return String(arg);
      }
    }
    return String(arg);
  }).join(' ');
  sendLogToConsoleHTML(message, 'log');
};

console.info = (...args: any[]) => {
  originalConsole.info(...args);
  const message = args.map(arg => {
    if (typeof arg === 'object') {
      try {
        return JSON.stringify(arg);
      } catch {
        return String(arg);
      }
    }
    return String(arg);
  }).join(' ');
  sendLogToConsoleHTML(message, 'info');
};

console.warn = (...args: any[]) => {
  originalConsole.warn(...args);
  const message = args.map(arg => {
    if (typeof arg === 'object') {
      try {
        return JSON.stringify(arg);
      } catch {
        return String(arg);
      }
    }
    return String(arg);
  }).join(' ');
  sendLogToConsoleHTML(message, 'warn');
};

console.error = (...args: any[]) => {
  originalConsole.error(...args);
  const message = args.map(arg => {
    if (typeof arg === 'object') {
      try {
        return JSON.stringify(arg);
      } catch {
        return String(arg);
      }
    }
    return String(arg);
  }).join(' ');
  sendLogToConsoleHTML(message, 'error');
};

// Custom console logging function (kept for backward compatibility)
function consoleLog(message: string, level: 'log' | 'info' | 'warn' | 'error' = 'log') {
  const logMethod = level === 'error' ? console.error :
                   level === 'warn' ? console.warn :
                   level === 'info' ? console.info : console.log;
  logMethod(message);
}
let textureUpdateInterval: NodeJS.Timeout | null = null; // Store texture update interval timer
let unityPollInterval: NodeJS.Timeout | null = null; // Store Unity polling interval timer
let resizeTimeout: NodeJS.Timeout | null = null; // Store resize debounce timer

// Configuration store
const store = new Store();

// Network communication for manually launched Unity
let unitySocket: net.Socket | null = null;

// Current Python process spawned by Reload (lifecycle tied to this app; killed on reload or quit)
let currentPythonChild: ChildProcess | null = null;

const DEFAULT_LEFT_PANEL_WIDTH = 250;
const DEFAULT_RIGHT_PANEL_WIDTH = 300;
const DEFAULT_BOTTOM_PANEL_HEIGHT = 200;
const PANEL_HEADER_HEIGHT = 30;
const SPLITTER_WIDTH = 5;

type Layout = { leftPanelWidth: number; rightPanelWidth: number; bottomPanelHeight: number };

// Unity configuration dialog
async function showUnitySettingsDialog() {
  if (!mainWindow) return;

  // Create settings window
  const settingsWindow = new BrowserWindow({
    parent: mainWindow,
    modal: true,
    width: 550,
    height: 550,
    resizable: false,
    minimizable: false,
    maximizable: false,
    title: 'Unity 设置',
    webPreferences: {
      nodeIntegration: true,
      contextIsolation: false
    },
    show: false
  });

  // Load the settings HTML
  const settingsPath = path.join(__dirname, '../renderer/unity-settings.html');
  settingsWindow.loadFile(settingsPath);

  // Show window when ready
  settingsWindow.once('ready-to-show', () => {
    settingsWindow.show();
  });

  // Clean up when closed
  settingsWindow.on('closed', () => {
    // Window is automatically cleaned up
  });
}

// Kill Unity application by process name (native implementation)
async function killUnityApp(): Promise<void> {
  try {
    const possiblePaths = [
      path.join(__dirname, '../../native/darwin/build/Release/app_launcher.node'),
      path.join(__dirname, '../../../native/darwin/build/Release/app_launcher.node'),
      path.join(process.cwd(), 'native/darwin/build/Release/app_launcher.node'),
      path.join(process.cwd(), 'unisis/app/editor/native/darwin/build/Release/app_launcher.node'),
    ];

    let launcherPath = '';
    for (const p of possiblePaths) {
      if (fs.existsSync(p)) {
        launcherPath = p;
        break;
      }
    }

    if (launcherPath) {
      const appLauncher = require(launcherPath) as {
        killApplicationByName: (processName: string) => number;
      };

      consoleLog('🛑 Killing existing Unity APP processes (unisis_app)...');
      const result = appLauncher.killApplicationByName('unisis_app');
      if (result === 0 || result === 1) {
        // 0 = killed successfully, 1 = no processes found (OK)
        consoleLog('✅ Unity APP cleanup complete');
      } else {
        consoleLog('⚠️  Unity APP kill returned code: ' + result, 'warn');
      }
      // Wait a bit for processes to fully terminate
      await new Promise(resolve => setTimeout(resolve, 500));
    } else {
      console.warn('⚠️  Native launcher module not found, cannot kill Unity APP');
    }
  } catch (error) {
    console.error('❌ Error killing Unity APP:', error);
  }
}

// Launch Unity APP in background using NSWorkspace (native macOS API)
async function launchUnityApp(): Promise<boolean> {
  const unityPath = store.get('unityPath', '') as string;

  if (!unityPath || !unityPath.trim()) {
    console.log('No Unity path configured, skipping Unity launch');
    return false;
  }

  // CRITICAL: Kill any existing Unity APP processes first to avoid conflicts
  await killUnityApp();

  // Verify the path exists
  try {
    await fs.promises.access(unityPath);
  } catch (error) {
    console.error('Unity path does not exist:', unityPath);
    return false;
  }

    consoleLog('🚀 Launching Unity APP: ' + unityPath);

  // Use native macOS NSWorkspace API through native binding
  try {
    const possiblePaths = [
      path.join(__dirname, '../../native/darwin/build/Release/app_launcher.node'),
      path.join(__dirname, '../../../native/darwin/build/Release/app_launcher.node'),
      path.join(process.cwd(), 'native/darwin/build/Release/app_launcher.node'),
      path.join(process.cwd(), 'unisis/app/editor/native/darwin/build/Release/app_launcher.node'),
    ];

    let launcherPath = '';
    for (const p of possiblePaths) {
      if (fs.existsSync(p)) {
        launcherPath = p;
        break;
      }
    }

    if (!launcherPath) {
      console.error('❌ Native launcher module not found. Searched paths:');
      possiblePaths.forEach(p => {
        console.error(`   - ${p} ${fs.existsSync(p) ? '(EXISTS)' : '(NOT FOUND)'}`);
      });
      return false;
    }

    console.log('✅ Using native app launcher module:', launcherPath);
    const appLauncher = require(launcherPath) as {
      launchApplication: (appPath: string, args: string[]) => number;
      killApplicationByName: (processName: string) => number;
    };

    consoleLog('📞 Calling native launchApplication with path: ' + unityPath);
    const result = appLauncher.launchApplication(unityPath, ['-logFile', '-']);
    consoleLog('📞 Native launcher returned code: ' + result);

    if (result === 0) {
      consoleLog('✅ Unity APP launched successfully with native NSWorkspace API');
      return true;
    } else {
      consoleLog('❌ Native launcher failed with code: ' + result, 'error');
      return false;
    }
  } catch (error) {
    console.error('❌ Native launcher error:', error);
    if (error instanceof Error) {
      console.error('   - Error message:', error.message);
      console.error('   - Stack:', error.stack);
    }
    return false;
  }
}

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
          label: 'Unity Settings...',
          click: () => { showUnitySettingsDialog(); }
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
      
      consoleLog('Creating native UI - Window handle: ' + windowHandle + ', Window ID: ' + windowId + ', Bounds: ' + JSON.stringify(windowBounds));

      if (nativeUIBridge) {
        const centerView = nativeUIBridge.createNativeUIWindow(windowId, windowBounds.width, windowBounds.height);
        if (centerView) {
          consoleLog('Native UI layout created successfully');
          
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

          // Set input event callback from native code
          // Set callback for WebView IPC messages (Resources panel + left panel Scene Hierarchy)
          nativeUIBridge.setWebViewMessageCallback(async (jsonMessage: string) => {
            try {
              const message = JSON.parse(jsonMessage);
              const { source, id, channel, args } = message;
              const isLeftPanel = source === 'left';

              let result: any = null;
              let error: string | null = null;

              try {
                if (isLeftPanel && channel === 'run-example-reload') {
                  const pyFileName = args && args[0];
                  if (pyFileName && typeof pyFileName === 'string' && pyFileName.endsWith('.py')) {
                    runExampleAndReloadUnity(pyFileName).catch(() => {});
                  }
                  return;
                }
                if (isLeftPanel && channel === 'get-examples-tree') {
                  const res = await getExamplesTreeData();
                  result = res;
                  error = res.success ? null : (res.error || 'Failed to load examples');
                } else if (!isLeftPanel && channel === 'get-assets-tree') {
                  try {
                    const assetsDir = path.resolve(path.join(__dirname, '../../../../..', 'assets'));
                    const stat = await fs.promises.stat(assetsDir);
                    if (!stat.isDirectory()) {
                      result = { success: false, tree: null, error: 'assets is not a directory' };
                    } else {
                      const children = await readDirRecursive(assetsDir, assetsDir);
                      const tree: AssetNode = { name: 'assets', path: 'assets', isDirectory: true, children };
                      result = { success: true, tree };
                    }
                  } catch (err: any) {
                    result = { success: false, tree: null, error: err?.message || String(err) };
                  }
                } else if (!isLeftPanel && channel === 'unity:get-config') {
                  result = {
                    unityPath: store.get('unityPath', '') as string,
                    autoLaunch: store.get('unityAutoLaunch', false) as boolean
                  };
                } else if (!isLeftPanel && channel === 'open-asset-path') {
                  const assetPath = args?.[0];
                  if (assetPath) {
                    try {
                      const assetsDir = path.resolve(path.join(__dirname, '../../../../..', 'assets'));
                      const fullPath = path.resolve(assetsDir, assetPath);
                      if (nativeUIBridge) {
                        nativeUIBridge.openFileWithSystemDefaultApp(fullPath);
                        result = { success: true };
                      } else {
                        error = 'Native UI bridge not available';
                      }
                    } catch (err: any) {
                      error = err?.message || String(err);
                    }
                  } else {
                    error = 'No file path provided';
                  }
                } else if (!isLeftPanel) {
                  error = `Unknown channel: ${channel}`;
                }
              } catch (err: any) {
                error = err?.message || String(err);
              }

              if (id === undefined || !nativeUIBridge) return;
              const responseScript = `window.electronAPI._handleResponse(${id}, ${error === null}, ${JSON.stringify(error || result)});`;
              if (isLeftPanel) {
                (nativeUIBridge as any).executeJavaScriptInLeft(responseScript);
              } else {
                nativeUIBridge.executeJavaScriptInResources(responseScript);
              }
            } catch (err: any) {
              console.error('Error handling WebView message:', err);
            }
          });

          nativeUIBridge.setInputEventCallback((jsonMessage: string) => {
            console.log('📥 Electron main process received input event from native:', jsonMessage);
            try {
              const inputData = JSON.parse(jsonMessage);
              // Log appropriate fields based on event type
              if (inputData.type === 'mousemove') {
                // mousemove events don't have button field
                console.log('📥 Parsed input event:', inputData.type, `x:${inputData.x}`, `y:${inputData.y}`, `deltaX:${inputData.deltaX}`, `deltaY:${inputData.deltaY}`);
              } else if (inputData.type === 'mousedown' || inputData.type === 'mouseup') {
                console.log('📥 Parsed input event:', inputData.type, `button:${inputData.button}`, `x:${inputData.x}`, `y:${inputData.y}`);
                // x,y are already Unity coords (top-left y=0) from native convertWindowPointToUnityCoordinates
                console.log('   → Unity coords (native converted): x=' + inputData.x + ', y=' + inputData.y + ' (y=0 at top, for ScreenPointToRay Unity will use Screen.height-y)');
              } else {
                console.log('📥 Parsed input event:', inputData.type, inputData.code || inputData.button);
              }
              // Forward to Unity via TCP socket - EXACTLY same as right mouse and keyboard
              if (unitySocket && unitySocket.writable && !unitySocket.destroyed) {
                const message = jsonMessage + '\n';
                unitySocket.write(message);
                console.log('📤 Sent input event to Unity via TCP:', inputData.type, `button:${inputData.button || 'N/A'}`);
              } else {
                console.warn('⚠️  Unity TCP socket not available, cannot send input event');
                console.warn('   - unitySocket:', unitySocket ? 'exists' : 'null');
                console.warn('   - writable:', unitySocket ? unitySocket.writable : 'N/A');
                console.warn('   - destroyed:', unitySocket ? unitySocket.destroyed : 'N/A');
              }
            } catch (error) {
              console.error('❌ Failed to parse input event JSON:', error);
              console.error('   - Raw message:', jsonMessage);
            }
          });
          console.log('✅ Input event callback set successfully');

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
                consoleLog('Unity IOSurface found - ID: ' + unityInfo.surfaceID + ', Mach Port: ' + unityInfo.machPort);
                // Use Unity's IOSurface instead of test renderer
                // Send event to renderer AND directly initialize display (in case Unity started first)
                mainWindow!.webContents.send('texture:ready', { 
                  surfaceID: unityInfo.surfaceID, 
                  machPort: unityInfo.machPort,
                  fromUnity: true 
                });
                // Also directly initialize display in case renderer hasn't set up listener yet
                setTimeout(async () => {
                  try {
                    const result = await textureBridge!.initIOSurfaceDisplay(unityInfo.surfaceID, unityInfo.machPort, width, height);
                    if (result && nativeUIBridge) {
                      nativeUIBridge.setUnityGameResolution(1920, 1080);
                      const windowId = mainWindow!.getNativeWindowHandle().readUInt32LE(0);
                      const centerBounds = nativeUIBridge.getCenterViewBounds();
                      if (centerBounds) {
                        const layerPtr = textureBridge!.createNativeIOSurfaceLayer(
                          windowId,
                          Math.round(centerBounds.x),
                          Math.round(centerBounds.y),
                          Math.round(centerBounds.width),
                          Math.round(centerBounds.height)
                        );
                        if (layerPtr) {
                          nativeLayerPtr = layerPtr;
                          nativeUIBridge.setIOSurfaceLayerPtr(layerPtr);
                          console.log('Directly initialized Unity IOSurface display (Unity started first)');
                        }
                      }
                    }
                  } catch (error) {
                    console.error('Failed to directly initialize Unity display:', error);
                  }
                }, 100); // Small delay to let renderer setup first
              } else {
                // Use test renderer
                const surfaceID = textureBridge!.getIOSurfaceID();
                console.log('Texture renderer initialized (test mode), IOSurface ID:', surfaceID);
                mainWindow!.webContents.send('texture:ready', { surfaceID, fromUnity: false });
              }
            }
            
            // Poll for Unity IOSurface ID (Unity APP should be starting now)
            let pollCount = 0;
            const maxPolls = 120; // Poll for max 60 seconds (120 * 500ms) since Unity is launched at startup
            const pollInterval = setInterval(async () => {
              pollCount++;
              if (pollCount > maxPolls) {
                clearInterval(pollInterval);
                console.log('Unity IOSurface polling timed out after', maxPolls * 0.5, 'seconds');
                return;
              }

              if (textureBridge && mainWindow) {
                const unityInfo = await textureBridge.readUnityIOSurfaceID();
                if (unityInfo.surfaceID > 0) {
                  console.log('Found Unity IOSurface - ID:', unityInfo.surfaceID, 'Mach Port:', unityInfo.machPort, 'after', pollCount * 0.5, 'seconds');
                  mainWindow.webContents.send('texture:ready', {
                    surfaceID: unityInfo.surfaceID,
                    machPort: unityInfo.machPort,
                    fromUnity: true
                  });
                  // Stop polling once found
                  clearInterval(pollInterval);
                }
              }
            }, 500); // Check every 500ms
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
    
    // Kill Unity APP when Electron closes
    if (store.get('unityAutoLaunch', false)) {
      console.log('🛑 Killing Unity APP before Electron closes...');
      killUnityApp().catch(err => {
        console.error('Error killing Unity APP on close:', err);
      });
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

// Unity configuration IPC handlers
ipcMain.handle('unity:get-config', async () => {
  return {
    unityPath: store.get('unityPath', ''),
    autoLaunch: store.get('unityAutoLaunch', true)
  };
});

ipcMain.handle('unity:set-config', async (event, config: { unityPath?: string }) => {
  if (config.unityPath !== undefined) {
    if (config.unityPath.trim()) {
      try {
        await fs.promises.access(config.unityPath);
        store.set('unityPath', config.unityPath);
        return { success: true, message: 'Unity 路径已保存' };
      } catch (error) {
        return { success: false, message: '指定的路径不存在或无法访问' };
      }
    } else {
      store.delete('unityPath');
      return { success: true, message: 'Unity 路径已清除' };
    }
  }
  return { success: false, message: '无效的配置参数' };
});

// Handle file selection dialog from settings window
ipcMain.handle('dialog:select-unity-path', async (event, currentPath: string) => {
  const result = await dialog.showOpenDialog(BrowserWindow.fromWebContents(event.sender)!, {
    title: '选择 Unity 应用程序',
    defaultPath: currentPath || '/Applications',
    properties: ['openFile'],
    filters: process.platform === 'darwin' ? [
      { name: '应用程序', extensions: ['app'] }
    ] : [
      { name: '可执行文件', extensions: ['exe', 'app'] },
      { name: '所有文件', extensions: ['*'] }
    ]
  });

  if (!result.canceled && result.filePaths.length > 0) {
    return { filePath: result.filePaths[0] };
  }
  return null;
});

// Handle full configuration save
ipcMain.handle('unity:set-full-config', async (event, config: { unityPath: string; autoLaunch: boolean }) => {
  // Validate and save Unity path
  if (config.unityPath && config.unityPath.trim()) {
    try {
      await fs.promises.access(config.unityPath);
      store.set('unityPath', config.unityPath);
    } catch (error) {
      throw new Error('Unity路径不存在或无法访问');
    }
  } else {
    store.delete('unityPath');
  }

  // Save auto-launch setting
  store.set('unityAutoLaunch', config.autoLaunch);

  return { success: true };
});

// Handle configuration reset
ipcMain.handle('unity:reset-config', async () => {
  store.delete('unityPath');
  store.delete('unityAutoLaunch');
  return { success: true };
});

// Input event handler from renderer process
ipcMain.on('input-event', (event, inputData) => {
  console.log('📥 Main process received input event:', inputData.type, 'from renderer');

  // Try Unity bridge first (for auto-launched Unity)
  if (unityBridge && unityBridge.isReady()) {
    try {
      console.log('🔄 Sending via Unity bridge (auto-launched mode)...');
      // Send to ElectronEventManager instead of CameraController
      unityBridge.sendMessage('ElectronEventManager', 'OnElectronInput', JSON.stringify(inputData));
      console.log('✅ Sent via Unity bridge successfully');
      return;
    } catch (error) {
      console.error('❌ Unity bridge failed:', error);
    }
  }

  // Fallback: Network communication for manually launched Unity
  if (unitySocket && unitySocket.writable) {
    try {
      const message = JSON.stringify(inputData) + '\n';
      unitySocket.write(message);
      console.log('📤 Sent input event via TCP to Unity:', inputData.type);
    } catch (error) {
      console.error('❌ TCP communication failed:', error);
    }
  } else {
    console.warn('⚠️  No Unity connection available');
    console.log('   - Unity bridge ready:', unityBridge ? unityBridge.isReady() : 'null');
    console.log('   - TCP socket connected:', unitySocket ? 'yes' : 'no');
  }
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
        nativeUIBridge?.setUnityGameResolution(1920, 1080);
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

// Examples tree for left panel (Scene Hierarchy): list .py files under examples/unisis_example
export interface ExamplesTreeNode {
  name: string;
  path?: string;
  icon?: string;
  children?: ExamplesTreeNode[];
}
async function getExamplesTreeData(): Promise<{ success: boolean; tree: ExamplesTreeNode | null; error?: string }> {
  try {
    const examplesDir = path.resolve(path.join(__dirname, '../../../../..', 'examples/unisis_example'));
    const stat = await fs.promises.stat(examplesDir);
    if (!stat.isDirectory()) {
      return { success: false, tree: null, error: 'examples/unisis_example is not a directory' };
    }
    const entries = await fs.promises.readdir(examplesDir, { withFileTypes: true });
    const pyFiles = entries
      .filter(e => e.isFile() && e.name.endsWith('.py') && e.name !== '__init__.py')
      .map(e => ({
        name: e.name,
        path: path.join(examplesDir, e.name),
        icon: 'py',
        children: [
          { name: 'Camera', icon: 'camera' },
          { name: 'Object', icon: 'object' },
          { name: 'Robot', icon: 'robot' },
        ] as ExamplesTreeNode[],
      }))
      .sort((a, b) => a.name.localeCompare(b.name));
    const tree: ExamplesTreeNode = {
      name: 'unisis_example',
      children: pyFiles,
    };
    return { success: true, tree };
  } catch (err: any) {
    return { success: false, tree: null, error: err?.message || String(err) };
  }
}
ipcMain.handle('get-examples-tree', async () => getExamplesTreeData());

// Project root (repo root): 5 levels up from dist/main
function getProjectRoot(): string {
  return path.resolve(path.join(__dirname, '../../../../..'));
}

// Poll for Unity IOSurface and attach to display (used after (re)launching Unity)
function pollAndAttachUnityIOSurface(): void {
  if (!mainWindow || !textureBridge || !nativeUIBridge || mainWindow.isDestroyed()) return;
  if (unityPollInterval) {
    clearInterval(unityPollInterval);
    unityPollInterval = null;
  }
  let pollCount = 0;
  const maxPolls = 120;
  let lastFailedSurfaceID = 0;
  let lastFailLogAt = 0;
  unityPollInterval = setInterval(async () => {
    pollCount++;
    if (pollCount > maxPolls) {
      if (unityPollInterval) clearInterval(unityPollInterval);
      unityPollInterval = null;
      consoleLog('Unity IOSurface polling timed out after ' + maxPolls * 0.5 + ' seconds', 'warn');
      return;
    }
    if (!textureBridge || !mainWindow || mainWindow.isDestroyed()) return;
    const unityInfo = await textureBridge.readUnityIOSurfaceID();
    if (unityInfo.surfaceID > 0) {
      // IMPORTANT: Do NOT stop polling just because ID exists.
      // Bootstrap service and IOSurface global visibility may lag behind file write.
      consoleLog('Found Unity IOSurface candidate - ID: ' + unityInfo.surfaceID + ' (after ' + pollCount * 0.5 + 's)');
      mainWindow.webContents.send('texture:ready', {
        surfaceID: unityInfo.surfaceID,
        machPort: unityInfo.machPort,
        fromUnity: true
      });
      if (!nativeUIBridge) return;
      const centerBounds = nativeUIBridge.getCenterViewBounds();
      if (centerBounds) {
        const width = Math.round(centerBounds.width);
        const height = Math.round(centerBounds.height);
        try {
          // Re-load IOSurface: clear old display so native can bind to the new surface
          textureBridge.cleanupIOSurfaceDisplayOnly();
          const result = await textureBridge.initIOSurfaceDisplay(unityInfo.surfaceID, unityInfo.machPort, width, height);
          if (result && nativeUIBridge) {
            if (unityPollInterval) clearInterval(unityPollInterval);
            unityPollInterval = null;
            nativeUIBridge.setUnityGameResolution(1920, 1080);
            const windowId = mainWindow.getNativeWindowHandle().readUInt32LE(0);
            const bounds = nativeUIBridge.getCenterViewBounds();
            if (bounds) {
              const layerPtr = textureBridge.createNativeIOSurfaceLayer(
                windowId,
                Math.round(bounds.x),
                Math.round(bounds.y),
                Math.round(bounds.width),
                Math.round(bounds.height)
              );
              if (layerPtr) {
                nativeLayerPtr = layerPtr;
                nativeUIBridge.setIOSurfaceLayerPtr(layerPtr);
                nativeUIBridge.setLayerHidden(false);
                consoleLog('Unity IOSurface display reattached (reload)');
              }
            }
          } else {
            const now = Date.now();
            // throttle repetitive fail logs for the same surface id
            if (unityInfo.surfaceID !== lastFailedSurfaceID || now - lastFailLogAt > 2000) {
              lastFailedSurfaceID = unityInfo.surfaceID;
              lastFailLogAt = now;
              consoleLog('IOSurface attach not ready yet (will retry): ID=' + unityInfo.surfaceID, 'warn');
            }
          }
        } catch (err: any) {
          const now = Date.now();
          if (unityInfo.surfaceID !== lastFailedSurfaceID || now - lastFailLogAt > 2000) {
            lastFailedSurfaceID = unityInfo.surfaceID;
            lastFailLogAt = now;
            console.error('Failed to reattach Unity IOSurface display (will retry):', err);
          }
        }
      }
    }
  }, 500);
}

// Kill the Python process spawned by Reload (if any); lifecycle tied to this app.
// Uses SIGKILL and kills the whole process tree (uv -> python -> ...) so nothing is left behind.
function killCurrentPythonProcess(): void {
  if (!currentPythonChild) return;
  const pid = currentPythonChild.pid;
  try {
    if (pid && process.platform === 'darwin') {
      // Kill entire process tree: first all descendants (uv -> python -> ...), then the main process (SIGKILL)
      try {
        execSync(`pkill -9 -P ${pid} 2>/dev/null || true`, { timeout: 2000 });
      } catch (_) {}
      try {
        process.kill(pid, 'SIGKILL');
      } catch (_) {}
    }
    if (currentPythonChild.kill) {
      currentPythonChild.kill('SIGKILL');
    }
  } catch (e) {
    // ignore
  }
  currentPythonChild = null;
  if (pid) sendLogToConsoleHTML('[Reload] Stopped previous Python process (SIGKILL)', 'info');
}

// Run example Python script in background, then kill + relaunch Unity and reattach IOSurface
async function runExampleAndReloadUnity(pyFileName: string): Promise<void> {
  const projectRoot = getProjectRoot();
  const scriptPath = 'examples/unisis_example/' + pyFileName;
  const cmd = 'uv run python ' + scriptPath + ' --cpu';
  consoleLog('Running: ' + cmd);
  sendLogToConsoleHTML('[Reload] ' + cmd, 'info');

  // 0. Kill any existing Python from a previous Reload (and Unity)
  killCurrentPythonProcess();
  await new Promise(r => setTimeout(r, 800)); // give OS time to release PIDs/ports
  consoleLog('Stopping current Unity app...');
  await killUnityApp();
  if (nativeUIBridge) nativeUIBridge.setLayerHidden(true);

  // 1. Run Python as child process (detached: false so it stays tied to this app; no extra dock icon)
  const child = spawn('uv', ['run', 'python', scriptPath, '--cpu'], {
    cwd: projectRoot,
    stdio: ['ignore', 'pipe', 'pipe'],
    detached: false,
    env: { ...process.env, PYTHONUNBUFFERED: '1' }
  });
  currentPythonChild = child;
  child.stdout?.on('data', (data: Buffer) => {
    sendLogToConsoleHTML(data.toString().trim(), 'log');
  });
  child.stderr?.on('data', (data: Buffer) => {
    sendLogToConsoleHTML(data.toString().trim(), 'error');
  });
  child.on('error', (err) => {
    sendLogToConsoleHTML('Failed to start process: ' + err.message, 'error');
    currentPythonChild = null;
  });
  child.on('exit', (code, signal) => {
    currentPythonChild = null;
    if (code != null) sendLogToConsoleHTML('[Python exit] code=' + code, code === 0 ? 'log' : 'error');
    if (signal) sendLogToConsoleHTML('[Python exit] signal=' + signal, 'warn');
  });

  // 3. Wait ~5 seconds for Python to start, then relaunch Unity (same as initial init)
  await new Promise(resolve => setTimeout(resolve, 5000));
  consoleLog('Launching Unity app...');
  const launched = await launchUnityApp();
  if (!launched) {
    sendLogToConsoleHTML('Unity launch failed. Check Unity path in settings.', 'error');
    if (nativeUIBridge) nativeUIBridge.setLayerHidden(false);
    return;
  }
  await new Promise(resolve => setTimeout(resolve, 3000));
  // Reconnect TCP to new Unity so mouse/keyboard events are forwarded again
  connectToUnityServer();
  pollAndAttachUnityIOSurface();
}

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
        consoleLog(`Unity texture update: frame ${frameCount}, size: ${pixelData.width}x${pixelData.height}, buffer length: ${buffer?.length || 0}, hasNonZeroData: ${hasNonZeroData}`);
        if (frameCount === 1 && buffer && buffer.length > 0) {
          // Log first few pixels
          consoleLog(`First pixel sample: R=${buffer[2]}, G=${buffer[1]}, B=${buffer[0]}, A=${buffer[3]}`);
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

// Connect to Unity TCP server as CLIENT
// Unity is the SERVER, Electron is the CLIENT
function connectToUnityServer() {
  if (unitySocket && !unitySocket.destroyed) {
    return; // Already connected
  }

  const client = net.createConnection({ host: '127.0.0.1', port: 7777 }, () => {
    consoleLog('✅ Connected to Unity TCP server');
    unitySocket = client;
  });

  client.on('error', (err: any) => {
    // Silently handle connection errors - Unity might not be running yet
    if (err.code === 'ECONNREFUSED') {
      // Unity not ready yet, will retry later
      unitySocket = null;
    } else {
      consoleLog('❌ TCP connection error: ' + err.message, 'error');
      unitySocket = null;
    }
  });

  client.on('close', () => {
    consoleLog('❌ Disconnected from Unity TCP server');
    unitySocket = null;
    // Retry connection after a delay
    setTimeout(() => {
      if (!unitySocket || unitySocket.destroyed) {
        connectToUnityServer();
      }
    }, 2000);
  });

  client.on('data', (data) => {
    const dataStr = data.toString();

    // Check if this is a log message from Unity
    if (dataStr.startsWith('LOG|')) {
      const parts = dataStr.trim().split('|');
      if (parts.length >= 4) {
        const level = parts[1];
        const timestamp = parts[2];
        const message = parts.slice(3).join('|');
        consoleLog(`[Unity ${timestamp}] ${message}`, level as 'log' | 'info' | 'warn' | 'error');
      }
    } else {
      consoleLog('📥 Received data from Unity: ' + dataStr);
    }
  });

  // Test send immediately to verify connection
  client.write('TEST_CONNECTION\n', (err) => {
    if (err) {
      consoleLog('❌ Failed to send test message: ' + err.message, 'error');
    } else {
      consoleLog('✅ Test message sent successfully');
    }
  });
}

// Try to connect to Unity server after app is ready
// Unity might start before Electron, so we retry if connection fails
app.whenReady().then(() => {
  // Try connecting immediately
  connectToUnityServer();
  
  // Also retry periodically if not connected
  setInterval(() => {
    if (!unitySocket || unitySocket.destroyed) {
      connectToUnityServer();
    }
  }, 5000); // Retry every 5 seconds
});

app.whenReady().then(async () => {
  // TCP connection to Unity is handled by connectToUnityServer()
  // Unity is the server, Electron connects as client

  // Test console logging to HTML
  consoleLog('🚀 Unisis Editor started successfully', 'info');

  // Test dynamic logging after a delay
  setTimeout(() => {
    consoleLog('📝 This is a test log message from main process', 'log');
  }, 2000);

  setTimeout(() => {
    consoleLog('ℹ️ This is a test info message', 'info');
  }, 4000);

  setTimeout(() => {
    consoleLog('⚠️ This is a test warning message', 'warn');
  }, 6000);

  setTimeout(() => {
    consoleLog('❌ This is a test error message', 'error');
  }, 8000);

  // Set name again after app is ready, just to be sure
  if (process.platform === 'darwin') {
    app.setName('Unisis');
  }

  // Handle Unity initialization based on auto-launch setting
  const autoLaunchEnabled = store.get('unityAutoLaunch', true) as boolean;
  console.log('Unity auto-launch setting:', autoLaunchEnabled);
  console.log('Unity path:', store.get('unityPath', ''));
  
  if (autoLaunchEnabled) {
    consoleLog('✅ Auto-launch enabled, launching Unity APP before creating window...');
    const unityLaunched = await launchUnityApp();
    if (unityLaunched) {
      consoleLog('✅ Unity APP launched successfully, waiting for it to initialize...');
      // Wait for Unity to fully start up (adjust timing as needed)
      await new Promise(resolve => setTimeout(resolve, 3000));
      consoleLog('Unity initialization wait complete, checking bridge status...');
      consoleLog('Unity bridge ready: ' + (unityBridge ? unityBridge.isReady() : 'null'));
    } else {
      consoleLog('❌ Unity APP launch failed or not configured', 'error');
      consoleLog('   - Check Unity path configuration in settings', 'error');
      consoleLog('   - Check native launcher module is compiled', 'error');
    }
  } else {
    console.log('Auto-launch disabled - Unity should be started manually');
    console.log('Note: Input controls will work once Unity is running and connected');
    // Still wait a bit in case user starts Unity manually
    await new Promise(resolve => setTimeout(resolve, 1000));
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
  // Kill Python process spawned by Reload (lifecycle tied to this app)
  killCurrentPythonProcess();
  // Kill Unity APP when Electron quits
  console.log('🛑 Killing Unity APP before Electron quits...');
  killUnityApp().catch(err => {
    console.error('Error killing Unity APP on quit:', err);
  });

  // Close TCP connections
  if (unitySocket) {
    unitySocket.end();
    unitySocket = null;
  }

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
