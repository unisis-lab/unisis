import { contextBridge, ipcRenderer } from 'electron';

// Expose safe APIs to renderer process
contextBridge.exposeInMainWorld('electronAPI', {
  // Unity related APIs (reserved)
  unityInit: () => ipcRenderer.invoke('unity:init'),
  unitySendMessage: (data: { gameObject: string; method: string; args: any }) =>
    ipcRenderer.invoke('unity:send-message', data),
  unityIsReady: () => ipcRenderer.invoke('unity:is-ready'),

  // Texture renderer APIs
  textureInit: (data: { width: number; height: number }) =>
    ipcRenderer.invoke('texture:init', data),
  textureGetSurfaceID: () => ipcRenderer.invoke('texture:get-surface-id'),
  textureReady: (callback: (data: { surfaceID: number; fromUnity?: boolean }) => void) => {
    ipcRenderer.on('texture:ready', (event, data) => callback(data));
  },
  textureDisplayUnity: (data: { surfaceID: number }) =>
    ipcRenderer.invoke('texture:display-unity', data),
  textureUnityUpdate: (callback: (data: { buffer: Buffer; width: number; height: number; bytesPerRow: number }) => void) => {
    ipcRenderer.on('texture:unity-update', (event, data) => callback(data));
  },
  textureSetLayerZPosition: (zPosition: number) =>
    ipcRenderer.invoke('texture:set-layer-zposition', zPosition),

  // Window controls
  minimize: () => ipcRenderer.invoke('window:minimize'),
  maximize: () => ipcRenderer.invoke('window:maximize'),
  close: () => ipcRenderer.invoke('window:close'),

  // Assets tree (for Resources panel)
  getAssetsTree: () => ipcRenderer.invoke('get-assets-tree'),

  // Unity configuration
  getUnityConfig: () => ipcRenderer.invoke('unity:get-config'),

  // Console logging
  onConsoleLog: (callback: (data: { message: string; level: string }) => void) => {
    ipcRenderer.on('console:log', (event, data) => callback(data));
  },
});

// TypeScript type definitions (for renderer process)
declare global {
  interface Window {
    electronAPI: {
      unityInit: () => Promise<{ success: boolean; message?: string }>;
      unitySendMessage: (data: { gameObject: string; method: string; args: any }) => Promise<{ success: boolean }>;
      unityIsReady: () => Promise<{ ready: boolean }>;
      textureInit: (data: { width: number; height: number }) => Promise<{ success: boolean; surfaceID?: number; message?: string }>;
      textureGetSurfaceID: () => Promise<{ surfaceID: number }>;
      textureReady: (callback: (data: { surfaceID: number; fromUnity?: boolean }) => void) => void;
      textureDisplayUnity: (data: { surfaceID: number; machPort?: number }) => Promise<{ success: boolean }>;
      textureUnityUpdate: (callback: (data: { buffer: Buffer; width: number; height: number; bytesPerRow: number }) => void) => void;
      textureSetLayerZPosition: (zPosition: number) => Promise<{ success: boolean }>;
      minimize: () => Promise<void>;
      maximize: () => Promise<void>;
      close: () => Promise<void>;
      getAssetsTree: () => Promise<{ success: boolean; tree: { name: string; path: string; isDirectory: boolean; children?: any[] } | null; error?: string }>;
      getUnityConfig: () => Promise<{ unityPath: string; autoLaunch: boolean }>;
      onConsoleLog: (callback: (data: { message: string; level: string }) => void) => void;
    };
  }
}
