// Global canvas reference for texture updates
let gTextureCanvas: HTMLCanvasElement | null = null;
let gStopPlaceholderAnimation: (() => void) | null = null;

// Main editor logic - register event listeners
console.log('Renderer script loaded, window.electronAPI:', !!window.electronAPI);

// Function to setup texture update listener
function setupTextureUpdateListener() {
  if (window.electronAPI && window.electronAPI.textureUnityUpdate) {
    console.log('Registering textureUnityUpdate listener...');
    let updateCount = 0;
    const listener = (data: { buffer: Buffer; width: number; height: number; bytesPerRow: number }) => {
      updateCount++;
      if (updateCount === 1 || updateCount % 60 === 0) {
        console.log(`Renderer received Unity texture update #${updateCount}, size: ${data.width}x${data.height}, buffer length: ${data.buffer?.length || 0}`);
      }
      // Stop placeholder animation immediately when Unity texture arrives
      if (gStopPlaceholderAnimation) {
        console.log('Stopping placeholder animation');
        gStopPlaceholderAnimation();
        gStopPlaceholderAnimation = null;
      }
      // Use global canvas reference or find it
      const canvas = gTextureCanvas || (document.getElementById('texture-canvas') as HTMLCanvasElement);
      if (canvas) {
        updateUnityTextureOnCanvas(canvas, data);
      } else {
        if (updateCount === 1) {
          console.warn('Canvas not found, storing update for later');
        }
      }
    };
    window.electronAPI.textureUnityUpdate(listener);
    console.log('textureUnityUpdate listener registered successfully');
    return true;
  } else {
    console.error('textureUnityUpdate API not available!', window.electronAPI);
    return false;
  }
}

// Try to setup immediately
if (!setupTextureUpdateListener()) {
  // If not available, try again after a short delay
  setTimeout(() => {
    console.log('Retrying textureUnityUpdate listener registration...');
    setupTextureUpdateListener();
  }, 100);
}

document.addEventListener('DOMContentLoaded', () => {
  console.log('Unisis Editor loaded');

  // Initialize texture renderer display
  initTextureDisplay();

  // Check Unity connection status
  checkUnityStatus();

  // Setup native menu listener
  setupNativeMenuListener();

  // Setup Unity control button events
  setupUnityControls();

  // Update status bar periodically
  updateStatusBar();
});


/**
 * Initialize texture display in Unity view area
 */
async function initTextureDisplay() {
  const unityViewContainer = document.getElementById('unity-view');
  if (!unityViewContainer) {
    console.error('Unity view container not found');
    return;
  }

  // Clear placeholder content
  unityViewContainer.innerHTML = '';
  
  // Create canvas for texture display
  const canvas = document.createElement('canvas');
  canvas.id = 'texture-canvas';
  canvas.style.width = '100%';
  canvas.style.height = '100%';
  canvas.style.display = 'block';
  unityViewContainer.appendChild(canvas);
  
  // Store global reference for event listener
  gTextureCanvas = canvas;
  console.log('Canvas created and stored in global reference');

  let placeholderAnimationRunning = false;
  let unityDisplayActive = false;

  // Listen for texture ready event
  if (window.electronAPI && window.electronAPI.textureReady) {
    window.electronAPI.textureReady(async (data: { surfaceID: number; fromUnity?: boolean }) => {
      console.log('Texture ready, IOSurface ID:', data.surfaceID, 'fromUnity:', data.fromUnity);
      
      if (data.fromUnity && data.surfaceID > 0) {
        // Unity IOSurface - use it for display
        console.log('Switching to Unity IOSurface:', data.surfaceID, 'Mach Port:', (data as any).machPort);
        // Stop placeholder immediately
        placeholderAnimationRunning = false;
        unityDisplayActive = true;
        
        // Request Electron to display Unity IOSurface
        if (window.electronAPI && window.electronAPI.textureDisplayUnity) {
          const result = await window.electronAPI.textureDisplayUnity({ 
            surfaceID: data.surfaceID,
            machPort: (data as any).machPort 
          });
          if (result.success) {
            // Stop placeholder animation
            // Start Unity texture update display
            startUnityTextureDisplay(canvas);
          } else {
            console.error('Failed to display Unity texture:', (result as any).message || 'Unknown error');
            const stopFn = startPlaceholderAnimation(canvas);
            if (stopFn) gStopPlaceholderAnimation = stopFn;
          }
        } else {
          const stopFn = startPlaceholderAnimation(canvas);
          if (stopFn) gStopPlaceholderAnimation = stopFn;
        }
      } else {
        // Test renderer - show placeholder
        const stopFn = startPlaceholderAnimation(canvas);
        if (stopFn) gStopPlaceholderAnimation = stopFn;
      }
    });
  }
  
  // Listen for Unity texture updates - MUST register BEFORE any events are sent
  console.log('Setting up textureUnityUpdate listener...', window.electronAPI);
  if (window.electronAPI && window.electronAPI.textureUnityUpdate) {
    console.log('textureUnityUpdate API is available, registering listener');
    let updateCount = 0;
    const listener = (data: { buffer: Buffer; width: number; height: number; bytesPerRow: number }) => {
      updateCount++;
      if (updateCount === 1 || updateCount % 60 === 0) {
        console.log(`Renderer received Unity texture update #${updateCount}, size: ${data.width}x${data.height}`);
      }
      if (!unityDisplayActive) {
        console.log('Switching to Unity display mode');
        unityDisplayActive = true;
        placeholderAnimationRunning = false;
      }
      updateUnityTextureOnCanvas(canvas, data);
    };
    window.electronAPI.textureUnityUpdate(listener);
    console.log('textureUnityUpdate listener registered successfully');
    
    // Also try direct IPC access as fallback
    const { ipcRenderer } = (window as any).electronAPI._ipcRenderer || require('electron').ipcRenderer;
    if (ipcRenderer) {
      console.log('Also registering direct IPC listener as fallback');
      ipcRenderer.on('texture:unity-update', (event: any, data: any) => {
        console.log('Direct IPC received texture:unity-update');
        listener(data);
      });
    }
  } else {
    console.error('textureUnityUpdate API not available!', window.electronAPI);
  }

  // Try to initialize texture renderer
  if (window.electronAPI && window.electronAPI.textureInit) {
    const unityViewRect = unityViewContainer.getBoundingClientRect();
    const result = await window.electronAPI.textureInit({
      width: Math.floor(unityViewRect.width) || 1370,
      height: Math.floor(unityViewRect.height) || 980
    });
    
      if (result.success && result.surfaceID) {
      console.log('Texture renderer initialized, Surface ID:', result.surfaceID);
      // Start animation while waiting for actual texture
      const stopFn = startPlaceholderAnimation(canvas);
      if (stopFn) gStopPlaceholderAnimation = stopFn;
    } else {
      console.error('Texture renderer initialization failed:', result.message);
      const stopFn = startPlaceholderAnimation(canvas);
      if (stopFn) gStopPlaceholderAnimation = stopFn;
    }
  } else {
    // Fallback: show placeholder animation
    const stopFn = startPlaceholderAnimation(canvas);
    if (stopFn) gStopPlaceholderAnimation = stopFn;
  }
}

/**
 * Start placeholder animation on canvas (temporary, until texture is ready)
 */
function startPlaceholderAnimation(canvas: HTMLCanvasElement) {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const resizeCanvas = () => {
    const rect = canvas.getBoundingClientRect();
    canvas.width = rect.width;
    canvas.height = rect.height;
  };
  resizeCanvas();
  window.addEventListener('resize', resizeCanvas);

  let frame = 0;
  let animationId: number | null = null;
  
  function animate() {
    if (!ctx) return;
    
    const width = canvas.width;
    const height = canvas.height;
    
    // Clear
    ctx.fillStyle = '#1a1a1a';
    ctx.fillRect(0, 0, width, height);
    
    // Draw animated gradient
    frame++;
    const hue = (frame % 360) / 360;
    const gradient = ctx.createLinearGradient(0, 0, width, height);
    gradient.addColorStop(0, `hsl(${hue * 360}, 70%, 50%)`);
    gradient.addColorStop(1, `hsl(${(hue + 0.5) * 360}, 70%, 30%)`);
    
    ctx.fillStyle = gradient;
    ctx.fillRect(0, 0, width, height);
    
    // Draw text - CHANGED to indicate waiting for Unity
    ctx.fillStyle = '#ffffff';
    ctx.font = '24px -apple-system, BlinkMacSystemFont, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('Waiting for Unity...', width / 2, height / 2 - 20);
    ctx.font = '14px monospace';
    ctx.fillText('Unity texture will appear here when ready', width / 2, height / 2 + 20);
    
    animationId = requestAnimationFrame(animate);
  }
  
  animate();
  
  // Return stop function
  const stopFunction = () => {
    if (animationId !== null) {
      cancelAnimationFrame(animationId);
      animationId = null;
    }
  };
  return stopFunction;
}

/**
 * Start Unity texture display on canvas
 */
function startUnityTextureDisplay(canvas: HTMLCanvasElement) {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  
  const resizeCanvas = () => {
    const rect = canvas.getBoundingClientRect();
    canvas.width = rect.width;
    canvas.height = rect.height;
  };
  resizeCanvas();
  window.addEventListener('resize', resizeCanvas);
  
  // Canvas will be updated via texture:unity-update event
}

/**
 * Update canvas with Unity texture data
 */
function updateUnityTextureOnCanvas(canvas: HTMLCanvasElement, data: { buffer: Buffer; width: number; height: number; bytesPerRow: number }) {
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    console.error('Canvas context not available!');
    return;
  }
  
  try {
    // Resize canvas if needed
    if (canvas.width !== data.width || canvas.height !== data.height) {
      console.log(`Resizing canvas from ${canvas.width}x${canvas.height} to ${data.width}x${data.height}`);
      canvas.width = data.width;
      canvas.height = data.height;
    }
    
    // Validate buffer
    if (!data.buffer || data.buffer.length === 0) {
      console.error('Invalid buffer data!', data);
      return;
    }
    
    // Create ImageData from buffer
    // Buffer is BGRA format, need to convert to RGBA for canvas
    const imageData = ctx.createImageData(data.width, data.height);
    const pixels = imageData.data;
    
    // Convert BGRA to RGBA using direct byte swapping (much faster than pixel-by-pixel loops)
    const buffer = data.buffer;
    const bytesPerRow = data.bytesPerRow;
    const width = data.width;
    const height = data.height;
    
    // Use Uint8Array for direct byte access
    const srcBytes = new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength);
    const dstBytes = pixels;
    
    // BGRA -> RGBA: swap B and R bytes (keep G and A)
    for (let y = 0; y < height; y++) {
      const srcRowOffset = y * bytesPerRow;
      const dstRowOffset = y * width * 4;
      
      for (let x = 0; x < width; x++) {
        const srcBase = srcRowOffset + x * 4;
        const dstBase = dstRowOffset + x * 4;
        
        // BGRA -> RGBA: swap B(0) and R(2), keep G(1) and A(3)
        dstBytes[dstBase]     = srcBytes[srcBase + 2]; // R
        dstBytes[dstBase + 1] = srcBytes[srcBase + 1]; // G
        dstBytes[dstBase + 2] = srcBytes[srcBase];     // B
        dstBytes[dstBase + 3] = srcBytes[srcBase + 3]; // A
      }
    }
    
    // Draw to canvas
    ctx.putImageData(imageData, 0, 0);
  } catch (error) {
    console.error('Error updating Unity texture on canvas:', error);
  }
}

/**
 * Check Unity connection status
 */
async function checkUnityStatus() {
  if (window.electronAPI) {
    const status = await window.electronAPI.unityIsReady();
    updateUnityStatus(status.ready);
  }
}

/**
 * Update Unity status display
 */
function updateUnityStatus(ready: boolean) {
  const statusItem = document.querySelector('.status-item:nth-child(2)');
  if (statusItem) {
    statusItem.textContent = ready ? 'Unity: Connected' : 'Unity: Not Connected';
  }
}

/**
 * Setup native menu action listener
 */
function setupNativeMenuListener() {
  // Listen for menu actions from native menu bar
  if (window.electronAPI) {
    const { ipcRenderer } = require('electron');
    ipcRenderer.on('menu-action', (event: any, action: string) => {
      handleMenuAction(action);
    });
    console.log('Native menu action listener registered');
  }
}

/**
 * Handle menu actions
 */
function handleMenuAction(action: string) {
  console.log('Menu action:', action);
  
  // Execute corresponding operations based on action
  switch (action) {
    // File menu
    case 'new':
      console.log('New scene');
      break;
    case 'open':
      console.log('Open scene');
      break;
    case 'save':
      console.log('Save scene');
      break;
    case 'save-as':
      console.log('Save as');
      break;
    case 'import':
      console.log('Import asset');
      break;
    case 'export':
      console.log('Export scene');
      break;
    case 'exit':
      if (window.electronAPI) {
        window.electronAPI.close();
      }
      break;
    
    // Edit menu
    case 'undo':
      console.log('Undo');
      break;
    case 'redo':
      console.log('Redo');
      break;
    case 'cut':
      console.log('Cut');
      break;
    case 'copy':
      console.log('Copy');
      break;
    case 'paste':
      console.log('Paste');
      break;
    case 'duplicate':
      console.log('Duplicate');
      break;
    case 'delete':
      console.log('Delete');
      break;
    case 'select-all':
      console.log('Select all');
      break;
    case 'deselect':
      console.log('Deselect');
      break;
    
    // View menu
    case 'scene-hierarchy':
      console.log('Toggle scene hierarchy panel');
      break;
    case 'inspector':
      console.log('Toggle inspector panel');
      break;
    case 'console':
      console.log('Toggle console');
      break;
    case 'wireframe':
      console.log('Toggle wireframe mode');
      break;
    case 'gizmos':
      console.log('Toggle gizmos display');
      break;
    case 'grid':
      console.log('Toggle grid display');
      break;
    case 'fullscreen':
      console.log('Toggle fullscreen');
      break;
    
    // Tools menu
    case 'preferences':
      console.log('Open preferences');
      break;
    case 'project-settings':
      console.log('Open project settings');
      break;
    case 'build':
      console.log('Build project');
      break;
    case 'package-manager':
      console.log('Open package manager');
      break;
    case 'clear-cache':
      console.log('Clear cache');
      break;
    case 'about':
      console.log('About');
      break;
    
    default:
      console.log('Unknown action:', action);
  }
}

/**
 * Setup Unity control button events
 */
function setupUnityControls() {
  // Play button
  document.getElementById('btn-play')?.addEventListener('click', async () => {
    console.log('Play');
    if (window.electronAPI) {
      await window.electronAPI.unitySendMessage({
        gameObject: 'EditorController',
        method: 'Play',
        args: {}
      });
    }
  });

  // Pause button
  document.getElementById('btn-pause')?.addEventListener('click', async () => {
    console.log('Pause');
    if (window.electronAPI) {
      await window.electronAPI.unitySendMessage({
        gameObject: 'EditorController',
        method: 'Pause',
        args: {}
      });
    }
  });

  // Stop button
  document.getElementById('btn-stop')?.addEventListener('click', async () => {
    console.log('Stop');
    if (window.electronAPI) {
      await window.electronAPI.unitySendMessage({
        gameObject: 'EditorController',
        method: 'Stop',
        args: {}
      });
    }
  });
}




/**
 * Setup input event listeners for Unity camera control
 */
function setupInputListeners() {
  const unityView = document.getElementById('unity-view');
  if (!unityView) {
    console.error('Unity view not found for input listeners');
    return;
  }

  console.log('Setting up input listeners for unity-view');

  // Keyboard events - listen on document for global capture
  document.addEventListener('keydown', (e) => {
    console.log('JS: Keydown detected:', e.key);
    sendInputEvent('keydown', {
      key: e.key,
      code: e.code,
      ctrlKey: e.ctrlKey,
      shiftKey: e.shiftKey,
      altKey: e.altKey
    });
  });

  document.addEventListener('keyup', (e) => {
    console.log('JS: Keyup detected:', e.key);
    sendInputEvent('keyup', {
      key: e.key,
      code: e.code,
      ctrlKey: e.ctrlKey,
      shiftKey: e.shiftKey,
      altKey: e.altKey
    });
  });

  // Mouse events - listen on unity view
  unityView.addEventListener('mousedown', (e) => {
    console.log('JS: Mouse down detected:', e.button);
    sendInputEvent('mousedown', {
      button: e.button,
      x: e.clientX,
      y: e.clientY
    });
  });

  unityView.addEventListener('mouseup', (e) => {
    console.log('JS: Mouse up detected:', e.button);
    sendInputEvent('mouseup', {
      button: e.button,
      x: e.clientX,
      y: e.clientY
    });
  });

  unityView.addEventListener('mousemove', (e) => {
    // Only send when mouse is down
    if (e.buttons & 2) { // Right mouse button
      sendInputEvent('mousemove', {
        x: e.clientX,
        y: e.clientY,
        deltaX: e.movementX,
        deltaY: e.movementY,
        buttons: e.buttons
      });
    }
  });

  console.log('Input listeners registered');
}

/**
 * Send input event to main process
 */
function sendInputEvent(type: string, data: any) {
  try {
    const { ipcRenderer } = require('electron');
    const eventData = {
      type: type,
      ...data,
      timestamp: Date.now()
    };
    console.log('JS: Sending input event to main process:', type);
    ipcRenderer.send('input-event', eventData);
  } catch (error) {
    console.error('Failed to send input event:', error);
  }
}

/**
 * Update status bar
 */
function updateStatusBar() {
  // Update FPS (example, actual value should come from Unity)
  const fpsElement = document.getElementById('status-fps');
  if (fpsElement) {
    fpsElement.textContent = 'FPS: 60';
  }

  // Update periodically
  setTimeout(updateStatusBar, 1000);
}
