using UnityEngine;
using System;
using System.Collections.Generic;
using System.Net.Sockets;
using System.IO;
using System.Threading;

/// <summary>
/// Electron Event Manager - Receives events from Electron and distributes them to Unity components
/// This is the central hub for all Electron events (input, output, etc.)
/// </summary>
public class ElectronEventManager : MonoBehaviour
{
    // Singleton instance
    private static ElectronEventManager _instance;
    public static ElectronEventManager Instance
    {
        get
        {
            if (_instance == null)
            {
                _instance = FindObjectOfType<ElectronEventManager>();
                if (_instance == null)
                {
                    GameObject go = new GameObject("ElectronEventManager");
                    _instance = go.AddComponent<ElectronEventManager>();
                }
            }
            return _instance;
        }
    }

    // Input event data structure
    [System.Serializable]
    public class InputEventData
    {
        public string type;
        public string key;
        public string code;
        public int button;
        public float x;
        public float y;
        public float deltaX;
        public float deltaY;
        public int buttons;
        public bool ctrlKey;
        public bool shiftKey;
        public bool altKey;
        public long timestamp;
    }

    // Events for keyboard input
    public static event Action<string> OnKeyDown;
    public static event Action<string> OnKeyUp;

    // Events for mouse input
    public static event Action<int, Vector2> OnMouseDown;  // button, position
    public static event Action<int, Vector2> OnMouseUp;    // button, position
    public static event Action<Vector2, Vector2> OnMouseMove; // position, delta

    // Convenience events for specific mouse buttons
    public static event Action<Vector2> OnLeftMouseDown;
    public static event Action<Vector2> OnLeftMouseUp;
    public static event Action<Vector2> OnRightMouseDown;
    public static event Action<Vector2> OnRightMouseUp;

    // Current mouse position (updated on every mouse move)
    public static Vector2 LastMousePosition { get; private set; }
    public static bool HasReceivedElectronMouseInput { get; private set; }

    // Network communication - Unity is the TCP SERVER, waiting for Electron to connect
    private TcpListener tcpListener;
    private TcpClient tcpClient;
    private NetworkStream networkStream;
    private StreamReader streamReader;
    private Thread acceptThread;
    private Thread networkThread;
    private Queue<System.Action> mainThreadActions = new Queue<System.Action>();

    private bool networkInitialized = false;
    private float networkInitDelay = 1.0f;
    private float networkInitTimer = 0f;
    private const int TCP_PORT = 7777;

    // Key state tracking (for components that need to query key state)
    private Dictionary<string, bool> keyStates = new Dictionary<string, bool>();

    // Mouse state tracking
    private bool rightMouseButtonDown = false;
    private bool leftMouseButtonDown = false;

    void Awake()
    {
        if (_instance == null)
        {
            _instance = this;
        }
        else if (_instance != this)
        {
            // IMPORTANT:
            // In multi-UnisisObject setups, ElectronEventManager may exist on multiple prefab instances.
            // Destroying the whole GameObject can accidentally delete an entire UnisisObject hierarchy.
            // Keep the first instance and only remove the duplicate component.
            Destroy(this);
            return;
        }
    }

    void Start()
    {
        // Network will be initialized in Update() after a short delay
    }

    void Update()
    {
        // Delayed network initialization
        if (!networkInitialized)
        {
            networkInitTimer += Time.deltaTime;
            if (networkInitTimer >= networkInitDelay)
            {
                InitializeNetworkConnection();
                networkInitialized = true;
            }
        }

        // Process queued actions from network thread
        lock (mainThreadActions)
        {
            while (mainThreadActions.Count > 0)
            {
                var action = mainThreadActions.Dequeue();
                action();
            }
        }

        // Process queued actions from network thread on main thread
        lock (mainThreadActions)
        {
            while (mainThreadActions.Count > 0)
            {
                mainThreadActions.Dequeue()?.Invoke();
            }
        }
    }

    /// <summary>
    /// Check if a key is currently pressed
    /// </summary>
    public bool IsKeyPressed(string keyCode)
    {
        return keyStates.ContainsKey(keyCode) && keyStates[keyCode];
    }

    /// <summary>
    /// Check if right mouse button is currently pressed
    /// </summary>
    public bool IsRightMouseButtonDown()
    {
        return rightMouseButtonDown;
    }

    /// <summary>
    /// Check if left mouse button is currently pressed
    /// </summary>
    public bool IsLeftMouseButtonDown()
    {
        return leftMouseButtonDown;
    }

    /// <summary>
    /// Start TCP server and wait for Electron to connect
    /// Unity is the SERVER, Electron is the CLIENT
    /// No logs - silently wait for connection
    /// </summary>
    private void InitializeNetworkConnection()
    {
        if (tcpListener != null && tcpListener.Server.IsBound)
        {
            return; // Already listening
        }

        CleanupConnection();

        try
        {
            tcpListener = new TcpListener(System.Net.IPAddress.Loopback, TCP_PORT);
            tcpListener.Start();
            
            // Start accept thread to wait for Electron connection (silently, no logs)
            acceptThread = new Thread(AcceptConnectionThread);
            acceptThread.IsBackground = true;
            acceptThread.Start();
        }
        catch (Exception e)
        {
            // Only log if port is already in use (real error)
            if (e.Message.Contains("already in use") || e.Message.Contains("EADDRINUSE"))
            {
                Debug.LogError($"[ElectronEventManager] Port {TCP_PORT} already in use: {e.Message}");
            }
            // Otherwise silently fail - Unity can work without Electron
        }
    }

    /// <summary>
    /// Thread that accepts incoming connections from Electron
    /// Silently waits - no logs until connection is established
    /// </summary>
    private void AcceptConnectionThread()
    {
        try
        {
            while (tcpListener != null && tcpListener.Server.IsBound)
            {
                try
                {
                    // Wait for Electron to connect (blocking call) - SILENTLY
                    tcpClient = tcpListener.AcceptTcpClient();
                    
                    if (tcpClient != null && tcpClient.Connected)
                    {
                        networkStream = tcpClient.GetStream();
                        networkStream.ReadTimeout = Timeout.Infinite;
                        streamReader = new StreamReader(networkStream);
                        
                        // Only log when connection is actually established
                        Debug.Log("[ElectronEventManager] ✅ Electron connected");
                        
                        // Start reading thread for this connection
                        networkThread = new Thread(NetworkReadThread);
                        networkThread.IsBackground = true;
                        networkThread.Start();
                        
                        // Exit accept thread after accepting one connection
                        break;
                    }
                }
                catch (Exception e)
                {
                    // Silently handle accept errors - Unity can work without Electron
                    if (tcpListener != null && tcpListener.Server.IsBound)
                    {
                        Thread.Sleep(1000); // Wait before retrying
                    }
                }
            }
        }
        catch (Exception e)
        {
            // Silently handle thread errors - Unity can work without Electron
        }
    }

    /// <summary>
    /// Clean up network connection resources and reset input state to prevent stuck keys/mouse causing camera drift.
    /// </summary>
    private void CleanupConnection()
    {
        // Reset input state so camera does not keep moving when connection is lost (e.g. missed keyup/mouseup)
        keyStates.Clear();
        rightMouseButtonDown = false;
        leftMouseButtonDown = false;

        try
        {
            if (networkStream != null)
            {
                networkStream.Close();
                networkStream = null;
            }
            if (streamReader != null)
            {
                streamReader.Close();
                streamReader = null;
            }
            if (tcpClient != null)
            {
                tcpClient.Close();
                tcpClient = null;
            }
            if (networkThread != null && networkThread.IsAlive)
            {
                networkThread.Abort();
            }
            networkThread = null;
            if (acceptThread != null && acceptThread.IsAlive)
            {
                acceptThread.Abort();
            }
            acceptThread = null;
            if (tcpListener != null)
            {
                tcpListener.Stop();
                tcpListener = null;
            }
        }
        catch { }
    }

    /// <summary>
    /// Network reading thread for TCP communication
    /// </summary>
    private void NetworkReadThread()
    {
        System.Text.StringBuilder buffer = new System.Text.StringBuilder();
        byte[] byteBuffer = new byte[4096];

        Debug.Log("[ElectronEventManager] Network read thread started");

        try
        {
            while (tcpClient != null && tcpClient.Connected && networkStream != null)
            {
                try
                {
                    if (networkStream.DataAvailable)
                    {
                        int bytesRead = networkStream.Read(byteBuffer, 0, byteBuffer.Length);
                        if (bytesRead > 0)
                        {
                            string data = System.Text.Encoding.UTF8.GetString(byteBuffer, 0, bytesRead);
                            buffer.Append(data);

                            string bufferStr = buffer.ToString();
                            int lastNewline = bufferStr.LastIndexOf('\n');
                            if (lastNewline >= 0)
                            {
                                string[] lines = bufferStr.Substring(0, lastNewline + 1).Split('\n');
                                buffer.Clear();
                                buffer.Append(bufferStr.Substring(lastNewline + 1));

                                foreach (string line in lines)
                                {
                                    if (!string.IsNullOrWhiteSpace(line))
                                    {
                                        ProcessInputLine(line.Trim());
                                    }
                                }
                            }
                        }
                    }
                    else
                    {
                        Thread.Sleep(10);
                    }
                }
                catch (IOException e)
                {
                    Debug.LogWarning("[ElectronEventManager] Network read error (disconnected): " + e.Message);
                    break;
                }
                catch (Exception e)
                {
                    Debug.LogWarning($"[ElectronEventManager] Network read thread error: {e.Message}");
                    Thread.Sleep(100);
                }
            }
        }
        catch (Exception e)
        {
            Debug.LogWarning($"[ElectronEventManager] Network read thread fatal error: {e.Message}");
        }
        finally
        {
            Debug.Log("[ElectronEventManager] Network read thread exited - connection lost, will retry");
            CleanupConnection();
            networkThread = null;
        }
    }

    /// <summary>
    /// Process a single input event line from Electron
    /// </summary>
    private void ProcessInputLine(string line)
    {
        // Skip empty lines
        if (string.IsNullOrWhiteSpace(line))
        {
            return;
        }

        // Handle special non-JSON messages (like connection test messages)
        if (line == "TEST_CONNECTION" || line.StartsWith("TEST_"))
        {
            Debug.Log($"[ElectronEventManager] Received test message: {line}");
            return;
        }

        // Try to parse as JSON input event
        try
        {
            var inputEvent = JsonUtility.FromJson<InputEventData>(line);
            if (inputEvent != null && !string.IsNullOrEmpty(inputEvent.type))
            {
                lock (mainThreadActions)
                {
                    mainThreadActions.Enqueue(() =>
                    {
                        switch (inputEvent.type)
                        {
                            case "keydown":
                                HandleKeyDown(inputEvent);
                                break;
                            case "keyup":
                                HandleKeyUp(inputEvent);
                                break;
                            case "mousedown":
                                HandleMouseDown(inputEvent);
                                break;
                            case "mouseup":
                                HandleMouseUp(inputEvent);
                                break;
                            case "mousemove":
                                HandleMouseMove(inputEvent);
                                break;
                            default:
                                Debug.LogWarning($"[ElectronEventManager] Unknown input event type: {inputEvent.type}");
                                break;
                        }
                    });
                }
            }
        }
        catch (Exception e)
        {
            // Only log warning if it's not a known test message
            if (!line.StartsWith("TEST_"))
            {
                Debug.LogWarning($"[ElectronEventManager] Failed to parse network input line: {line}, Error: {e.Message}");
            }
        }
    }

    /// <summary>
    /// Handle key down event
    /// </summary>
    private void HandleKeyDown(InputEventData inputEvent)
    {
        string keyCode = inputEvent.code;
        keyStates[keyCode] = true;
        OnKeyDown?.Invoke(keyCode);
    }

    /// <summary>
    /// Handle key up event
    /// </summary>
    private void HandleKeyUp(InputEventData inputEvent)
    {
        string keyCode = inputEvent.code;
        keyStates[keyCode] = false;
        OnKeyUp?.Invoke(keyCode);
    }

    /// <summary>
    /// Handle mouse down event
    /// </summary>
    private void HandleMouseDown(InputEventData inputEvent)
    {
        // Electron/native sends Unity screen space: x in [0, width], y in [0, height] with y=0 at BOTTOM, y=height at TOP
        Vector2 unityPos = new Vector2(inputEvent.x, inputEvent.y);
        LastMousePosition = unityPos;
        HasReceivedElectronMouseInput = true;

        Debug.Log($"[ElectronEventManager] MouseDown: x={inputEvent.x:F2} y={inputEvent.y:F2} | Screen={Screen.width}x{Screen.height} (y=0 bottom, y=height top)");

        if (inputEvent.button == 0) // Left mouse button
        {
            leftMouseButtonDown = true;
            OnLeftMouseDown?.Invoke(unityPos);
        }
        else if (inputEvent.button == 1) // Right mouse button
        {
            rightMouseButtonDown = true;
            OnRightMouseDown?.Invoke(unityPos);
        }

        OnMouseDown?.Invoke(inputEvent.button, unityPos);
    }

    /// <summary>
    /// Handle mouse up event
    /// </summary>
    private void HandleMouseUp(InputEventData inputEvent)
    {
        Vector2 unityPos = new Vector2(inputEvent.x, inputEvent.y);
        LastMousePosition = unityPos;
        HasReceivedElectronMouseInput = true;

        Debug.Log($"[ElectronEventManager] MouseUp: x={inputEvent.x:F2} y={inputEvent.y:F2} | Screen={Screen.width}x{Screen.height} (y=0 bottom, y=height top)");

        if (inputEvent.button == 0) // Left mouse button
        {
            leftMouseButtonDown = false;
            OnLeftMouseUp?.Invoke(unityPos);
        }
        else if (inputEvent.button == 1) // Right mouse button
        {
            rightMouseButtonDown = false;
            OnRightMouseUp?.Invoke(unityPos);
        }

        OnMouseUp?.Invoke(inputEvent.button, unityPos);
    }

    /// <summary>
    /// Handle mouse move event
    /// </summary>
    private void HandleMouseMove(InputEventData inputEvent)
    {
        Vector2 unityPos = new Vector2(inputEvent.x, inputEvent.y);
        Vector2 delta = new Vector2(inputEvent.deltaX, inputEvent.deltaY);
        LastMousePosition = unityPos;
        HasReceivedElectronMouseInput = true;

        OnMouseMove?.Invoke(unityPos, delta);
    }

    /// <summary>
    /// Handle input events from Electron via Unity bridge (for auto-launched Unity)
    /// This method can be called directly from Unity bridge
    /// </summary>
    public void OnElectronInput(string jsonData)
    {
        try
        {
            var inputEvent = JsonUtility.FromJson<InputEventData>(jsonData);
            if (inputEvent != null && !string.IsNullOrEmpty(inputEvent.type))
            {
                switch (inputEvent.type)
                {
                    case "keydown":
                        HandleKeyDown(inputEvent);
                        break;
                    case "keyup":
                        HandleKeyUp(inputEvent);
                        break;
                    case "mousedown":
                        HandleMouseDown(inputEvent);
                        break;
                    case "mouseup":
                        HandleMouseUp(inputEvent);
                        break;
                    case "mousemove":
                        HandleMouseMove(inputEvent);
                        break;
                    default:
                        Debug.LogWarning($"[ElectronEventManager] Unknown input event type: {inputEvent.type}");
                        break;
                }
            }
        }
        catch (Exception e)
        {
            Debug.LogWarning($"[ElectronEventManager] Failed to parse Electron input JSON: {jsonData}, Error: {e.Message}");
        }
    }

    void OnDisable()
    {
        CleanupConnection();
    }

    void OnDestroy()
    {
        CleanupConnection();
        if (_instance == this)
        {
            _instance = null;
        }
    }
}
