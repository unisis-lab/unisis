"""
TCP Socket Transport Implementation

Bidirectional communication via TCP socket
"""

import json
import socket
import threading
import time
from typing import Callable, Optional

from unisis.engine.transports.base import Transport


class TCP(Transport):
    """
    TCP Socket Transport Implementation

    This is the currently used transport method, bidirectional communication via TCP socket
    """

    def __init__(self, host="127.0.0.1", port=8888):
        """
        Initialize TCP transport

        Args:
            host: Server address
            port: Server port
        """
        self.host = host
        self.port = port
        self.socket = None
        self.client = None
        self.running = False

        # Send queue
        self.send_queue = []
        self.queue_lock = threading.Lock()

        # Callback functions
        self.receive_callback = None
        self.connected_callback = None
        self.disconnected_callback = None

        # Worker threads
        self._send_thread = None
        self._accept_thread = None
        self._receive_thread = None

        # Serialize all writes to the TCP socket (queued sends + immediate small control messages).
        self._send_lock = threading.Lock()

    def start(self) -> bool:
        """Start TCP server"""
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.socket.bind((self.host, self.port))
            self.socket.listen(1)
            self.socket.settimeout(1.0)  # Set timeout to check running status
            self.running = True

            print(f"[TCP] ✓ TCP server started on {self.host}:{self.port}")
            print(f"[TCP] Waiting for Unity connection...")
            print(f"[TCP] Please ensure:")
            print(f"  1. Unity scene is running (press Play button)")
            print(f"  2. Sync script is attached to GenesisObject")
            print(f"  3. Sync port is set to {self.port}")

            # Start thread to accept connections
            self._accept_thread = threading.Thread(
                target=self._accept_connection, daemon=True
            )
            self._accept_thread.start()

            # Start send thread
            self._send_thread = threading.Thread(target=self._send_worker, daemon=True)
            self._send_thread.start()

            return True
        except OSError as e:
            if e.errno == 48:  # Address already in use
                print(
                    f"[TCP] Error: Port {self.port} is already in use, please close other programs or use another port"
                )
            else:
                print(f"[TCP] Failed to start server: {e}")
                import traceback

                traceback.print_exc()
            self.running = False
            if self.socket:
                try:
                    self.socket.close()
                except Exception:
                    pass
                self.socket = None
            return False
        except Exception as e:
            print(f"[TCP] Failed to start server: {e}")
            import traceback

            traceback.print_exc()
            self.running = False
            if self.socket:
                try:
                    self.socket.close()
                except Exception:
                    pass
                self.socket = None
            return False

    def stop(self):
        """Stop TCP server and wait for worker threads to exit before closing sockets."""
        self.running = False
        # Wait for send thread to exit first (avoid "Bad file descriptor" when closing socket while it's sending)
        if self._send_thread and self._send_thread.is_alive():
            self._send_thread.join(timeout=0.5)
        if self._receive_thread and self._receive_thread.is_alive():
            self._receive_thread.join(timeout=0.3)
        if self._accept_thread and self._accept_thread.is_alive():
            self._accept_thread.join(timeout=0.5)
        if self.client:
            try:
                self.client.close()
            except Exception:
                pass
            self.client = None
        if self.socket:
            try:
                self.socket.close()
            except Exception:
                pass
            self.socket = None
        print("[TCP] Server stopped")

    def is_connected(self) -> bool:
        """Check if connected"""
        return self.client is not None and self.running

    def send(self, data: str) -> bool:
        """
        Send data (async, add to queue)

        Args:
            data: Data to send (string, usually JSON)

        Returns:
            bool: Whether successfully added to send queue
        """
        if not self.is_connected():
            return False

        with self.queue_lock:
            # Limit queue size to avoid excessive memory usage
            if len(self.send_queue) < 10:  # Keep at most 10 frames of data
                self.send_queue.append(data)
            else:
                # Queue full, discard oldest data
                self.send_queue.pop(0)
                self.send_queue.append(data)

        return True

    def send_immediate(self, data: str) -> bool:
        """
        Send UTF-8 JSON (one line) immediately, bypassing the async queue.

        Used for small control messages (camera_sensors, camera_frame_request) so they are not
        stuck behind large per-step state payloads.
        """
        if not self.is_connected():
            return False
        try:
            data_bytes = data.encode("utf-8")
            with self._send_lock:
                self.client.sendall(data_bytes)
            return True
        except Exception as e:
            if self.running:
                print(f"[TCP] ✗✗✗ send_immediate failed: {e}")
            return False

    def set_receive_callback(self, callback: Optional[Callable[[dict], None]]):
        """Set receive data callback function"""
        self.receive_callback = callback

    def set_connected_callback(self, callback: Optional[Callable[[], None]]):
        """Set connection success callback function"""
        self.connected_callback = callback

    def set_disconnected_callback(self, callback: Optional[Callable[[], None]]):
        """Set disconnection callback function"""
        self.disconnected_callback = callback

    def _client_socket_alive(self) -> bool:
        """True if the current client socket appears connected (not half-closed)."""
        if self.client is None:
            return False
        try:
            import select

            readable, _, _ = select.select([self.client], [], [], 0)
            if not readable:
                return True
            peek = self.client.recv(1, socket.MSG_PEEK)
            return bool(peek)
        except OSError:
            return False

    def _accept_connection(self):
        """Accept Unity connection"""
        while self.running:
            try:
                client, addr = self.socket.accept()
                if self.client is not None:
                    if self._client_socket_alive():
                        try:
                            client.close()
                        except Exception:
                            pass
                        print(
                            f"[TCP] Rejected extra Unity connection from {addr}: "
                            f"only one client per port (this server is {self.host}:{self.port}). "
                            f"If running multiple Unity instances, give each Sync a unique port matching each Python --unity-port."
                        )
                        continue
                    print(
                        f"[TCP] Replacing stale Unity connection with new client from {addr}"
                    )
                    try:
                        self.client.close()
                    except Exception:
                        pass
                    self.client = None
                    if self.disconnected_callback:
                        self.disconnected_callback()
                self.client = client
                self.client.settimeout(
                    120.0
                )  # Set long timeout (120 seconds) for fast sending of large data
                print(f"[TCP] Unity connected: {addr}")

                # Call connection success callback
                if self.connected_callback:
                    self.connected_callback()

                # Start receive thread (bidirectional communication: receive commands)
                self._receive_thread = threading.Thread(
                    target=self._receive_worker, daemon=True
                )
                self._receive_thread.start()
                print(f"[TCP] Receive thread started, ready to receive commands...")

            except socket.timeout:
                continue
            except Exception as e:
                if self.running:
                    print(f"[TCP] Accept connection error: {e}")
                break

    def _send_worker(self):
        """Background send thread, process data in queue"""
        while self.running:
            try:
                # Pop data from queue to send
                json_str = None

                with self.queue_lock:
                    queue_len = len(self.send_queue)
                    if self.send_queue and self.is_connected():
                        json_str = self.send_queue.pop(0)
                        if queue_len > 10:
                            print(f"[TCP] Queue length: {queue_len}, sending...")

                if json_str and self.is_connected():
                    try:
                        data_bytes = json_str.encode("utf-8")
                        data_size_mb = len(data_bytes) / (1024 * 1024)

                        if data_size_mb > 1:
                            print(
                                f"[TCP] Sending large data packet: {data_size_mb:.2f} MB"
                            )

                        # Fast segmented sending of large data, use 5MB chunks to speed up sending
                        with self._send_lock:
                            if len(data_bytes) > 1024 * 1024:  # Larger than 1MB
                                chunk_size = 5 * 1024 * 1024  # 5MB chunks, fast sending
                                sent = 0
                                while sent < len(data_bytes):
                                    chunk = data_bytes[sent : sent + chunk_size]
                                    self.client.sendall(chunk)
                                    sent += len(chunk)
                                print(
                                    f"[TCP] ✓ Large data packet sent: {data_size_mb:.2f} MB"
                                )
                            else:
                                self.client.sendall(data_bytes)
                    except Exception as e:
                        if self.running:
                            print(f"[TCP] ✗✗✗ Failed to send data: {e}")
                            import traceback

                            traceback.print_exc()
                        self.client = None
                        # Call disconnection callback only when not shutting down
                        if self.running and self.disconnected_callback:
                            self.disconnected_callback()

                # Avoid excessive CPU usage
                time.sleep(0.001)  # 1ms
            except Exception as e:
                if self.running:
                    print(f"[TCP] Send thread error: {e}")
                time.sleep(0.01)

    def _receive_worker(self):
        """Background receive thread, receive commands from Unity"""
        buffer = b""
        while self.running and self.is_connected():
            try:
                if not self.is_connected():
                    break

                # Non-blocking receive
                try:
                    data = self.client.recv(4096)
                    if not data:
                        # Connection closed, exit loop
                        break
                    buffer += data

                    # Process complete messages (separated by newline)
                    while b"\n" in buffer:
                        line, buffer = buffer.split(b"\n", 1)
                        if line:
                            try:
                                line_str = line.decode("utf-8").strip()
                                # Unity Sync sends log lines (and stack traces) on the same socket; only JSON commands start with { or [
                                if line_str.startswith("LOG|") or (
                                    line_str and line_str[0] not in ("{", "[")
                                ):
                                    continue  # skip log lines and non-JSON (e.g. stack trace continuation)
                                cmd = json.loads(line_str)

                                # Call receive callback
                                if self.receive_callback:
                                    self.receive_callback(cmd)

                            except json.JSONDecodeError as e:
                                # Only log parse failure for lines that looked like JSON
                                print(
                                    f"[TCP] JSON parse failed: {e}, data: {line_str[:120]}"
                                )
                            except Exception as e:
                                print(f"[TCP] Failed to process command: {e}")
                                import traceback

                                traceback.print_exc()
                except socket.timeout:
                    # Timeout is normal, continue loop
                    continue
                except Exception as e:
                    if self.running:
                        print(f"[TCP] Receive data error: {e}")
                        import traceback

                        traceback.print_exc()
                    break

                # Avoid excessive CPU usage
                time.sleep(0.001)
            except Exception as e:
                if self.running:
                    print(f"[TCP] Receive thread error: {e}")
                    import traceback

                    traceback.print_exc()
                time.sleep(0.01)

        # Connection disconnected
        if self.client is not None:
            self.client = None
            print("[TCP] Unity connection disconnected")
            # Call disconnection callback
            if self.disconnected_callback:
                self.disconnected_callback()
