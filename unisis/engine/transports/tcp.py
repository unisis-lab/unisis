"""
TCP Socket Transport Implementation

Bidirectional communication via TCP socket
"""
import json
import logging
import socket
import threading
import time
from typing import Callable, Optional

from unisis.engine.transports.base import Transport

logger = logging.getLogger(__name__)


class TCP(Transport):
    """
    TCP Socket Transport Implementation

    This is the currently used transport method, bidirectional communication via TCP socket
    """

    def __init__(self, host="127.0.0.1", port=9888):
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
        self._connection_lock = threading.Lock()

    def start(self) -> bool:
        """Start TCP server"""
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.socket.bind((self.host, self.port))
            self.socket.listen(1)
            self.socket.settimeout(1.0)  # Set timeout to check running status
            self.running = True

            logger.info(f"[TCP] ✓ TCP server started on {self.host}:{self.port}")
            logger.info("[TCP] Waiting for Unity connection...")
            logger.info("[TCP] Please ensure:")
            logger.info("  1. Unity scene is running (press Play button)")
            logger.info("  2. Sync script is attached to GenesisObject")
            logger.info(f"  3. Sync port is set to {self.port}")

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
                logger.error(f"[TCP] Error: Port {self.port} is already in use, please close other programs or use another port")
            else:
                logger.error(f"[TCP] Failed to start server: {e}")
                import traceback

                traceback.print_exc()
            self.running = False
            if self.socket:
                try:
                    self.socket.close()
                except OSError as exc:
                    logger.debug("TCP socket close after bind error ignored: %s", exc)
                self.socket = None
            return False
        except Exception as e:
            logger.error(f"[TCP] Failed to start server: {e}")
            import traceback

            traceback.print_exc()
            self.running = False
            if self.socket:
                try:
                    self.socket.close()
                except OSError as exc:
                    logger.debug("TCP socket close after bind error ignored: %s", exc)
                self.socket = None
            return False

    def stop(self):
        """Stop TCP server and wait for worker threads to exit before closing sockets."""
        self.running = False
        self._drop_client(self.client)
        for worker in (self._send_thread, self._receive_thread, self._accept_thread):
            if (
                worker
                and worker.is_alive()
                and worker is not threading.current_thread()
            ):
                worker.join(timeout=1.1)
        if self.socket:
            try:
                self.socket.close()
            except OSError as exc:
                logger.debug("TCP socket close during stop ignored: %s", exc)
            self.socket = None
        logger.info("[TCP] Server stopped")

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
        client = self.client
        try:
            data_bytes = data.encode("utf-8")
            with self._send_lock:
                client.sendall(data_bytes)
            return True
        except Exception as e:
            if self.running:
                logger.warning(f"[TCP] send_immediate failed: {e}")
            self._drop_client(client)
            return False

    def _drop_client(self, client):
        if client is None:
            return
        with self._connection_lock:
            owned = self.client is client
            if owned:
                self.client = None
        try:
            client.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        client.close()
        if owned and self.running and self.disconnected_callback:
            self.disconnected_callback()

    def set_receive_callback(self, callback: Optional[Callable[[dict], None]]):
        """Set receive data callback function"""
        self.receive_callback = callback

    def set_connected_callback(self, callback: Optional[Callable[[], None]]):
        """Set connection success callback function"""
        self.connected_callback = callback

    def set_disconnected_callback(self, callback: Optional[Callable[[], None]]):
        """Set disconnection callback function"""
        self.disconnected_callback = callback

    def _accept_connection(self):
        """Accept Unity connection"""
        while self.running:
            try:
                client, addr = self.socket.accept()
                client.settimeout(120.0)
                with self._connection_lock:
                    old_client = self.client
                    self.client = client
                self._drop_client(old_client)
                with self.queue_lock:
                    self.send_queue.clear()
                logger.info(f"[TCP] Unity connected: {addr}")

                # Call connection success callback
                if self.connected_callback:
                    self.connected_callback()

                # Start receive thread (bidirectional communication: receive commands)
                self._receive_thread = threading.Thread(
                    target=self._receive_worker, args=(client,), daemon=True
                )
                self._receive_thread.start()
                logger.info("[TCP] Receive thread started, ready to receive commands...")

            except socket.timeout:
                continue
            except Exception as e:
                if self.running:
                    logger.error(f"[TCP] Accept connection error: {e}")
                break

    def _send_worker(self):
        """Background send thread, process data in queue"""
        while self.running:
            try:
                # Pop data from queue to send
                json_str = None
                client = self.client

                with self.queue_lock:
                    queue_len = len(self.send_queue)
                    if self.send_queue and self.is_connected():
                        json_str = self.send_queue.pop(0)
                        if queue_len > 10:
                            logger.debug(f"[TCP] Queue length: {queue_len}, sending...")

                if json_str and client is not None and self.client is client:
                    try:
                        data_bytes = json_str.encode("utf-8")
                        data_size_mb = len(data_bytes) / (1024 * 1024)

                        if data_size_mb > 1:
                            logger.info(f"[TCP] Sending large data packet: {data_size_mb:.2f} MB")

                        # Fast segmented sending of large data, use 5MB chunks to speed up sending
                        with self._send_lock:
                            if len(data_bytes) > 1024 * 1024:  # Larger than 1MB
                                chunk_size = 5 * 1024 * 1024  # 5MB chunks, fast sending
                                sent = 0
                                while sent < len(data_bytes):
                                    chunk = data_bytes[sent : sent + chunk_size]
                                    client.sendall(chunk)
                                    sent += len(chunk)
                                logger.info(f"[TCP] ✓ Large data packet sent: {data_size_mb:.2f} MB")
                            else:
                                client.sendall(data_bytes)
                    except Exception as e:
                        if self.running:
                            logger.error(f"[TCP] ✗✗✗ Failed to send data: {e}")
                            import traceback

                            traceback.print_exc()
                        self._drop_client(client)

                # Avoid excessive CPU usage
                time.sleep(0.001)  # 1ms
            except Exception as e:
                if self.running:
                    logger.error(f"[TCP] Send thread error: {e}")
                time.sleep(0.01)

    def _receive_worker(self, client):
        """Background receive thread, receive commands from Unity"""
        buffer = bytearray()
        while self.running and self.client is client:
            try:
                if not self.is_connected():
                    break

                # Blocking receive with socket timeout
                try:
                    data = client.recv(65536)
                    if not data or self.client is not client:
                        # Connection closed, exit loop
                        break
                    buffer.extend(data)

                    # Process complete messages (separated by newline)
                    start = 0
                    while True:
                        nl = buffer.find(b"\n", start)
                        if nl < 0:
                            break
                        line = bytes(buffer[start:nl])
                        start = nl + 1
                        if line:
                            line_str = ""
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
                                logger.warning(f"[TCP] JSON parse failed: {e}, data: {line_str[:120]}")
                            except Exception as e:
                                logger.warning(f"[TCP] Failed to process command: {e}")
                                import traceback

                                traceback.print_exc()
                    if start > 0:
                        del buffer[:start]
                except socket.timeout:
                    # Timeout is normal, continue loop
                    continue
                except Exception as e:
                    if self.running:
                        logger.error(f"[TCP] Receive data error: {e}")
                        import traceback

                        traceback.print_exc()
                    break
            except Exception as e:
                if self.running:
                    logger.error(f"[TCP] Receive thread error: {e}")
                    import traceback

                    traceback.print_exc()
                time.sleep(0.01)

        self._drop_client(client)
