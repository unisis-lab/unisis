import socket
import threading
import unittest
from unittest.mock import Mock

from unisis.engine.transports.tcp import TCP


class TCPConnections(unittest.TestCase):
    def test_old_receiver_cannot_disconnect_replacement(self):
        transport = TCP()
        transport.running = True
        old, peer = socket.socketpair()
        new, new_peer = socket.socketpair()
        for s in (old, peer, new, new_peer):
            self.addCleanup(s.close)
        transport.client = old
        transport.disconnected_callback = Mock()
        thread = threading.Thread(target=transport._receive_worker, args=(old,))
        thread.start()
        with transport._connection_lock:
            transport.client = new
        peer.close()
        thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertIs(transport.client, new)
        transport.disconnected_callback.assert_not_called()
        transport._drop_client(old)
        self.assertIs(transport.client, new)
        transport._drop_client(new)
        self.assertIsNone(transport.client)
        transport.disconnected_callback.assert_called_once()
        transport.running = False
