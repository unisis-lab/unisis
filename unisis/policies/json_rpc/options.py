"""Transport settings for the Unisis JSON policy protocol."""

# Three 640x480 RGB cameras fit even when expanded to JSON integer arrays.
GRPC_OPTIONS = (
    ("grpc.max_receive_message_length", 64 * 1024 * 1024),
    ("grpc.max_send_message_length", 64 * 1024 * 1024),
)
