# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

import socket
import sys


def find_available_port(start_port, end_port):
    for port in range(start_port, end_port + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("localhost", port))
                return port
            except OSError as e:
                if e.errno == 98:  # Address already in use
                    continue
    raise RuntimeError("No available port in the range")


if __name__ == "__main__":
    # Port range for DDP usage
    start_port = 29500
    end_port = 29510
    
    # Parse command line arguments
    if len(sys.argv) > 1:
        start_port = int(sys.argv[1])
    if len(sys.argv) > 2:
        end_port = int(sys.argv[2])
    
    # Find an available port
    available_port = find_available_port(start_port, end_port)
    
    print(available_port)
