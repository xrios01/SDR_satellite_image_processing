import socket
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client_sock:
    client_sock.connect(('20.151.87.139', 12345))
    print("Connected successfully")
