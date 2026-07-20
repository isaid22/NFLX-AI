def notify_with_retry(socket_system, message):
    for _ in range(3):
        try:
            socket_system.connect_and_send(message)
            return True
        except ConnectionError:
            continue
    return False