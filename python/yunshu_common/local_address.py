"""Identify addresses belonging to this machine."""


def is_this_machine(url: str) -> bool:
    """True when every address the URL's host resolves to is one of this Mac's own."""
    import socket
    from urllib.parse import urlsplit

    try:
        host = urlsplit(url).hostname or ""
        if host == "localhost" or host.endswith(".localhost"):
            return True
        found = socket.getaddrinfo(host, None, type=socket.SOCK_DGRAM)
        for family, kind, proto, _, address in found:
            with socket.socket(family, kind, proto) as probe:
                probe.bind((address[0], 0, *address[2:]))  # only an own address binds
    except (OSError, ValueError):
        return False
    return bool(found)
