import socket

import pytest

from modules.api import api


def _addrinfo(*ips):
    return [
        (socket.AF_INET6 if ":" in ip else socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 80))
        for ip in ips
    ]


@pytest.mark.parametrize("ips,expected", [
    (["93.184.216.34"], True),
    (["2606:2800:220:1:248:1893:25c8:1946"], True),
    # A public A record must not hide a private AAAA record.
    (["93.184.216.34", "fd00::1"], False),
    (["192.168.1.1"], False),
    # Transition addresses embedding a link-local IPv4 address.
    (["64:ff9b::a9fe:a9fe"], False),
    (["::ffff:0:a9fe:a9fe"], False),
    (["::a9fe:a9fe"], False),
    (["::ffff:127.0.0.1"], False),
])
def test_verify_url_checks_every_resolved_address(monkeypatch, ips, expected):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args, **kwargs: _addrinfo(*ips))
    assert api.verify_url("http://example.com/image.png") is expected


def test_verify_url_rejects_non_http_scheme():
    assert api.verify_url("file:///etc/passwd") is False


class _Response:
    def __init__(self, status_code, location=None):
        self.status_code = status_code
        self.headers = {"Location": location} if location else {}
        self.content = b"image"


def test_redirect_to_local_address_is_blocked(monkeypatch):
    monkeypatch.setattr(api.opts, "api_forbid_local_requests", True)
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, *args, **kwargs: _addrinfo(
        "169.254.169.254" if host == "169.254.169.254" else "93.184.216.34"))
    monkeypatch.setattr(api.requests, "get",
                        lambda url, **kwargs: _Response(302, "http://169.254.169.254/latest/meta-data/"))
    with pytest.raises(api.HTTPException):
        api._get_url("http://example.com/image.png", {})


def test_redirect_to_public_address_is_followed(monkeypatch):
    monkeypatch.setattr(api.opts, "api_forbid_local_requests", True)
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args, **kwargs: _addrinfo("93.184.216.34"))
    responses = {
        "http://example.com/image.png": _Response(302, "/real.png"),
        "http://example.com/real.png": _Response(200),
    }
    monkeypatch.setattr(api.requests, "get", lambda url, **kwargs: responses[url])
    assert api._get_url("http://example.com/image.png", {}).status_code == 200
