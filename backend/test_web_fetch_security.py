import asyncio
import socket

import httpcore
import main


def _dns_record(address):
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    return (family, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (address, 443))


def test_public_target_rejects_dns_answers_containing_private_addresses(monkeypatch):
    monkeypatch.setattr(
        main.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            _dns_record("93.184.216.34"),
            _dns_record("127.0.0.1"),
        ],
    )

    result = asyncio.run(main._resolve_public_http_target("https://example.org/article"))

    assert result is None


def test_public_target_returns_only_validated_public_addresses(monkeypatch):
    expected = ["93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946"]
    monkeypatch.setattr(
        main.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [_dns_record(address) for address in expected],
    )

    result = asyncio.run(main._resolve_public_http_target("https://example.org/article"))

    assert result == expected


def test_pinned_network_backend_connects_to_validated_ip_and_rejects_other_hosts():
    class FakeBackend:
        def __init__(self):
            self.hosts = []

        async def connect_tcp(self, host, port, **kwargs):
            self.hosts.append((host, port))
            return object()

    backend = FakeBackend()
    pinned = main._PinnedAsyncNetworkBackend(
        "example.org", ["93.184.216.34"], backend=backend
    )

    connection = asyncio.run(pinned.connect_tcp("example.org", 443))
    assert connection is not None
    assert backend.hosts == [("93.184.216.34", 443)]

    try:
        asyncio.run(pinned.connect_tcp("attacker.example", 443))
        assert False, "a hostname outside the validated request must be rejected"
    except httpcore.ConnectError as exc:
        assert "does_not_match_validated_hostname" in str(exc)

    assert backend.hosts == [("93.184.216.34", 443)]


def test_redirect_to_private_address_is_revalidated_before_second_request(monkeypatch):
    validations = []
    transports = []

    async def fake_resolve(url):
        validations.append(url)
        if len(validations) == 1:
            return ["93.184.216.34"]
        return None

    class FakeStream:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def stream(self, method, url):
            assert method == "GET"
            assert url == "https://example.org/start"
            return FakeStream()

    class FakeTransport:
        def __init__(self, hostname, addresses):
            transports.append((hostname, addresses))

    monkeypatch.setattr(main, "_resolve_public_http_target", fake_resolve)
    monkeypatch.setattr(main, "_PinnedAsyncHTTPTransport", FakeTransport)
    monkeypatch.setattr(main.httpx, "AsyncClient", FakeClient)
    monkeypatch.setattr(
        FakeStream,
        "__aenter__",
        lambda self: _async_response_context(
            self,
            status_code=302,
            headers={"location": "http://127.0.0.1/internal"},
        ),
    )

    result = asyncio.run(main.fetch_search_page(
        {"title": "Example", "url": "https://example.org/start"},
        "example",
    ))

    assert result["page_status"] == "fetch_failed"
    assert result["fetch_error"] == "ValueError"
    assert validations == [
        "https://example.org/start",
        "http://127.0.0.1/internal",
    ]
    assert transports == [("example.org", ["93.184.216.34"])]


async def _async_response_context(stream, *, status_code, headers):
    class Response:
        def __init__(self):
            self.status_code = status_code
            self.headers = headers

    return Response()
