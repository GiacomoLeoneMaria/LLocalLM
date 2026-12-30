"""`mlx_lm server` plus an API key, which it does not support by itself.

Without a key any web page could post to the engine port and make mlx_lm download and load a model of its choice."""

import hmac
import os

from mlx_lm import server

KEY_ENV = "LLOCALM_ENGINE_KEY"


def require_key(handler: type, key: str) -> None:
    """Make an http.server handler class refuse every request without the key, except /health."""
    parse_request = handler.parse_request

    def checked(self) -> bool:
        if not parse_request(self):
            return False
        sent = self.headers.get("Authorization", "")
        if self.path == "/health" or hmac.compare_digest(sent.encode(), f"Bearer {key}".encode()):
            return True
        self.close_connection = True
        self.send_error(401)
        return False

    handler.parse_request = checked


if __name__ == "__main__":
    require_key(server.APIHandler, os.environ[KEY_ENV])
    server.main()
