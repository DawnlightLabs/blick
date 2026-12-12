"""MCP server exposing Blick peripheral-vision tools to AI coding and desktop agents."""

from __future__ import annotations

from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    """MCP server entrypoint registered as `blick-mcp` (requires `pip install blick[mcp]`)."""
    raise NotImplementedError("blick-mcp server is not implemented yet.")


if __name__ == "__main__":
    raise SystemExit(main())
