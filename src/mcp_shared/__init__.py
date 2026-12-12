"""One shared mailrag MCP daemon for every session on this machine.

``./mailrag mcp`` normally starts one full server per Claude session, each with
its own copy of the bge-m3 model. With ``MAILRAG_MCP_SHARED=1`` it instead runs
:mod:`src.mcp_shared.forwarder`, a small stdlib-only process that attaches to
(or starts) one :mod:`src.mcp_shared.daemon` and passes the session's MCP
messages through. See ``docs/MCP_SERVER.md``.

Keep this package ``__init__`` empty of imports: the forwarder must start without
loading the server, torch or the SDK.
"""
