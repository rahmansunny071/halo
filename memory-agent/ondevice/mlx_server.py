"""`mlx_lm.server` with a tolerant tool-call formatter.

Qwen3 sometimes emits `<tool_call>{"name": ...}</tool_call>` with no "arguments" key (or with
"parameters", or arguments as a JSON string). Stock mlx-lm raises KeyError on that request and
drops the connection; at temperature 0 every client retry repeats it. Here the call is normalized
instead, so the eval sees the call and scores it like any other. Arguments are as for mlx_lm.server.
"""

import contextlib
import json

from mlx_lm import server

_format = server.ToolCallFormatter._format


def _tolerant_format(self, tc):
    args = tc.pop("arguments", None)
    if args is None:
        args = tc.pop("parameters", None)
    if isinstance(args, str):
        with contextlib.suppress(json.JSONDecodeError):
            args = json.loads(args)
    tc["arguments"] = {} if args is None else args
    return _format(self, tc)


server.ToolCallFormatter._format = _tolerant_format

if __name__ == "__main__":
    server.main()
