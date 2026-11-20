#!/bin/sh
# Use the local SDK installation on the benchmark host, or the project's Python.
runtime="$HOME/.cache/geo-nesting-bench/venv/bin/python"
if [ -x "$runtime" ]; then
    exec "$runtime" "$@"
fi
exec ./geo pt "$@"
