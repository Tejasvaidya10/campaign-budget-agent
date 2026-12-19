"""Summarize executed decisions from actual tool-use traces."""

from collections import Counter


def summarize(traces: list) -> dict:
    runs = [t for t in traces if t.get("loop_turns")]
    if not runs:
        return {}
    turns = sum(len(t["loop_turns"]) for t in runs)
    counts = Counter(c["name"] for t in runs for e in t["loop_turns"] for c in e["tools"])
    fallbacks = sum(t["loop_status"] == "verified_fallback" for t in runs)
    return {
        "cases": len(runs),
        "turns": turns,
        "average_turns": turns / len(runs),
        "tools": dict(counts.most_common()),
        "fallbacks": fallbacks,
        "fallback_rate": fallbacks / len(runs),
    }


def markdown(stats: dict) -> str:
    if not stats:
        return ""
    return (
        f"{stats['cases']} cases averaged {stats['average_turns']:.2f} model turns. "
        f"{stats['fallbacks']} used the verified fallback ({stats['fallback_rate']:.1%}).\n\n"
        "| Tool | Calls |\n|---|---:|\n"
        + "\n".join(f"| {n} | {v} |" for n, v in stats["tools"].items())
        + "\n"
    )
