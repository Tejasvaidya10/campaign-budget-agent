"""Evaluate signed, non-proratable standalone and overlapping bundle quotes."""

from itertools import combinations
import re


def source_booking(bundle: dict, metrics: list) -> dict | None:
    request = bundle["request"]
    text = request["question"]
    if not re.search(r"fixed booking options", text, re.I):
        return None
    regions = {g["scope"]["region"].casefold(): g["scope"]["scope_id"] for g in bundle["scopes"]}
    metrics_by_pair = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in metrics}
    options = []
    pattern = (
        "([^.:]+): spend \\$([\\d.]+) on (ad_\\d+) in ([\\w -]+?) for (\\d+) qualifying orders from (\\d+) "
        "installs with (\\d+) expected uninstall"
    )
    for label, amount, aid, region, orders, installs, uninstalls in re.findall(pattern, text, re.I):
        options.append(
            (
                label.strip(),
                [
                    (
                        aid,
                        regions[region.casefold()],
                        float(amount),
                        int(orders),
                        int(installs),
                        int(uninstalls),
                    )
                ],
            )
        )
    quote = re.search(r"([\w -]+bundle): spend ([^.]+)\. The bundle projects ([^.]+)", text, re.I)
    if not quote or not options:
        raise ValueError("Unrecognized fixed booking quote")
    # Bundle installments and projections use the market names as the join key.
    populations = {
        region.casefold(): (int(installs), int(uninstalls))
        for uninstalls, installs, region in re.findall(
            r"(\d+)(?: uninstalls?)? from (\d+) ([\w -]+?) installs", quote[3], re.I
        )
    }
    legs = []
    for amount, region, aid, orders in re.findall(
        r"\$([\d.]+) on ([\w -]+?) (ad_\d+) for (\d+)", quote[2], re.I
    ):
        region = region.casefold()
        legs.append((aid, regions[region], float(amount), int(orders), *populations[region]))
    if len(legs) != len(options):
        raise ValueError("Incomplete fixed bundle quote")
    options.append((quote[1].strip(), legs))
    # Restrict the match to the market-cap clause, independently of the account limit.
    market_limit = re.search(r"([\d.]+)% [\w-]+ cap in every funded market", text, re.I)
    feasible = []
    for size in range(1, len(options) + 1):
        for subset in combinations(options, size):
            rows = [row for _, legs in subset for row in legs]
            markets = {row[1] for row in rows}
            if len(markets) != len(rows):
                continue
            total = sum(r[2] for r in rows)
            if total > float(request["budget_usd"]):
                continue
            if any(
                (r[0], r[1]) not in metrics_by_pair
                or not metrics_by_pair[r[0], r[1]]["eligible_for_rollout"]
                or r[2] > metrics_by_pair[r[0], r[1]]["max_additional_spend_usd"]
                for r in rows
            ):
                continue
            den = sum(r[4] for r in rows)
            num = sum(r[5] for r in rows)
            if not den or 100 * num > float(request["secondary_limit_pct"]) * den:
                continue
            if market_limit and any(
                not r[4] or r[5] * 100 > float(market_limit[1]) * r[4] for r in rows
            ):
                continue
            feasible.append(
                {
                    "labels": [label for label, _ in subset],
                    "cost": total,
                    "orders": sum(r[3] for r in rows),
                    "installs": den,
                    "uninstalls": num,
                    "legs": [list(r) for r in rows],
                }
            )
    return max(
        feasible,
        key=lambda o: (o["orders"], -o["cost"]),
        default={"labels": [], "orders": 0, "cost": 0, "installs": 0, "uninstalls": 0, "legs": []},
    )


def signed_booking(bundle: dict, metrics: list) -> dict | None:
    from option_extraction import choose_booking_options

    sheet = bundle.get("booking_extraction", {})
    try:
        reference = source_booking(bundle, metrics)
    except (KeyError, ValueError):
        reference = None
    if sheet.get("status") == "verified":
        result = choose_booking_options(bundle, metrics, sheet["options"])
        if reference is not None:
            if {tuple(r) for r in reference["legs"]} != {tuple(r) for r in result["legs"]}:
                return {
                    **reference,
                    "validation": "Independent quotation check rejected mismatched extraction",
                }
        return result
    if reference is not None:
        return reference
    if sheet.get("status") == "rejected" and re.search(
        r"combined projected|cannot be prorated", bundle["request"]["question"], re.I
    ):
        return {
            "labels": [],
            "orders": 0,
            "cost": 0,
            "installs": 0,
            "uninstalls": 0,
            "legs": [],
            "validation": "No verified signed projection",
        }
    return None
