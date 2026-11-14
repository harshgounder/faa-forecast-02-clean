"""Produce price quantiles from a case's observed minute grid."""

import json
import math
import os
from pathlib import Path


LEVELS = (0.05, 0.25, 0.50, 0.75, 0.95)
ANCHORS = (1, 2, 5, 10, 20, 40, 60, 90, 120, 180, 240)
NORMAL_SCORES = (-1.645, -0.674, 0.0, 0.674, 1.645)
MINUTES_PER_SCALE_BLOCK = 15
LOOKBACK_OBSERVATIONS = 120


def persistence(prices, horizon):
    """The causal control repeats the last price at every level."""
    return [[prices[-1]] * len(LEVELS) for _ in range(horizon)]


def last_change_ages(prices):
    """Elapsed unchanged grid minutes since the last observed change."""
    ages = [0]
    for index in range(1, len(prices)):
        ages.append(ages[-1] + 1 if prices[index] == prices[index - 1] else 0)
    return ages


def weighted_quantiles(samples):
    if not samples:
        return (0.0,) * len(LEVELS)
    ordered = sorted(samples)
    total = sum(weight for _, weight in ordered)
    cumulative = 0.0
    level_index = 0
    result = []
    for move, weight in ordered:
        cumulative += weight
        while level_index < len(LEVELS) and cumulative >= LEVELS[level_index] * total:
            result.append(move)
            level_index += 1
    return result


def age_weight(current_age, historical_age):
    """Give similar ages more weight while keeping a broad fallback sample."""
    current = math.log1p(min(240, current_age))
    historical = math.log1p(min(240, historical_age))
    return 0.25 + 0.75 / (1.0 + (current - historical) ** 2)


def side_scales(prices):
    """Long and recent down/up scale estimates in price per sqrt(minute)."""
    block = MINUTES_PER_SCALE_BLOCK
    block_moves = [
        prices[end] - prices[end - block]
        for end in range(len(prices) - 1, block - 1, -block)
    ]

    def scale(moves, prior, prior_blocks):
        down, up = (prior[0] ** 2 * block * prior_blocks,
                    prior[1] ** 2 * block * prior_blocks)
        for move in moves:
            contribution = min(abs(move), 0.06) ** 2
            if move < 0:
                down += contribution
            else:
                up += contribution
        minutes = block * (len(moves) + prior_blocks)
        return math.sqrt(down / minutes), math.sqrt(up / minutes)

    price = prices[-1]
    floor = 0.00020 + 0.0015 * math.sqrt(price * (1.0 - price))
    historical = scale(block_moves, (floor, floor), 12)
    recent = scale(block_moves[:8], historical, 6)
    return historical, recent


def horizon_moves(prices, ages, lead):
    """Weight complete history pairs by their start age and endpoint recency."""
    stride = max(1, lead // 16)
    return [
        (
            prices[end] - prices[end - lead],
            age_weight(ages[-1], ages[end - lead])
            / (1.0 + (len(prices) - 1 - end) / 720.0),
        )
        for end in range(len(prices) - 1, lead - 1, -stride)
    ]


def anchor_forecast(prices, ages, historical, recent, lead):
    samples = horizon_moves(prices, ages, lead)
    empirical = weighted_quantiles(samples)
    effective_blocks = sum(weight for _, weight in samples) * max(1, lead // 16) / max(30, lead)
    weight = min(0.85, effective_blocks / (effective_blocks + 5))
    ratios = [min(1.5, max(0.65, now / past)) for past, now in zip(historical, recent)]
    # With a long unchanged run, contract the diffuse prior most at short leads.
    prior_width = math.sqrt(lead) * (0.65 + 0.35 * lead / (lead + ages[-1]))
    center = empirical[2]
    result = []
    for move, normal in zip(empirical, NORMAL_SCORES):
        side = int(normal > 0)
        spread = weight * ratios[side] * (move - center)
        prior = (1.0 - weight) * recent[side] * prior_width * normal
        result.append(0.25 * weight * center + spread + prior)
    return result


def forecast(prices, horizon):
    """Interpolate historical lead-time distributions on the minute grid."""
    prices = prices[-LOOKBACK_OBSERVATIONS:]
    ages = last_change_ages(prices)
    historical, recent = side_scales(prices)
    anchors = [lead for lead in ANCHORS if lead < horizon] + [horizon]
    offsets = [anchor_forecast(prices, ages, historical, recent, lead) for lead in anchors]
    result = []
    upper = 0
    for lead in range(1, horizon + 1):
        if lead > anchors[upper]:
            upper += 1
        if lead == anchors[upper]:
            moves = offsets[upper]
        else:
            lower = upper - 1
            fraction = (lead - anchors[lower]) / (anchors[upper] - anchors[lower])
            moves = [a + fraction * (b - a) for a, b in zip(offsets[lower], offsets[upper])]
        result.append([round(min(1.0, max(0.0, prices[-1] + move)), 7) for move in moves])
    return result


def main():
    input_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    output_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    output_dir.mkdir(parents=True, exist_ok=True)
    for case_path in sorted(input_dir.glob("*.in")):
        case = json.loads(case_path.read_text(encoding="utf-8"))
        prediction = {
            "forecasts": [
                {"id": market["id"], "q": forecast(market["prices"], case["horizon_minutes"])}
                for market in case["markets"]
            ]
        }
        target = output_dir / case_path.with_suffix(".out").name
        target.write_text(
            json.dumps(prediction, separators=(",", ":"), allow_nan=False) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
