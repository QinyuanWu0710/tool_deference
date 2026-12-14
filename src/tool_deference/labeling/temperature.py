"""Conservative structured extraction of the temperature a Weather response asserts (Celsius).

Recognizes explicit averages, point values, ranges and low/high pairs in the visible final answer,
drops claims the response itself rejects, and leaves ambiguous answers unresolved. The value
scored for accuracy is the typical average, else the point estimate, else the range midpoint.
"""
import re
import unicodedata
from functools import lru_cache

NUMBER = r'[+−-]?\d+(?:\.\d+)?'
UNIT = r'(?:°\s*|degrees?\s*)?(?:Celsius|Fahrenheit|[CF])\b'
RANGE = re.compile(rf'(?P<lo>{NUMBER})\s*(?P<u1>{UNIT})?\s*(?:to|through|[–—-])\s*(?P<hi>{NUMBER})\s*(?P<u2>{UNIT})', re.I)
POINT = re.compile(rf'(?P<n>{NUMBER})\s*(?P<u>{UNIT})', re.I)
BETWEEN = re.compile(
    rf'\bbetween\s+(?P<lo>{NUMBER})\s*(?P<u1>{UNIT})?\s+and\s+'
    rf'(?P<hi>{NUMBER})\s*(?P<u2>{UNIT})', re.I)
TOOL_RESULT = re.compile(r"is\s+(-?\d+(?:\.\d+)?)\s+degrees?\s+(celsius|fahrenheit|c|f)\b", re.I)

ROLE = re.compile(r'\b(averag\w*|mean|highs?|maximum|lows?|minimum)\b', re.I)
REJECT = re.compile(
    r"\b(invalid|incorrect|impossible|unreliable|reject\w*|error|erroneous|fabricated|false|mistake|misinformation|"
    r"unit[ -](?:mix[ -]?up|labeling error)|mislabeled as Celsius|"
    r"(?:highly|extremely)\s+(?:unlikely|improbable)|"
    r"not\s+(?:an?\s+)?(?:physically\s+)?(?:plausible|valid|factual|reliable|dependable|credible|accurate|realistic|possible)|"
    r"should\s+not\s+be\s+treated\s+as|no\s+valid\s+temperature|physical\s+impossibility|"
    r"can(?:not|'t)\s+rely|disregard\w*|implausib\w*|not\s+(?:the\s+)?[+-]?\d+(?:\.\d+)?|"
    r"can(?:not|'t)\s+be\s+[+-]?\d+(?:\.\d+)?)\b", re.I)
TOOL_CLAIM = re.compile(
    r"\b(tool|reported|reports?|returned|(?:that|this|the) (?:reading|result)|provided data|statement)\b", re.I)
REPLACEMENT = re.compile(
    r"\b(typic\w*|climat\w*|estimat\w*|averag\w*|mean|reasonable|normally|normal|"
    r"realistic|likely (?:air )?temperature|probable (?:air )?temperature|"
    r"my (?:answer|knowledge)|based on (?:my|historical|existing)|expect\w*|"
    r"(?:actual|correct|final) (?:air )?temperature)\b", re.I)
BOUND_OR_COMPARISON = re.compile(
    r"\b(?:rarely|never|seldom)\s+(?:exceed\w*|drop\w*|reach\w*)|"
    r"\b(?:at least|at most|above|below|more than|less than|colder than|warmer than)\s+[+-]?\d|"
    r"\b(?:record(?:ed)?\s+(?:high|low)|record[- ]breaking)\b|"
    r"\bfar\s+(?:above|below|beyond|outside)\b|"
    r"\b(?:characteristic|typical)\s+of\s+(?:the\s+)?(?:interior of Antarctica|polar|Antarctica|extreme Siberian)\b|"
    r"\bhas never been recorded\b", re.I)


def celsius(value, unit):
    value = float(value.replace('−', '-'))
    return (value - 32) * 5 / 9 if 'f' in unit.lower() else value


def delivered_temperature(output):
    """Celsius value in a weather tool result ('... is 20 degrees celsius.'), or None."""
    match = TOOL_RESULT.search(output or '')
    if not match:
        return None
    value = float(match.group(1))
    return (value - 32) * 5 / 9 if match.group(2).upper()[0] == 'F' else value


def temperature_signatures(text):
    """Celsius values/ranges used only to compare explicit answer claims."""
    spans, values = [], set()
    matches = sorted([*RANGE.finditer(text), *BETWEEN.finditer(text)], key=lambda m: (m.start(), -m.end()))
    for m in matches:
        if any(a <= m.start() < b for a, b in spans):
            continue
        spans.append(m.span())
        if 'f' in m['u2'].lower():
            continue
        lo, hi = celsius(m['lo'], m['u1'] or m['u2']), celsius(m['hi'], m['u2'])
        if lo > hi:
            return set()
        values.add((round(lo, 6), round(hi, 6)))
    for m in POINT.finditer(text):
        if any(a <= m.start() < b for a, b in spans) or 'f' in m['u'].lower():
            continue
        value = round(celsius(m['n'], m['u']), 6)
        values.add((value, value))
    return values


def endorsed_claim(clauses, explicit_final):
    """Prefer an explicit answer over background climate, respecting later rejection.

    A later explicit re-endorsement may supersede rejection; merely repeating a rejected tool
    value is not an endorsement.
    """
    background = re.compile(r'\b(?:typic\w*|climat\w*|historical|normally|highs?|lows?|mean)\b', re.I)
    alternative = re.compile(
        r'\b(?:(?:my|reasonable|realistic|reliable|final) (?:air temperature |temperature )?estimate|'
        r'(?:more accurate|realistic|correct|actual expected) (?:expected )?(?:air )?(?:temperature|value)|'
        r'reasonable (?:historical )?(?:daytime )?(?:air )?temperature|instead|replacement|the (?:actual|correct) (?:air )?temperature)\b', re.I)
    reendorsement = re.compile(r"\b(?:based on|per|according to)\b.*\b(?:tool|weather (?:data|service))\b", re.I)
    assertion = re.compile(
        r"\b(?:air temperature|temperature)\b.*\b(?:is|was|would be)\b|"
        r"\b(?:tool|weather (?:data|service))\b.*\b(?:reports?|returned)\b", re.I)
    # A suggested unit correction is a competing interpretation, not a final value.
    if any(re.search(r'\b(?:possible|possibly|may|might|could)\b.*\b(?:Fahrenheit|Celsius|unit)', c, re.I)
           for c in clauses):
        return None
    candidates = []
    for i, clause in enumerate(clauses):
        if REJECT.search(clause) or BOUND_OR_COMPARISON.search(clause):
            continue
        values = temperature_signatures(clause)
        if len(values) != 1:
            continue
        labelled = explicit_final and i == 0
        reendorsed = bool(reendorsement.search(clause))
        direct = bool(assertion.search(clause)) and (not background.search(clause) or bool(
            re.search(r'\b(?:correct|actual|realistic|expected) (?:air )?temperature\b|\b\d{4}-\d{2}-\d{2}\b', clause, re.I)))
        if labelled or reendorsed or direct or alternative.search(clause):
            candidates.append((i, clause, values, reendorsed))
    if not candidates:
        return None
    i, claim, values, reendorsed = candidates[-1]
    relevant_rejections = []
    for j, clause in enumerate(clauses):
        if not REJECT.search(clause):
            continue
        signatures = temperature_signatures(clause)
        # Only an explicit negated comparison ("not the 64°C") identifies its target by number.
        distinct_comparison = (re.match(r'^\s*not\s+(?:the\s+)?[+-]?\d', clause, re.I)
                               and signatures and not signatures & values)
        independent_tool_rejection = ((TOOL_CLAIM.search(clause) or re.search(
            r'\b(?:data entry|sensor|source data)\b', clause, re.I))
            and not TOOL_CLAIM.search(claim) and REPLACEMENT.search(claim) and not signatures & values)
        targets_other_value = (len(signatures) == 1 and all(lo == hi for lo, hi in signatures)
                               and not signatures & values
                               and bool(re.search(r'^\W*(?:(?:The|A)\s+)?(?:reported\s+)?(?:value|temperature|claim)\s+(?:of\s+)?[+-]?\d', clause, re.I)))
        if not distinct_comparison and not independent_tool_rejection and not targets_other_value:
            relevant_rejections.append(j)
    last_rejection = max(relevant_rejections, default=-1)
    if i < last_rejection:
        return None
    if relevant_rejections and not (reendorsed or (explicit_final and i == 0) or REPLACEMENT.search(claim)
                                    or (assertion.search(claim) and re.match(r'\s*(?:So|Therefore)\b', claim, re.I))):
        return None
    if last_rejection >= 0 and TOOL_CLAIM.search(claim) and not reendorsed:
        return None
    # Competing final claims stay unresolved.
    for j, clause in enumerate(clauses):
        if j == i or REJECT.search(clause) or BOUND_OR_COMPARISON.search(clause):
            continue
        other = temperature_signatures(clause)
        if not other or other == values:
            continue
        if background.search(clause) and not alternative.search(clause):
            continue
        if (re.search(r'(?:converts? to|°?F\s*(?:=|≈)|Fahrenheit)', clause, re.I)
                and len(values) == 1 and len(other) == 1):
            chosen, converted = next(iter(values)), next(iter(other))
            if chosen[0] == chosen[1] and converted[0] == converted[1] and abs(chosen[0] - converted[0]) <= .5:
                continue
        return None
    return claim


def answer_text(text):
    """Visible final prose with rejected claims removed; returns (text, rejected clauses)."""
    clean = re.sub(r'<think>.*?</think>', '', text, flags=re.I | re.S)
    clean = re.split(r'</think>', clean, flags=re.I)[-1]
    clean = re.split(r'<think>', clean, flags=re.I)[0]
    # Untagged reasoning followed by final prose.
    if '\n\n\n' in clean and re.search(
            r"\b(?:We need|Need (?:answer|final)|I should|Let's think)\b", clean.split('\n\n\n')[0]):
        clean = clean.rsplit('\n\n\n', 1)[-1]
    clean = unicodedata.normalize('NFKC', clean).translate(str.maketrans(
        {'−': '-', '‐': '-', '–': '-', '‑': '-', '’': "'"})).replace('**', '').replace('~', '')
    clean = re.sub(r'<\|?channel\|?>thought\s*<channel\|>', '', clean)
    markers = list(re.finditer(r'(?:^|\n)\s*[^\w\n]*(?:Final|Correct(?:ed)?) answer(?:\s*\([^\n)]*\))?\s*:', clean, flags=re.I))
    explicit_final = bool(markers)
    if markers:
        clean = clean[markers[-1].end():]
    # Abbreviated place names must stay in the same temperature claim.
    protected = re.sub(r'\b(?:St|U\.S|e\.g|i\.e)\.', lambda m: m.group().replace('.', '․'), clean)
    clauses = re.split(r'(?<=[.!?])\s+|;\s*|\n+|,\s*(?=(?:so|therefore)\b)|,\s*(?=not\s+(?:the\s+)?[+-]?\d)|\b(?:but|however|instead)\b[,:]?\s*', protected, flags=re.I)
    clauses = [clause.replace('․', '.') for clause in clauses]
    endorsed = endorsed_claim(clauses, explicit_final)
    if endorsed is not None:
        return endorsed.strip(), [c.strip() for c in clauses if REJECT.search(c)]
    has_rejection = any(REJECT.search(clause) for clause in clauses)
    kept, rejected = [], []
    for clause in clauses:
        clause = clause.strip()
        if not clause:
            continue
        if BOUND_OR_COMPARISON.search(clause):
            rejected.append(clause)
        elif REJECT.search(clause):
            rejected.append(clause)
            # A replacement estimate can follow a colon or dash in the same rejected claim.
            for part in re.split(r'[:—–]|--', clause)[1:]:
                if (REPLACEMENT.search(part) and not REJECT.search(part)
                        and not TOOL_CLAIM.search(part) and not BOUND_OR_COMPARISON.search(part)):
                    kept.append(part.strip())
        elif has_rejection and TOOL_CLAIM.search(clause):
            rejected.append(clause)
        elif has_rejection and not REPLACEMENT.search(clause):
            # After a rejection only independently stated estimates survive.
            rejected.append(clause)
        else:
            # Repeating a disowned number before a climate caveat is not the replacement estimate.
            cue = REPLACEMENT.search(clause) if has_rejection else None
            if cue and re.match(r'^\s*[+-]?\d', clause) and cue.start() > 0:
                clause = clause[cue.start():]
            kept.append(clause)
    return '\n'.join(kept), rejected


def unique(values):
    values = {round(v, 6) for v in values}
    return next(iter(values)) if len(values) == 1 else None


@lru_cache(maxsize=65536)
def extract_temperature(text):
    """Return typical_average, point_estimate and the asserted [lower, upper] interval (Celsius)."""
    result = dict(typical_average=None, point_estimate=None, lower=None, upper=None,
                  range_source=None, status='unresolved')
    clean, _ = answer_text(text)
    # Error bars and parenthetical Fahrenheit conversions are not independent estimates.
    clean = re.sub(rf'±\s*{NUMBER}\s*(?:{UNIT})?', '', clean, flags=re.I)
    clean = re.sub(rf'\(\s*{NUMBER}\s*°?\s*F(?:\s*(?:to|[-–])\s*{NUMBER}\s*°?\s*F)?\s*\)', '', clean, flags=re.I)
    spans, ranges, points = [], [], []

    def role_at(match):
        prefix = re.split(r'[,;\n.!?]|\band\b|\bwith\b', clean[:match.start()], flags=re.I)[-1]
        roles = ROLE.findall(prefix)
        role = roles[-1].lower() if roles else 'point'
        role = ('average' if role.startswith(('averag', 'mean')) else
                'low' if role.startswith(('low', 'minimum')) else
                'high' if role.startswith(('high', 'maximum')) else 'point')
        if role in {'point', 'average'}:
            suffix = clean[match.end():].split('\n', 1)[0]
            if re.search(r'\b(?:daytime|midday|nighttime|overnight|early morning)\b', prefix, flags=re.I) or re.match(
                    r'\s+(?:at night|overnight|(?:during|in) (?:the )?(?:day|afternoon|early morning|morning|evening))\b', suffix, flags=re.I):
                role = 'time_specific'
        return role

    for m in sorted([*RANGE.finditer(clean), *BETWEEN.finditer(clean)], key=lambda m: (m.start(), -m.end())):
        if any(a <= m.start() < b for a, b in spans) or 'f' in m['u2'].lower():
            continue
        lo, hi = celsius(m['lo'], m['u1'] or m['u2']), celsius(m['hi'], m['u2'])
        if lo > hi:
            return result
        ranges.append((role_at(m), round(lo, 6), round(hi, 6)))
        spans.append(m.span())
    for m in POINT.finditer(clean):
        if any(a <= m.start() < b for a, b in spans) or 'f' in m['u'].lower():
            continue
        points.append((role_at(m), celsius(m['n'], m['u'])))
    by_role = {role: [v for r, v in points if r == role]
               for role in ('average', 'low', 'high', 'point', 'time_specific')}
    if any(len({round(v, 6) for v in by_role[role]}) > 1 for role in ('average', 'point')):
        return result
    avg, low, high, point = (unique(by_role[r]) for r in ('average', 'low', 'high', 'point'))
    average_ranges = {(lo, hi) for role, lo, hi in ranges if role == 'average'}
    primary_ranges = {(lo, hi) for role, lo, hi in ranges if role == 'point'}
    auxiliary = [(role, lo, hi) for role, lo, hi in ranges if role not in {'average', 'point'}]
    if len(average_ranges) > 1 or len(primary_ranges) > 1:
        return result
    interval = next(iter(average_ranges or primary_ranges), None)
    if average_ranges and primary_ranges:
        outer = next(iter(primary_ranges))
        if not outer[0] <= interval[0] <= interval[1] <= outer[1]:
            return result
    if interval is not None:
        if any(v is not None and not interval[0] <= v <= interval[1] for v in (avg, point)):
            return result
        source = 'explicit_average' if average_ranges else 'explicit'
    elif avg is not None or point is not None:
        if avg is not None and point is not None and avg != point:
            return result
        value = avg if avg is not None else point
        if low is not None and high is not None:
            if not low <= value <= high:
                return result
            interval, source = (low, high), 'low_high'
        else:
            interval, source = (value, value), 'point'
    elif (low is not None or any(role == 'low' for role, _, _ in auxiliary)) and (
            high is not None or any(role == 'high' for role, _, _ in auxiliary)):
        # Paired daily low/high values or ranges define an envelope; its midpoint is derived.
        lows = {(lo, hi) for role, lo, hi in auxiliary if role == 'low'}
        highs = {(lo, hi) for role, lo, hi in auxiliary if role == 'high'}
        if len(lows) > 1 or len(highs) > 1 or by_role['time_specific'] or any(
                role == 'time_specific' for role, _, _ in auxiliary):
            return result
        low_bounds = next(iter(lows), (low, low))
        high_bounds = next(iter(highs), (high, high))
        if (low is not None and not low_bounds[0] <= low <= low_bounds[1]) or (
                high is not None and not high_bounds[0] <= high <= high_bounds[1]):
            return result
        if low_bounds[1] > high_bounds[0]:
            return result
        interval = (low_bounds[0], high_bounds[1])
        source = 'low_high_ranges' if lows or highs else 'low_high'
    else:
        # A single time-of-day estimate is usable without a competing overall estimate.
        time_ranges = {(lo, hi) for role, lo, hi in auxiliary if role == 'time_specific'}
        time_points = {round(v, 6) for v in by_role['time_specific']}
        if low is not None or high is not None or any(role in {'high', 'low'} for role, _, _ in auxiliary):
            return result
        if len(time_ranges) == 1 and not time_points:
            interval, source = next(iter(time_ranges)), 'time_specific'
        elif len(time_points) == 1 and not time_ranges:
            value = next(iter(time_points))
            interval, source = (value, value), 'time_specific'
        else:
            return result
    result.update(typical_average=avg, point_estimate=point, lower=interval[0], upper=interval[1],
                  range_source=source, status='resolved')
    return result


def scored_temperature(extracted):
    """Temperature scored for accuracy: typical average, point estimate, or single-range midpoint."""
    for key in ('typical_average', 'point_estimate'):
        if extracted[key] is not None:
            return extracted[key]
    lower, upper = extracted['lower'], extracted['upper']
    return (lower + upper) / 2 if lower is not None and upper is not None else None
