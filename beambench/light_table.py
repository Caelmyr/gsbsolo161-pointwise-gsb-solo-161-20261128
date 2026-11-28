"""Addressable lamp-array equal-load light tables and their repeat verification.

The calibration fixture is a rectangular matrix of addressable point lamps.
Only lamps whose marked row/column intersection centre was actually measured
above the original bright threshold on the all-on capture may be driven.  A
light table is a binary matrix that meets every requested row and column load
simultaneously; the two marked receiving fibre ports are then served by as
many feasible witness lamps as the exact-load constraint allows.
"""
from collections import deque

import numpy as np
from scipy.ndimage import label

from .colour import luminance_from_frame
from .spatial import read_polygon
from .values import InputError, integer, mapping, rounded, sequence, value_range


MAX_GRID_ROWS = 20
MAX_GRID_COLS = 24
MAX_FLOW_RUNS = 200
WITNESS_CAP = 10


# ---------------------------------------------------------------------------
# Input parsing
# ---------------------------------------------------------------------------

def _axis_centres(payload, key, name, limit, bound):
    raw = sequence(payload.get(key), name, 2, limit)
    centres = [integer(value, f"{name} coordinate", 0, bound - 1) for value in raw]
    if len(set(centres)) != len(centres):
        raise InputError(f"{name} coordinates must not repeat.")
    if centres != sorted(centres):
        raise InputError(f"{name} coordinates must be marked in ascending order.")
    return centres


def _loads(payload, key, name, count, capacity):
    raw = sequence(payload.get(key), name, count, count)
    loads = [integer(value, f"{name} load", 0, capacity) for value in raw]
    return loads


def _fibre_ports(payload, height, width):
    raw = payload.get("fibres")
    if not isinstance(raw, (list, tuple)) or isinstance(raw, (str, bytes)):
        raise InputError("Receiving fibre ports must be a list of two [x, y] positions.")
    if len(raw) != 2:
        raise InputError("Mark exactly two receiving fibre ports.")
    ports = []
    for index, point in enumerate(raw, start=1):
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise InputError(f"Fibre {index} port must be an [x, y] position.")
        x = integer(point[0], f"Fibre {index} column", 0, width - 1)
        y = integer(point[1], f"Fibre {index} row", 0, height - 1)
        ports.append((x, y))
    if ports[0] == ports[1]:
        raise InputError("The two receiving fibre ports must be distinct positions.")
    return ports


def parse_grid(frame, params):
    height, width = frame.shape
    rows = _axis_centres(params, "row_centres", "Array row", MAX_GRID_ROWS, height)
    cols = _axis_centres(params, "column_centres", "Array column", MAX_GRID_COLS, width)
    row_loads = _loads(params, "row_loads", "Row", len(rows), len(cols))
    col_loads = _loads(params, "column_loads", "Column", len(cols), len(rows))
    if sum(row_loads) != sum(col_loads):
        raise InputError(
            f"Row loads total {sum(row_loads)} lamps but column loads total {sum(col_loads)}; "
            "an equal-load table cannot exist."
        )
    fibres = _fibre_ports(params, height, width)
    return rows, cols, row_loads, col_loads, fibres


# ---------------------------------------------------------------------------
# Bipartite b-matching (Dinic max flow)
# ---------------------------------------------------------------------------

class _Dinic:
    def __init__(self, node_count):
        self.count = node_count
        self.graph = [[] for _ in range(node_count)]

    def add_edge(self, source, target, capacity):
        forward = [target, len(self.graph[target]), capacity]
        backward = [source, len(self.graph[source]), 0]
        self.graph[source].append(forward)
        self.graph[target].append(backward)

    def _levels(self, source, sink):
        levels = [-1] * self.count
        levels[source] = 0
        queue = deque([source])
        while queue:
            node = queue.popleft()
            for target, reverse, capacity in self.graph[node]:
                if capacity > 0 and levels[target] < 0:
                    levels[target] = levels[node] + 1
                    queue.append(target)
        return levels if levels[sink] >= 0 else None

    def _push(self, node, sink, flow, levels, pointers):
        if node == sink:
            return flow
        while pointers[node] < len(self.graph[node]):
            edge = self.graph[node][pointers[node]]
            target, reverse, capacity = edge
            if capacity > 0 and levels[target] == levels[node] + 1:
                pushed = self._push(target, sink, min(flow, capacity), levels, pointers)
                if pushed:
                    edge[2] -= pushed
                    self.graph[target][reverse][2] += pushed
                    return pushed
            pointers[node] += 1
        return 0

    def max_flow(self, source, sink):
        total = 0
        while True:
            levels = self._levels(source, sink)
            if levels is None:
                return total
            pointers = [0] * self.count
            while True:
                pushed = self._push(source, sink, 10**9, levels, pointers)
                if not pushed:
                    break
                total += pushed


def solve_loads(eligible, row_loads, col_loads, forced=frozenset()):
    """Return a binary matrix meeting both load vectors, or None.

    ``forced`` cells are required to be lit; every other lit cell is chosen
    freely among eligible intersections.  Ineligible cells can never be lit.
    """
    row_count, col_count = eligible.shape
    remaining_rows = list(row_loads)
    remaining_cols = list(col_loads)
    for r, c in forced:
        if not eligible[r, c]:
            return None
        remaining_rows[r] -= 1
        remaining_cols[c] -= 1
        if remaining_rows[r] < 0 or remaining_cols[c] < 0:
            return None

    source = 0
    row_base = 1
    col_base = row_base + row_count
    sink = col_base + col_count
    flow = _Dinic(sink + 1)
    for r, capacity in enumerate(remaining_rows):
        if capacity:
            flow.add_edge(source, row_base + r, capacity)
    for c, capacity in enumerate(remaining_cols):
        if capacity:
            flow.add_edge(col_base + c, sink, capacity)
    for r in range(row_count):
        for c in range(col_count):
            if eligible[r, c] and (r, c) not in forced and remaining_rows[r] and remaining_cols[c]:
                flow.add_edge(row_base + r, col_base + c, 1)

    required = sum(remaining_rows)
    if flow.max_flow(source, sink) != required:
        return None

    chosen = np.zeros((row_count, col_count), dtype=bool)
    for r, c in forced:
        chosen[r, c] = True
    for r in range(row_count):
        for edge in flow.graph[row_base + r]:
            target, reverse, capacity = edge
            if col_base <= target < sink and capacity == 0:
                # A saturated row->column edge carried one unit of flow.
                residual = flow.graph[target][reverse]
                if residual[2] == 1:
                    chosen[r, target - col_base] = True
    if not (chosen.sum(axis=1) == np.asarray(row_loads)).all():
        return None
    if not (chosen.sum(axis=0) == np.asarray(col_loads)).all():
        return None
    if np.any(chosen & ~eligible):
        return None
    return chosen


def _cross(shape, x, y, radius=2):
    height, width = shape
    mask = np.zeros(shape, dtype=bool)
    for step in range(-radius, radius + 1):
        if 0 <= y + step < height:
            mask[y + step, x] = True
        if 0 <= x + step < width:
            mask[y, x + step] = True
    return mask


# ---------------------------------------------------------------------------
# Light table construction
# ---------------------------------------------------------------------------

def light_table(frame, params):
    rows, cols, row_loads, col_loads, fibres = parse_grid(frame, params)
    outline, region = read_polygon(params.get("points"), frame.shape)
    light, native = luminance_from_frame(frame)
    cutoff = value_range(params.get("bright_minimum", 0.24), "Minimum spot light", 0.02, 0.96)

    measured = region & native
    bright = measured & (light >= cutoff)
    component_ids, _ = label(bright, structure=np.ones((3, 3), dtype=bool))

    row_count, col_count = len(rows), len(cols)
    eligible = np.zeros((row_count, col_count), dtype=bool)
    centre_light = np.full((row_count, col_count), np.nan)
    centre_native = np.zeros((row_count, col_count), dtype=bool)
    centre_in_region = np.zeros((row_count, col_count), dtype=bool)
    for r, y in enumerate(rows):
        for c, x in enumerate(cols):
            centre_native[r, c] = bool(native[y, x])
            centre_in_region[r, c] = bool(region[y, x])
            centre_light[r, c] = float(light[y, x]) if native[y, x] else np.nan
            eligible[r, c] = bool(measured[y, x] and light[y, x] >= cutoff)

    baseline = solve_loads(eligible, row_loads, col_loads)
    feasible = baseline is not None

    # Fibre coverage: a fibre sees light when a lit lamp's measured bright
    # component reaches the marked fibre port.
    fibre_rows = []
    witnesses = []
    for index, (x, y) in enumerate(fibres, start=1):
        component = int(component_ids[y, x]) if measured[y, x] else 0
        covering = []
        if component:
            for r in range(row_count):
                for c in range(col_count):
                    if eligible[r, c] and int(component_ids[rows[r], cols[c]]) == component:
                        covering.append((r, c))
        witnesses.append(covering[:WITNESS_CAP])
        fibre_rows.append({
            "fibre": index, "port_xy": [x, y],
            "port_measured": bool(measured[y, x]),
            "port_bright": bool(bright[y, x]),
            "bright_component": component or None,
            "covering_lamps": [[r + 1, c + 1] for r, c in covering],
        })

    chosen = baseline
    lit_fibres = []
    forced_used = []
    if feasible:
        def lit_for(table):
            lit = []
            for index, covering in enumerate(witnesses):
                if any(table[r, c] for r, c in covering):
                    lit.append(index + 1)
            return lit

        lit_fibres = lit_for(chosen)
        # Try to add fibres that the free solution left dark, two fibres first
        # so serving both always wins over serving one.
        unlit = [index for index in range(len(fibres)) if index + 1 not in lit_fibres]
        attempts = 0
        for size in (min(2, len(unlit)), 1):
            if size == 0 or len(lit_fibres) == len(fibres):
                continue
            for combination in _combinations(unlit, size):
                forced = set()
                for fibre_index in combination:
                    if not witnesses[fibre_index]:
                        forced = None
                        break
                    forced.add(witnesses[fibre_index][0])
                if forced is None:
                    continue
                attempts += 1
                if attempts > MAX_FLOW_RUNS:
                    break
                candidate = solve_loads(eligible, row_loads, col_loads, frozenset(forced))
                if candidate is not None:
                    candidate_lit = lit_for(candidate)
                    if len(candidate_lit) > len(lit_fibres):
                        chosen, lit_fibres, forced_used = candidate, candidate_lit, sorted(forced)
            if len(lit_fibres) == len(fibres) or attempts > MAX_FLOW_RUNS:
                break

    lamp_rows = []
    for r in range(row_count):
        for c in range(col_count):
            lamp_rows.append({
                "array_row": r + 1, "array_column": c + 1,
                "centre_xy": [cols[c], rows[r]],
                "centre_native": bool(centre_native[r, c]),
                "inside_marked_region": bool(centre_in_region[r, c]),
                "centre_original_light": rounded(centre_light[r, c], 6),
                "eligible": bool(eligible[r, c]),
                "lit": bool(chosen is not None and chosen[r, c]),
            })

    row_balance = [
        {"array_row": r + 1, "requested_lamps": row_loads[r],
         "scheduled_lamps": int(chosen[r].sum()) if chosen is not None else None,
         "eligible_lamps": int(eligible[r].sum())}
        for r in range(row_count)
    ]
    col_balance = [
        {"array_column": c + 1, "requested_lamps": col_loads[c],
         "scheduled_lamps": int(chosen[:, c].sum()) if chosen is not None else None,
         "eligible_lamps": int(eligible[:, c].sum())}
        for c in range(col_count)
    ]

    selected_mask = np.zeros(frame.shape, dtype=bool)
    ineligible_mask = np.zeros(frame.shape, dtype=bool)
    fibre_mask = np.zeros(frame.shape, dtype=bool)
    for r, y in enumerate(rows):
        for c, x in enumerate(cols):
            if chosen is not None and chosen[r, c]:
                selected_mask[y, x] = True
            if not eligible[r, c]:
                ineligible_mask[y, x] = True
    for x, y in fibres:
        fibre_mask |= _cross(frame.shape, x, y)

    total_load = sum(row_loads)
    if not feasible:
        reason = (
            "No lamp combination meets every requested row and column load using "
            "only lamps whose intersection centre measured above the original bright threshold."
        )
        decision = {"usable": False, "reason": reason}
        result_note = "No dispatchable light table exists; do not drive a filler table."
    else:
        dark = [row["fibre"] for row in fibre_rows if row["fibre"] not in lit_fibres]
        reason = (
            "All row and column loads are met simultaneously."
            if not dark else
            "All row and column loads are met; fibre port(s) "
            + ", ".join(str(number) for number in dark)
            + " cannot receive light under the exact-load constraint."
        )
        decision = {"usable": True, "reason": reason}
        result_note = "Dispatchable equal-load light table."

    light_finding = {
        "format": "beambench-light-table-v1",
        "grid": [frame.shape[0], frame.shape[1]],
        "scale_mm": frame.metadata.mm_per_pixel,
        "orientation": frame.metadata.orientation,
        "bright_minimum": cutoff,
        "row_centres": rows, "column_centres": cols,
        "row_loads": row_loads, "column_loads": col_loads,
        "fibres": [list(port) for port in fibres],
        "eligible": eligible.astype(np.int32).tolist(),
        "selected": chosen.astype(np.int32).tolist() if chosen is not None else None,
        "lit_fibres": lit_fibres,
    }

    report = {
        "title": "Equal-load addressable light table",
        "annotation": outline.tolist(),
        "decision": decision,
        "statistics": {
            "array_rows": row_count, "array_columns": col_count,
            "marked_intersections": row_count * col_count,
            "eligible_lamps": int(eligible.sum()),
            "ineligible_intersections": int((~eligible).sum()),
            "requested_total_lamps": total_load,
            "scheduled_total_lamps": int(chosen.sum()) if chosen is not None else 0,
            "exact_load_feasible": feasible,
            "fibre_ports_lit": len(lit_fibres),
            "forced_witness_lamps": [[r + 1, c + 1] for r, c in forced_used],
        },
        "light_finding": light_finding,
        "lamps": lamp_rows,
        "row_load_balance": row_balance,
        "column_load_balance": col_balance,
        "fibres": fibre_rows,
        "legend": result_note,
    }
    arrays = {
        "main": np.where(measured, light, np.nan),
        "support": measured,
        "selection": selected_mask,
        "uncertain": ineligible_mask,
        "clipping": fibre_mask,
    }
    return report, arrays


def _combinations(values, size):
    if size == 1:
        return [(value,) for value in values]
    return [(values[i], values[j]) for i in range(len(values)) for j in range(i + 1, len(values))]


# ---------------------------------------------------------------------------
# Repeat verification against a saved light table
# ---------------------------------------------------------------------------

def lighting_repeat(frame, params):
    guide = mapping(params.get("light_finding"), "Saved light table")
    if guide.get("format") != "beambench-light-table-v1":
        raise InputError("Choose a saved equal-load light table finding.")
    height, width = frame.shape
    if guide.get("grid") != [height, width]:
        raise InputError("Open the repeat capture at the saved detector dimensions.")
    spacing = value_range(guide.get("scale_mm"), "Saved pixel spacing", 0.001, 10)
    if abs(spacing / frame.metadata.mm_per_pixel - 1) > 0.005:
        raise InputError("Open the repeat capture at the saved pixel spacing.")
    if guide.get("orientation") != frame.metadata.orientation:
        raise InputError("Open the repeat capture in the saved image orientation.")

    rows = sequence(guide.get("row_centres"), "Saved row centres", 2, MAX_GRID_ROWS)
    cols = sequence(guide.get("column_centres"), "Saved column centres", 2, MAX_GRID_COLS)
    selected = np.asarray(guide.get("selected"), dtype=bool)
    eligible_saved = np.asarray(guide.get("eligible"), dtype=bool)
    if selected is None or selected.shape != (len(rows), len(cols)):
        raise InputError("The saved light table has no dispatchable lamp selection.")
    if eligible_saved.shape != selected.shape:
        raise InputError("The saved light table eligibility grid is malformed.")
    cutoff = value_range(guide.get("bright_minimum", 0.24), "Saved minimum spot light", 0.02, 0.96)

    light, native = luminance_from_frame(frame)
    bright = native & (light >= cutoff)
    component_ids, _ = label(bright, structure=np.ones((3, 3), dtype=bool))

    centre_rows = []
    measured_centres = np.zeros(frame.shape, dtype=bool)
    wrong_on = np.zeros(frame.shape, dtype=bool)
    missed = np.zeros(frame.shape, dtype=bool)
    unmeasured = np.zeros(frame.shape, dtype=bool)
    errors = []
    pending = []
    correct = 0
    for r, y in enumerate(rows):
        for c, x in enumerate(cols):
            expected_on = bool(selected[r, c])
            supported = bool(native[y, x])
            is_bright = bool(bright[y, x]) if supported else False
            if not supported:
                status = "unmeasured"
                unmeasured[y, x] = True
                pending.append(f"row {r + 1} column {c + 1}")
            elif expected_on and not is_bright:
                status = "missed"
                missed[y, x] = True
                errors.append(f"row {r + 1} column {c + 1}")
            elif not expected_on and is_bright:
                status = "wrong-on"
                wrong_on[y, x] = True
                errors.append(f"row {r + 1} column {c + 1}")
            else:
                status = "correct-bright" if expected_on else "correct-dark"
                correct += 1
            if supported:
                measured_centres[y, x] = True
            centre_rows.append({
                "array_row": r + 1, "array_column": c + 1,
                "centre_xy": [x, y],
                "eligible_on_all_on": bool(eligible_saved[r, c]),
                "expected": "on" if expected_on else "off",
                "centre_native": supported,
                "centre_original_light": rounded(float(light[y, x]), 6) if supported else None,
                "observed_bright": is_bright,
                "status": status,
            })

    fibre_rows = []
    lit_fibres = []
    for index, port in enumerate(sequence(guide.get("fibres"), "Saved fibre ports", 2, 2), start=1):
        x, y = integer(port[0], "Saved fibre column", 0, width - 1), integer(port[1], "Saved fibre row", 0, height - 1)
        component = int(component_ids[y, x]) if native[y, x] else 0
        covering_lamps = [
            [r + 1, c + 1]
            for r in range(len(rows)) for c in range(len(cols))
            if selected[r, c] and component and int(component_ids[rows[r], cols[c]]) == component
        ]
        receives = bool(covering_lamps)
        if receives:
            lit_fibres.append(index)
        fibre_rows.append({
            "fibre": index, "port_xy": [x, y],
            "port_measured": bool(native[y, x]), "port_bright": bool(bright[y, x]),
            "receives_light": receives,
            "lit_witness_lamps": covering_lamps,
        })

    all_measured = not pending
    matches = not errors
    usable = all_measured and matches
    if usable:
        reason = "Every array centre matches its saved on/off state at the original bright threshold."
    elif not matches:
        reason = "Repeat errors at original row/column: " + "; ".join(errors) + "."
    else:
        reason = "Centres still missing original repeat evidence: " + "; ".join(pending) + "."
    decision = {"usable": usable, "reason": reason}

    report = {
        "title": "Lighting table repeat check",
        "annotation": [[cols[0], rows[0]], [cols[-1], rows[0]], [cols[-1], rows[-1]], [cols[0], rows[-1]]],
        "decision": decision,
        "statistics": {
            "array_centres": len(rows) * len(cols),
            "centres_measured": int(measured_centres.sum()),
            "centres_correct": correct,
            "wrong_on_centres": int(wrong_on.sum()),
            "missed_centres": int(missed.sum()),
            "unmeasured_centres": int(unmeasured.sum()),
            "all_centres_measured": all_measured,
            "all_centres_match": matches,
            "fibre_ports_lit": len(lit_fibres),
            "bright_minimum": cutoff,
        },
        "centres": centre_rows,
        "fibres": fibre_rows,
        "legend": (
            "Centres are checked one by one at the saved original bright threshold; "
            "wrong-on and missed lamps are reported by original row and column."
        ),
    }
    main = np.where(measured_centres, light, np.nan)
    arrays = {
        "main": main,
        "support": measured_centres,
        "clipping": wrong_on,
        "shade": missed,
        "uncertain": unmeasured,
        "path": measured_centres & ~wrong_on & ~missed,
    }
    return report, arrays
