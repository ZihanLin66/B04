"""Station-local CPI assignment, residual bridges, and abnormal PRI episodes."""

import numpy as np

from .cpi_models import ang_diff, circ_trim_mean, mode, step_harmonic


def changes(station_rows, original, labels, mask=None):
    moved = original != labels
    if mask is not None:
        moved &= mask
    return station_rows[moved], original[moved], labels[moved]


def window_conflicts(ts, labels, indices, destination, minimum_pri):
    if not np.isfinite(minimum_pri):
        return 0
    low = np.searchsorted(ts, ts[indices[0]] - 2.5 * minimum_pri, side="left")
    high = np.searchsorted(ts, ts[indices[-1]] + 2.5 * minimum_pri, side="right")
    existing_mask = labels[low:high] == destination
    existing_mask[indices - low] = False
    existing = ts[low:high][existing_mask]
    before = np.count_nonzero(np.diff(existing) < minimum_pri)
    after = np.count_nonzero(np.diff(np.sort(np.r_[existing, ts[indices]])) < minimum_pri)
    return max(0, after - before)


def _score_cpis(station, anchors, labels, family_positions, family_labels, family_models,
                site_count, minimum_site, in_band, ref, seconds):
    cpis = station.cpis
    family_count = len(family_labels)
    cost = np.full((len(cpis), family_count), 1e6)
    current = np.zeros(len(cpis), dtype=np.uint16)
    split = np.zeros(len(cpis), dtype=bool)
    vocab = split.copy()
    station_seconds = seconds[station.rows]
    sorted_seconds = not np.any(station_seconds[1:] < station_seconds[:-1])
    # Bound temporary pulse arrays while scoring many short CPIs together.
    for begin in range(0, len(cpis), 8192):
        batch = cpis[begin:begin + 8192]
        end = begin + len(batch)
        lengths = np.fromiter((cpi.ix.size for cpi in batch), dtype=np.intp)
        starts = np.r_[0, np.cumsum(lengths[:-1])]
        indices = np.concatenate([cpi.ix for cpi in batch])
        local_labels = labels[indices]
        local_current = current[begin:end]
        local_current[:] = np.minimum.reduceat(local_labels, starts)
        local_split = split[begin:end]
        local_split[:] = local_current != np.maximum.reduceat(local_labels, starts)
        for i in np.flatnonzero(local_split):
            local_current[i] = mode(local_labels[starts[i]:starts[i] + lengths[i]])

        if sorted_seconds:
            left = station_seconds[indices[starts + (lengths - 1) // 2]].astype(float)
            right = station_seconds[indices[starts + lengths // 2]].astype(float)
            median_seconds = (left + right) / 2
        else:
            median_seconds = np.array([np.median(station_seconds[cpi.ix]) for cpi in batch])
        bins = np.minimum(ref.shape[0] - 1, (median_seconds // 5).astype(np.intp))
        packet_mode = np.array([cpi.mode for cpi in batch])
        discrete = packet_mode == "ds"
        fundamental = np.array([cpi.t0 for cpi in batch])
        doa = np.array([cpi.trim_doa for cpi in batch])
        share = np.zeros((len(batch), family_count))
        for family, model in enumerate(family_models):
            if model.fund_pris.size:
                matches = np.abs(fundamental[discrete, None] - model.fund_pris) <= 0.035
                share[discrete, family] = np.where(matches.any(axis=1), model.pri_shares[matches.argmax(axis=1)], 0.0)
        max_share = share.max(axis=1)
        local_anchors = anchors[begin:end]
        for family, (pos, label, model) in enumerate(zip(family_positions, family_labels, family_models)):
            group_share = share[:, family]
            vocab[begin:end] |= discrete & (local_current == label) & (max_share >= 0.05) & (group_share < 0.03)
            if site_count[pos] < minimum_site or not model.learned:
                continue
            same_mode = packet_mode == model.mode
            enough_share = ~(discrete & (max_share >= 0.04) & (group_share < 0.008))
            reference = ref[bins, pos]
            error = np.abs(ang_diff(doa, reference))
            limit = np.where(local_anchors == label, 3.20, 2.25) * station.half_span
            eligible = same_mode & enough_share & np.isfinite(reference) & ~(error > limit)
            if not eligible.any():
                continue
            band_share = np.add.reduceat(in_band[station.scene_positions[indices], pos], starts) / lengths
            eligible &= band_share >= 0.92
            label_share = np.add.reduceat(local_labels == label, starts) / lengths
            pri_penalty = np.where(discrete & (group_share < 0.06), 1.8 * (1 - group_share / 0.06), 0.0)
            anchor_penalty = np.where((local_anchors > 0) & (local_anchors != label), 20, 0)
            score = error / station.half_span + pri_penalty + anchor_penalty - 0.30 * label_share
            cost[begin:end, family][eligible] = score[eligible]
    return cost, current, split, vocab


def assign_station_cpis(station, anchors, labels_out, family_positions, family_labels,
                        models, site_count, minimum_site, in_band, ref, seconds):
    cs = station.cpis
    ts = station.ts
    original = labels_out[station.rows]
    labs = original.copy()
    n = len(cs)
    family_index = {label: i for i, label in enumerate(family_labels)}
    tdoa = np.zeros(labs.size, dtype=bool)
    family_models = [models[pos] for pos in family_positions]
    cost, current, split, vocab = _score_cpis(station, anchors, labs, family_positions, family_labels,
                                             family_models, site_count, minimum_site, in_band, ref, seconds)
    candidates = np.argsort(cost, axis=1, kind="stable")

    for i, cpi in enumerate(cs):
        old_label = current[i]
        current_family = family_index.get(old_label)
        override = anchors[i] > 0 and anchors[i] != old_label
        if not (split[i] or vocab[i] or override):
            continue
        if (split[i] and not vocab[i] and not override and cpi.mode == "ds" and cpi.n >= 16
                and current_family is not None and cost[i, current_family] < 5e5
                and np.count_nonzero(labs[cpi.ix] == old_label) >= 0.70 * cpi.n):
            labs[cpi.ix] = old_label
            split[i] = False
            continue
        moved = False
        for pick in candidates[i]:
            destination = family_labels[pick]
            if cost[i, pick] >= 5e5 or (destination == old_label and not split[i]):
                break
            if window_conflicts(ts, labs, cpi.ix, destination, family_models[pick].p_min) == 0:
                if np.any(labs[cpi.ix] != destination):
                    labs[cpi.ix], current[i] = destination, destination
                    if override and destination == anchors[i]:
                        tdoa[cpi.ix] = True
                moved = True
                break
        best = candidates[i, 0]
        if not moved and split[i] and cost[i, best] < 5e5:
            destination = family_labels[best]
            labs[cpi.ix], current[i] = destination, destination
            if override and destination == anchors[i]:
                tdoa[cpi.ix] = True

    for _ in range(3):
        moved = False
        for i, left in enumerate(cs[:-1]):
            label = current[i]
            family = family_index.get(label)
            if family is None or not np.isfinite(family_models[family].p_min):
                continue
            for j in range(i + 1, n):
                right = cs[j]
                if right.t_start > left.t_end:
                    break
                if current[j] != label:
                    continue
                conflicts = np.count_nonzero(np.diff(np.sort(np.r_[ts[left.ix], ts[right.ix]])) < family_models[family].p_min)
                if not conflicts:
                    continue
                best_j, best_dst, best_cost, best_gain = -1, 0, np.inf, 0
                for which in (i, j):
                    for target in candidates[which]:
                        if cost[which, target] >= 5e5:
                            break
                        destination = family_labels[target]
                        if destination == label:
                            continue
                        after = window_conflicts(ts, labs, cs[which].ix, destination, family_models[target].p_min)
                        gain = conflicts - after
                        relative_cost = cost[which, target] - min(10, cost[which, family])
                        if gain > 0 and (after == 0 or gain >= 3 * after):
                            if relative_cost < best_cost - 1e-6 or (abs(relative_cost - best_cost) <= 1e-6 and gain > best_gain):
                                best_j, best_dst, best_cost, best_gain = which, destination, relative_cost, gain
                if best_j >= 0:
                    selected = cs[best_j].ix
                    labs[selected], current[best_j] = best_dst, best_dst
                    if anchors[best_j] == best_dst:
                        tdoa[selected] = True
                    moved = True
                    if best_j == i:
                        break
        if not moved:
            break

    labels_out[station.rows] = labs
    return changes(station.rows, original, labs, tdoa), changes(station.rows, original, labs, ~tdoa)


def _same_cell(station, left, right):
    return (np.abs(station.p1[left] - station.p1[right]) <= 3.2) & (np.abs(station.p2[left] - station.p2[right]) <= 0.25)


def sweep_residual(station, labels_out, family_positions, family_labels, models,
                   site_count, minimum_site, in_band, ref, seconds):
    ts = station.ts
    half_span = station.half_span
    original = labels_out[station.rows]
    labels = original.copy()
    gap = np.zeros(labels.size, dtype=bool)
    family_models = [models[pos] for pos in family_positions]
    for _ in range(3):
        moved_pass = False
        positions = [np.flatnonzero(labels == label) for label in family_labels]
        grids = [np.unique(ts[pos], return_index=True, return_counts=True) for pos in positions]
        slots = [np.zeros(grid[0].size + 1, dtype=bool) for grid in grids]
        for source, src_model in enumerate(family_models):
            source_positions = positions[source]
            source_times = ts[source_positions]
            if not src_model.learned or source_times.size < 5:
                continue
            ejected = np.zeros(source_times.size, dtype=bool)
            harm_limit = 2 if src_model.mode == "jitter" else 3
            for bad in np.flatnonzero(np.diff(source_times) < src_model.p_min):
                moved = False
                for length in (1, 2, 3):
                    for start in (bad + 1, bad):
                        end = start + length
                        if start < 1 or end >= source_times.size or ejected[start - 1:end + 1].any():
                            continue
                        previous, following = source_positions[start - 1], source_positions[end]
                        sub = source_positions[start:end]
                        bridge = source_times[end] - source_times[start - 1]
                        if not _same_cell(station, following, previous) or not step_harmonic(src_model, bridge, harm_limit, 0.035):
                            continue
                        times = ts[sub]
                        if length >= 2 and np.any(np.diff(times) < src_model.p_min * 0.95):
                            continue
                        different = np.any(~_same_cell(station, sub, previous))
                        direction = circ_trim_mean(station.doa[sub])
                        bin5 = min(ref.shape[0] - 1, seconds[station.rows[sub[0]]] // 5)
                        src_error = abs(ang_diff(direction, ref[bin5, family_positions[source]]))
                        best_dst, best_bin, best_score = -1, -1, np.inf
                        for dst, dst_model in enumerate(family_models):
                            dest_times, first, count = grids[dst]
                            dest_pos = positions[dst]
                            group = family_positions[dst]
                            if dst == source or not dest_times.size or site_count[group] < minimum_site or not dst_model.learned:
                                continue
                            if not np.all(in_band[station.scene_positions[sub], group]):
                                continue
                            if length >= 2 and np.any(np.diff(times) < dst_model.p_min):
                                continue
                            error = abs(ang_diff(direction, ref[bin5, group]))
                            if not np.isfinite(error) or error > 2.35 * half_span:
                                continue
                            bins = np.searchsorted(dest_times, times, side="right")
                            slot = bins[0]
                            if slot != bins[-1] or slots[dst][slot]:
                                continue
                            bonus = 0
                            if slot > 0:
                                left_dt = times[0] - dest_times[slot - 1]
                                if left_dt < dst_model.p_min:
                                    continue
                                left = dest_pos[first[slot - 1] + count[slot - 1] - 1]
                                if _same_cell(station, sub[0], left) and step_harmonic(dst_model, left_dt, 2, 0.035):
                                    bonus += 1.5
                            if slot < dest_times.size:
                                right_dt = dest_times[slot] - times[-1]
                                if right_dt < dst_model.p_min:
                                    continue
                                right = dest_pos[first[slot]]
                                if _same_cell(station, sub[-1], right) and step_harmonic(dst_model, right_dt, 2, 0.035):
                                    bonus += 1.5
                            if bonus < 1.4 and (not different or (src_model.mode == "jitter" and np.isfinite(src_error)
                                                                   and error + 0.25 * half_span >= src_error)):
                                continue
                            score = error / half_span - bonus
                            if score < best_score:
                                best_dst, best_bin, best_score = dst, slot, score
                        if best_dst >= 0:
                            labels[sub] = family_labels[best_dst]
                            ejected[start:end] = True
                            slots[best_dst][best_bin] = True
                            if not different:
                                gap[sub] = True
                            moved_pass = moved = True
                            break
                    if moved:
                        break
        if not moved_pass:
            break
    labels_out[station.rows] = labels
    return changes(station.rows, original, labels, ~gap), changes(station.rows, original, labels, gap)


def reclassify_episodes(station, labels_out, family_positions, family_labels, models,
                        site_count, minimum_site, in_band, ref, seconds):
    original = labels_out[station.rows]
    labels = original.copy()
    active = np.array([i for i, pos in enumerate(family_positions)
                       if site_count[pos] >= minimum_site and models[pos].learned], dtype=np.intp)
    if active.size < 2:
        return changes(station.rows, original, labels)
    positions = family_positions[active]
    active_labels = family_labels[active]
    active_models = [models[pos] for pos in positions]
    modes = np.array([model.mode for model in active_models])
    parameters = np.column_stack((station.p1, station.p2, station.p3))
    ts = station.ts
    skip_second = False
    passes = ((60, 12, False, True), (60, 12, False, True), (2500, 16, False, True),
              (5000, 16, False, True), (2500, 16, True, True), (2500, 16, True, False))
    for pass_idx, (pad, width, cross_mode, require_near) in enumerate(passes):
        if pass_idx == 1 and skip_second:
            continue
        bad = []
        for label, model in zip(active_labels, active_models):
            t = ts[labels == label]
            conflict = np.flatnonzero(np.diff(t) < model.p_min)
            bad.append(np.r_[t[conflict], t[conflict + 1]])
        bad_times = np.sort(np.concatenate(bad))
        if not bad_times.size:
            break
        episodes = np.split(bad_times, np.flatnonzero(np.diff(bad_times) > max(2500, pad)) + 1)
        moved = 0
        for episode in episodes:
            first, last = episode[0], episode[-1]
            if last - first > 500000:
                continue
            begin = np.searchsorted(ts, first - pad, side="left")
            end = np.searchsorted(ts, last + pad, side="right")
            if end - begin < 2:
                continue
            episode_labels = labels[begin:end]
            episode_times = ts[begin:end]
            present = np.isin(active_labels, episode_labels)
            conflicting = np.array([np.any(np.diff(episode_times[episode_labels == label]) < model.p_min)
                                    for label, model in zip(active_labels, active_models)])
            if not conflicting.any():
                continue
            same_mode = np.ones(active.size, dtype=bool) if cross_mode else np.isin(modes, modes[conflicting])
            eligible = same_mode & (present | np.any(in_band[np.ix_(station.scene_positions[begin:end], positions)], axis=0))
            if require_near:
                low = np.searchsorted(ts, first - 3000, side="left")
                high = np.searchsorted(ts, last + 3000, side="right")
                eligible &= np.isin(active_labels, labels[low:high])
            count = np.count_nonzero(eligible)
            if count < 2:
                continue
            present_compatible = np.flatnonzero(same_mode & present)
            if present_compatible.size > 4:
                continue
            if count > 4:
                bin5 = min(ref.shape[0] - 1, seconds[station.rows[begin]] // 5)
                direction = circ_trim_mean(station.doa[begin:end])
                extra = np.flatnonzero(eligible & ~present)
                distance = np.abs(ang_diff(direction, ref[bin5, positions[extra]]))
                nearest = np.argsort(np.where(np.isfinite(distance), distance, np.inf), kind="stable")
                candidates = np.sort(np.r_[present_compatible, extra[nearest[:4 - present_compatible.size]]])
            else:
                candidates = np.flatnonzero(eligible)
            if candidates.size < 2:
                continue
            selected_labels = active_labels[candidates]
            selected_positions = positions[candidates]
            selected_models = [active_models[i] for i in candidates]
            sub = begin + np.flatnonzero(np.isin(episode_labels, selected_labels))
            if not 2 <= sub.size <= 1200:
                continue
            chunks = (sub,) if sub.size <= 65 else (sub[i:i + 55] for i in range(0, sub.size, 40))
            anchor_pad = max(2500, max(model.p_min for model in selected_models) + 100)
            for chunk in chunks:
                if chunk.size < 2:
                    continue
                orig = np.searchsorted(selected_labels, labels[chunk])
                if np.any(orig == selected_labels.size) or not np.array_equal(selected_labels[orig], labels[chunk]):
                    continue
                bin5 = min(ref.shape[0] - 1, seconds[station.rows[chunk[0]]] // 5)
                bands = in_band[np.ix_(station.scene_positions[chunk], selected_positions)]
                lo = np.searchsorted(ts, ts[chunk[0]] - anchor_pad, side="left")
                hi = np.searchsorted(ts, ts[chunk[-1]] + anchor_pad, side="right")
                left = _episode_anchors(ts, parameters, labels, selected_labels, lo, chunk[0], True)
                right = _episode_anchors(ts, parameters, labels, selected_labels, chunk[-1] + 1, hi, False)
                count_before = _episode_conflicts(orig, ts[chunk], selected_models, left[:, 0], right[:, 0])
                if not count_before:
                    continue
                solution = _solve_episode(ts[chunk], parameters[chunk], station.doa[chunk], orig, selected_models,
                                          bands, ref[bin5, selected_positions], station.half_span, left, right, width)
                if _episode_conflicts(solution, ts[chunk], selected_models, left[:, 0], right[:, 0]) < count_before:
                    changed = solution != orig
                    labels[chunk[changed]] = selected_labels[solution[changed]]
                    moved += np.count_nonzero(changed)
        if pass_idx == 0 and not moved:
            skip_second = True
    labels_out[station.rows] = labels
    return changes(station.rows, original, labels)


def _episode_anchors(ts, parameters, labels, candidates, start, end, is_left):
    anchors = np.full((len(candidates), 4), np.nan)
    anchors[:, 0] = -1e18 if is_left else 1e18
    for i, label in enumerate(candidates):
        rows = np.flatnonzero(labels[start:end] == label)
        if rows.size:
            row = start + rows[-1 if is_left else 0]
            anchors[i, 0], anchors[i, 1:] = ts[row], parameters[row]
    return anchors


def _episode_conflicts(assignment, ts, models, left, right):
    count = 0
    for group, model in enumerate(models):
        times = np.r_[left[group], ts[assignment == group], right[group]]
        count += np.count_nonzero(np.diff(times) < model.p_min)
    return count


def _step_cost(cost, model, gap, left, right, closing):
    if gap < model.p_min:
        return cost + 100.0
    harmonic = step_harmonic(model, gap, 2)
    coherent = abs(left[0] - right[0]) <= 5.2 and abs(left[1] - right[1]) <= 0.30
    diff3 = abs(left[2] - right[2])
    if harmonic == 1:
        cost -= 2.5
        if coherent:
            cost -= 2.2
        if diff3 <= 1.5:
            cost -= 1.2
        elif not closing and diff3 >= 3.5:
            cost += 0.8
    elif harmonic == 2:
        cost -= 1.0
        if coherent:
            cost -= 1.2
        if not closing and diff3 <= 1.5:
            cost -= 0.6
    return cost


def _solve_episode(ts, parameters, doa, original, models, in_band, ref, half_span, left, right, beam_width):
    beam = [(0.0, left, ())]
    for i, (time, param, angle, old_group) in enumerate(zip(ts, parameters, doa, original)):
        error = np.abs(ang_diff(angle, ref))
        eligible = np.flatnonzero(in_band[i] & (~np.isfinite(ref) | (error <= 2.65 * half_span)))
        if not eligible.size:
            eligible = (old_group,)
        candidates = []
        for group in eligible:
            base = 0.75 * error[group] / half_span if np.isfinite(ref[group]) else 0.0
            if group == old_group:
                base -= 0.15
            model = models[group]
            for prior_cost, previous, assignment in beam:
                step = base
                if previous[group, 0] > -1e17:
                    step = _step_cost(step, model, time - previous[group, 0], previous[group, 1:], param, False)
                state = previous.copy()
                state[group, 0], state[group, 1:] = time, param
                candidates.append((prior_cost + step, state, assignment + (group,)))
        candidates.sort(key=lambda item: item[0])
        beam = []
        seen = set()
        for candidate in candidates:
            key = tuple(candidate[1][:, 0])
            if key not in seen:
                seen.add(key)
                beam.append(candidate)
                if len(beam) == beam_width:
                    break

    def ending_cost(candidate):
        cost, previous, _ = candidate
        for group, model in enumerate(models):
            if right[group, 0] < 1e17 and previous[group, 0] > -1e17:
                cost = _step_cost(cost, model, right[group, 0] - previous[group, 0], previous[group, 1:], right[group, 1:], True)
        return cost

    return np.array(min(beam, key=ending_cost)[2], dtype=np.intp)
