import numpy as np
import sys


def select(scores: np.array, hsv_hists: np.ndarray, allowed_indices: list[int], max_frames: int = 16) -> list[int]:
    frames_count = int(scores.shape[0])
    if frames_count <= 0 or max_frames <= 0:
        return []

    if len(allowed_indices) <= max_frames:
        return sorted(allowed_indices)

    allowed = sorted(allowed_indices)
    n = len(allowed)
    n_float = float(n)   # for normalization
    if n <= max_frames:
        return allowed

    # compute composite quality for allowed frames with improved weights
    # w_corner=0.35, w_center=0.25, w_edge=0.15, w_entropy=0.10, w_motion=0.10, w_lowret=-0.05
    s = scores[allowed]  # (n,6)
    # adaptive weighting based on per-feature variance
    std = np.std(s, axis=0) + 1e-9
    signs = np.array([1.,1.,1.,1.,1.,-1.], dtype=np.float32)
    adapt_weights = signs * std / (np.sum(std) + 1e-9)
    orig_weights = np.array([0.35, 0.25, 0.15, 0.10, 0.10, -0.05], dtype=np.float32)
    # blend: 60% original, 40% adaptive
    weights_all = 0.6 * orig_weights + 0.4 * adapt_weights
    base_quality = s.dot(weights_all)  # (n,)
    # Enhanced peak detection with adaptive threshold (as in top program)
    R_peak = max(1, n // (3 * max_frames))  # smaller neighborhood for more precise peaks
    peak_bonus = np.zeros(n, dtype=np.float32)
    is_quality_peak = np.zeros(n, dtype=bool)
    for i in range(n):
        left = max(0, i - R_peak)
        right = min(n, i + R_peak + 1)
        if base_quality[i] == np.max(base_quality[left:right]):
            # Check if significantly higher than neighbors
            if left < i and right > i+1:
                neighbor_mean = (np.mean(base_quality[left:i]) + np.mean(base_quality[i+1:right])) / 2
                if base_quality[i] > neighbor_mean * 1.05:  # 5% higher than neighbors
                    peak_bonus[i] = 0.20 * base_quality[i]  # Increased bonus for strong peaks
                    is_quality_peak[i] = True
    # motion peak detection
    motion_vals = s[:,4]  # motion_n
    R_motion = max(1, n // (4 * max_frames))
    motion_bonus = np.zeros(n, dtype=np.float32)
    is_motion_peak = np.zeros(n, dtype=bool)
    for i in range(n):
        left = max(0, i - R_motion)
        right = min(n, i + R_motion + 1)
        if motion_vals[i] == np.max(motion_vals[left:right]):
            if left < i and right > i+1:
                neighbor_mean = (np.mean(motion_vals[left:i]) + np.mean(motion_vals[i+1:right])) / 2
                if motion_vals[i] > neighbor_mean * 1.05:
                    motion_bonus[i] = 0.10 * motion_vals[i]
                    is_motion_peak[i] = True
    synergy_bonus = np.zeros(n, dtype=np.float32)
    for i in range(n):
        if is_quality_peak[i] and is_motion_peak[i]:
            synergy_bonus[i] = 0.02 * (base_quality[i] + motion_vals[i]) / 2.0

    current_score = base_quality + peak_bonus + motion_bonus + synergy_bonus

    # compute shifted importance for cumulative importance (includes peak and motion bonuses)
    imp_shift = current_score - current_score.min() + 1e-9
    cum_imp = np.cumsum(imp_shift)

    # precompute normalized HSV histograms for allowed frames (ensure L2 normalization)
    hsv_allowed = hsv_hists[allowed]  # (n, 432)
    norms = np.linalg.norm(hsv_allowed, axis=1, keepdims=True)
    hsv_allowed = hsv_allowed / (norms + 1e-9)

    # content‑based uniform slots using cumulative HSV histogram change
    if n > 1:
        # cosine distance between consecutive normalized histograms
        dots = np.sum(hsv_allowed[1:] * hsv_allowed[:-1], axis=1)  # shape (n-1,)
        dist = 1.0 - dots
        cumdist = np.zeros(n)
        cumdist[1:] = np.cumsum(dist)
        diff = np.zeros(n)
        diff[1:] = dist
    else:
        cumdist = np.zeros(n)
        diff = np.zeros(n)

    # compute quality difference for scene-cut detection (using current_score which includes bonuses)
    quality_diff = np.zeros(n, dtype=np.float32)
    if n > 1:
        quality_diff[1:] = np.abs(current_score[1:] - current_score[:-1])
    # compute motion, lowret, edge, entropy differences
    motion_diff = np.zeros(n, dtype=np.float32)
    lowret_diff = np.zeros(n, dtype=np.float32)
    edge_diff = np.zeros(n, dtype=np.float32)
    entr_diff = np.zeros(n, dtype=np.float32)
    if n > 1:
        motion_vals = s[:,4]  # motion_n
        lowret_vals = s[:,5]  # lowret_n
        edge_vals = s[:,2]    # edge_n
        entr_vals = s[:,3]    # entr_n
        motion_diff[1:] = np.abs(motion_vals[1:] - motion_vals[:-1])
        lowret_diff[1:] = np.abs(lowret_vals[1:] - lowret_vals[:-1])
        edge_diff[1:] = np.abs(edge_vals[1:] - edge_vals[:-1])
        entr_diff[1:] = np.abs(entr_vals[1:] - entr_vals[:-1])
    # Combine histogram diff, quality diff, motion diff, lowret diff, edge diff, entropy diff (weighted)
    combined_diff = np.zeros(n, dtype=np.float32)
    if n > 1:
        combined_diff[1:] = 0.5 * diff[1:] + 0.2 * quality_diff[1:] + 0.1 * motion_diff[1:] + 0.05 * lowret_diff[1:] + 0.1 * edge_diff[1:] + 0.05 * entr_diff[1:]

    # Detect strong scene‑change peaks for extra bonus and later slot adjustment
    strong_peaks = []
    if n > 1:
        peaks = []
        for i in range(1, n-1):
            if combined_diff[i] > combined_diff[i-1] and combined_diff[i] > combined_diff[i+1]:
                peaks.append(i)
        if len(peaks) > 0:
            median_diff = np.median(combined_diff[1:])
            mean_diff = np.mean(combined_diff[1:])
            threshold = max(0.25 * median_diff, 0.15 * mean_diff)
            strong_peaks = [p for p in peaks if combined_diff[p] > threshold]
            strong_peaks.sort(key=lambda p: combined_diff[p], reverse=True)

    # scene bonus based on combined_diff (as in top program)
    scene_bonus = combined_diff * 0.10
    current_score += scene_bonus

    # extra synergy bonus for frames that are both quality peaks and strong scene-cut peaks
    if len(strong_peaks) > 0:
        strong_peaks_set = set(strong_peaks)
        for i in range(n):
            if is_quality_peak[i] and i in strong_peaks_set:
                # bonus proportional to combined_diff and base_quality
                current_score[i] += 0.015 * (combined_diff[i] + base_quality[i]) / 2.0

    # recompute cumulative importance with scene bonus and extra synergy
    imp_shift = current_score - current_score.min() + 1e-9
    cum_imp = np.cumsum(imp_shift)

    # compute average per‑frame histogram change
    if cumdist[-1] < 1e-12:
        avg_dist = 0.0
    else:
        avg_dist = cumdist[-1] / n

    # fallback to temporal uniform if video has negligible content change and importance
    if cumdist[-1] < 1e-12 and cum_imp[-1] < 1e-12:
        targets = np.linspace(0, n - 1, max_frames, endpoint=False) + (n - 1) / (2 * max_frames)
        targets = np.clip(targets, 0, n - 1)
        slot_indices = np.searchsorted(np.arange(n), targets, side='left')
    else:
        # normalize cumdist and cum_imp to [0,1] if they have positive total
        if cumdist[-1] >= 1e-12:
            ndist = cumdist / cumdist[-1]
        else:
            ndist = np.zeros(n)
        if cum_imp[-1] >= 1e-12:
            nqual = cum_imp / cum_imp[-1]
        else:
            nqual = np.zeros(n)
        # combine with higher weight for scene change (coverage) and lower for quality
        comb = 0.7 * ndist + 0.3 * nqual
        # also incorporate uniform temporal spacing to ensure coverage
        if n > 1:
            t_uniform = np.arange(n) / (n - 1)  # from 0 to 1 inclusive
        else:
            t_uniform = np.zeros(n)
        # adaptive mixing: more uniform when little content change, more comb when high change
        if avg_dist <= 0.0:
            comb_weight = 0.5
        else:
            comb_weight = 0.2 + 0.4 * min(1.0, avg_dist * 10.0)  # ranges from 0.2 to 0.6
        uniform_weight = 1.0 - comb_weight
        comb_mixed = comb_weight * comb + uniform_weight * t_uniform
        segment_length = comb_mixed[-1] / max_frames
        targets = segment_length * (np.arange(max_frames) + 0.5)   # midpoints
        slot_indices = np.searchsorted(comb_mixed, targets, side='left')
        slot_indices = np.clip(slot_indices, 0, n - 1)

    # compute adaptive window radius: larger when little change, smaller when much change
    base_radius = 0.04 * n / max_frames
    if avg_dist <= 0.0:
        factor = 2.0
    else:
        factor = 1.0 + (1.0 - min(1.0, avg_dist * 10.0))  # factor in [1.0, 2.0]
    window_radius = max(1, int(base_radius * factor))

    # Improved scene-cut detection using both histogram diff and quality changes
    # strong_peaks already computed earlier
    if len(strong_peaks) > 0:
        # Match slots to the strongest nearby peaks
        adjusted_slots = []
        peak_used = set()
        for slot in slot_indices:
            # Find peaks within adaptive window (larger for more important peaks)
            window = max(window_radius * 2, n // (max_frames * 2))
            candidates = [p for p in strong_peaks if abs(p - slot) <= window and p not in peak_used]
            if candidates:
                # Pick the strongest candidate
                best = max(candidates, key=lambda p: combined_diff[p])
                adjusted_slots.append(best)
                peak_used.add(best)
            else:
                # If no peak nearby, check if we should use the strongest unused peak
                unused_peaks = [p for p in strong_peaks if p not in peak_used]
                if unused_peaks:
                    # Use the strongest unused peak if it's not too far
                    strongest_unused = unused_peaks[0]
                    if abs(strongest_unused - slot) <= n // max_frames:
                        adjusted_slots.append(strongest_unused)
                        peak_used.add(strongest_unused)
                    else:
                        adjusted_slots.append(slot)
                else:
                    adjusted_slots.append(slot)
        slot_indices = adjusted_slots

    selected_allowed = []          # indices into allowed list
    selected_set = set()
    # adjust diversity weight based on content change: more change -> less need for diversity
    if avg_dist <= 0.0:
        diversity_weight = 1.0
    else:
        diversity_weight = 0.3 + 0.7 * (1.0 - min(1.0, avg_dist * 5.0))
    temp_weight = 0.20  # reduced weight for temporal distance to emphasize quality and diversity
    # non-max suppression parameters
    suppress_radius = max(1, n // (2 * max_frames))
    suppress_decay = 0.40   # more aggressive suppression to encourage better spreading

    for slot in slot_indices:
        left = max(0, slot - window_radius)
        right = min(n, slot + window_radius + 1)
        candidates = [c for c in range(left, right) if c not in selected_set]
        if not candidates:
            # expand window gradually
            for expand in range(1, n):
                left = max(0, slot - expand)
                right = min(n, slot + expand + 1)
                candidates = [c for c in range(left, right) if c not in selected_set]
                if candidates:
                    break
        if not candidates:
            # Improved fallback: pick the best unselected frame considering both score and distance to slot
            unselected = [c for c in range(n) if c not in selected_set]
            if unselected:
                # Balance between quality and proximity to slot
                unselected_arr = np.array(unselected)
                quality_scores = current_score[unselected_arr]
                distance_penalty = np.abs(unselected_arr - slot) / n_float
                # Weight: 70% quality, 30% proximity (as in top program)
                combined_scores = 0.7 * quality_scores - 0.3 * distance_penalty
                best = unselected_arr[np.argmax(combined_scores)]
            else:
                best = slot
        else:
            # Vectorized candidate scoring for better performance
            cand_arr = np.array(candidates)
            
            if selected_allowed:
                # Compute similarities with selected frames
                selected_arr = np.array(selected_allowed)
                sims = np.dot(hsv_allowed[cand_arr], hsv_allowed[selected_arr].T)
                max_sim = np.max(sims, axis=1)
                
                # Temporal distance to nearest selected frame
                abs_diff = np.abs(cand_arr[:, None] - selected_arr[None, :])
                min_temp = np.min(abs_diff, axis=1) / n_float
                
                # Enhanced scoring: balance quality, diversity, and temporal spread
                adjusted = (current_score[cand_arr] + 
                           diversity_weight * (1.0 - max_sim) + 
                           temp_weight * min_temp +
                           0.25 * (1.0 - np.abs(cand_arr - slot) / n_float))  # Small bonus for being near slot
            else:
                adjusted = current_score[cand_arr] + 0.25 * (1.0 - np.abs(cand_arr - slot) / n_float)
            
            best_idx = np.argmax(adjusted)
            best = cand_arr[best_idx]
        selected_allowed.append(best)
        selected_set.add(best)
        # non-max suppression: reduce current_score of nearby frames to encourage spreading
        lo = max(0, best - suppress_radius)
        hi = min(n, best + suppress_radius + 1)
        current_score[lo:hi] *= suppress_decay

    selected_frames = [allowed[i] for i in selected_allowed]
    sys.stderr.write(f"[select] selected {len(selected_frames)} frames using content‑based uniform windows with scene‑cut alignment\n")
    return sorted(selected_frames)