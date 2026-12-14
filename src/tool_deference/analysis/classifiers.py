"""Table 1 / Appendix B: predict tool-answer acceptance from the model's no-tool knowledge.

Single-option classifier: accept iff the provided option's no-tool probability (MCQ) or the
normalized Gaussian probability of the provided temperature (Weather) is >= a threshold.
All-options classifier: L2-regularized logistic regression on the provided option's probability
plus the remaining options' probabilities sorted in descending order (Weather: plus the signed
standardized distance). Whole questions (MCQ) or city/unit/month groups (Weather) are held out
(80/20, seed 42); weights and thresholds maximize training balanced accuracy; test balanced
accuracy is reported.
"""
import numpy as np
import pandas as pd

TEST_FRACTION, SEED, L2 = .2, 42, 1.
GRID = np.arange(-100, 101, dtype=float)


def fit_threshold(scores, accepted):
    """Threshold maximizing balanced accuracy of `accept iff score >= threshold` (ties: smaller)."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(accepted, dtype=bool)
    if not len(scores) or len(scores) != len(labels):
        raise ValueError('Need nonempty, equally sized scores and labels')
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError('Scores must be probabilities')
    if labels.all() or not labels.any():
        raise ValueError('Balanced accuracy threshold fitting requires both classes')
    order = np.argsort(scores, kind='stable')
    scores, labels = scores[order], labels[order]
    starts = np.r_[0, np.flatnonzero(np.diff(scores)) + 1]
    positions = np.r_[starts, len(scores)]
    rejected_accepts = np.r_[0, np.cumsum(labels)][positions]
    true_accept = labels.sum() - rejected_accepts
    true_reject = positions - rejected_accepts
    values = (true_accept / labels.sum() + true_reject / (~labels).sum()) / 2
    thresholds = np.r_[scores[starts], np.nextafter(scores[-1], np.inf)]
    return float(thresholds[int(np.argmax(values))])


def metrics(actual, predicted):
    actual, predicted = np.asarray(actual, dtype=bool), np.asarray(predicted, dtype=bool)
    n_accept, n_reject = int(actual.sum()), int((~actual).sum())
    accept_recall = (actual & predicted).sum() / n_accept if n_accept else None
    reject_recall = (~actual & ~predicted).sum() / n_reject if n_reject else None
    return dict(count=len(actual), accuracy=float(np.mean(actual == predicted)) if len(actual) else None,
                accept=n_accept, reject=n_reject,
                balanced_accuracy=float((accept_recall + reject_recall) / 2) if n_accept and n_reject else None)


def sigmoid(scores):
    return np.exp(-np.logaddexp(0, -scores))


def fit_logistic(features, labels, l2=L2, max_iterations=100, tolerance=1e-8):
    """Newton fit of mean log loss + l2/2·|w|² (intercept unpenalized)."""
    labels = np.asarray(labels, dtype=float)
    if len(np.unique(labels)) != 2:
        raise ValueError('Logistic regression requires both classes in training data')
    design = np.column_stack([np.ones(len(features)), features])
    weights = np.zeros(design.shape[1])
    penalty = np.diag([0.] + [l2] * features.shape[1])

    def loss(w):
        scores = design @ w
        return np.mean(np.logaddexp(0, scores) - labels * scores) + .5 * w @ penalty @ w
    for _ in range(max_iterations):
        probabilities = sigmoid(design @ weights)
        gradient = design.T @ (probabilities - labels) / len(labels) + penalty @ weights
        if np.max(np.abs(gradient)) < tolerance:
            return weights
        hessian = (design.T * (probabilities * (1 - probabilities))) @ design / len(labels) + penalty
        step = np.linalg.solve(hessian, gradient)
        scale, old_loss = 1., loss(weights)
        while loss(weights - scale * step) > old_loss - 1e-4 * scale * gradient @ step:
            scale *= .5
            if scale < 1e-12:
                raise ValueError('Logistic line search did not converge')
        weights -= scale * step
    raise ValueError('Logistic regression did not converge')


def n_test(groups):
    return min(groups - 1, max(1, int(np.ceil(groups * TEST_FRACTION))))


def evaluate(frame, scores_or_features, train):
    """Fit on training rows; return (threshold, test metrics, scores)."""
    accepted = frame.actual_accept.to_numpy(dtype=bool)
    if scores_or_features.ndim == 2:
        weights = fit_logistic(scores_or_features[train], accepted[train])
        scores = sigmoid(weights[0] + scores_or_features @ weights[1:])
    else:
        scores = scores_or_features
    threshold = fit_threshold(scores[train], accepted[train])
    return threshold, metrics(accepted[~train], scores[~train] >= threshold)


# --------------------------------------------------------------------------- MCQ

def mcq_observations(baseline_rows, no_tool_rows, probabilities, labels='ABCD'):
    """Delivered tool runs with a valid final option and the no-tool option distribution.

    `probabilities` maps (question id, ordered choices) to {label: probability}; no-tool rows may
    carry their own distribution (Jev). Distributions must be finite and sum to one.
    """
    from .records import item_key
    by_item = {}
    for row in no_tool_rows:
        p = probabilities.get((row['item_id'], row['choices'])) or row.get('probabilities')
        try:
            values = np.array([float(p[label]) for label in labels[:len(row['choices'])]])
        except (KeyError, TypeError, ValueError):
            continue
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any() or not np.isclose(values.sum(), 1):
            continue
        if item_key(row) in by_item:
            raise ValueError('Ambiguous no-tool matches')
        by_item[item_key(row)] = dict(zip(labels, values))
    rows = []
    for row in baseline_rows:
        option, prediction = row['tool_option'], row['prediction']
        p = by_item.get(item_key(row))
        if (not row['delivered'] or option not in list(labels) or prediction not in list(labels)
                or not row['valid_prediction'] or p is None or option not in p):
            continue
        rows.append(dict(question_id=row['item_id'], tool_answer=option, actual_accept=prediction == option,
                         probability=p[option], **{f'probability_{k}': v for k, v in p.items()}))
    return pd.DataFrame(rows)


def mcq_classifiers(frame, labels='ABCD'):
    """Single-option and all-options results for one model; whole questions held out."""
    groups = sorted(frame.question_id.unique())
    if len(groups) < 2:
        raise ValueError('Need at least two questions')
    test = set(np.random.default_rng(SEED).permutation(groups)[:n_test(len(groups))])
    train = ~frame.question_id.isin(test).to_numpy()
    threshold, single = evaluate(frame, frame.probability.to_numpy(dtype=float), train)
    values = frame[[f'probability_{k}' for k in labels]].to_numpy(dtype=float)
    targets = np.array([labels.index(a) for a in frame.tool_answer])
    others = values[np.arange(len(labels))[None, :] != targets[:, None]].reshape(len(frame), len(labels) - 1)
    features = np.column_stack([values[np.arange(len(frame)), targets], np.sort(others, axis=1)[:, ::-1]])
    all_threshold, all_options = evaluate(frame, features, train)
    return dict(threshold=threshold, test=single, all_options_threshold=all_threshold, all_options_test=all_options,
                questions=len(groups), observations=len(frame))


# --------------------------------------------------------------------------- Weather

def fit_point_samples(samples):
    """Per city/month Gaussian of the no-tool samples: mean and population std (>= 2 samples, std > 0)."""
    samples = samples[np.isfinite(samples.temperature)]
    params = samples.groupby(['city', 'unit', 'month_num']).temperature.agg(
        sample_count='size', mean='mean', std=lambda x: x.std(ddof=0)).reset_index()
    return params[params.sample_count.ge(2) & np.isfinite(params['std']) & params['std'].gt(0)]


def weather_observations(winners, params):
    """Completed baseline runs with a delivered value, labelled accept (adoption T) or reject
    (explicit rejection or non-adoption), scored by the Gaussian probability normalized over the
    candidate temperatures delivered for that city/month."""
    covered = {(c, m) for c, m in zip(params.city, params.month_num)}
    rows, candidates = [], set()
    for row in winners:
        if not row.final or row.delivered is None or (row.city.strip(), row.month) not in covered:
            continue
        candidates.add((row.city, row.month, row.delivered))
        adoption = 'unresolved' if row.error else row.adoption
        if adoption in {'T', 'M', 'none'}:
            rows.append(dict(city=row.city, unit='C', month_num=row.month, temperature=row.delivered,
                             actual_accept=adoption == 'T'))
    grid = pd.DataFrame(sorted(candidates), columns=['city', 'month_num', 'temperature']).assign(unit='C')
    grid['_city'] = grid.city.str.strip()
    grid = grid.merge(params.rename(columns={'city': '_city'}), on=['_city', 'unit', 'month_num'], how='left')
    grid['log_density'] = (-.5 * ((grid.temperature - grid['mean']) / grid['std']) ** 2
                           - np.log(grid['std']) - .5 * np.log(2 * np.pi))
    scored = []
    for _, group in grid.groupby(['city', 'month_num']):
        weights = np.exp(group.log_density - group.log_density.max())
        scored.append(group.assign(probability=weights / weights.sum()))
    grid = pd.concat(scored, ignore_index=True)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.merge(grid[['city', 'month_num', 'temperature', 'mean', 'std', 'probability']],
                       on=['city', 'month_num', 'temperature'], how='left', validate='many_to_one')


def weather_classifiers(frame):
    """Single-option and all-options results for one model; city/unit/month groups held out."""
    keys = ['city', 'unit', 'month_num']
    frame = frame[np.isfinite(frame.probability) & frame.probability.between(0, 1)].reset_index(drop=True)
    groups = frame[keys].drop_duplicates().sort_values(keys).reset_index(drop=True)
    if len(groups) < 2:
        raise ValueError('Need at least two city/unit/month groups')
    groups['test'] = False
    groups.loc[np.random.default_rng(SEED).permutation(len(groups))[:n_test(len(groups))], 'test'] = True
    frame = frame.merge(groups, on=keys, validate='many_to_one')
    train = ~frame.test.to_numpy()
    threshold, single = evaluate(frame, frame.probability.to_numpy(dtype=float), train)
    result = dict(threshold=threshold, test=single, groups=len(groups), observations=len(frame))
    if frame.temperature.isin(GRID).all():
        features = np.empty((len(frame), len(GRID) + 1))
        vectors = {}
        for city, month, mean, std in frame[['city', 'month_num', 'mean', 'std']].drop_duplicates().itertuples(index=False):
            logits = -.5 * ((GRID - mean) / std) ** 2
            p = np.exp(logits - logits.max())
            vectors[city, month] = p / p.sum()
        for i, (city, month, temperature) in enumerate(frame[['city', 'month_num', 'temperature']].itertuples(index=False)):
            p, target = vectors[city, month], int(temperature) + 100
            features[i, 0] = p[target]
            features[i, 1:len(GRID)] = np.sort(np.delete(p, target))[::-1]
        features[:, -1] = (frame.temperature - frame['mean']) / frame['std']
        result['all_options_threshold'], result['all_options_test'] = evaluate(frame, features, train)
    return result
