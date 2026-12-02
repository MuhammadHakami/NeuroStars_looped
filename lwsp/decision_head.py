"""Temporal decision head: a System-One classifier over the frozen navigator's own numbers.

The navigator is asked for a plan every few actions. At each such decision the head answers one
fixed question, "has the goal been reached?", from
  * the navigator's last-layer state for this request,
  * the four-way log probabilities along its plan (how soon and how surely it would stop),
  * a clocked memory of earlier decisions.
The memory follows the Continuous Memory Machine: a short-term matrix of the last decisions and
long-term slots, read through exponentially decayed traces. Unlike the released machine the
decay runs on the action clock (decisions are 1 to 20 actions apart), so the head knows how long
ago something was seen. No weight is trained by gradient descent: the projection and the answer
weights are solved in closed form on training-split episodes (scripts/fit_decision_head.py).
"""
import numpy as np

PLAN = 10                       # plan positions the agent can execute
HALF_LIVES = (8.0, 32.0, 128.0)  # memory traces, in actions
CLOCK_SCALE = 500.0             # the action limit


def plan_reading(four):
    """(P, 4) log probabilities along the plan -> what the navigator says about stopping."""
    stop = np.full(PLAN, -20.0)
    rows = np.asarray(four, dtype=np.float64)[:PLAN]
    stop[:len(rows)] = rows[:, 0]
    first = int(np.argmax(stop > np.log(0.5))) if (stop > np.log(0.5)).any() else PLAN
    return np.array([stop[0], stop[:4].max(), stop.max(), np.logaddexp.reduce(stop) - np.log(PLAN),
                     first / PLAN, float(np.argmax(stop)) / PLAN])


def clock(step, count):
    return np.array([step / CLOCK_SCALE, np.log1p(step) / np.log1p(CLOCK_SCALE), count / 50.0])


def episode_features(states, fours, steps, projection):
    """Causal features for every decision of one episode: (T, F).

    states (T, D) navigator states, fours T lists of (P, 4), steps (T,) action index of each
    decision, projection (D, K) with its mean: a fixed linear map of the state."""
    mean, basis = projection
    codes = (np.asarray(states, dtype=np.float64) - mean) @ basis
    traces = [np.zeros(codes.shape[1] + 6) for _ in HALF_LIVES]
    weights = [0.0 for _ in HALF_LIVES]
    best, rows, last = np.full(6, -20.0), [], 0
    for k, (code, four, step) in enumerate(zip(codes, fours, steps)):
        reading = plan_reading(four)
        now = np.concatenate([code, reading])
        memory = []
        for index, half_life in enumerate(HALF_LIVES):          # read, then write (causal)
            keep = 0.5 ** ((step - last) / half_life)
            traces[index], weights[index] = traces[index] * keep, weights[index] * keep
            memory.append(traces[index] / weights[index] if weights[index] else np.zeros_like(now))
            traces[index] = traces[index] + now
            weights[index] += 1.0
        rows.append(np.concatenate([now, *memory, now - memory[0], best, reading - best,
                                    clock(step, k), [(step - last) / 20.0]]))
        best, last = np.maximum(best, reading), step
    return np.stack(rows)


def fit_projection(states, size):
    """Principal directions of the navigator states (closed form)."""
    mean = states.mean(0)
    _, scale, directions = np.linalg.svd(states - mean, full_matrices=False)
    return mean, directions[:size].T / (scale[:size] / np.sqrt(len(states)))


def fit_answer(features, target, strength, weight=None):
    """Ridge answer weights in closed form (dual when there are fewer rows than features)."""
    weight = np.ones(len(target)) if weight is None else weight
    mean, scale = features.mean(0), features.std(0) + 1e-6
    rows = (features - mean) / scale * np.sqrt(weight)[:, None]
    goal = (target - np.average(target, weights=weight)) * np.sqrt(weight)
    if len(rows) < rows.shape[1]:
        answer = rows.T @ np.linalg.solve(rows @ rows.T + strength * np.eye(len(rows)), goal)
    else:
        answer = np.linalg.solve(rows.T @ rows + strength * np.eye(rows.shape[1]), rows.T @ goal)
    return {"mean": mean, "scale": scale, "answer": answer,
            "offset": float(np.average(target, weights=weight))}


def answer(head, features):
    return (features - head["mean"]) / head["scale"] @ head["answer"] + head["offset"]
