import math

from ray.tune import Stopper


class ThresholdStopper(Stopper):
    def __init__(self, metric: str, threshold: float):
        self.metric = metric
        self.threshold = threshold

        self.best_score = -math.inf
        self.best_trial_id = None
        self.threshold_reached = False

    def __call__(self, trial_id: str, result: dict) -> bool:
        if self.threshold_reached:
            return True

        score = result.get(self.metric)

        if score is None:
            return False

        score = float(score)

        if not math.isfinite(score):
            return False

        if score > self.best_score:
            self.best_score = score
            self.best_trial_id = trial_id

        if score >= self.threshold:
            self.threshold_reached = True

            print(
                f"[HPO] Early stopping triggered: "
                f"{self.metric}={score:.6f} >= "
                f"{self.threshold:.6f} "
                f"(trial={trial_id})",
                flush=True,
            )

        return self.threshold_reached

    def stop_all(self) -> bool:
        return self.threshold_reached