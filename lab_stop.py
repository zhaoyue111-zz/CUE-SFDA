"""Validation based early stopping for the current lab experiment."""


class EarlyStop:
    def __init__(self, patient=10, min_delta=0.0):
        if patient < 1:
            raise ValueError('patient must be a positive number of validations')
        self.patient = int(patient)
        self.min_delta = float(min_delta)
        self.best = float('-inf')
        self.stale = 0

    def update(self, score, save_best):
        score = float(score)
        if score > self.best + self.min_delta:
            save_best('best.ckpt')
            self.best = score
            self.stale = 0
        else:
            self.stale += 1
        return self.stale >= self.patient
