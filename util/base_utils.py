class AverageMeter:
    """
    Class to be an average meter for any average metric like loss, accuracy, etc..
    """

    def __init__(self):
        self.value = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
        self.reset()

    def reset(self):
        self.value = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.value = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    @property
    def val(self):
        return self.avg


class Accuracy:
    """
    Class to compute the accuracy of a model
    """

    def __init__(self):
        self.correct = 0
        self.total = 0

    def reset(self):
        self.correct = 0
        self.total = 0

    def update(self, pred, target, f1=False):
        if f1:
            TP = (pred * target).sum(dim=1)
            TN = ((1 - pred) * (1 - target)).sum(dim=1)
            FP = (pred * (1 - target)).sum(dim=1)
            FN = ((1 - pred) * target).sum(dim=1)
            F1 = 2 * TP / (2 * TP + FP + FN)
            
            self.correct += F1.sum().item()
            # self.correct += pred.eq(target.view_as(pred)).sum().item()
        else:
            target = target.flatten()
            pred = pred.flatten()
            self.correct += pred.eq(target.view_as(pred)).sum().item()
        self.total += target.size(0)

    @property
    def acc(self):
        return 100. * self.correct / self.total
