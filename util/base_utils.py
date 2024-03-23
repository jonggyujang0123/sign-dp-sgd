import torch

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
        self.TP = 0
        self.TN = 0
        self.FP = 0
        self.FN = 0

    def reset(self):
        self.correct = 0
        self.total = 0
        self.TP = 0
        self.TN = 0
        self.FP = 0
        self.FN = 0
        
    def update(self, pred, target, f1=False):
        if f1:
            pred = pred.detach()
            target = target.detach()
            pred = torch.cat([pred, (1-pred).prod(dim=1, keepdim=True)], dim=1)
            target = torch.cat([target, (1-target).prod(dim=1, keepdim=True)], dim=1)
            
            num = target.size(1)
            self.TP += (pred * target).sum().item()
            self.TN += ((1 - pred) * (1 - target)).sum().item()
            self.FP += (pred * (1 - target)).sum().item()
            self.FN += ((1 - pred) * target).sum().item()
            # TP = (pred * target).sum()
            # TN = ((1 - pred) * (1 - target)).sum()
            # FP = (pred * (1 - target)).sum()
            # FN = ((1 - pred) * target).sum()
            # F1 = 2 * TP / (2 * TP + FP + FN + 1e-4) * (TN < num)
            # precision = self.TP / (self.TP + self.FP + 1e-4)
            # self.correct += F1.sum().item()
            # self.correct += pred.eq(target.view_as(pred)).sum().item()
        else:
            target = target.flatten()
            pred = pred.flatten()
            self.correct += pred.eq(target.view_as(pred)).sum().item()
        self.total += target.size(0)

    @property
    def acc(self):
        if self.correct == 0:
            precision = (self.TP) / (self.FP + self.TP + 1e-4)
            recall = (self.TP) / (self.FN + self.TP + 1e-4)
            return 100. * 2 * precision * recall / (precision + recall + 1e-4)
            # return precision * 100.
        else:
            return 100. * self.correct / self.total
