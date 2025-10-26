import os
import numpy as np
import torch


class EarlyStopping:
    """Early stopping mechanism to stop training when the validation loss no longer improves"""

    def __init__(self, patience=10, delta=0, verbose=True):
        """
        :param patience: Number of epochs to wait for improvement
        :param delta: Minimum change considered as an improvement
        :param verbose: Whether to print information
        """
        self.patience = patience
        self.delta = delta
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf

        self.best_model = None
        self.best_optimizer = None
        self.best_scheduler = None
        self.best_epoch = -1

    def __call__(self, val_loss, model, optimizer, scheduler, epoch):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, optimizer, scheduler, epoch)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter}/{self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, optimizer, scheduler, epoch)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, optimizer, scheduler, epoch):
        """Save the model checkpoint"""
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model...')

        self.val_loss_min = val_loss
        self.best_model = model.state_dict().copy()
        self.best_optimizer = optimizer.state_dict().copy()
        self.best_scheduler = scheduler.state_dict().copy()
        self.best_epoch = epoch

    def load_best_model(self, model):
        """Load the best model"""
        model.load_state_dict(self.best_model)
        return model

    def get_best_optimizer_state(self):
        """Get the best optimizer state for the model"""
        return self.best_optimizer

    def get_best_scheduler_state(self):
        """Get the best scheduler state for the model"""
        return self.best_scheduler
