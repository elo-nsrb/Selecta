
import pytorch_lightning as pl
import numpy as np

class BatchAccumulatedMetricsCallback(pl.callbacks.Callback):
    """
    from https://github.com/tanmay17061/pytorch-potpourri/blob/master/src/potpourri/
    """
    def __init__(self, metric_to_function_dict):
        self.metric_to_function_dict = metric_to_function_dict

    def on_train_epoch_start(self, trainer, pl_module):
        self.train_actual_labels_npy = np.empty(shape=(0,), dtype=int)
        self.train_pred_labels_npy = np.empty(shape=(0,), dtype=int)

    def on_train_epoch_end(self, trainer, pl_module):
        for m,fn_args in self.metric_to_function_dict.items():
            fn,args = fn_args
            pl_module.log("train_" + m, fn(self.train_actual_labels_npy,self.train_pred_labels_npy,**args))

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        self.train_actual_labels_npy = np.concatenate((self.train_actual_labels_npy,outputs["actual_labels"],))
        self.train_pred_labels_npy = np.concatenate((self.train_pred_labels_npy,outputs["pred_labels"],))

    def on_validation_start(self, trainer, pl_module):
        self.val_actual_labels_npy = np.empty(shape=(0,), dtype=int)
        self.val_pred_labels_npy = np.empty(shape=(0,), dtype=int)

    def on_validation_epoch_end(self, trainer, pl_module):
        for m,fn_args in self.metric_to_function_dict.items():
            fn,args = fn_args
            pl_module.log("val_" + m, fn(self.val_actual_labels_npy,self.val_pred_labels_npy,**args))
            self.log("val_" + m, fn(self.val_actual_labels_npy,self.val_pred_labels_npy,**args))

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        self.val_actual_labels_npy = np.concatenate((self.val_actual_labels_npy,outputs["actual_labels"],))
        self.val_pred_labels_npy = np.concatenate((self.val_pred_labels_npy,outputs["pred_labels"],))
