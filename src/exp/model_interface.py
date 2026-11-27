import numpy as np
import random
from pytorch_lightning.loggers import TensorBoardLogger
from torchmetrics import ClasswiseWrapper, MetricCollection, CalibrationError
from torchmetrics.classification import MulticlassAccuracy, MulticlassRecall, MulticlassPrecision, MulticlassF1Score, \
    MulticlassAUROC, MulticlassAveragePrecision
from torchmetrics.classification import *
from torchmetrics import Metric

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchmetrics

import pytorch_lightning as pl


class UniClassification(pl.LightningModule):
    """
    PyTorch Lightning module for unified binary classification.
    Handles training, validation, testing, and prediction steps, logging metrics and losses.
    Supports learning rate warm-up, custom optimizer configuration, and metric tracking.
    """

    def __init__(self,
                 model: torch.nn.Module,
                 config: dict,
                 exp_params: dict,
                 tb_logger: TensorBoardLogger,
                 **kargs):
        """
        Initialize UniClassification module.
        Args:
            model: Neural network model.
            config: Experiment configuration dictionary.
            exp_params: Experiment parameters dictionary.
            tb_logger: TensorBoard logger instance.
            **kargs: Additional keyword arguments.
        """
        super(UniClassification, self).__init__()
        self.save_hyperparameters()
        self.automatic_optimization = True
        self.model = model  # Neural network model
        self.curr_device = None  # Device for current batch
        self.exp_params = exp_params  # Experiment parameters
        torch.autograd.set_detect_anomaly(True)
        self.config = config  # Experiment config
        self.log_path = config["save_dir"]  # Directory for logs
        self.loss_function = nn.CrossEntropyLoss()  # Loss function
        self.num_classes = self.config['model_params']['n_classes']  # Number of classes
        self.loss_function = nn.CrossEntropyLoss()  # Loss function
        self.tb_logger = tb_logger
        self.log_dir = self.tb_logger.log_dir.replace(self.tb_logger.sub_dir, "")
        self.m1 = self.config["m1"]

        #self.early_stopping_monitor_auroc = MulticlassAUROC(num_classes=self.num_classes, average='macro')
        self.early_stopping_monitor_auroc = BinaryAUROC()#num_classes=self.num_classes, average='macro')
        #self.early_stopping_monitor_auprc = MulticlassAveragePrecision(num_classes=self.num_classes, average='macro')
        self.early_stopping_monitor_auprc = BinaryAveragePrecision()#num_classes=self.num_classes, average='macro')
        metrics = MetricCollection(
            {"Top-1": BinaryAccuracy(),#num_classes=self.num_classes),
             "F1Score": BinaryF1Score(),#num_classes=self.num_classes),
             "Precision": BinaryPrecision(),#num_classes=self.num_classes),
             "Recall": BinaryRecall(), #num_classes=self.num_classes),
             "AUROC": BinaryAUROC(), #num_classes=self.num_classes),
             "AUPRC": BinaryAveragePrecision()},#num_classes=self.num_classes),
             #"accuracy": ClasswiseWrapper(BinaryAccuracy(), #num_classes=self.num_classes, top_k=1, average=None),
             #                             labels=None)},
            prefix=f'{self.m1}/'
        )


        self.validation_step_outputs = []
        self.test_step_outputs = []

        self.val_metrics = metrics.clone(prefix = 'val_')
        self.test_metrics = metrics.clone(prefix = 'test_')


    @property
    def global_relative_step(self):
        return int(self.global_step / self.trainer.estimated_stepping_batches * 100000)

    #---->remove v_num
    def get_progress_bar_dict(self):
        # don't show the version number
        items = super().get_progress_bar_dict()
        items.pop("v_num", None)
        return items

    def on_train_batch_start(self, batch, batch_idx):
        # adjust learning rate for warm up
        opt = self.optimizers()
        warm_up_epoch = self.exp_params["warm_up_epoch"]
        warm_up_step = self.trainer.estimated_stepping_batches // self.trainer.max_epochs * warm_up_epoch

        if self.global_step < warm_up_step:

            # linear learning rate warm up
            lr_scale = (self.global_step + 1) / warm_up_step
            for i in range(len(opt.param_groups)):
                opt.param_groups[i]['lr'] = lr_scale * self.initial_lr[i]

    #def on_validation_start(self) -> None:
    #    self.log(f"Val/AveragePrecision", 0., sync_dist=True, on_epoch=True, prog_bar=False, logger=True)

    def training_step(self, batch, batch_idx):
        #---->inference
        x, labels = batch
        m1_feature = self.model.feature_extraction(x)
        m1_logits = self.model(m1_feature)
        m1_loss = self.loss_function(m1_logits, labels)
        self.tb_logger.experiment.add_scalar(f"Train/{self.m1}_loss", m1_loss, self.global_relative_step)
        self.log("Train/loss", m1_loss)
        return {'loss':m1_loss, 'pred_labels':m1_logits.cpu().detach().numpy()[:,1],
                'actual_labels':labels.cpu().detach().numpy()}



    def validation_step(self, batch, batch_idx):
        m1_input, labels = batch
        self.curr_device = labels.device
        m1_feature = self.model.feature_extraction(m1_input)
        m1_logits = self.model(m1_feature)
        m1_loss = self.loss_function(m1_logits, labels)
        self.log("Val/loss", m1_loss,  on_step=False,
                        on_epoch=True,logger=True)
        prob_m1 = torch.softmax(m1_logits, dim=-1)[:,1]
        #print(prob_m1.shape)
        self.early_stopping_monitor_auroc.update(prob_m1, labels)
        self.early_stopping_monitor_auprc.update(prob_m1, labels)
        self.val_metrics.update(prob_m1, labels)

        self.validation_step_outputs.append(m1_loss)
        return {'loss':m1_loss, 'pred_labels':m1_logits.cpu().detach().numpy()[:,1],
                'actual_labels':labels.cpu().detach().numpy()}


    def on_validation_epoch_end(self):
        m1_loss = 0.
        i = 0
        for _, each_m1_loss in enumerate(self.validation_step_outputs):
            m1_loss += float(each_m1_loss)
            i+=1
            
        m1_loss /= i
        self.tb_logger.experiment.add_scalar(f"Val/{self.m1}_loss", m1_loss, self.global_relative_step)
        self.log("Val/end_epoch_loss", m1_loss, sync_dist=True, on_epoch=True, prog_bar=True, logger=True)
        self.log_dict(self.val_metrics.compute(), sync_dist=True, logger=True)
        self.val_metrics.reset()
        self.validation_step_outputs.clear()
        self.log(f"Val/AUPRC", self.early_stopping_monitor_auprc.compute(), sync_dist=True, on_epoch=True,
                 prog_bar=False, logger=True)
        self.log(f"Val/AUROC", self.early_stopping_monitor_auroc.compute(), sync_dist=True, on_epoch=True,
                 prog_bar=False, logger=True)
        print(f"Val loss: {m1_loss}")
        self.early_stopping_monitor_auprc.reset()
        self.early_stopping_monitor_auroc.reset()

    def on_test_start(self) -> None:
        self.test_metrics.reset()


    def test_step(self, batch, batch_idx):
        m1_input, labels = batch
        self.curr_device = labels.device
        m1_feature = self.model.feature_extraction(m1_input)
        m1_logits = self.model(m1_feature)
        m1_prob = torch.softmax(m1_logits, dim=-1)
        self.test_metrics.update(m1_prob[:,1], labels)
        m1_loss = self.loss_function(m1_logits, labels)
        prev = (labels==1).sum()
        tot = len(labels)
        self.test_step_outputs.append([m1_loss,prev, tot])


    def on_test_epoch_end(self):
        m1_loss = 0.
        i = 0
        prev = 0
        tot = 0
        for i, (each_m1_loss, prevb, totb) in enumerate(self.test_step_outputs):
            m1_loss += float(each_m1_loss)
            prev += prevb
            tot +=totb
        if i !=0:
            m1_loss /= i
        # self.tb_logger.experiment.add_scalar(f"Test/{self.m1}_loss", m1_loss, self.global_relative_step)
        self.log("Test_loss", m1_loss, sync_dist=True, on_epoch=True, prog_bar=True, logger=True)
        self.log("Number of case", prev, sync_dist=True, on_epoch=True, prog_bar=True, logger=True)
        self.log("Prevalence", prev/tot, sync_dist=True, on_epoch=True, prog_bar=True, logger=True)

        self.log_dict(self.test_metrics.compute(), sync_dist=True, logger=True)
        self.test_metrics.reset()
        self.test_step_outputs.clear()
        
    def predict_step(self, batch, batch_idx):
        m1_input, labels, sample_id = batch
        self.curr_device = labels.device
        m1_feature = self.model.feature_extraction(m1_input)
        m1_logits = self.model(m1_feature)
        m1_prob = torch.softmax(m1_logits, dim=-1)
        self.test_metrics.update(m1_prob[:,1], labels)
        m1_loss = self.loss_function(m1_logits, labels)
        prev = (labels==1).sum()
        tot = len(labels)
        self.test_step_outputs.append([m1_loss,prev, tot])
        return m1_feature, None, labels, sample_id

    def configure_optimizers(self):

        for p in self.model.parameters():
            p.requires_grad = True

        optimizer_dict = {
            "adamw": torch.optim.AdamW,
            "sgd": torch.optim.SGD,
            "adam": torch.optim.Adam,
        }

        optimizer = optimizer_dict[self.exp_params["optimizer"]]([
                {"params": [p for p in self.model.m1_classifier.parameters() if p.requires_grad], 
                 **self.exp_params["classifier"]},
                {"params": [p for p in self.model.m1_model.parameters() if p.requires_grad],
                 **self.exp_params["m1_model"]},
            ])

        self.initial_lr = [p_g['lr'] for p_g in optimizer.param_groups]
        lr_schedule = torch.optim.lr_scheduler.MultiStepLR(optimizer=optimizer,
                                                           milestones=self.exp_params["milestones"], gamma=0.1)

        return [optimizer], [lr_schedule]

