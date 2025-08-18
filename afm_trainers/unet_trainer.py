import numpy as np
import cv2
import torch
import pytorch_lightning as pl
from torchvision.utils import make_grid

from upsrt.model.model import UpSRT
from dino.model.model import DINOv2KeyExtractor

from accelerate import Accelerator

from upsrt.model.small_cnn import SmallCNN

from upsrt.model.unet import Encoder, Decoder
from einops import rearrange
import wandb

class UNetTrainer(pl.LightningModule):
	def __init__(self, cfg, optimizer=None, loss_fn=None, Scheduler=None):
		super(UNetTrainer, self).__init__()
		self.cfg = cfg
		self.encoder = Encoder(cfg)
		self.decoder = Decoder(cfg)
		self.optimizer = optimizer
		self.scheduler = Scheduler
		self.loss_fn = torch.nn.MSELoss() #loss_fn
		
		# if cfg.data.use_depth:
		# 	self.depth_loss_fn = torch.nn.MSELoss()
		# 	if cfg.data.use_raw_depth:
		# 		self.depth_loss_fn = torch.nn.L1Loss()
		# self.loss_fn = torch.nn.L1Loss()
		
		self.save_hyperparameters()
	
	def forward(self, inp_img):
		self.embd_list = self.encoder(inp_img)
		pred = self.decoder(self.embd_list)
		
		return pred, inp_img
	
	def training_step(self, batch, batch_idx):  
		# batch: (batch_size, 6, 3, 256, 256)
		if self.cfg.data.use_raw_depth:
			batch = rearrange(batch, 'b n c h w -> (b n) c h w') # (batch_size*6, 3, 256, 256)
		preds, gts = self.forward(batch)

		loss = self.loss_fn(preds, gts)
		losses = {'train/loss': loss}
		self.log_dict(losses, prog_bar=True)
		
		if batch_idx % 100 == 0:
			num_imgs_to_show = 10
			pred = preds.detach().cpu()[:num_imgs_to_show]
			gt = gts.detach().cpu()[:num_imgs_to_show]
			grid_images = torch.cat([gt, pred], dim=0) # shape (2*batch_size, 3, 256, 256)
			captions = ["GT"] * num_imgs_to_show + ["Pred"] * num_imgs_to_show
			self.logger.experiment.log(
				{"train/samples": [wandb.Image(img, caption=caption) for (img, caption) in zip(grid_images, captions)]})
		return loss

	def validation_step(self, batch, batch_idx):
		if self.cfg.data.use_raw_depth:
			batch = batch.view(-1, 3, 256, 256) # (batch_size*6, 3, 256, 256)
		preds, gts = self.forward(batch)
		loss = self.loss_fn(preds, gts)
		losses = {'val/loss': loss}
		self.log_dict(losses, prog_bar=True)
		
		if batch_idx % 100 == 0:
			num_imgs_to_show = 10
			pred = preds.detach().cpu()[:num_imgs_to_show]
			gt = gts.detach().cpu()[:num_imgs_to_show]
			grid_images = torch.cat([gt, pred], dim=0) # shape (2*batch_size, 3, 256, 256)
			captions = ["GT"] * num_imgs_to_show + ["Pred"] * num_imgs_to_show
			self.logger.experiment.log(
				{"val/samples": [wandb.Image(img, caption=caption) for (img, caption) in zip(grid_images, captions)]})
	
	def configure_optimizers(self):                         
		lr = self.cfg.unet.training.lr
		weight_decay = self.cfg.unet.training.weight_decay #self.cfg.TRAIN.L2_PENALTY
		model_params = list(self.encoder.parameters()) + list(self.decoder.parameters())
		opt = torch.optim.Adam((model_params), lr, weight_decay=weight_decay)
			  
		return opt