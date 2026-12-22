import os
import sys
import shutil
import cv2
import json
import torch
from torchvision.ops import nms
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix
from tifffile import imread,imwrite
from skimage import exposure
from EZannot.detectron2 import model_zoo
from EZannot.detectron2.checkpoint import DetectionCheckpointer
from EZannot.detectron2.config import get_cfg
from EZannot.detectron2.data import DatasetMapper,MetadataCatalog,DatasetCatalog,build_detection_test_loader,build_detection_train_loader,transforms as T
from EZannot.detectron2.data.datasets import register_coco_instances
from EZannot.detectron2.engine import DefaultTrainer,DefaultPredictor
from EZannot.detectron2.engine.train_loop import HookBase
from EZannot.detectron2.utils.visualizer import Visualizer
from EZannot.detectron2.evaluation import COCOEvaluator,inference_on_dataset
from EZannot.detectron2.modeling import build_model
from .tools import compute_device,ensure_ssl_certificates,mask_to_polygon


class TrainingCancelledError(Exception):
	"""Raised when the user cancels a running Annotator training job."""
	pass


class _ProgressHook(HookBase):
	"""Detectron2 hook reporting iteration/loss progress and checking cancellation."""

	def __init__(self, max_iter, progress_callback=None, stop_event=None):
		super().__init__()
		self.max_iter = int(max_iter)
		self.progress_callback = progress_callback
		self.stop_event = stop_event
		self.last_loss = None

	def after_step(self):
		if self.stop_event is not None and self.stop_event.is_set():
			raise TrainingCancelledError('Training cancelled by user.')
		step = int(self.trainer.iter) + 1
		loss = None
		try:
			latest = self.trainer.storage.latest()
			if 'total_loss' in latest:
				val = latest['total_loss']
				loss = float(val[0] if isinstance(val, (tuple, list)) else val)
				self.last_loss = loss
		except Exception:
			pass
		if self.progress_callback is not None:
			self.progress_callback(step, self.max_iter, loss)


def export_as_labgym_detector(annotator_dir, output_dir):
	"""Export a trained EZannot Annotator into LabGym's Detector folder format.

	Translates model_parameters.txt keys:
	  object_names   -> animal_names
	  object_mapping -> animal_mapping
	and copies model_final.pth + config.yaml.
	"""
	model_file = os.path.join(annotator_dir, 'model_final.pth')
	cfg_file = os.path.join(annotator_dir, 'config.yaml')
	params_file = os.path.join(annotator_dir, 'model_parameters.txt')
	for req in (model_file, cfg_file, params_file):
		if not os.path.isfile(req):
			raise FileNotFoundError(f'Missing required Annotator file: {req}')

	with open(params_file, 'r') as f:
		raw_params = json.loads(f.read())

	animal_names = list(raw_params.get('object_names') or raw_params.get('animal_names') or [])
	raw_mapping = raw_params.get('object_mapping') or raw_params.get('animal_mapping') or {}
	animal_mapping = {str(k): str(v) for k, v in raw_mapping.items()}
	labgym_params = {
		'animal_names': animal_names,
		'animal_mapping': animal_mapping,
		'inferencing_framesize': int(raw_params.get('inferencing_framesize', 640)),
	}

	os.makedirs(output_dir, exist_ok=True)
	shutil.copy2(model_file, os.path.join(output_dir, 'model_final.pth'))
	shutil.copy2(cfg_file, os.path.join(output_dir, 'config.yaml'))
	out_params = os.path.join(output_dir, 'model_parameters.txt')
	with open(out_params, 'w') as f:
		f.write(json.dumps(labgym_params))

	return {
		'output_dir': output_dir,
		'animal_names': animal_names,
		'inferencing_framesize': labgym_params['inferencing_framesize'],
	}



def build_in_memory_augmentations(inference_size, aug_methods=None):
	"""Build fast on-the-fly Detectron2 augmentations matching EZannot's preset names."""
	augs = [T.ResizeShortestEdge([int(inference_size), int(inference_size)], int(inference_size))]
	methods = set(aug_methods or [])
	if 'horizontal flipping' in methods:
		augs.append(T.RandomFlip(prob=0.5, horizontal=True, vertical=False))
	if 'vertical flipping' in methods:
		augs.append(T.RandomFlip(prob=0.5, horizontal=False, vertical=True))
	has_bright = 'random brightening' in methods
	has_dim = 'random dimming' in methods
	if has_bright and has_dim:
		augs.append(T.RandomApply(T.RandomBrightness(0.82, 1.18), prob=0.5))
		augs.append(T.RandomApply(T.RandomContrast(0.85, 1.15), prob=0.5))
	elif has_bright:
		augs.append(T.RandomApply(T.RandomBrightness(1.0, 1.18), prob=0.5))
	elif has_dim:
		augs.append(T.RandomApply(T.RandomBrightness(0.82, 1.0), prob=0.5))
	if 'random rotation' in methods:
		augs.append(T.RandomApply(T.RandomRotation(angle=[-20, 20], expand=False), prob=0.4))
	return augs


class Annotator():

	def __init__(self):

		self.device=compute_device(prefer_mps=False) # cuda or cpu (avoid Detectron2 MPS op issues)
		self.object_mapping=None # the object categories and names in an Annotator
		self.inferencing_framesize=None
		self.black_background=None
		self.current_annotator=None # the current Annotator used for inference
		self._resize_aug=None


	def train(self,path_to_annotation,path_to_trainingimages,path_to_annotator,iteration_num,inference_size,num_rois,black_background=0,progress_callback=None,stop_event=None,aug_methods=None,init_weights=None,base_lr=None):

		# path_to_annotation: the path to the .json file that stores the annotations in coco format
		# path_to_trainingimages: the folder that stores all the training images
		# iteration_num: the number of training iterations
		# inference_size: the annotator inferencing frame size
		# num_rois: the batch size of ROI heads per image
		# black_background: whether the background of images to analyze is black/darker

		if str('EZannot_annotator_train') in DatasetCatalog.list():
			DatasetCatalog.remove('EZannot_annotator_train')
			MetadataCatalog.remove('EZannot_annotator_train')

		ensure_ssl_certificates()
		register_coco_instances('EZannot_annotator_train',{},path_to_annotation,path_to_trainingimages)

		datasetcat=DatasetCatalog.get('EZannot_annotator_train')
		metadatacat=MetadataCatalog.get('EZannot_annotator_train')

		classnames=metadatacat.thing_classes

		model_parameters_dict={}
		model_parameters_dict['object_names']=[]

		annotation_data=json.load(open(path_to_annotation))

		for i in annotation_data['categories']:
			if i['id']>0:
				model_parameters_dict['object_names'].append(i['name'])

		print('Object names in annotation file: '+str(model_parameters_dict['object_names']))

		cfg=get_cfg()
		cfg.merge_from_file(model_zoo.get_config_file('COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml'))
		cfg.OUTPUT_DIR=path_to_annotator
		cfg.DATASETS.TRAIN=('EZannot_annotator_train',)
		cfg.DATASETS.TEST=()
		cfg.DATALOADER.NUM_WORKERS=0 if (self.device=='cpu' or sys.platform in ('darwin','win32')) else 2
		use_warm=bool(init_weights and os.path.isfile(init_weights))
		cfg.MODEL.WEIGHTS=init_weights if use_warm else model_zoo.get_checkpoint_url('COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml')
		cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE=num_rois
		cfg.MODEL.ROI_HEADS.NUM_CLASSES=int(len(classnames))
		cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST=0.5
		cfg.MODEL.DEVICE=self.device
		cfg.SOLVER.IMS_PER_BATCH=2 if self.device=='cpu' else 4
		cfg.SOLVER.MAX_ITER=int(iteration_num)
		if base_lr is not None:
			cfg.SOLVER.BASE_LR=float(base_lr)
		else:
			cfg.SOLVER.BASE_LR=0.0005 if use_warm else 0.001
		cfg.SOLVER.WARMUP_ITERS=int(iteration_num*0.1)
		cfg.SOLVER.STEPS=(int(iteration_num*0.4),int(iteration_num*0.8))
		cfg.SOLVER.GAMMA=0.5
		cfg.SOLVER.CHECKPOINT_PERIOD=100000000000000000
		cfg.INPUT.MIN_SIZE_TEST=int(inference_size)
		cfg.INPUT.MAX_SIZE_TEST=int(inference_size)
		cfg.INPUT.MIN_SIZE_TRAIN=(int(inference_size),)
		cfg.INPUT.MAX_SIZE_TRAIN=int(inference_size)
		os.makedirs(cfg.OUTPUT_DIR,exist_ok=True)

		if aug_methods:
			in_mem_augs=build_in_memory_augmentations(inference_size,aug_methods)
			class _EZannotTrainer(DefaultTrainer):
				@classmethod
				def build_train_loader(cls,trainer_cfg):
					mapper=DatasetMapper(trainer_cfg,is_train=True,augmentations=in_mem_augs)
					return build_detection_train_loader(trainer_cfg,mapper=mapper)
			trainer=_EZannotTrainer(cfg)
		else:
			trainer=DefaultTrainer(cfg)
		progress_hook=_ProgressHook(int(iteration_num),progress_callback=progress_callback,stop_event=stop_event)
		if progress_callback is not None or stop_event is not None:
			trainer.register_hooks([progress_hook])
		if progress_callback is not None:
			progress_callback(0,int(iteration_num),None)
		trainer.resume_or_load(False)
		trainer.train()

		model_parameters=os.path.join(cfg.OUTPUT_DIR,'model_parameters.txt')
		
		model_parameters_dict['object_mapping']={}
		model_parameters_dict['inferencing_framesize']=int(inference_size)
		model_parameters_dict['black_background']=int(black_background)

		for i in range(len(classnames)):
			model_parameters_dict['object_mapping'][i]=classnames[i]

		with open(model_parameters,'w') as f:
			f.write(json.dumps(model_parameters_dict))

		predictor=DefaultPredictor(cfg)
		model=predictor.model

		DetectionCheckpointer(model).resume_or_load(os.path.join(cfg.OUTPUT_DIR,'model_final.pth'))
		model.eval()

		config=os.path.join(cfg.OUTPUT_DIR,'config.yaml')

		with open(config,'w') as f:
			f.write(cfg.dump())

		print('Annotator training completed!')
		return {'output_dir':cfg.OUTPUT_DIR,'final_loss':progress_hook.last_loss,'iterations':int(iteration_num),'device':self.device}


	def test(self,path_to_annotation,path_to_testingimages,path_to_annotator,output_path):

		# path_to_annotation: the path to the .json file that stores the annotations in coco format
		# path_to_testingimages: the folder that stores all the ground-truth testing images
		# output_path: the folder that stores the testing images with annotations

		if str('EZannot_annotator_test') in DatasetCatalog.list():
			DatasetCatalog.remove('EZannot_annotator_test')
			MetadataCatalog.remove('EZannot_annotator_test')

		register_coco_instances('EZannot_annotator_test',{},path_to_annotation,path_to_testingimages)

		datasetcat=DatasetCatalog.get('EZannot_annotator_test')
		metadatacat=MetadataCatalog.get('EZannot_annotator_test')

		objectmapping=os.path.join(path_to_annotator,'model_parameters.txt')

		with open(objectmapping) as f:
			model_parameters=f.read()

		object_names=json.loads(model_parameters)['object_names']
		dt_infersize=int(json.loads(model_parameters)['inferencing_framesize'])
		bg=int(json.loads(model_parameters)['black_background'])

		print('The total categories of objects in this Annotator: '+str(object_names))
		print('The inferencing framesize of this Annotator: '+str(dt_infersize))
		if bg==0:
			print('The images that can be analyzed by this Annotator have black/darker background')
		else:
			print('The images that can be analyzed by this Annotator have white/lighter background')

		cfg=get_cfg()
		cfg.set_new_allowed(True)
		cfg.merge_from_file(os.path.join(path_to_annotator,'config.yaml'))
		cfg.MODEL.WEIGHTS=os.path.join(path_to_annotator,'model_final.pth')
		cfg.MODEL.DEVICE=self.device

		predictor=DefaultPredictor(cfg)

		for d in datasetcat:
			im=cv2.imread(d['file_name'])
			outputs=predictor(im)
			v=Visualizer(im[:,:,::-1],MetadataCatalog.get('EZannot_annotator_test'),scale=1.2)
			out=v.draw_instance_predictions(outputs['instances'].to('cpu'))
			cv2.imwrite(os.path.join(output_path,os.path.basename(d['file_name'])),out.get_image()[:,:,::-1])

		evaluator=COCOEvaluator('EZannot_annotator_test',cfg,False,output_dir=output_path)
		val_loader=build_detection_test_loader(cfg,'EZannot_annotator_test')

		inference_on_dataset(predictor.model,val_loader,evaluator)

		mAP=evaluator._results['bbox']['AP']

		print('The mean average precision (mAP) of the Annotator is: '+str(mAP*100)+'%.')
		print('Annotator testing completed!')


	def load(self,path_to_annotator,object_kinds):

		# object_kinds: the catgories of objects / objects to be analyzed

		config=os.path.join(path_to_annotator,'config.yaml')
		annotator_model=os.path.join(path_to_annotator,'model_final.pth')
		objectmapping=os.path.join(path_to_annotator,'model_parameters.txt')
		with open(objectmapping) as f:
			model_parameters=f.read()
		self.object_mapping=json.loads(model_parameters)['object_mapping']
		object_names=json.loads(model_parameters)['object_names']
		self.inferencing_framesize=int(json.loads(model_parameters)['inferencing_framesize'])
		bg=int(json.loads(model_parameters)['black_background'])

		print('The total categories of objects in this Annotator: '+str(object_names))
		print('The objects of interest in this Annotator: '+str(object_kinds))
		print('The inferencing framesize of this Annotator: '+str(self.inferencing_framesize))
		if bg==0:
			self.black_background=True
			print('The images that can be analyzed by this Annotator have black/darker background')
		else:
			self.black_background=False
			print('The images that can be analyzed by this Annotator have white/lighter background')

		cfg=get_cfg()
		cfg.set_new_allowed(True)
		cfg.merge_from_file(config)
		cfg.MODEL.DEVICE=self.device
		self.current_annotator=build_model(cfg)
		DetectionCheckpointer(self.current_annotator).load(annotator_model)
		self.current_annotator.eval()
		self._resize_aug=T.ResizeShortestEdge(
			[self.inferencing_framesize,self.inferencing_framesize],
			self.inferencing_framesize,
		)


	def inference(self,inputs):

		# inputs: images that the current Annotator runs on

		with torch.no_grad():
			outputs=self.current_annotator(inputs)

		return outputs


	def predict_image_with_scores(
		self,
		image_bgr,
		object_kinds=None,
		detection_threshold=None,
		filters=None,
		sliding=False,
		overlap=0.2,
		epsilon_ratio=0.005,
		max_counts=None,
	):
		"""Run instance segmentation on one BGR image and retain per-polygon confidence scores.

		Resizes full frames to inferencing_framesize matching DefaultPredictor so Detectron2 runs
		at the exact scale it was trained on (and scales output masks back to native resolution).
		"""
		filters=filters or {}
		allowed=set(object_kinds) if object_kinds else set(self.object_mapping.values())
		thresholds=detection_threshold or {}
		max_counts=max_counts or {}
		results=[]

		if sliding and self.inferencing_framesize:
			h,w=image_bgr.shape[:2]
			win=self.inferencing_framesize
			step=max(1,int(win*(1-overlap)))
			coords=[]
			for y in range(0,max(1,h-win+1),step):
				for x in range(0,max(1,w-win+1),step):
					coords.append((x,y))
			for (x,y) in coords:
				crop=image_bgr[y:y+win,x:x+win]
				output=self.inference([{'image':torch.as_tensor(crop.astype('float32').transpose(2,0,1))}])
				instances=output[0]['instances'].to('cpu')
				masks=instances.pred_masks.numpy().astype(np.uint8)
				boxes=instances.pred_boxes.tensor.numpy()
				classes=[self.object_mapping[str(c)] for c in instances.pred_classes.numpy()]
				scores=instances.scores.numpy()
				for i in range(len(masks)):
					full_mask=np.zeros(image_bgr.shape[:2],dtype=np.uint8)
					hm,wm=masks[i].shape
					full_mask[y:y+hm,x:x+wm]=np.maximum(full_mask[y:y+hm,x:x+wm],masks[i])
					results.append({'mask':full_mask,'score':float(scores[i]),'class':classes[i],'box':boxes[i]+np.array([x,y,x,y])})
		else:
			orig_h,orig_w=image_bgr.shape[:2]
			if self._resize_aug is not None and max(orig_h,orig_w)!=self.inferencing_framesize:
				inp_img=self._resize_aug.get_transform(image_bgr).apply_image(image_bgr)
			else:
				inp_img=image_bgr
			output=self.inference([{
				'image':torch.as_tensor(inp_img.astype('float32').transpose(2,0,1)),
				'height':orig_h,
				'width':orig_w,
			}])
			instances=output[0]['instances'].to('cpu')
			masks=instances.pred_masks.numpy().astype(np.uint8)
			boxes=instances.pred_boxes.tensor.numpy()
			classes=[self.object_mapping[str(c)] for c in instances.pred_classes.numpy()]
			scores=instances.scores.numpy()
			for i in range(len(masks)):
				results.append({'mask':masks[i],'score':float(scores[i]),'class':classes[i],'box':boxes[i]})

		if not results:
			return []

		temp_boxes=np.array([r['box'] for r in results])
		temp_scores=np.array([r['score'] for r in results])
		temp_classes=np.array([r['class'] for r in results])
		kept=[]
		for cs in np.unique(temp_classes):
			if cs not in allowed:
				continue
			cs_inds=np.where(temp_classes==cs)[0]
			keep=nms(torch.tensor(temp_boxes[cs_inds],dtype=torch.float32),torch.tensor(temp_scores[cs_inds],dtype=torch.float32),iou_threshold=0.45)
			for k in keep:
				kept.append(results[cs_inds[int(k)]])

		predictions=[]
		for cname in allowed:
			cls_items=[r for r in kept if r['class']==cname]
			if not cls_items:
				continue
			obj_masks=[r['mask'] for r in cls_items]
			obj_scores=[r['score'] for r in cls_items]
			if len(obj_masks)>1:
				mask_area=np.maximum(1,np.sum(np.asarray(obj_masks),axis=(1,2)))
				flat=csr_matrix(np.asarray(obj_masks,dtype=np.uint8).reshape(len(obj_masks),-1))
				inter=np.asarray((flat @ flat.T).todense())
				excl=np.zeros(len(obj_masks),dtype=bool)
				excl[np.where((inter/mask_area[:,None]>0.65) & (mask_area[:,None]<mask_area[None,:]))[0]]=True
				obj_masks=[m for m,ex in zip(obj_masks,excl) if not ex]
				obj_scores=[s for s,ex in zip(obj_scores,excl) if not ex]

			min_score=float(thresholds.get(cname,0.0)) if isinstance(thresholds,dict) else float(thresholds)
			cls_preds=[]
			for mask,score in zip(obj_masks,obj_scores):
				if score<min_score:
					continue
				closed=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
				area=float(np.sum(closed))
				if area<=0:
					continue
				poly=mask_to_polygon(closed,epsilon_ratio=epsilon_ratio)
				if len(poly)<3:
					continue
				if 'area' in filters and (area<filters['area'][0] or area>filters['area'][1]):
					continue
				cls_preds.append({'polygon':poly,'class_name':cname,'score':float(score)})

			cls_preds.sort(key=lambda r: r['score'],reverse=True)
			cap=max_counts.get(cname)
			if cap is not None:
				cls_preds=cls_preds[:max(0,int(cap))]
			predictions.extend(cls_preds)

		predictions.sort(key=lambda r: r['score'],reverse=True)
		return predictions



class AutoAnnotation():

	def __init__(self,image_paths,path_to_annotator,object_kinds,detection_threshold=None,filters={}):

		self.image_paths=image_paths
		self.annotation_path=os.path.dirname(self.image_paths[0])
		self.annotator=Annotator()
		self.annotator.load(path_to_annotator,object_kinds)
		self.object_kinds=object_kinds
		self.object_mapping=self.annotator.object_mapping
		self.inferencing_framesize=self.annotator.inferencing_framesize
		self.detection_threshold=detection_threshold
		if self.detection_threshold is None:
			self.detection_threshold={}
			for object_name in self.object_kinds:
				self.detection_threshold[object_name]=0
		self.filters=filters
		self.information={}


	def sliding_window(self,image,inferencing_framesize,overlap=0.2):

		h,w=image.shape[:2]
		win_w,win_h=inferencing_framesize,inferencing_framesize

		step_w=int(win_w*(1-overlap))
		step_h=int(win_h*(1-overlap))

		for y in range(0,h-win_h+1,step_h):
			for x in range(0,w-win_w+1,step_w):
				crop=image[y:y+win_h,x:x+win_w]
				yield (x,y,crop)

		if (h-win_h)%step_h!=0:
			for x in range(0,w-win_w+1,step_w):
				yield (x,h-win_h,image[h-win_h:h,x:x+win_w])
		if (w-win_w)%step_w!=0:
			for y in range(0,h-win_h+1,step_h):
				yield (w-win_w,y,image[y:y+win_h,w-win_w:w])
		if (h-win_h)%step_h!=0 and (w-win_w)%step_w!=0:
			yield (w-win_w,h-win_h,image[h-win_h:h,w-win_w:w])


	def annotate_images(self,sliding=False,overlap=0.2):

		coco_format={
		'info':{'year':'','version':'1','description':'EZannot annotations','contributor':'','url':'https://github.com/yujiahu415/EZannot','date_created':''},
		'licenses':[],
		'categories':[],
		'images':[],
		'annotations':[]}

		for i,object_name in enumerate(self.object_kinds):
			coco_format['categories'].append({
				'id':i+1,
				'name':object_name,
				'supercategory':'none'})

		annotation_id=0

		for image_id,image_path in enumerate(self.image_paths):

			image_name=os.path.basename(image_path)
			self.information[image_name]={'segmentations':[],'class_names':[]}

			if os.path.splitext(image_name)[1] in ['.jpg','.JPG','.png','.PNG']:
				image=cv2.imread(image_path)
			else:
				image=imread(image_path)
				image=cv2.cvtColor(image,cv2.COLOR_RGB2BGR)

			results=[]

			if sliding:

				for (x,y,crop) in self.sliding_window(image,self.inferencing_framesize,overlap=overlap):

					output=self.annotator.inference([{'image':torch.as_tensor(crop.astype('float32').transpose(2,0,1))}])
					instances=output[0]['instances'].to('cpu')
					masks=instances.pred_masks.numpy().astype(np.uint8)
					boxes=instances.pred_boxes.tensor.numpy()
					classes=instances.pred_classes.numpy()
					classes=[self.object_mapping[str(x)] for x in classes]
					scores=instances.scores.numpy()

					for i in range(len(masks)):
						full_mask=np.zeros(image.shape[:2],dtype=np.uint8)
						mask=masks[i].astype(np.uint8)
						h_m,w_m=mask.shape
						full_mask[y:y+h_m,x:x+w_m]=np.maximum(full_mask[y:y+h_m,x:x+w_m],mask)
						results.append({'mask':full_mask,'score':scores[i],'class':classes[i],'box':boxes[i]+np.array([x,y,x,y])})

			else:

				orig_h,orig_w=image.shape[:2]
				if self.annotator._resize_aug is not None and max(orig_h,orig_w)!=self.inferencing_framesize:
					inp_img=self.annotator._resize_aug.get_transform(image).apply_image(image)
				else:
					inp_img=image
				output=self.annotator.inference([{
					'image':torch.as_tensor(inp_img.astype('float32').transpose(2,0,1)),
					'height':orig_h,
					'width':orig_w,
				}])

				instances=output[0]['instances'].to('cpu')
				masks=instances.pred_masks.numpy().astype(np.uint8)
				boxes=instances.pred_boxes.tensor.numpy()
				classes=instances.pred_classes.numpy()
				classes=[self.object_mapping[str(x)] for x in classes]
				scores=instances.scores.numpy()

				for i in range(len(masks)):
					results.append({'mask':masks[i],'score':scores[i],'class':classes[i],'box':boxes[i]})

			temp_boxes=np.array([r['box'] for r in results])
			temp_scores=np.array([r['score'] for r in results])
			temp_classes=np.array([r['class'] for r in results])

			masks,scores,classes=[],[],[]

			for cs in np.unique(temp_classes):
				cs_inds=np.where(temp_classes==cs)[0]
				boxes_cs=torch.tensor(temp_boxes[cs_inds],dtype=torch.float32)
				scores_cs=torch.tensor(temp_scores[cs_inds],dtype=torch.float32)
				keep=nms(boxes_cs,scores_cs,iou_threshold=0.5)

				for k in keep:
					masks.append(results[cs_inds[k]]['mask'])
					scores.append(results[cs_inds[k]]['score'])
					classes.append(results[cs_inds[k]]['class'])

			if len(masks)>0:

				for object_name in self.object_kinds:

					object_masks=[masks[a] for a,name in enumerate(classes) if name==object_name]
					object_scores=[scores[a] for a,name in enumerate(classes) if name==object_name]

					if len(object_masks)>0:

						mask_area=np.sum(np.array(object_masks),axis=(1,2))
						exclusion_mask=np.zeros(len(object_masks),dtype=bool)
						flat = csr_matrix(np.asarray(object_masks, dtype=np.uint8).reshape(len(object_masks),-1))
						inter = np.asarray((flat @ flat.T).todense())
						exclusion_mask[np.where((inter / mask_area[:, None] > 0.8) & (mask_area[:, None] < mask_area[None, :]))[0]] = True
						object_masks=[m for m,exclude in zip(object_masks,exclusion_mask) if not exclude]
						object_scores=[s for s,exclude in zip(object_scores,exclusion_mask) if not exclude]

						if len(object_masks)>0:

								goodmasks=[object_masks[x] for x,score in enumerate(object_scores) if score>=self.detection_threshold[object_name]]

								if len(goodmasks)>0:

									for mask in goodmasks:
										mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
										cnts,_=cv2.findContours((mask*255).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
										if len(cnts)>0:
											cnt=sorted(cnts,key=cv2.contourArea,reverse=True)[0]
											area=np.sum(np.array(mask),axis=(0,1))
											perimeter=cv2.arcLength(cnt,closed=True)
											roundness=(perimeter*perimeter)/(4*np.pi*area)
											(_,_),(wd,ht),_=cv2.minAreaRect(cnt)
											segmentation=cnt.flatten().tolist()
											if 'area' in self.filters:
												if area<self.filters['area'][0] or area>self.filters['area'][1]:
													continue
											if 'perimeter' in self.filters:
												if perimeter<self.filters['perimeter'][0] or perimeter>self.filters['perimeter'][1]:
													continue
											if 'roundness' in self.filters:
												if roundness<self.filters['roundness'][0] or roundness>self.filters['roundness'][1]:
													continue
											if 'height' in self.filters:
												if ht<self.filters['height'][0] or ht>self.filters['height'][1]:
													continue
											if 'width' in self.filters:
												if wd<self.filters['width'][0] or wd>self.filters['width'][1]:
													continue
											if area>0:
												self.information[image_name]['segmentations'].append(segmentation)
												self.information[image_name]['class_names'].append(object_name)

			coco_format['images'].append({
				'id':image_id,
				'width':image.shape[1],
				'height':image.shape[0],
				'file_name':image_name})

			for i,seg in enumerate(self.information[image_name]['segmentations']):

				category_id=self.object_kinds.index(self.information[image_name]['class_names'][i])+1
				polygon=[(seg[x],seg[x+1]) for x in range(0,len(seg)-1,2)]

				n=len(polygon)
				area=0
				for idx in range(n):
					x1,y1=polygon[idx]
					x2,y2=polygon[(idx+1)%n]
					area+=x1*y2-x2*y1
				area=abs(area)/2

				x_coords,y_coords=zip(*polygon)
				x_min=int(min(x_coords))
				y_min=int(min(y_coords))
				x_max=int(max(x_coords))
				y_max=int(max(y_coords))
				bbox=[x_min,y_min,x_max-x_min,y_max-y_min]

				coco_format['annotations'].append({
					'id':annotation_id,
					'image_id':image_id,
					'category_id':category_id,
					'segmentation':[seg],
					'area':area,
					'bbox':bbox,
					'iscrowd':0})

				annotation_id+=1

		with open(os.path.join(self.annotation_path,'annotations.json'),'w') as json_file:
			json.dump(coco_format,json_file)

		print('Auto annotation completed!')


