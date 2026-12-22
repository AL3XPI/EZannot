import os
import ssl
import cv2
import json
import random
import shutil
import itertools
import numpy as np
from pycocotools import mask as mk
import pandas as pd
from scipy.ndimage import rotate
from PIL import Image


def ensure_ssl_certificates():
	"""Ensure OpenSSL/urllib can verify HTTPS certs on python.org macOS installs using certifi."""
	env_ca = os.environ.get('SSL_CERT_FILE')
	if env_ca and os.path.isfile(env_ca):
		return env_ca
	default_ca = ssl.get_default_verify_paths().cafile
	if default_ca and os.path.isfile(default_ca):
		return default_ca
	try:
		import certifi
		ca = certifi.where()
		if ca and os.path.isfile(ca):
			os.environ['SSL_CERT_FILE'] = ca
			os.environ.setdefault('REQUESTS_CA_BUNDLE', ca)
			return ca
	except Exception:
		pass
	return None


def compute_device(prefer_mps=True):
	"""Return best available PyTorch device ('cuda', 'mps', or 'cpu')."""
	import torch
	if torch.cuda.is_available():
		return 'cuda'
	if prefer_mps and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
		return 'mps'
	return 'cpu'


def normalize_open_polygon(polygon):
	"""Return integer (x, y) tuples with any redundant duplicate closing vertex removed."""
	pts = [(int(round(p[0])), int(round(p[1]))) for p in polygon]
	if len(pts) >= 2 and pts[0] == pts[-1]:
		pts = pts[:-1]
	return pts


def point_in_polygon(x, y, polygon):
	"""Return True if point (x, y) lies inside or on the boundary of polygon."""
	pts = normalize_open_polygon(polygon)
	if len(pts) < 3:
		return False
	contour = np.asarray(pts, dtype=np.float32)
	return cv2.pointPolygonTest(contour, (float(x), float(y)), False) >= 0


def read_annotation(annotation_path,color_map={}):

	annotation_files=[]
	information={}
	fallback_classnames=list(color_map.keys())
	read_classnames=len(fallback_classnames)==0

	if not annotation_path or not os.path.isdir(annotation_path):
		return information

	for i in sorted(os.listdir(annotation_path)):
		if i.endswith('.json') and not i.startswith('.'):
			annotation_files.append(os.path.join(annotation_path,i))

	for annotation_file in annotation_files:
		if not os.path.exists(annotation_file):
			continue
		try:
			with open(annotation_file,'r') as f:
				annotation=json.load(f)
		except (json.JSONDecodeError,OSError):
			continue
		if not isinstance(annotation,dict):
			continue
		images=annotation.get('images')
		annotations=annotation.get('annotations')
		categories=annotation.get('categories')
		if not isinstance(images,list) or not isinstance(annotations,list) or not isinstance(categories,list):
			continue

		id_to_filename={}
		for img in images:
			if not isinstance(img,dict) or 'file_name' not in img or 'id' not in img:
				continue
			fname=os.path.basename(str(img['file_name']))
			id_to_filename[img['id']]=fname
			if fname not in information:
				information[fname]={'polygons':[],'class_names':[]}

		cat_id_to_name={}
		for cat in categories:
			if not isinstance(cat,dict):
				continue
			cid=cat.get('id',0)
			cname=cat.get('name')
			if cid is not None and cid>0 and cname is not None:
				cat_id_to_name[cid]=str(cname)
				if read_classnames and str(cname) not in fallback_classnames:
					fallback_classnames.append(str(cname))

		for ann in annotations:
			if not isinstance(ann,dict):
				continue
			image_name=id_to_filename.get(ann.get('image_id'))
			if image_name is None:
				continue
			seg_list=ann.get('segmentation')
			if not isinstance(seg_list,list) or not seg_list:
				continue
			raw_seg=seg_list[0]
			if not isinstance(raw_seg,list) or len(raw_seg)<6:
				continue
			poly=normalize_open_polygon([(raw_seg[x],raw_seg[x+1]) for x in range(0,len(raw_seg)-1,2)])
			if len(poly)<3:
				continue
			cat_id=ann.get('category_id')
			classname=cat_id_to_name.get(cat_id)
			if classname is None and fallback_classnames:
				try:
					idx=max(0,min(int(cat_id)-1,len(fallback_classnames)-1))
					classname=fallback_classnames[idx]
				except (TypeError,ValueError):
					continue
			if classname is None:
				continue
			information[image_name]['polygons'].append(poly)
			information[image_name]['class_names'].append(classname)

	return information


def mask_to_polygon(mask,epsilon_ratio=0.005):

	contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
	if not contours:
		return []

	max_contour=max(contours,key=cv2.contourArea)
	epsilon=float(epsilon_ratio)*cv2.arcLength(max_contour,True)
	approx=cv2.approxPolyDP(max_contour,epsilon,True)

	return [(int(point[0][0]),int(point[0][1])) for point in approx]


def compute_area(polygon):

	n=len(polygon)
	area=0

	for i in range(n):
		x1,y1=polygon[i]
		x2,y2=polygon[(i+1)%n]
		area+=x1*y2-x2*y1

	return abs(area)/2


def compute_bbox(polygon):

	x_coords,y_coords=zip(*polygon)
	x_min=int(min(x_coords))
	y_min=int(min(y_coords))
	x_max=int(max(x_coords))
	y_max=int(max(y_coords))

	return [x_min,y_min,x_max-x_min,y_max-y_min]


def rotate_point(x,y,cx,cy,angle,image_width,image_height):

	angle_rad=np.radians(-angle)
	cos_theta=np.cos(angle_rad)
	sin_theta=np.sin(angle_rad)
	x_shifted,y_shifted=x-cx,y-cy
	new_x=round(cos_theta*x_shifted-sin_theta*y_shifted+cx)
	new_y=round(sin_theta*x_shifted+cos_theta*y_shifted+cy)

	return max(0,min(image_width-1,new_x)),max(0,min(image_height-1,new_y))


def generate_annotation(path_to_images,information,original_path,result_path,aug_methods,color_map):

	remove=[]

	all_methods=['','_rot1','_rot2','_rot3','_rot4','_rot5','_rot6','_blur']
	options=['_rot7','_flph','_flpv','_brih','_bril','_exph','_expl']
	for r in range(1,len(options)+1):
		all_methods.extend([''.join(c) for c in itertools.combinations(options,r)])

	for i in all_methods:
		if 'random rotation' not in aug_methods:
			if 'rot' in i:
				remove.append(i)
		if 'horizontal flipping' not in aug_methods:
			if 'flph' in i:
				remove.append(i)
		if 'vertical flipping' not in aug_methods:
			if 'flpv' in i:
				remove.append(i)
		if 'random brightening' not in aug_methods:
			if 'brih' in i:
				remove.append(i)
			if 'exph' in i:
				remove.append(i)
		if 'random dimming' not in aug_methods:
			if 'bril' in i:
				remove.append(i)
			if 'expl' in i:
				remove.append(i)
		if 'random blurring' not in aug_methods:
			if 'blur' in i:
				remove.append(i)

	methods=list(set(all_methods)-set(remove))

	coco_format={'info':{'year':'','version':'1','description':'EZannot annotations','contributor':'','url':'https://github.com/yujiahu415/EZannot','date_created':''},'licenses':[],'categories':[],'images':[],'annotations':[]}

	for i,class_name in enumerate(sorted(list(color_map.keys()))):
		coco_format['categories'].append({
			'id':i+1,
			'name':class_name,
			'supercategory':'none'})

	image_id=0
	annotation_id=0

	for image_name in information:

		random.shuffle(methods)

		for m in methods:

			image=cv2.imread(os.path.join(path_to_images,image_name))
			image_width=image.shape[1]
			image_height=image.shape[0]

			if 'rot1' in m:
				angle=np.random.uniform(5,45)
			elif 'rot2' in m:
				angle=np.random.uniform(45,85)
			elif 'rot3' in m:
				angle=90.0
			elif 'rot4' in m:
				angle=np.random.uniform(95,135)
			elif 'rot5' in m:
				angle=np.random.uniform(135,175)
			elif 'rot6' in m:
				angle=180.0
			elif 'rot7' in m:
				angle=np.random.uniform(5,175)
			else:
				angle=None

			if 'flphflpv' in m:
				code=-1
			elif 'flph' in m:
				code=1
			elif 'flpv' in m:
				code=0
			else:
				code=None

			if 'brihbril' in m:
				beta=np.random.uniform(0.6,1.6)
			elif 'brih' in m:
				beta=np.random.uniform(1.1,1.6)
			elif 'bril' in m:
				beta=np.random.uniform(0.6,0.9)
			else:
				beta=None

			if 'exphexpl' in m:
				expo=np.random.uniform(-25,25)
			elif 'exph' in m:
				expo=np.random.uniform(10,25)
			elif 'expl' in m:
				expo=np.random.uniform(-25,-10)
			else:
				expo=None

			if 'blur' in m:
				blur=random.choice([1,3,5])
			else:
				blur=None

			if code is not None:
				image=cv2.flip(image,code)

			if beta is not None:
				image=image.astype('float')
				image=image*beta
				image=np.uint8(np.clip(image,0,255))

			if expo is not None:
				image=image.astype('float')
				image+=expo
				image=np.uint8(np.clip(image,0,255))

			if angle is not None:
				image=rotate(image,angle,reshape=False,prefilter=False)

			if blur is not None:
				image=cv2.GaussianBlur(image,(blur,blur),0)

			new_name=image_name.split('.'+image_name.split('.')[-1])[0]+str(m)+'.'+image_name.split('.')[-1]
			cv2.imwrite(os.path.join(result_path,new_name),image)

			coco_format['images'].append({
				'id':image_id,
				'width':image.shape[1],
				'height':image.shape[0],
				'file_name':new_name})

			polygons=information[image_name]['polygons']

			if len(polygons)>0:

				for j,polygon in enumerate(information[image_name]['polygons']):

					category_id=sorted(list(color_map.keys())).index(information[image_name]['class_names'][j])+1
					segmentation=[np.array(polygon).flatten().tolist()]
					area=compute_area(polygon)
					bbox=compute_bbox(polygon)

					if code is not None or angle is not None:

						new_segmentation=[]
						for seg in segmentation:
							transformed_seg=[]
							for i in range(0,len(seg),2):
								if code==1:
									x=image_width-seg[i]
									y=seg[i+1]
								elif code==0:
									x=seg[i]
									y=image_height-seg[i+1]
								elif code==-1:
									x=image_width-seg[i]
									y=image_height-seg[i+1]
								else:
									x=seg[i]
									y=seg[i+1]
								if angle is not None:
									x,y=rotate_point(x,y,image_width/2,image_height/2,angle,image_width,image_height)
								transformed_seg.extend([int(x),int(y)])
							new_segmentation.append(transformed_seg)
						segmentation=new_segmentation

						[x,y,w,h]=bbox
						if code==1:
							x=image_width-(x+w)
						elif code==0:
							y=image_height-(y+h)
						elif code==-1:
							x=image_width-(x+w)
							y=image_height-(y+h)
						if angle is not None:
							box_points=np.array([[x,y],[x+w,y],[x,y+h],[x+w,y+h]])
							rotated_box=np.array([rotate_point(px,py,image_width/2,image_height/2,angle,image_width,image_height) for px,py in box_points])
							x,y=rotated_box.min(axis=0)
							x_max,y_max=rotated_box.max(axis=0)
							w=x_max-x
							h=y_max-y
						bbox=[int(x),int(y),int(w),int(h)]

					coco_format['annotations'].append({
						'id':annotation_id,
						'image_id':image_id,
						'category_id':category_id,
						'segmentation':segmentation,
						'area':area,
						'bbox':bbox,
						'iscrowd':0
						})

					annotation_id+=1

			image_id+=1

	with open(os.path.join(original_path,'annotations.json'),'w') as json_file:
		json.dump(coco_format,json_file)


def measure_annotation(path_to_images,result_path,information,color_map,show_ids=False,threshold=None):

	data={}
	parameters=['center','area','height','width','perimeter','roundness','intensity']

	for image_name in information:

		filename=os.path.splitext(image_name)[0]
		data[filename]={}
		for object_name in color_map:
			data[filename][object_name]={}
			for parameter in parameters:
				data[filename][object_name][parameter]=[]

		image=cv2.imread(os.path.join(path_to_images,image_name))
		image_width=image.shape[1]
		image_height=image.shape[0]
		thickness=max(1,round(max(image_width,image_height)/960))
		to_annotate=image

		polygons=information[image_name]['polygons']

		if len(polygons)>0:

			for j,polygon in enumerate(information[image_name]['polygons']):

				mask=np.zeros((image_height,image_width),dtype=np.uint8)
				object_name=information[image_name]['class_names'][j]
				pts=np.array(polygon,dtype=np.int32).reshape((-1,1,2))
				cv2.fillPoly(mask,[pts],color=1)
				if threshold is not None:
					excluded_pixels=np.all(image>threshold,axis=2)
					mask[excluded_pixels]=0
				cnts,_=cv2.findContours((mask*255).astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
				if len(cnts)>0:
					cnt=sorted(cnts,key=cv2.contourArea,reverse=True)[0]
					area=np.sum(np.array(mask),axis=(0,1))
					perimeter=cv2.arcLength(cnt,closed=True)
					roundness=(perimeter*perimeter)/(4*np.pi*area)
					(_,_),(wd,ht),_=cv2.minAreaRect(cnt)
					intensity=(np.sum(image*cv2.cvtColor(mask*255,cv2.COLOR_GRAY2BGR))/3)/max(area,1)
					if area>0:
						cx=int(cv2.moments(cnt)['m10']/cv2.moments(cnt)['m00'])
						cy=int(cv2.moments(cnt)['m01']/cv2.moments(cnt)['m00'])
						data[filename][object_name]['center'].append((cx,cy))
						data[filename][object_name]['area'].append(area)
						data[filename][object_name]['height'].append(ht)
						data[filename][object_name]['width'].append(wd)
						data[filename][object_name]['perimeter'].append(perimeter)
						data[filename][object_name]['roundness'].append(roundness)
						data[filename][object_name]['intensity'].append(intensity)
						color=(color_map[object_name][2],color_map[object_name][1],color_map[object_name][0])
						if threshold is None:
							cv2.drawContours(to_annotate,[cnt],0,color,thickness)
						else:
							cv2.drawContours(to_annotate,sorted(cnts,key=cv2.contourArea,reverse=True)[:min(2,len(cnts))],-1,color,thickness)
						if show_ids:
							cv2.putText(to_annotate,str(len(data[filename][object_name]['center'])),(cx,cy),cv2.FONT_HERSHEY_SIMPLEX,thickness,color,thickness)

		cv2.imwrite(os.path.join(result_path,filename+'_annotated.jpg'),to_annotate)

	with pd.ExcelWriter(os.path.join(result_path,'measurements.xlsx'),engine='openpyxl') as writer:

		for object_name in color_map:

			rows=[]
			columns=['filename','ID']+parameters

			for name,name_data in data.items():
				if object_name in name_data:
					values=zip(*[name_data[object_name][parameter] for parameter in parameters])
					for idx,value in enumerate(values):
						rows.append([name,idx+1]+list(value))

			df=pd.DataFrame(rows,columns=columns)
			df.to_excel(writer,sheet_name=object_name,float_format='%.2f',index=False)

	print('Measurements exported successfully.')


def bbox_intersects(bbox,tile_x,tile_y,tile_w,tile_h):

	x,y,w,h=bbox
	return not (x+w<tile_x or x>tile_x+tile_w or y+h<tile_y or y>tile_y+tile_h)


def tile_annotation(path_to_images,out_path,tile_size=(640,640),overlap_ratio=0.2,black_background=False):

	annotation_files=[]

	for i in os.listdir(path_to_images):
		if i.endswith('.json'):
			annotation_files.append(os.path.join(path_to_images,i))

	if len(annotation_files)<=0:

		print('No annotation files.')

	else:

		for i,a in enumerate(annotation_files):

			with open(a,'r') as f:
				coco=json.load(f)

			images=coco['images']
			annotations=coco['annotations']
			categories=coco['categories']

			new_images=[]
			new_annotations=[]
			ann_id=0

			for img_info in images:
				img_path=os.path.join(path_to_images,img_info['file_name'])
				image=Image.open(img_path)
				img_w,img_h=image.size

				tile_w,tile_h=tile_size
				step_x=int(tile_w*(1-overlap_ratio))
				step_y=int(tile_h*(1-overlap_ratio))

				for y in range(0,img_h,step_y):

					for x in range(0,img_w,step_x):

						if black_background:
							tile_box=(x,y,x+tile_w,y+tile_h)
							tile_crop=image.crop(tile_box)
						else:
							tile_box=(x,y,x+tile_w,y+tile_h)
							tile_crop=Image.new('RGB',(tile_w,tile_h),(255,255,255))
							left=max(0,x)
							upper=max(0,y)
							right=min(img_w,x+tile_w)
							lower=min(img_h,y+tile_h)
							crop_region=image.crop((left,upper,right,lower))
							paste_x=max(0,-x)
							paste_y=max(0,-y)
							tile_crop.paste(crop_region,(paste_x,paste_y))

						new_filename=os.path.splitext(img_info['file_name'])[0]+'_'+str(x)+'_'+str(y)+os.path.splitext(img_info['file_name'])[1]
						tile_crop.save(os.path.join(out_path,new_filename))

						new_img_id=len(new_images)
						new_images.append({'id':new_img_id,'file_name':new_filename,'width':tile_w,'height':tile_h})

						for ann in annotations:
							if ann['image_id']!=img_info['id']:
								continue

							if not bbox_intersects(ann['bbox'],x,y,tile_w,tile_h):
								continue

							ann_copy=ann.copy()
							ann_copy['id']=ann_id
							ann_copy['image_id']=new_img_id

							segs=[]
							if isinstance(ann_copy['segmentation'],list):
								for seg in ann_copy['segmentation']:
									seg=np.array(seg).reshape(-1,2)
									seg[:,0]-=x
									seg[:,1]-=y
									seg=seg[(seg[:,0]>=0) & (seg[:,0]<=tile_w) & (seg[:,1]>=0) & (seg[:,1]<=tile_h)]
									if len(seg)>=3:
										segs.append(seg.flatten().tolist())
							elif isinstance(ann_copy['segmentation'],dict):
								rle=mk.frPyObjects([ann_copy['segmentation']],img_h,img_w)
								mask=mk.decode(rle)[0][y:y+tile_h,x:x+tile_w]
								new_rle=mk.encode(np.asfortranarray(mask))
								new_rle['counts']=new_rle['counts'].decode('ascii')
								ann_copy['segmentation']=new_rle

							if len(segs)==0 and not isinstance(ann_copy['segmentation'],dict):
								continue

							ann_copy['segmentation']=segs if len(segs)>0 else ann_copy['segmentation']

							bx,by,bw,bh=ann_copy['bbox']
							new_bbox=[bx-x,by-y,bw,bh]
							ann_copy['bbox']=new_bbox
							new_annotations.append(ann_copy)
							ann_id+=1

			new_coco={'images':new_images,'annotations':new_annotations,'categories':categories}

			with open(os.path.join(out_path,'annotations_'+str(i)+'.json'),'w') as f:
				json.dump(new_coco,f)

		print('Annotation tiling completed.')


def resize_annotation(path_to_images,out_path,scale=0.5):

	annotation_files=[]

	for i in os.listdir(path_to_images):
		if i.endswith('.json'):
			annotation_files.append(os.path.join(path_to_images,i))

	if len(annotation_files)<=0:

		print('No annotation files.')

	else:

		for i,a in enumerate(annotation_files):

			with open(a,'r') as f:
				coco=json.load(f)

			images=coco['images']
			annotations=coco['annotations']
			categories=coco['categories']

			for img_info in images:
				img_path=os.path.join(path_to_images,img_info['file_name'])
				image=Image.open(img_path)
				img_w,img_h=image.size
				new_w,new_h=int(img_w*scale),int(img_h*scale)
				image_resized=image.resize((new_w,new_h),Image.Resampling.LANCZOS)
				image_resized.save(os.path.join(out_path,img_info['file_name']))
				img_info['width']=new_w
				img_info['height']=new_h

			for ann in annotations:
				x,y,w,h=ann['bbox']
				ann['bbox']=[x*scale,y*scale,w*scale,h*scale]
				if isinstance(ann['segmentation'],list):
					new_segs=[]
					for seg in ann['segmentation']:
						new_seg=[]
						for s in range(0,len(seg),2):
							new_seg.append(seg[s]*scale)
							new_seg.append(seg[s+1]*scale)
						new_segs.append(new_seg)
					ann['segmentation']=new_segs
				ann['area']*=(scale*scale)

			with open(os.path.join(out_path,'annotations_'+str(i)+'.json'),'w') as f:
				json.dump(coco,f)

		print('Annotation resizing completed.')


def _build_aug_method_list(aug_methods):
	"""Expand human-readable augmentation selections into EZannot suffix tokens."""
	aug_methods=list(aug_methods or [])
	if not aug_methods:
		return ['']

	remove=[]
	all_methods=['','_rot1','_rot2','_rot3','_rot4','_rot5','_rot6','_blur']
	options=['_rot7','_flph','_flpv','_brih','_bril','_exph','_expl']
	for r in range(1,len(options)+1):
		all_methods.extend([''.join(c) for c in itertools.combinations(options,r)])

	for i in all_methods:
		if 'random rotation' not in aug_methods and 'rot' in i:
			remove.append(i)
		if 'horizontal flipping' not in aug_methods and 'flph' in i:
			remove.append(i)
		if 'vertical flipping' not in aug_methods and 'flpv' in i:
			remove.append(i)
		if 'random brightening' not in aug_methods and ('brih' in i or 'exph' in i):
			remove.append(i)
		if 'random dimming' not in aug_methods and ('bril' in i or 'expl' in i):
			remove.append(i)
		if 'random blurring' not in aug_methods and 'blur' in i:
			remove.append(i)

	methods=sorted(list(set(all_methods)-set(remove)))
	return methods if methods else ['']


def _atomic_dump_json(path,payload,backup=True):
	"""Atomically write JSON with fsync and optional .bak copy of previous file."""
	parent=os.path.dirname(os.path.abspath(path))
	os.makedirs(parent,exist_ok=True)
	if backup and os.path.isfile(path):
		shutil.copy2(path,path+'.bak')
	tmp_path=path+'.tmp'
	with open(tmp_path,'w') as f:
		json.dump(payload,f)
		f.flush()
		os.fsync(f.fileno())
	os.replace(tmp_path,path)


def export_coco_dataset(
	image_dir,
	information,
	out_dir,
	color_map,
	aug_methods=None,
	include_images=None,
	write_source_json=False,
	copy_images=True,
	progress_callback=None,
	max_size=None,
):
	"""Clean, atomic COCO instance-segmentation export compatible with LabGym Detectors.

	When include_images is provided, ONLY those image basenames are exported (e.g. verified
	Annotated + No Subject frames), preventing accidental leakage of Pending or unverified AI
	predictions into training sets.
	"""
	os.makedirs(out_dir,exist_ok=True)
	aug_list=_build_aug_method_list(aug_methods)
	classnames=sorted(list(color_map.keys()))

	# Include any class names present in exported information even if color_map is partial.
	if include_images is not None:
		target_names=sorted(set(include_images))
	else:
		target_names=sorted(list(information.keys()))

	for name in target_names:
		rec=information.get(name,{})
		for cname in rec.get('class_names',[]):
			if cname not in classnames:
				classnames.append(cname)
	classnames.sort()
	cat_name_to_id={cname:idx+1 for idx,cname in enumerate(classnames)}

	def make_coco_shell():
		return {
			'info':{
				'year':'',
				'version':'1',
				'description':'EZannot annotations',
				'contributor':'',
				'url':'https://github.com/yujiahu415/EZannot',
				'date_created':'',
			},
			'licenses':[],
			'categories':[
				{'id':cat_name_to_id[c],'name':c,'supercategory':'none'}
				for c in classnames
			],
			'images':[],
			'annotations':[],
		}

	coco_aug=make_coco_shell()
	coco_src=make_coco_shell() if write_source_json else None
	image_id=0
	src_image_id=0
	annotation_id=0
	src_annotation_id=0
	empty_images=0
	warnings=[]

	same_dir=os.path.realpath(image_dir)==os.path.realpath(out_dir)
	total=len(target_names)
	if progress_callback:
		progress_callback(0,total,'')

	for idx,image_name in enumerate(target_names,start=1):
		src_path=os.path.join(image_dir,image_name)
		if not os.path.isfile(src_path):
			warnings.append(f'Missing image file skipped: {image_name}')
			if progress_callback:
				progress_callback(idx,total,image_name)
			continue

		rec=information.get(image_name,{'polygons':[],'class_names':[]})
		raw_polygons=rec.get('polygons',[])
		raw_classes=rec.get('class_names',[])
		clean_pairs=[]
		for poly,cname in zip(raw_polygons,raw_classes):
			pts=normalize_open_polygon(poly)
			if len(pts)<3:
				warnings.append(f'Skipped degenerate polygon (<3 pts) in {image_name}')
				continue
			if compute_area(pts)<=0:
				warnings.append(f'Skipped zero-area polygon in {image_name}')
				continue
			if cname not in cat_name_to_id:
				continue
			clean_pairs.append((pts,cname))

		if not clean_pairs:
			empty_images+=1

		src_img=cv2.imread(src_path)
		if src_img is None:
			warnings.append(f'Unreadable image skipped: {image_name}')
			if progress_callback:
				progress_callback(idx,total,image_name)
			continue
		image_height,image_width=src_img.shape[:2]
		stem,ext=os.path.splitext(image_name)

		if coco_src is not None:
			coco_src['images'].append({
				'id':src_image_id,
				'width':image_width,
				'height':image_height,
				'file_name':image_name,
			})
			for pts,cname in clean_pairs:
				flat=[int(v) for p in pts for v in p]
				coco_src['annotations'].append({
					'id':src_annotation_id,
					'image_id':src_image_id,
					'category_id':cat_name_to_id[cname],
					'segmentation':[flat],
					'area':float(compute_area(pts)),
					'bbox':compute_bbox(pts),
					'iscrowd':0,
				})
				src_annotation_id+=1
			src_image_id+=1

		was_resized=False
		if max_size is not None and max(image_height,image_width)>int(max_size):
			scale=float(max_size)/float(max(image_height,image_width))
			new_w=max(1,int(round(image_width*scale)))
			new_h=max(1,int(round(image_height*scale)))
			src_img=cv2.resize(src_img,(new_w,new_h),interpolation=cv2.INTER_AREA)
			scaled_pairs=[]
			for pts,cname in clean_pairs:
				spts=[
					(
						max(0,min(new_w-1,int(round(x*scale)))),
						max(0,min(new_h-1,int(round(y*scale)))),
					)
					for x,y in pts
				]
				if len(spts)>=3 and compute_area(spts)>0:
					scaled_pairs.append((spts,cname))
			clean_pairs=scaled_pairs
			image_height,image_width=new_h,new_w
			was_resized=True

		for m in aug_list:
			img=src_img.copy() if m!='' else src_img
			angle=None
			code=None
			beta=None
			expo=None
			blur=None

			if 'rot1' in m:
				angle=np.random.uniform(5,45)
			elif 'rot2' in m:
				angle=np.random.uniform(45,85)
			elif 'rot3' in m:
				angle=90.0
			elif 'rot4' in m:
				angle=np.random.uniform(95,135)
			elif 'rot5' in m:
				angle=np.random.uniform(135,175)
			elif 'rot6' in m:
				angle=180.0
			elif 'rot7' in m:
				angle=np.random.uniform(5,175)

			if 'flphflpv' in m:
				code=-1
			elif 'flph' in m:
				code=1
			elif 'flpv' in m:
				code=0

			if 'brihbril' in m:
				beta=np.random.uniform(0.6,1.6)
			elif 'brih' in m:
				beta=np.random.uniform(1.1,1.6)
			elif 'bril' in m:
				beta=np.random.uniform(0.6,0.9)

			if 'exphexpl' in m:
				expo=np.random.uniform(-25,25)
			elif 'exph' in m:
				expo=np.random.uniform(10,25)
			elif 'expl' in m:
				expo=np.random.uniform(-25,-10)

			if 'blur' in m:
				blur=random.choice([1,3,5])

			if code is not None:
				img=cv2.flip(img,code)
			if beta is not None:
				img=np.uint8(np.clip(img.astype('float')*beta,0,255))
			if expo is not None:
				img=np.uint8(np.clip(img.astype('float')+expo,0,255))
			if angle is not None:
				img=rotate(img,angle,reshape=False,prefilter=False)
			if blur is not None:
				img=cv2.GaussianBlur(img,(blur,blur),0)

			out_name=f'{stem}{m}{ext}'
			out_img_path=os.path.join(out_dir,out_name)
			if copy_images:
				if m=='' and same_dir and not was_resized:
					pass
				elif m=='' and not was_resized:
					shutil.copy2(src_path,out_img_path)
				else:
					cv2.imwrite(out_img_path,img)

			coco_aug['images'].append({
				'id':image_id,
				'width':img.shape[1],
				'height':img.shape[0],
				'file_name':out_name,
			})

			for pts,cname in clean_pairs:
				transformed=[]
				for x,y in pts:
					if code==1:
						x=image_width-x
					elif code==0:
						y=image_height-y
					elif code==-1:
						x=image_width-x
						y=image_height-y
					if angle is not None:
						x,y=rotate_point(x,y,image_width/2,image_height/2,angle,image_width,image_height)
					x=max(0,min(image_width-1,int(x)))
					y=max(0,min(image_height-1,int(y)))
					transformed.append((x,y))

				area=float(compute_area(transformed))
				if area<=0:
					continue
				bbox=compute_bbox(transformed)
				flat=[int(v) for p in transformed for v in p]
				coco_aug['annotations'].append({
					'id':annotation_id,
					'image_id':image_id,
					'category_id':cat_name_to_id[cname],
					'segmentation':[flat],
					'area':area,
					'bbox':bbox,
					'iscrowd':0,
				})
				annotation_id+=1

			image_id+=1

		if progress_callback:
			progress_callback(idx,total,image_name)

	out_json=os.path.join(out_dir,'annotations.json')
	_atomic_dump_json(out_json,coco_aug,backup=True)

	src_json=None
	if coco_src is not None and not same_dir:
		src_json=os.path.join(image_dir,'annotations.json')
		_atomic_dump_json(src_json,coco_src,backup=True)

	return {
		'json_path':out_json,
		'source_json_path':src_json,
		'images_written':len(coco_aug['images']),
		'annotations_written':len(coco_aug['annotations']),
		'empty_images':empty_images,
		'categories':classnames,
		'warnings':warnings,
	}


_IMAGE_SAMPLER_EXTS=frozenset({'.jpg','.jpeg','.png','.tif','.tiff','.bmp'})


def _sampler_is_valid_image_filename(filename):

	return os.path.splitext(filename)[1].lower() in _IMAGE_SAMPLER_EXTS


def _sampler_pool_entries(image_pool_dir):

	entries=[]
	if not image_pool_dir or not os.path.isdir(image_pool_dir):
		return entries
	for name in sorted(os.listdir(image_pool_dir)):
		if name.startswith('.'):
			continue
		path=os.path.join(image_pool_dir,name)
		if os.path.isfile(path) and _sampler_is_valid_image_filename(name):
			entries.append((name,path))
	return entries


def _sampler_used_basenames_lower(dataset_dir):

	used=set()
	if not dataset_dir or not os.path.isdir(dataset_dir):
		return used
	ann_path=os.path.join(dataset_dir,'annotations.json')
	if not os.path.isfile(ann_path):
		return used
	try:
		with open(ann_path) as f:
			data=json.load(f)
	except (json.JSONDecodeError,OSError):
		return used
	for img in data.get('images',[]) or []:
		fn=img.get('file_name')
		if fn:
			used.add(os.path.basename(str(fn)).lower())
	return used


def _sampler_disk_image_basenames_lower(dataset_dir):

	on_disk=set()
	if not dataset_dir or not os.path.isdir(dataset_dir):
		return on_disk
	for name in os.listdir(dataset_dir):
		if name.startswith('.'):
			continue
		path=os.path.join(dataset_dir,name)
		if os.path.isfile(path) and _sampler_is_valid_image_filename(name):
			on_disk.add(os.path.basename(name).lower())
	return on_disk


def _sampler_all_used_basenames_lower(dataset_dir):

	return _sampler_used_basenames_lower(dataset_dir)|_sampler_disk_image_basenames_lower(dataset_dir)


def _sampler_dataset_image_count(dataset_dir):

	return len(_sampler_all_used_basenames_lower(dataset_dir))


def _sampler_eligible_entries(image_pool_dir,dataset_dir):

	used=_sampler_all_used_basenames_lower(dataset_dir)
	out=[]
	for name,path in _sampler_pool_entries(image_pool_dir):
		if os.path.basename(name).lower() not in used:
			out.append((name,path))
	return out


def image_sampler_directory_stats(image_pool_dir,dataset_dir):

	"""Counts for Image Sampler UI: pool size, distinct used basenames (annotations ∪ on-disk), eligible."""

	pool=_sampler_pool_entries(image_pool_dir)
	eligible=_sampler_eligible_entries(image_pool_dir,dataset_dir)
	return {
		'pool_count':len(pool),
		'dataset_image_count':_sampler_dataset_image_count(dataset_dir),
		'eligible_count':len(eligible),
	}


def sample_from_pool(image_pool_dir,dataset_dir,n_samples,seed=42,progress_callback=None):

	"""Non-destructively sample N new images from an image pool into a dataset folder."""

	eligible=_sampler_eligible_entries(image_pool_dir,dataset_dir)
	available=len(eligible)
	warning=None
	if n_samples>available and available>0:
		warning='Requested {} images but only {} eligible; all {} will be copied.'.format(n_samples,available,available)
	elif n_samples>0 and available==0:
		warning='No eligible images in pool (all may already appear in the dataset folder or annotations).'

	k=min(max(n_samples,0),available)
	rng=random.Random(seed)
	if k==0:
		sampled=[]
	else:
		sampled=rng.sample(eligible,k)

	total=len(sampled)
	if progress_callback is not None:
		progress_callback(0,total,'')

	copied=0
	copied_names=[]
	os.makedirs(dataset_dir,exist_ok=True)
	for i,(name,src) in enumerate(sampled,1):
		dst=os.path.join(dataset_dir,name)
		if not os.path.exists(dst):
			shutil.copy2(src,dst)
			copied+=1
			copied_names.append(name)
		if progress_callback is not None:
			progress_callback(i,total,name)

	return {
		'copied':copied,
		'copied_names':copied_names,
		'requested':n_samples,
		'available':available,
		'warning':warning,
	}







