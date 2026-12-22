import os
import wx
import wx.aui
import wx.lib.agw.hyperlink as hl
from EZannot import __version__
from .project_state import RecentProjectsStore, reset_project_folder


HOME_TAB_TITLE='Welcome'


def find_page_index(notebook,title):

	for i in range(notebook.GetPageCount()):
		if notebook.GetPageText(i)==title:
			return i
	return None


def open_or_select_page(notebook,title,panel_factory):

	idx=find_page_index(notebook,title)
	if idx is not None:
		notebook.SetSelection(idx)
		return notebook.GetPage(idx)
	panel=panel_factory()
	notebook.AddPage(panel,title,select=True)
	return panel


from .gui_training import PanelLv1_TrainingModule
from .gui_annotating import PanelLv1_AnnotationModule
from .gui_processing import PanelLv1_ProcessingModule
from .gui_merge import PanelLv2_MergeDatasets



class InitialPanel(wx.Panel):

	def __init__(self,parent):

		super().__init__(parent)
		self.notebook=parent
		self.recent_store=RecentProjectsStore()
		self._recent_entries=[]
		self.dispaly_window()


	def dispaly_window(self):

		panel=self
		root=wx.BoxSizer(wx.VERTICAL)

		header=wx.BoxSizer(wx.VERTICAL)
		self.text_welcome=wx.StaticText(panel,label='Welcome to EZannot',style=wx.ALIGN_CENTER)
		title_font=self.text_welcome.GetFont()
		title_font.SetPointSize(title_font.GetPointSize()+8)
		title_font.SetWeight(wx.FONTWEIGHT_BOLD)
		self.text_welcome.SetFont(title_font)
		header.Add(self.text_welcome,0,wx.ALIGN_CENTER|wx.TOP,18)

		subtitle=wx.StaticText(panel,label='LabGym companion for image annotation and Detector training',style=wx.ALIGN_CENTER)
		header.Add(subtitle,0,wx.ALIGN_CENTER|wx.TOP,4)

		links=wx.BoxSizer(wx.HORIZONTAL)
		self.text_developers=wx.StaticText(panel,label='Created by Yujia Hu  •  Contributors: Bobby Tomlinson, Alex Chumak')
		links.Add(self.text_developers,0,wx.ALIGN_CENTER_VERTICAL|wx.RIGHT,18)
		homepage=hl.HyperLinkCtrl(panel,wx.ID_ANY,'Home Page',URL='https://github.com/yujiahu415/EZannot')
		userguide=hl.HyperLinkCtrl(panel,wx.ID_ANY,'Extended Guide',URL='https://github.com/yujiahu415/EZannot/blob/master/EZannot_extended_user_guide.pdf')
		links.Add(homepage,0,wx.ALIGN_CENTER_VERTICAL|wx.RIGHT,12)
		links.Add(userguide,0,wx.ALIGN_CENTER_VERTICAL)
		header.Add(links,0,wx.ALIGN_CENTER|wx.TOP,8)
		root.Add(header,0,wx.EXPAND|wx.LEFT|wx.RIGHT,20)

		# Recent Projects section
		recent_box=wx.StaticBox(panel,label='Recent Projects (auto-saved)')
		recent_sizer=wx.StaticBoxSizer(recent_box,wx.VERTICAL)

		self.recent_list=wx.ListCtrl(panel,style=wx.LC_REPORT|wx.LC_SINGLE_SEL|wx.BORDER_SUNKEN)
		self.recent_list.InsertColumn(0,'Project',width=200)
		self.recent_list.InsertColumn(1,'Progress',width=230)
		self.recent_list.InsertColumn(2,'Last Saved',width=160)
		self.recent_list.InsertColumn(3,'Folder',width=380)
		self.recent_list.Bind(wx.EVT_LIST_ITEM_ACTIVATED,self.on_resume_selected)
		self.recent_list.Bind(wx.EVT_LIST_ITEM_SELECTED,self.on_recent_selection_changed)
		self.recent_list.Bind(wx.EVT_LIST_ITEM_DESELECTED,self.on_recent_selection_changed)
		recent_sizer.Add(self.recent_list,1,wx.EXPAND|wx.ALL,8)

		recent_actions=wx.BoxSizer(wx.HORIZONTAL)
		self.btn_resume=wx.Button(panel,label='Resume Selected',size=(160,34))
		self.btn_resume.Bind(wx.EVT_BUTTON,self.on_resume_selected)
		self.btn_resume.Enable(False)

		btn_open=wx.Button(panel,label='Open Project Folder…',size=(180,34))
		btn_open.Bind(wx.EVT_BUTTON,self.on_open_project_folder)

		btn_new=wx.Button(panel,label='New Project',size=(140,34))
		btn_new.Bind(wx.EVT_BUTTON,self.panel_new_project)

		self.btn_remove_recent=wx.Button(panel,label='Remove',size=(90,34))
		self.btn_remove_recent.Bind(wx.EVT_BUTTON,self.on_remove_recent)
		self.btn_remove_recent.Enable(False)

		self.btn_reset_recent=wx.Button(panel,label='Reset Project...',size=(130,34))
		self.btn_reset_recent.Bind(wx.EVT_BUTTON,self.on_reset_recent)
		self.btn_reset_recent.Enable(False)

		btn_clean_missing=wx.Button(panel,label='Clean Missing',size=(120,34))
		btn_clean_missing.Bind(wx.EVT_BUTTON,self.on_clean_missing)

		recent_actions.Add(self.btn_resume,0,wx.RIGHT,8)
		recent_actions.Add(btn_open,0,wx.RIGHT,8)
		recent_actions.Add(btn_new,0,wx.RIGHT,8)
		recent_actions.AddStretchSpacer(1)
		recent_actions.Add(btn_clean_missing,0,wx.RIGHT,8)
		recent_actions.Add(self.btn_reset_recent,0,wx.RIGHT,8)
		recent_actions.Add(self.btn_remove_recent,0)
		recent_sizer.Add(recent_actions,0,wx.EXPAND|wx.LEFT|wx.RIGHT|wx.BOTTOM,8)

		root.Add(recent_sizer,1,wx.EXPAND|wx.ALL,20)

		# Module buttons row
		module_modules=wx.BoxSizer(wx.HORIZONTAL)
		button_annotate=wx.Button(panel,label='Annotation Module',size=(210,40))
		button_annotate.Bind(wx.EVT_BUTTON,self.panel_annotate)
		wx.Button.SetToolTip(button_annotate,'Open/create an annotation project, batch auto-annotate, sample frames, or merge datasets.')

		button_merge=wx.Button(panel,label='Merge Datasets',size=(210,40))
		button_merge.Bind(wx.EVT_BUTTON,self.panel_merge)
		wx.Button.SetToolTip(button_merge,'Combine two annotated dataset folders into one COCO dataset with side-by-side collision review.')

		button_train=wx.Button(panel,label='Training Module',size=(210,40))
		button_train.Bind(wx.EVT_BUTTON,self.panel_train)
		wx.Button.SetToolTip(button_train,'Train and evaluate an Annotator model (Detectron2 Mask R-CNN).')

		button_process=wx.Button(panel,label='Processing Module',size=(210,40))
		button_process.Bind(wx.EVT_BUTTON,self.panel_process)
		wx.Button.SetToolTip(button_process,'Measure annotated objects, tile large images, or resize datasets.')

		module_modules.Add(button_annotate,0,wx.LEFT|wx.RIGHT,8)
		module_modules.Add(button_merge,0,wx.LEFT|wx.RIGHT,8)
		module_modules.Add(button_train,0,wx.LEFT|wx.RIGHT,8)
		module_modules.Add(button_process,0,wx.LEFT|wx.RIGHT,8)
		root.Add(module_modules,0,wx.ALIGN_CENTER|wx.BOTTOM,20)

		panel.SetSizer(root)
		self.refresh_recent_projects()


	def refresh_recent_projects(self):

		self.recent_store.load()
		self.recent_list.DeleteAllItems()
		self._recent_entries=list(self.recent_store.recent_projects)
		for idx,entry in enumerate(self._recent_entries):
			name=str(entry.get('project_name') or os.path.basename(str(entry.get('image_dir',''))))
			ann=int(entry.get('annotated',0))
			ai=int(entry.get('ai_suggested',0))
			ns=int(entry.get('no_subject',0))
			tot=int(entry.get('total',0))
			folder=str(entry.get('image_dir') or '')
			if not folder or not os.path.isdir(folder):
				progress='[Folder missing]'
			else:
				progress=f'{ann} labeled, {ns} empty'
				if ai>0:
					progress+=f', {ai} AI'
				if tot>0:
					progress+=f' / {tot}'
			updated=str(entry.get('updated_at') or '').replace('T',' ').replace('Z','')
			row=self.recent_list.InsertItem(idx,name)
			self.recent_list.SetItem(row,1,progress)
			self.recent_list.SetItem(row,2,updated)
			self.recent_list.SetItem(row,3,folder)
			if not folder or not os.path.isdir(folder):
				self.recent_list.SetItemTextColour(row,wx.Colour(231,76,60))
		if self._recent_entries:
			self.recent_list.Select(0)
		self.on_recent_selection_changed(None)


	def on_recent_selection_changed(self,event):

		sel=self.recent_list.GetFirstSelected()
		has_sel=sel!=wx.NOT_FOUND and 0<=sel<len(self._recent_entries)
		folder_exists=False
		if has_sel:
			folder=str(self._recent_entries[sel].get('image_dir') or '')
			folder_exists=bool(folder and os.path.isdir(folder))
		self.btn_resume.Enable(has_sel and folder_exists)
		self.btn_reset_recent.Enable(has_sel and folder_exists)
		self.btn_remove_recent.Enable(has_sel)


	def on_clean_missing(self,event):

		removed=self.recent_store.prune_missing()
		self.refresh_recent_projects()
		if removed>0:
			wx.MessageBox(f'Removed {removed} missing project entr{"y" if removed==1 else "ies"}.','Cleaned',wx.OK|wx.ICON_INFORMATION)
		else:
			wx.MessageBox('All listed project folders exist.','Nothing to Clean',wx.OK|wx.ICON_INFORMATION)


	def on_reset_recent(self,event):

		sel=self.recent_list.GetFirstSelected()
		if sel==wx.NOT_FOUND or sel<0 or sel>=len(self._recent_entries):
			return
		folder=str(self._recent_entries[sel].get('image_dir') or '')
		if not folder or not os.path.isdir(folder):
			return
		dlg=wx.Dialog(self,title='Reset Project',size=(440,220))
		s=wx.BoxSizer(wx.VERTICAL)
		txt=wx.StaticText(
			dlg,
			label=(
				f'Reset EZannot project metadata in:\n{folder}\n\n'
				'Removes .ezannot_project.json, draft annotations, and caches.\n'
				'Your images and exported annotations.json are NOT deleted.'
			),
		)
		txt.Wrap(400)
		s.Add(txt,0,wx.ALL,14)
		chk_models=wx.CheckBox(dlg,label='Also delete trained models/ folder')
		s.Add(chk_models,0,wx.LEFT|wx.RIGHT,14)
		row=wx.BoxSizer(wx.HORIZONTAL)
		row.AddStretchSpacer(1)
		row.Add(wx.Button(dlg,wx.ID_OK,label='Reset'),0,wx.RIGHT,8)
		row.Add(wx.Button(dlg,wx.ID_CANCEL,label='Cancel'),0)
		s.Add(row,0,wx.EXPAND|wx.ALL,14)
		dlg.SetSizer(s)
		dlg.CentreOnParent()
		if dlg.ShowModal()==wx.ID_OK:
			reset_project_folder(folder,delete_models=chk_models.GetValue())
			self.refresh_recent_projects()
		dlg.Destroy()


	def _open_folder(self,folder):

		if not folder or not os.path.isdir(folder):
			wx.MessageBox(f'Folder does not exist:\n{folder}','Missing Folder',wx.OK|wx.ICON_WARNING)
			return
		from . import gui_annotating
		if hasattr(gui_annotating,'open_project_workspace'):
			gui_annotating.open_project_workspace(self,folder,on_saved=lambda:wx.CallAfter(self.refresh_recent_projects))
		else:
			open_or_select_page(self.notebook,'Annotation Module',lambda:PanelLv1_AnnotationModule(self.notebook))


	def on_resume_selected(self,event):

		sel=self.recent_list.GetFirstSelected()
		if sel==wx.NOT_FOUND or sel<0 or sel>=len(self._recent_entries):
			return
		folder=self._recent_entries[sel].get('image_dir')
		self._open_folder(folder)


	def on_open_project_folder(self,event):

		dialog=wx.DirDialog(self,'Select an image / EZannot project folder','',style=wx.DD_DEFAULT_STYLE)
		if dialog.ShowModal()==wx.ID_OK:
			folder=dialog.GetPath()
			dialog.Destroy()
			self._open_folder(folder)
		else:
			dialog.Destroy()


	def on_remove_recent(self,event):

		sel=self.recent_list.GetFirstSelected()
		if sel==wx.NOT_FOUND or sel<0 or sel>=len(self._recent_entries):
			return
		folder=self._recent_entries[sel].get('image_dir')
		if folder:
			self.recent_store.remove_project(folder)
			self.refresh_recent_projects()


	def panel_new_project(self,event):

		from . import gui_annotating
		if hasattr(gui_annotating,'PanelLv2_ProjectSetup'):
			open_or_select_page(self.notebook,'Annotation Project',lambda:gui_annotating.PanelLv2_ProjectSetup(self.notebook))
		else:
			open_or_select_page(self.notebook,'Annotation Module',lambda:PanelLv1_AnnotationModule(self.notebook))


	def panel_train(self,event):

		open_or_select_page(self.notebook,'Training Module',lambda:PanelLv1_TrainingModule(self.notebook))


	def panel_annotate(self,event):

		open_or_select_page(self.notebook,'Annotation Module',lambda:PanelLv1_AnnotationModule(self.notebook))


	def panel_merge(self,event):

		open_or_select_page(self.notebook,'Merge Datasets',lambda:PanelLv2_MergeDatasets(self.notebook))


	def panel_process(self,event):

		open_or_select_page(self.notebook,'Processing Module',lambda:PanelLv1_ProcessingModule(self.notebook))



class MainFrame(wx.Frame):

	def __init__(self):
		super().__init__(None,title='EZannot v'+str(__version__))
		self.SetSize((1080,600))

		self.aui_manager=wx.aui.AuiManager()
		self.aui_manager.SetManagedWindow(self)

		self.notebook=wx.aui.AuiNotebook(self)
		self.aui_manager.AddPane(self.notebook,wx.aui.AuiPaneInfo().CenterPane())
		self.notebook.Bind(wx.aui.EVT_AUINOTEBOOK_PAGE_CLOSE,self.on_page_close)

		self.welcome_panel=InitialPanel(self.notebook)
		self.notebook.AddPage(self.welcome_panel,HOME_TAB_TITLE,select=True)

		sizer=wx.BoxSizer(wx.VERTICAL)
		sizer.Add(self.notebook,1,wx.EXPAND)
		self.SetSizer(sizer)

		self.aui_manager.Update()
		self.Centre()
		self.Show()


	def on_page_close(self,event):

		if self.notebook.GetPageText(event.GetSelection())==HOME_TAB_TITLE:
			event.Veto()
			return
		event.Skip()



def main_window():

	app=wx.App()
	MainFrame()
	print('The user interface initialized!')
	app.MainLoop()


if __name__=='__main__':

	main_window()
