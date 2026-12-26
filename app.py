import sys,json,hashlib,os,time
from collections import OrderedDict
from PySide6.QtCore import QObject,Signal,QRunnable,QThreadPool,QSettings
from PySide6.QtCore import QSize,QRectF,QPointF,QEvent,QItemSelectionModel
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QListWidget,QListWidgetItem,QListView
from workspace import Histogram,Distribution,IMAGE_EXTS
from catalog import Catalog,metadata,field,signature,cached_thumbnail,read_xmp,write_xmp
from pathlib import Path
import numpy as np
from PySide6.QtCore import Qt,QTimer,QSignalBlocker
from PySide6.QtGui import QImage,QPixmap,QPainter,QColor,QPen
from PySide6.QtWidgets import QApplication,QMainWindow,QWidget,QVBoxLayout,QHBoxLayout,QGridLayout,QLabel,QPushButton,QComboBox,QSlider,QFileDialog,QMessageBox,QSizePolicy,QSpinBox,QDoubleSpinBox,QGroupBox,QSplitter,QScrollArea,QTabWidget,QCheckBox,QAbstractSpinBox,QLineEdit,QTextEdit,QPlainTextEdit,QAbstractItemView,QToolButton
from PIL import Image
import engine
import mask_studio as masks
import geometry
import cv2

PRESETS={
    'Analysis':['Original','Light / Fine','Color','Saliency Map','Space cues'],
    'Lighting':['Original','Contours / Medium','Gradient Flow / Medium','Light / Fine'],
    'Multi-scale':['Original','Contours / Fine','Contours / Medium','Contours / Coarse','Contours / Global'],
    'Color':['Original','Color','Hue','Chroma','Saliency Color'],
    'Space':['Original','Volume / Normal AI','Depth / AI','Contours / Medium'],
    'Relighting':['Original','Relighting / Clay','Volume / Normal AI','Depth / AI'],
    'Quick Look':['Original','Saliency Map','Saliency Light','Saliency Color'],
    'LOFE':['Original','Edges','LOFE candidates','Contours / Medium','Gradient Flow / Medium'],
    'Composition':['Original','Major Lines','Edge Direction','Saliency Map','Space cues'],
    'Develop':['Before','Original','Contours / Medium','Color'],
    'Compare':['Before','Original']
}
PRESET_HELP={
    'Analysis':'光・色彩・空間・視覚認知の総合観察',
    'Lighting':'明暗の遷移・明度勾配・階調構成',
    'Multi-scale':'同じ画像のL*構造を4段階の空間スケールで比較。固有色や照明の分離ではありません',
    'Color':'色面・色相・彩度・局所色差',
    'Space':'明度構造とAIによる表面法線・相対深度の比較。人間の知覚や実測形状ではありません',
    'Relighting':'推定法線による仮想照明。均一な拡散反射材質の陰影表示',
    'Quick Look':'撮影時の即時評価：総合・明度・色彩の局所コントラスト。視線計測ではありません',
    'LOFE':'境界の強弱の候補。境界所有の推定ではありません',
    'Composition':'線・方向・顕著性による構図観察の手掛かり',
    'Develop':'現像前後と構造変化',
    'Compare':'現像前後の比較',
    'Custom':'ユーザー設定'
}

# Keep legacy render modes available for old saved configurations.
DEFAULT_MODES={'Light':'Light / Fine','Contours':'Contours / Medium','Gradient Flow':'Gradient Flow / Medium'}
HIDDEN_MODES={m for m in engine.MODES if m=='Perception' or m.startswith('Tonal Zones')}
ALL_MODES=engine.MODES+list(geometry.MODES)
DISPLAY_MODES=[m for m in ALL_MODES if m not in HIDDEN_MODES]
# Put the preferred scale first within each group without removing the original modes.
for base,preferred in DEFAULT_MODES.items():
    DISPLAY_MODES.remove(preferred)
    DISPLAY_MODES.insert(DISPLAY_MODES.index(base),preferred)

def select_mode(combo,mode):
    if mode=='Perception':mode='Saliency Map'
    if mode not in ALL_MODES:return False
    if combo.findText(mode)<0:combo.addItem(mode)
    combo.setCurrentText(mode)
    return True

class JobSignals(QObject):
    finished=Signal(object,object,object)

class Job(QRunnable):
    def __init__(self,key,fn):
        super().__init__();self.key=key;self.fn=fn;self.signals=JobSignals()
    def run(self):
        try: result=self.fn();error=None
        except Exception as e:result=None;error=str(e)
        self.signals.finished.emit(self.key,result,error)

def decode_preview(p,mode='Neutral',ev=0.):
    start=time.perf_counter()
    full=engine.load_image(p,mode,ev);h,w=full.shape[:2]
    diagnostics=engine.clipping(full)
    return engine.preview(full,1200),w,h,(time.perf_counter()-start)*1000,diagnostics

class ResetSlider(QSlider):
    def __init__(self, default=0):
        super().__init__(Qt.Orientation.Horizontal); self.default=default
        self.setToolTip('ダブルクリックで初期値に戻す')
    def mouseDoubleClickEvent(self,e):
        if e.button()==Qt.MouseButton.LeftButton:
            self.setValue(self.default); self.sliderReleased.emit(); e.accept()
        else: super().mouseDoubleClickEvent(e)
    def keyPressEvent(self,e):
        if e.modifiers() & Qt.KeyboardModifier.ShiftModifier and e.key() in (Qt.Key.Key_Left,Qt.Key.Key_Right):
            self.setValue(self.value()+(10 if e.key()==Qt.Key.Key_Right else -10));e.accept()
        else: super().keyPressEvent(e)

class LightDial(QWidget):
    """Top-down lighting diagram. Azimuth zero is camera/front."""
    def __init__(self,az,el):
        super().__init__();self.az=az;self.el=el;self.setMinimumHeight(132);self.setMaximumHeight(164)
        self.setToolTip('クリック・ドラッグで光源の水平角を変更。高さは右の側面図またはElevationで変更。')
        az.valueChanged.connect(self.update);el.valueChanged.connect(self.update)
    def layout_geometry(self):
        w,h=self.width(),self.height()
        return w*.32,h*.47,min(w*.23,h*.32),w*.78,h*.47,min(w*.15,h*.30)
    def paintEvent(self,event):
        p=QPainter(self);p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(),QColor('#232528'))
        x,y,r,u,v,q=self.layout_geometry()
        p.setPen(QPen(QColor('#777b80'),1));p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(x,y),r,r);p.drawEllipse(QPointF(u,v),q,q)
        p.setPen(QPen(QColor('#484c50'),1))
        p.drawLine(QPointF(x-r,y),QPointF(x+r,y));p.drawLine(QPointF(x,y-r),QPointF(x,y+r))
        p.drawLine(QPointF(u-q,v),QPointF(u+q,v));p.drawLine(QPointF(u,v-q),QPointF(u,v+q))
        p.setPen(Qt.PenStyle.NoPen);p.setBrush(QColor('#9ca0a5'))
        p.drawEllipse(QPointF(x,y),10,10);p.drawEllipse(QPointF(u,v),8,8)
        p.drawRect(QRectF(x-9,y+r+7,18,9));p.drawRect(QRectF(u+q+5,v-4,10,8))
        a=np.deg2rad(self.az.value());e=np.deg2rad(self.el.value())
        for cx,cy,tx,ty in ((x,y,x+r*np.sin(a),y+r*np.cos(a)),(u,v,u+q*np.cos(e),v-q*np.sin(e))):
            p.setPen(QPen(QColor('#f4c66a'),1,Qt.PenStyle.DashLine));p.drawLine(QPointF(cx,cy),QPointF(tx,ty))
            p.setPen(Qt.PenStyle.NoPen);p.setBrush(QColor('#f4c66a'));p.drawEllipse(QPointF(tx,ty),7,7)
        p.setPen(QColor('#c5c8cc'))
        p.drawText(QRectF(0,1,self.width()*.64,18),Qt.AlignmentFlag.AlignCenter,'TOP / 水平角')
        p.drawText(QRectF(self.width()*.59,1,self.width()*.40,18),Qt.AlignmentFlag.AlignCenter,'SIDE / 高さ')
        p.drawText(QRectF(0,y+r+19,self.width()*.64,17),Qt.AlignmentFlag.AlignCenter,'CAMERA')
        p.drawText(QRectF(self.width()*.58,v+q+8,self.width()*.42,17),Qt.AlignmentFlag.AlignCenter,f'{self.el.value()}°')
        p.end()
    def move_light(self,pos):
        x,y,r,u,v,q=self.layout_geometry()
        if pos.x()<self.width()*.60:
            if np.hypot(pos.x()-x,pos.y()-y)>4:self.az.setValue(round(np.rad2deg(np.arctan2(pos.x()-x,pos.y()-y))))
        else:
            if np.hypot(pos.x()-u,pos.y()-v)>4:self.el.setValue(round(np.clip(np.rad2deg(np.arctan2(v-pos.y(),max(0,pos.x()-u))),-90,90)))
    def mousePressEvent(self,event):
        if event.button()==Qt.MouseButton.LeftButton:self.move_light(event.position());event.accept()
    def mouseMoveEvent(self,event):
        if event.buttons() & Qt.MouseButton.LeftButton:self.move_light(event.position());event.accept()

class View(QWidget):
    def __init__(self,owner):
        super().__init__();self.owner=owner;self.pix=None;self.last=None;self.roi_start=None;self.brush_last=None;self.setMinimumSize(80,80);self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    def image_rect(self):
        if not self.pix:return QRectF()
        s=min(self.width()/self.pix.width(),self.height()/self.pix.height())*self.owner.zoom
        w,h=self.pix.width()*s,self.pix.height()*s
        return QRectF(self.width()/2-w*(.5+self.owner.pan[0]),self.height()/2-h*(.5+self.owner.pan[1]),w,h)
    def normalized(self,pos):
        r=self.image_rect()
        if r.isEmpty():return None
        return (float(np.clip((pos.x()-r.x())/r.width(),0,1)),float(np.clip((pos.y()-r.y())/r.height(),0,1)))
    def paintEvent(self,event):
        p=QPainter(self);p.fillRect(self.rect(),QColor('#161616'))
        if self.pix:
            r=self.image_rect()
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            p.drawPixmap(r,self.pix,QRectF(self.pix.rect()))
            if self.owner.mask_overlay is not None and self.owner.mask_show.isChecked():
                p.drawPixmap(r,self.owner.mask_overlay,QRectF(self.owner.mask_overlay.rect()))
            if self.owner.poly_points:
                p.setPen(QPen(QColor('#63d7ed'),2))
                pts=[(r.x()+x*r.width(),r.y()+y*r.height()) for x,y in self.owner.poly_points]
                from PySide6.QtCore import QPointF
                for x,y in pts:p.drawEllipse(QPointF(x,y),3,3)
                p.setPen(QPen(QColor('#ffdc79'),2));p.drawEllipse(QPointF(*pts[0]),6,6)
                p.setPen(QPen(QColor('#63d7ed'),2))
                for a,b in zip(pts,pts[1:]):p.drawLine(QPointF(*a),QPointF(*b))
            box=self.owner.roi_draft if self.owner.roi_draft is not None else self.owner.roi
            if box is not None:
                x0,y0,x1,y1=box
                rr=QRectF(r.x()+x0*r.width(),r.y()+y0*r.height(),(x1-x0)*r.width(),(y1-y0)*r.height())
                p.save();p.setClipRect(r)
                p.setPen(QPen(QColor('#63d7ed'),2,Qt.PenStyle.DashLine));p.drawRect(rr)
                p.restore()
    def wheelEvent(self,e):
        self.owner.zoom=max(1,min(16,self.owner.zoom*1.2**(e.angleDelta().y()/120)));self.owner.repaint_views()
    def mousePressEvent(self,e):
        if e.button()!=Qt.MouseButton.LeftButton:return
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        if self.owner.roi_toggle.isChecked() and not self.owner.loading and self.owner.a is not None and self.image_rect().contains(e.position()):
            pos=self.normalized(e.position());tool=self.owner.mask_tool.currentText()
            if tool=='Rectangle':
                self.roi_start=pos;self.owner.roi_draft=(*pos,*pos);self.owner.repaint_views()
            elif tool in ('Brush','Eraser'):
                self.brush_last=pos;self.owner.paint_mask(pos,pos)
            elif tool=='Polygon':
                self.setFocus();pts=self.owner.poly_points
                r=self.image_rect()
                if len(pts)>=3 and np.hypot((pos[0]-pts[0][0])*r.width(),(pos[1]-pts[0][1])*r.height())<=12:
                    self.owner.finish_polygon()
                else:
                    pts.append(pos);self.owner.polygon_status();self.owner.repaint_views()
            elif tool=='Color range':self.owner.pick_color(pos)
        elif not self.owner.roi_toggle.isChecked():self.last=e.position()
    def mouseReleaseEvent(self,e):
        if self.brush_last is not None:
            self.brush_last=None;self.owner.mask_changed()
        if self.roi_start is not None:
            start=self.roi_start;self.roi_start=None
            end=self.normalized(e.position())
            self.owner.roi_draft=None
            if end is not None:
                x0,x1=sorted((start[0],end[0]));y0,y1=sorted((start[1],end[1]))
                if x1-x0>=.005 and y1-y0>=.005:self.owner.set_roi((x0,y0,x1,y1))
            self.owner.repaint_views()
        self.last=None
    def mouseMoveEvent(self,e):
        if self.brush_last is not None:
            pos=self.normalized(e.position())
            if pos is not None:self.owner.paint_mask(self.brush_last,pos);self.brush_last=pos
        elif self.roi_start is not None:
            end=self.normalized(e.position())
            if end is not None:
                x0,x1=sorted((self.roi_start[0],end[0]));y0,y1=sorted((self.roi_start[1],end[1]));self.owner.roi_draft=(x0,y0,x1,y1);self.owner.repaint_views()
        elif self.last is not None and self.pix:
            d=e.position()-self.last;self.last=e.position();r=self.image_rect()
            self.owner.pan=np.clip(self.owner.pan-np.array([d.x()/r.width(),d.y()/r.height()]),-.5,.5);self.owner.repaint_views()
    def mouseDoubleClickEvent(self,e):
        if self.owner.roi_toggle.isChecked() and self.owner.mask_tool.currentText()=='Polygon':
            if self.image_rect().contains(e.position()) and self.owner.poly_points:
                pos=self.normalized(e.position());pts=self.owner.poly_points
                if pos!=pts[-1] and np.linalg.norm(np.asarray(pos)-pts[-1])>.002:pts.append(pos)
                self.owner.finish_polygon()
            e.accept()
        elif not self.owner.roi_toggle.isChecked():self.owner.zoom=1;self.owner.pan=np.zeros(2);self.owner.repaint_views()
    def keyPressEvent(self,e):
        if self.owner.roi_toggle.isChecked() and self.owner.mask_tool.currentText()=='Polygon':
            if e.key() in (Qt.Key.Key_Return,Qt.Key.Key_Enter):self.owner.finish_polygon();e.accept();return
            if e.key()==Qt.Key.Key_Escape:self.owner.cancel_polygon();e.accept();return
            if e.key()==Qt.Key.Key_Backspace and self.owner.poly_points:
                self.owner.poly_points.pop();self.owner.polygon_status();self.owner.repaint_views();e.accept();return
        super().keyPressEvent(e)
    def image(self,a):
        a=np.ascontiguousarray(a);h,w=a.shape[:2];self.pix=QPixmap.fromImage(QImage(a.data,w,h,a.strides[0],QImage.Format.Format_RGB888).copy());self.update()

class Window(QMainWindow):
    def __init__(self):
        super().__init__();self.setWindowTitle('TakaLab 0.3.7.3.1 | Rating & Relighting');self.resize(1500,850);self.a=None;self.path=None;self.zoom=1;self.pan=np.zeros(2);self.history=[];self.idx=0;self.images=[];self.controls={};self.panels=[];self.roi=None;self.roi_draft=None;self.mask_data=None;self.mask_bank={};self.mask_overlay=None;self.poly_points=[];self.session=Catalog();self.settings=QSettings('TakaLab','TakaLab');self.switching=False;self.preview_cache=OrderedDict();self.analysis_key=None;self.analysis_cache={};self.support=None;self.load_token=0;self.pending=None;self.loading=False;self.thumb_busy=False;self.catalog_token=0;self.thumb_cache=OrderedDict();self.load_pool=QThreadPool(self);self.load_pool.setMaxThreadCount(1);self.thumb_pool=QThreadPool(self);self.thumb_pool.setMaxThreadCount(1);self.meta_pool=QThreadPool(self);self.meta_pool.setMaxThreadCount(1);self.meta_busy=False;self.meta_index=0;self.geometry_pool=QThreadPool(self);self.geometry_pool.setMaxThreadCount(1);self.geometry_busy=False;self.geometry_result=None;self.geometry_key=None;self.geometry_cache=OrderedDict();self.geometry_revision=0
        root=QWidget();self.setCentralWidget(root);v=QVBoxLayout(root);bar=QHBoxLayout();v.addLayout(bar)
        for title,entries in [('ファイル',[('開く',self.open,'Ctrl+O'),('フォルダ',self.open_folder,'Ctrl+Shift+O'),('サンプル画像',self.demo,''),('設定保存',self.save_project,'Ctrl+S'),('設定読込',self.load_project,''),('現像出力',self.export,''),('比較保存',self.compare,'')]),('編集',[('Undo',lambda:self.undo(-1),'Ctrl+Z'),('Redo',lambda:self.undo(1),'Ctrl+Y'),('Reset',self.reset,'')]),('表示',[('Workspace設定',self.preset_menu,''),('初期表示',self.default_menu,'')])]:
            menu=self.menuBar().addMenu(title)
            for label,fn,shortcut in entries:
                action=menu.addAction(label);action.triggered.connect(fn)
                if shortcut:action.setShortcut(shortcut)
        for name,fn in [('開く',self.open),('フォルダ',self.open_folder),('サンプル画像',self.demo),('現像出力',self.export)]:
            b=QPushButton(name);b.clicked.connect(fn);bar.addWidget(b)
        self.layout_mode=QComboBox();self.layout_mode.addItems(['5','4','2','1']);bar.addWidget(QLabel('画面数'));bar.addWidget(self.layout_mode);self.layout_mode.currentTextChanged.connect(self.layout_views)
        info_row=QHBoxLayout();v.addLayout(info_row)
        self.info=QLabel('画像を開いてください');info_row.addWidget(self.info,1)
        info_row.addWidget(QLabel('Rating'))
        self.rating_buttons={}
        for n,label in [(-1,'×'),(0,'0'),(1,'☆'),(2,'☆'),(3,'☆'),(4,'☆'),(5,'☆')]:
            button=QToolButton();button.setText(label);button.setEnabled(False);button.setToolTip('Reject (X)' if n==-1 else f'Rating {n} ({n})')
            button.clicked.connect(lambda checked=False,n=n:self.set_rating(n));info_row.addWidget(button);self.rating_buttons[n]=button
        self.auto_advance=QCheckBox('自動送り');self.auto_advance.setToolTip('評価後、次の表示対象写真へ移動');info_row.addWidget(self.auto_advance)
        self.horizontal=QSplitter(Qt.Orientation.Horizontal);v.addWidget(self.horizontal,1)
        self.vertical=QSplitter(Qt.Orientation.Vertical)
        canvas=QWidget();self.grid=QGridLayout(canvas);self.grid.setContentsMargins(0,0,0,0);self.vertical.addWidget(canvas)
        self.workspace=QComboBox();self.workspace.addItems(['Custom',*PRESETS]);bar.addWidget(self.workspace);self.workspace.currentTextChanged.connect(self.change_workspace)
        bar.addStretch(1)
        self.toggle=QPushButton('調整パネルを隠す');self.toggle.setCheckable(True);bar.addWidget(self.toggle);self.toggle.toggled.connect(self.toggle_controls)
        for mode in ['Original','Light / Fine','Color','Saliency Map','Space cues']:
            panel=QWidget();pv=QVBoxLayout(panel);pv.setContentsMargins(0,0,0,0);combo=QComboBox();combo.addItems(DISPLAY_MODES);combo.setCurrentText(mode);pv.addWidget(combo);view=View(self);pv.addWidget(view,1);opacity=self.make_slider(pv,"Overlay %",0,100,100);combo.currentTextChanged.connect(self.schedule);opacity.valueChanged.connect(self.schedule);self.panels.append((panel,combo,view,opacity))
        self.bottom=QWidget();self.bottom.setMinimumWidth(265);bv=QVBoxLayout(self.bottom);bv.setContentsMargins(4,4,4,4)
        bv.addWidget(QLabel('Histogram'));self.histogram=Histogram();bv.addWidget(self.histogram)
        self.hist_mode=QComboBox();self.hist_mode.addItems(['RGB','L*']);self.hist_mode.currentTextChanged.connect(self.histogram.set_mode);bv.addWidget(self.hist_mode)
        hr=QHBoxLayout();bv.addLayout(hr);self.hist_scale=QComboBox();self.hist_scale.addItems(['Linear','Log']);self.hist_scale.currentTextChanged.connect(self.histogram.set_scale);hr.addWidget(self.hist_scale);self.hist_stage=QComboBox();self.hist_stage.addItems(['Developed','Decoded']);self.hist_stage.currentTextChanged.connect(self.update_histogram);hr.addWidget(self.hist_stage)
        self.tabs=QTabWidget();bv.addWidget(self.tabs,1);self.tab_layouts={}
        for name in ('Analysis','Develop','Mask','Space','Relight','Info'):
            scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setFrameShape(QScrollArea.Shape.NoFrame);body=QWidget();scroll.setWidget(body);layout=QVBoxLayout(body);layout.setContentsMargins(2,4,2,4);self.tabs.addTab(scroll,name);self.tab_layouts[name]=layout
        analysis=self.tab_layouts['Analysis'];region=self.tab_layouts['Mask'];info=self.tab_layouts['Info'];groups=self.tab_layouts['Develop']
        self.clip_label=QLabel('Clipping: —');self.clip_label.setWordWrap(True);analysis.addWidget(self.clip_label);self.clip_label.setToolTip('Endpoint occupancy, not raw sensor saturation. Decoded: full-size RGB. Developed: preview RGB.')
        rr=QHBoxLayout();region.addLayout(rr);self.roi_toggle=QPushButton('マスク編集');self.roi_toggle.setCheckable(True);rr.addWidget(self.roi_toggle);clear_roi=QPushButton('全体');clear_roi.clicked.connect(lambda:self.set_roi(None));rr.addWidget(clear_roi)
        self.mask_show=QPushButton('Overlay');self.mask_show.setCheckable(True);self.mask_show.setChecked(True);self.mask_show.toggled.connect(lambda _:self.repaint_views());region.addWidget(self.mask_show)
        self.mask_tool=QComboBox();self.mask_tool.addItems(['Rectangle','Brush','Eraser','Polygon','Color range']);region.addWidget(self.mask_tool);self.mask_tool.currentTextChanged.connect(lambda _:self.cancel_polygon())
        self.mask_combine=QComboBox();self.mask_combine.addItems(['Replace','Add','Subtract','Intersect']);region.addWidget(self.mask_combine)
        self.brush_radius=QSpinBox();self.brush_radius.setRange(1,200);self.brush_radius.setValue(25);self.brush_radius.setPrefix('Brush radius: ');self.brush_radius.setSuffix(' px');region.addWidget(self.brush_radius)
        pr=QHBoxLayout();region.addLayout(pr)
        for label,fn in [('多角形確定',self.finish_polygon),('取消',self.cancel_polygon),('反転',self.invert_mask)]:
            button=QPushButton(label);button.clicked.connect(fn);pr.addWidget(button)
        region.addWidget(QLabel('L* range'))
        lr=QHBoxLayout();region.addLayout(lr);self.mask_low=QSpinBox();self.mask_low.setRange(0,100);lr.addWidget(self.mask_low);self.mask_high=QSpinBox();self.mask_high.setRange(0,100);self.mask_high.setValue(50);lr.addWidget(self.mask_high)
        button=QPushButton('明度範囲を適用');button.clicked.connect(self.apply_light_range);region.addWidget(button)
        self.mask_tolerance=QSpinBox();self.mask_tolerance.setRange(1,150);self.mask_tolerance.setValue(20);self.mask_tolerance.setPrefix('色差 ΔE76: ');region.addWidget(self.mask_tolerance)
        self.mask_names=QComboBox();region.addWidget(self.mask_names)
        mr=QHBoxLayout();region.addLayout(mr)
        for label,fn in [('保存',self.save_mask),('読込',self.load_mask),('削除',self.delete_mask)]:
            button=QPushButton(label);button.clicked.connect(fn);mr.addWidget(button)
        self.polygon_label=QLabel('');self.polygon_label.setWordWrap(True);region.addWidget(self.polygon_label)
        self.roi_label=QLabel('Mask: Full image');region.addWidget(self.roi_label)
        region_hint=QLabel('編集ONで描画。Polygonは始点クリック・Enter・ダブルクリック・多角形確定で閉じる。Escで取消、Backspaceで頂点を戻す。Color rangeは画像上をクリック。Brush/Eraserは直接加筆・消去。範囲選択は現像済みプレビューの固定マスクを生成。');region_hint.setWordWrap(True);region.addWidget(region_hint)
        self.region_summary=QLabel('No image');self.region_summary.setWordWrap(True);region.addWidget(self.region_summary)
        self.distribution=Distribution();analysis.addWidget(self.distribution)
        space=self.tab_layouts['Space']
        space.addWidget(QLabel('GEOMETRY ESTIMATION'))
        self.geometry_backend=QComboBox();self.geometry_backend.addItems(['MoGe-2','Depth Anything V2 Small']);space.addWidget(self.geometry_backend)
        self.geometry_device=QComboBox();self.geometry_device.addItems(['Auto','CPU','CUDA']);space.addWidget(self.geometry_device)
        self.geometry_source=QComboBox();self.geometry_source.addItems(['Developed','Decoded']);space.addWidget(self.geometry_source)
        self.geometry_run=QPushButton('Geometry解析');space.addWidget(self.geometry_run);self.geometry_run.clicked.connect(self.run_geometry)
        self.geometry_status=QLabel('Not computed');self.geometry_status.setWordWrap(True);space.addWidget(self.geometry_status)
        gh=QLabel('Depth: 白=手前、黒=奥（画像ごとに正規化）\nVolume: RGBで表面法線を表示（MoGe-2のみ）\nAI推定値は実測形状や人間の知覚ではありません。モデル初回取得には通信が必要です。');gh.setWordWrap(True);details=QToolButton();details.setText('解析の説明 ▸');details.setCheckable(True);space.addWidget(details);space.addWidget(gh);gh.hide();details.toggled.connect(gh.setVisible);details.toggled.connect(lambda on:details.setText('解析の説明 ▾' if on else '解析の説明 ▸'))
        go_light=QPushButton('仮想照明を表示 / Relighting');space.addWidget(go_light);go_light.clicked.connect(self.show_relighting)
        for control in (self.geometry_backend,self.geometry_device,self.geometry_source):control.currentTextChanged.connect(self.geometry_settings_changed)
        relight=self.tab_layouts['Relight']
        relight.addWidget(QLabel('VIRTUAL LIGHT / CLAY'))
        show_clay=QPushButton('仮想照明を表示 / Relighting');relight.addWidget(show_clay);show_clay.clicked.connect(self.show_relighting)
        self.relight_run=QPushButton('Geometry解析 / MoGe-2');relight.addWidget(self.relight_run);self.relight_run.clicked.connect(self.run_relight_geometry)
        self.clay_hint=QLabel('Relightingを表示して、MoGe-2でGeometry解析してください。');self.clay_hint.setWordWrap(True);relight.addWidget(self.clay_hint)
        self.light_az=self.make_slider(relight,'Azimuth °',-180,180,-45)
        self.light_el=self.make_slider(relight,'Elevation °',-90,90,35)
        self.light_fill=self.make_slider(relight,'Fill %',0,100,15)
        self.light_key=self.make_slider(relight,'Key %',0,100,85)
        relight.insertWidget(1,LightDial(self.light_az,self.light_el))
        for sl in (self.light_az,self.light_el,self.light_fill,self.light_key):sl.valueChanged.connect(self.schedule)
        lights=QComboBox();lights.addItems(['Custom / choose preset','Front','Left 45°','Right 45°','Side left','Side right','Top','Under']);relight.insertWidget(2,lights)
        def light_preset(i):
            presets=[None,(0,0),(-45,45),(45,45),(-90,0),(90,0),(0,90),(0,-45)]
            if presets[i] is not None:
                az,el=presets[i];self.light_az.setValue(az);self.light_el.setValue(el)
                self.light_fill.setValue(15);self.light_key.setValue(85)
                lights.setCurrentIndex(0)
        lights.currentIndexChanged.connect(light_preset)
        lh=QLabel('Relighting Workspace: MoGe-2の推定法線を再利用。光源操作でAI再推論は行いません。投影影・鏡面反射・材質推定なし。');lh.setWordWrap(True);relight.addWidget(lh)
        self.info_detail=QLabel('画像を開いてください');self.info_detail.setWordWrap(True);self.info_detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse);info.addWidget(self.info_detail)
        self.info_exif=QLabel('EXIF');self.info_exif.setWordWrap(True);self.info_exif.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse);info.addWidget(self.info_exif)
        self.info_perf=QLabel('');self.info_perf.setWordWrap(True);info.addWidget(self.info_perf)
        raw_group=QGroupBox('RAW DECODE');rg=QVBoxLayout(raw_group);groups.addWidget(raw_group);self.raw_mode=QComboBox();self.raw_mode.addItems(engine.RAW_MODES);rg.addWidget(self.raw_mode);self.raw_ev=QDoubleSpinBox();self.raw_ev.setRange(-2,3);self.raw_ev.setDecimals(2);self.raw_ev.setSingleStep(.25);self.raw_ev.setSuffix(' EV (RAW)');rg.addWidget(self.raw_ev);rb=QPushButton('RAW設定を適用');rg.addWidget(rb);rb.clicked.connect(self.redecode);self.decode_settings=('Neutral',0.);self.decode_clip=None;self.developed=None
        specs=[('LIGHT / TONE',[('exposure','Exposure (EV)'),('contrast','Contrast'),('highlights','Highlights'),('shadows','Shadows'),('black','Black point'),('white','White point')]),('COLOR',[('temperature','Temperature'),('tint','Tint'),('saturation','Saturation'),('vibrance','Vibrance')]),('CURVE',[('curve','S curve')]),('VISUALIZATION',[])]
        for title,items in specs:
            g=QGroupBox(title);g.setCheckable(True);g.setChecked(True);outer=QVBoxLayout(g);inner=QWidget();gl=QVBoxLayout(inner);outer.addWidget(inner);g.toggled.connect(inner.setVisible);(analysis if title=='VISUALIZATION' else groups).addWidget(g)
            for key,name in items:
                lim=500 if key=='exposure' else 100
                sl=self.make_slider(gl,name,-lim,lim,engine.DEFAULTS[key]);self.controls[key]=sl;sl.valueChanged.connect(self.schedule);sl.sliderReleased.connect(self.record)
            if title=='VISUALIZATION':
                self.interval=self.make_slider(gl,'Contour interval',2,25,10)
                self.threshold=self.make_slider(gl,'LOFE threshold',5,90,25)
                self.smooth=self.make_slider(gl,'Contour smoothing',0,8,2)
                self.linewidth=self.make_slider(gl,'Contour width',1,5,1)
                self.flow=self.make_slider(gl,'Flow density',10,40,25)
                self.arrow=self.make_slider(gl,'Arrow width',1,5,2)
                for sl in (self.interval,self.threshold,self.smooth,self.linewidth,self.flow,self.arrow):sl.valueChanged.connect(self.schedule)
        for layout in self.tab_layouts.values():layout.addStretch(1)
        self.tabs.currentChanged.connect(self.on_tool_tab_changed)
        self.horizontal.addWidget(self.bottom);self.horizontal.addWidget(self.vertical);self.horizontal.setStretchFactor(0,0);self.horizontal.setStretchFactor(1,1);self.horizontal.setSizes([320,1180])
        self.catalog=QWidget();cl=QVBoxLayout(self.catalog);cl.setContentsMargins(0,0,0,0);cb=QHBoxLayout();cl.addLayout(cb);self.catalog_label=QLabel('Catalog');cb.addWidget(self.catalog_label);self.star=QComboBox();self.star.addItems(['Reject','0 ★','1 ★','2 ★','3 ★','4 ★','5 ★']);self.star.setCurrentIndex(1);cb.addWidget(self.star);self.star.currentIndexChanged.connect(self.rate_current);self.filter=QComboBox();self.filter.addItems(['All','Unrated','1+ ★','2+ ★','3+ ★','4+ ★','5 ★','Reject']);cb.addWidget(self.filter);self.filter.currentIndexChanged.connect(self.filter_items);cb.addStretch();self.thumb_size=self.make_slider(cb,'Size',80,220,120);self.thumb_size.valueChanged.connect(self.resize_thumbs)
        self.strip=QListWidget();self.strip.setViewMode(QListView.ViewMode.IconMode);self.strip.setFlow(QListView.Flow.LeftToRight);self.strip.setWrapping(False);self.strip.setResizeMode(QListView.ResizeMode.Adjust);self.strip.setMovement(QListView.Movement.Static);self.strip.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection);self.strip.setHorizontalScrollMode(QListWidget.ScrollMode.ScrollPerPixel);self.strip.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff);self.strip.setIconSize(QSize(120,90));cl.addWidget(self.strip,1);self.strip.currentItemChanged.connect(self.select_thumb)
        mb=QHBoxLayout();cl.addLayout(mb);self.meta_label=QLabel('EXIF');mb.addWidget(self.meta_label,1);self.xmp_import=QPushButton('XMP読込');mb.addWidget(self.xmp_import);self.xmp_import.clicked.connect(self.import_rating);self.xmp_export=QPushButton('XMP出力');mb.addWidget(self.xmp_export);self.xmp_export.clicked.connect(self.export_rating)
        self.vertical.addWidget(self.catalog);self.vertical.setStretchFactor(0,1);self.vertical.setStretchFactor(1,0);self.vertical.setSizes([650,180]);self.catalog_toggle=QPushButton('Catalog');self.catalog_toggle.setCheckable(True);self.catalog_toggle.setChecked(True);bar.addWidget(self.catalog_toggle);self.catalog_toggle.toggled.connect(self.catalog.setVisible)
        self.meta_timer=QTimer(self);self.meta_timer.timeout.connect(self.fill_meta);self.thumb_timer=QTimer(self);self.thumb_timer.timeout.connect(self.fill_thumb);self.timer=QTimer(self);self.timer.setSingleShot(True);self.timer.timeout.connect(self.refresh);self.migrate_workspace_names();self.restore_defaults();QApplication.instance().installEventFilter(self);self.setStyleSheet('QPushButton {padding:5px;} QGroupBox {font-weight:bold; margin-top:10px; padding-top:8px;} QGroupBox::title {subcontrol-origin:margin; left:8px;} QSpinBox {padding:2px;} QSplitter::handle {background:#505050;}')
    def on_tool_tab_changed(self,index):
        if self.tabs.tabText(index)!='Mask':self.roi_toggle.setChecked(False);self.cancel_polygon()
    def capture_workspace(self):
        return {'workspace':self.workspace.currentText(),'layout':self.layout_mode.currentText(),'modes':[c.currentText() for _,c,_,_ in self.panels],'opacity':[o.value() for _,_,_,o in self.panels],'histogram':self.hist_mode.currentText()}
    def read_workspace(self,key):
        try:
            data=json.loads(self.settings.value(key,'{}',type=str))
            return data if isinstance(data,dict) else {}
        except (ValueError,TypeError):return {}
    def save_workspace(self,key):
        self.settings.setValue(key,json.dumps(self.capture_workspace()));self.settings.sync()
        if self.settings.status()!=QSettings.Status.NoError:QMessageBox.warning(self,'Workspace','設定を保存できませんでした')
        else:self.statusBar().showMessage('Workspaceを保存しました',4000)
    def preset_menu(self):
        name=self.workspace.currentText();key='presets/'+name
        dialog=QMessageBox(self);dialog.setWindowTitle('Workspace設定');dialog.setText(name+' | '+PRESET_HELP.get(name,''))
        save=dialog.addButton('現在の構成を保存',QMessageBox.ButtonRole.AcceptRole)
        reset=dialog.addButton('標準構成に戻す',QMessageBox.ButtonRole.ResetRole)
        dialog.addButton(QMessageBox.StandardButton.Cancel);dialog.exec()
        if dialog.clickedButton()==save:self.save_workspace(key)
        elif dialog.clickedButton()==reset:
            self.settings.remove(key);self.settings.sync();self.change_workspace(name)
    def default_menu(self):
        dialog=QMessageBox(self)
        dialog.setWindowTitle('初期表示設定')
        dialog.setText('起動時の解析画面を設定します。現在の画面数・各画面の解析モード・Overlay・ヒストグラム種類を保存できます。')
        save=dialog.addButton('現在の表示を保存',QMessageBox.ButtonRole.AcceptRole)
        restore=dialog.addButton('保存済みの表示に戻す',QMessageBox.ButtonRole.ActionRole)
        reset=dialog.addButton('工場出荷時の設定',QMessageBox.ButtonRole.ResetRole)
        dialog.addButton(QMessageBox.StandardButton.Cancel)
        dialog.exec()
        clicked=dialog.clickedButton()
        if clicked==save:
            data=self.capture_workspace()
            self.settings.setValue('startup/workspace',json.dumps(data))
            self.settings.sync()
            if self.settings.status()!=QSettings.Status.NoError:
                QMessageBox.warning(self,'初期表示','設定を保存できませんでした')
            else:self.statusBar().showMessage('初期表示を保存しました',4000)
        elif clicked==restore:self.restore_defaults()
        elif clicked==reset:
            self.settings.remove('startup/workspace');self.settings.sync();self.restore_defaults()
    def migrate_workspace_names(self):
        old='presets/Perception';new='presets/Quick Look'
        if not self.settings.value('migration/quick-look-v1',False,type=bool):
            if not self.settings.contains(new) and self.settings.contains(old):
                self.settings.setValue(new,self.settings.value(old))
            self.settings.setValue('migration/quick-look-v1',True)
            self.settings.sync()
    def restore_defaults(self):
        self.apply_workspace(self.read_workspace('startup/workspace'))
    def apply_workspace(self,data):
        base={'layout':'5','modes':['Original','Light / Fine','Color','Saliency Map','Space cues'],'opacity':[100]*5,'histogram':'RGB'}
        layout=data.get('layout',base['layout'])
        modes=data.get('modes',base['modes'])
        opacity=data.get('opacity',base['opacity'])
        if not isinstance(modes,list):modes=base['modes']
        if not isinstance(opacity,list):opacity=base['opacity']
        name=data.get('workspace','Custom');name='Quick Look' if name=='Perception' else name;name=name if name in PRESET_HELP else 'Custom'
        with QSignalBlocker(self.workspace):self.workspace.setCurrentText(name)
        self.workspace.setToolTip(PRESET_HELP[name])
        if name in ('Space','Relighting'):self.tabs.setCurrentIndex(4 if name=='Relighting' else 3)
        with QSignalBlocker(self.layout_mode):self.layout_mode.setCurrentText(layout if layout in ('1','2','4','5') else '5')
        for i,(_,combo,_,sl) in enumerate(self.panels):
            m=modes[i] if i<len(modes) else base['modes'][i]
            with QSignalBlocker(combo):select_mode(combo,m if m in ALL_MODES else base['modes'][i])
            try:o=int(opacity[i])
            except (IndexError,ValueError,TypeError):o=100
            sl.setValue(max(0,min(100,o)))
        h=data.get('histogram','RGB')
        self.hist_mode.setCurrentText(h if h in ('RGB','L*') else 'RGB')
        self.layout_views()
    def make_slider(self,layout,name,lo,hi,default):
        row=QHBoxLayout();label=QLabel(name);label.setMinimumWidth(90);row.addWidget(label)
        sl=ResetSlider(default);sl.setRange(lo,hi);sl.setValue(default);row.addWidget(sl,1)
        if name=='Exposure (EV)':
            num=QDoubleSpinBox();num.setDecimals(2);num.setSingleStep(.01);num.setRange(lo/100,hi/100);num.setValue(default/100);num.setFixedWidth(72);num.setKeyboardTracking(False);row.addWidget(num);sl.valueChanged.connect(lambda v:num.setValue(v/100));num.valueChanged.connect(lambda v:sl.setValue(round(v*100)))
        else:
            num=QSpinBox();num.setRange(lo,hi);num.setValue(default);num.setFixedWidth(58);num.setKeyboardTracking(False);row.addWidget(num);sl.valueChanged.connect(num.setValue);num.valueChanged.connect(sl.setValue)
        num.editingFinished.connect(sl.sliderReleased.emit);layout.addLayout(row);return sl
    def toggle_controls(self,hidden):
        self.bottom.setVisible(not hidden);self.toggle.setText('調整パネルを表示' if hidden else '調整パネルを隠す')
    def show_relighting(self,*_):
        # Explicit display action must not restore an old custom preset without Clay.
        self.apply_workspace({'workspace':'Relighting','layout':'4','modes':list(PRESETS['Relighting']),'opacity':[100]*5,'histogram':self.hist_mode.currentText()})
        self.tabs.setCurrentIndex(4)
        self.schedule()
    def change_workspace(self,name):
        if name in ('Space','Relighting'):self.tabs.setCurrentIndex(4 if name=='Relighting' else 3)
        self.workspace.setToolTip(PRESET_HELP.get(name,''))
        saved=self.read_workspace('presets/'+name)
        if saved and name=='Relighting':
            modes=saved.get('modes',[]);n=saved.get('layout','4')
            if not isinstance(modes,list) or n not in ('1','2','4','5') or 'Relighting / Clay' not in modes[:int(n)]:
                self.show_relighting();return
        if saved:
            self.apply_workspace({**saved,'workspace':name})
        elif name in PRESETS:
            modes=PRESETS[name]
            self.apply_workspace({'workspace':name,'layout':str(len(modes)),'modes':modes,'opacity':[100]*5,'histogram':'RGB'})
        elif name=='Custom':
            self.apply_workspace({'workspace':'Custom'})
    def layout_views(self,*_):
        n=int(self.layout_mode.currentText())
        if hasattr(self,'view_split'):
            for panel,*_ in self.panels: panel.setParent(self.grid.parentWidget())
            self.grid.removeWidget(self.view_split);self.view_split.deleteLater()
        self.view_split=QSplitter(Qt.Orientation.Vertical if n==4 else Qt.Orientation.Horizontal);self.grid.addWidget(self.view_split,0,0)
        rows=[]
        if n==4:
            for _ in range(2):
                row=QSplitter(Qt.Orientation.Horizontal);self.view_split.addWidget(row);rows.append(row)
        for i,(panel,*_) in enumerate(self.panels):
            if i<n:(rows[i//2] if n==4 else self.view_split).addWidget(panel)
            panel.setVisible(i<n)
        self.view_split.setSizes([500,500] if n==4 else [1000//n]*n)
        for row in rows:row.setSizes([500,500])
        self.schedule()
    def repaint_views(self):
        for _,_,view,_ in self.panels:view.update()
    def schedule(self,*_):
        if hasattr(self,'timer') and self.a is not None and not self.switching and not self.loading:self.timer.start(60)
    def params(self):return {k:s.value() for k,s in self.controls.items()}
    def record(self):
        p=self.params()
        if not self.history or p!=self.history[self.idx]:self.history=self.history[:self.idx+1]+[p];self.idx=len(self.history)-1
    def apply(self,p):
        for k,s in self.controls.items():s.setValue(int(p.get(k,0)))
        self.schedule()
    def reset(self):self.apply(engine.DEFAULTS);self.record()
    def undo(self,d):
        if not self.history:return
        if d<0:self.record()
        self.idx=max(0,min(len(self.history)-1,self.idx+d));self.apply(self.history[self.idx])
    def open(self):
        p,_=QFileDialog.getOpenFileName(self,'画像選択','','Images (*.cr3 *.CR3 *.cr2 *.raf *.RAF *.dng *.nef *.arw *.jpg *.jpeg *.JPG *.png *.tif *.tiff *.TIF *.TIFF);;All files (*)')
        if p:self.open_paths([p],p)
    def open_folder(self):
        p=QFileDialog.getExistingDirectory(self,'撮影フォルダ')
        if p:
            paths=sorted((str(x) for x in Path(p).iterdir() if x.is_file() and x.suffix.lower() in IMAGE_EXTS),key=str.casefold)
            if paths:self.open_paths(paths,paths[0])
            else:QMessageBox.information(self,'Catalog','対応画像がありません')
    def resize_thumbs(self,n):
        self.strip.setIconSize(QSize(n,round(n*.75)))
    def open_paths(self,paths,selected):
        self.catalog_token+=1;self.thumb_timer.stop();self.meta_timer.stop();self.meta_index=0;self.strip.blockSignals(True);self.strip.setUpdatesEnabled(False);self.strip.clear()
        for p in paths:
            item=QListWidgetItem(Path(p).name);item.setData(Qt.ItemDataRole.UserRole,str(Path(p).resolve()));item.setToolTip(p);self.strip.addItem(item);self.decorate(item)
        self.strip.setUpdatesEnabled(True);self.strip.blockSignals(False);self.catalog_label.setText(f'Catalog | {len(paths)} images');self.strip.setCurrentRow(paths.index(selected));self.thumb_index=0;self.thumb_timer.start(20);self.meta_timer.start(80);self.filter_items()
    def fill_thumb(self):
        if self.thumb_busy or self.loading:return
        if self.thumb_index>=self.strip.count():self.thumb_timer.stop();return
        item=self.strip.item(self.thumb_index);self.thumb_index+=1
        p=item.data(Qt.ItemDataRole.UserRole)
        key=(self.catalog_token,self.thumb_index-1,p)
        if p in self.thumb_cache:
            self.thumb_done(key,self.thumb_cache[p],None);return
        self.thumb_busy=True
        job=Job(key,lambda:cached_thumbnail(p));job.signals.finished.connect(self.thumb_done);self.thumb_pool.start(job)
    def thumb_done(self,key,a,error):
        self.thumb_busy=False
        token,i,p=key
        if error or a is None:return
        self.thumb_cache[p]=a;self.thumb_cache.move_to_end(p)
        while len(self.thumb_cache)>512:self.thumb_cache.popitem(last=False)
        if token!=self.catalog_token or i>=self.strip.count():return
        item=self.strip.item(i)
        if item.data(Qt.ItemDataRole.UserRole)!=p:return
        h,w=a.shape[:2];item.setIcon(QIcon(QPixmap.fromImage(QImage(a.data,w,h,a.strides[0],QImage.Format.Format_RGB888).copy())))
    def decorate(self,item):
        p=item.data(Qt.ItemDataRole.UserRole);n=self.session.stars(p)
        item.setText(Path(p).name+(' | Reject' if n<0 else ' | '+'★'*n if n else ''))
    def filter_items(self,*_):
        i=self.filter.currentIndex()
        for j in range(self.strip.count()):
            item=self.strip.item(j);n=self.session.stars(item.data(Qt.ItemDataRole.UserRole))
            item.setHidden(not (i==0 or (i==1 and n==0) or (i==7 and n==-1) or (2<=i<=6 and n>=i-1)))
    def update_metadata_ui(self):
        if not self.path:return
        d=self.session.meta(self.path)
        labels=['Model','LensModel','FocalLength','FNumber','ISO','ExposureTime','DateTimeOriginal']
        self.meta_label.setText(' | '.join(f'{k}: {field(d,k)}' for k in labels if field(d,k) is not None) or 'EXIF unavailable / pending')
        self.info_exif.setText('\n'.join(f'{k}: {v}' for k,v in d.items()) or 'EXIF unavailable / pending')
        self.sync_rating()
    def sync_rating(self):
        n=self.session.stars(self.path) if self.path else 0
        with QSignalBlocker(self.star):self.star.setCurrentIndex(n+1)
        for value,button in self.rating_buttons.items():
            button.setEnabled(bool(self.path) and not self.loading)
            button.setText(('★' if 0<value<=n else '☆') if value>0 else ('×' if value==-1 else '0'))
            button.setStyleSheet('color:#e8b84d;' if 0<value<=n else 'color:#ef7777;' if value==-1 and n==-1 else 'font-weight:bold;' if value==0 and n==0 else '')
    def rate_current(self,i):
        self.set_rating(i-1)
    def visible_neighbor(self,step):
        rows=[j for j in range(self.strip.count()) if not self.strip.item(j).isHidden()]
        row=next((j for j in range(self.strip.count()) if self.strip.item(j).data(Qt.ItemDataRole.UserRole)==self.path),self.strip.currentRow())
        candidates=[j for j in rows if (j>row if step>0 else j<row)]
        return (min(candidates) if step>0 else max(candidates)) if candidates else None
    def navigate_photo(self,step):
        if self.loading:return
        row=self.visible_neighbor(step)
        if row is not None:self.strip.setCurrentRow(row,QItemSelectionModel.SelectionFlag.ClearAndSelect)
    def set_rating(self,n,batch=True,advance=True):
        if self.loading or not self.path:return
        chosen=self.strip.selectedItems() if batch else []
        paths={item.data(Qt.ItemDataRole.UserRole) for item in chosen} if len(chosen)>1 and any(item.data(Qt.ItemDataRole.UserRole)==self.path for item in chosen) else {self.path}
        for p in paths:self.session.set_stars(p,n)
        for j in range(self.strip.count()):
            item=self.strip.item(j)
            if item.data(Qt.ItemDataRole.UserRole) in paths:self.decorate(item)
        self.sync_rating();self.filter_items()
        if advance and len(paths)==1 and self.auto_advance.isChecked():self.navigate_photo(1)
    def eventFilter(self,obj,event):
        if event.type()==QEvent.Type.KeyPress and QApplication.activeWindow()==self and self.path and not self.loading:
            focus=QApplication.focusWidget()
            # Protect actual text/numeric entry, not ordinary combo boxes or sliders.
            if isinstance(focus,(QAbstractSpinBox,QLineEdit,QTextEdit,QPlainTextEdit)):
                return super().eventFilter(obj,event)
            if self.roi_toggle.isChecked():
                return super().eventFilter(obj,event)
            modifiers=event.modifiers()
            if not (modifiers & (Qt.KeyboardModifier.ControlModifier|Qt.KeyboardModifier.AltModifier|Qt.KeyboardModifier.MetaModifier|Qt.KeyboardModifier.ShiftModifier)):
                key=event.key()
                # Qt key codes cover both number row and NumLock keypad.
                if Qt.Key.Key_0<=key<=Qt.Key.Key_5:
                    if not event.isAutoRepeat():self.set_rating(int(key)-int(Qt.Key.Key_0))
                    event.accept();return True
                if key==Qt.Key.Key_X:
                    if not event.isAutoRepeat():self.set_rating(-1)
                    event.accept();return True
                if key in (Qt.Key.Key_Left,Qt.Key.Key_Right) and not isinstance(focus,(QComboBox,QSlider)):
                    self.navigate_photo(-1 if key==Qt.Key.Key_Left else 1);event.accept();return True
        return super().eventFilter(obj,event)
    def import_rating(self):
        if self.loading or not self.path:return
        try:
            n=read_xmp(self.path)
            if n is None:raise ValueError('XMP rating not found')
            self.set_rating(n,batch=False,advance=False)
        except Exception as e:QMessageBox.warning(self,'XMP',str(e))
    def export_rating(self):
        if self.loading or not self.path:return
        try:
            p=write_xmp(self.path,self.session.stars(self.path));QMessageBox.information(self,'XMP',str(p))
        except Exception as e:QMessageBox.warning(self,'XMP',str(e))
    def fill_meta(self):
        if self.meta_busy or self.loading or self.thumb_busy:return
        # Pause metadata until visible thumbnail population is complete.
        if self.thumb_timer.isActive():return
        while self.meta_index<self.strip.count():
            item=self.strip.item(self.meta_index);self.meta_index+=1;p=item.data(Qt.ItemDataRole.UserRole)
            if self.session.needs_meta(p):
                self.meta_busy=True
                job=Job(p,lambda:(signature(p),metadata(p)));job.signals.finished.connect(self.meta_done);self.meta_pool.start(job);return
        self.meta_timer.stop()
    def meta_done(self,p,result,error):
        self.meta_busy=False
        if error or result is None:return
        self.session.put_meta(p,*result)
        for j in range(self.strip.count()):
            item=self.strip.item(j)
            if item.data(Qt.ItemDataRole.UserRole)==p:self.decorate(item);break
        if p==self.path:self.update_metadata_ui()
        if self.filter.currentIndex()!=0:self.filter_items()
    def redecode(self):
        if self.loading or not self.path:return
        self.request_preview(self.path)
    def select_thumb(self,item,previous):
        if item is None:return
        self.request_preview(item.data(Qt.ItemDataRole.UserRole))
    def request_preview(self,p):
        mode,ev=self.raw_mode.currentText(),self.raw_ev.value()
        cache_key=(p,mode,ev)
        self.load_token+=1;token=self.load_token;self.pending=(token,cache_key)
        self.timer.stop();self.loading=True;self.star.setEnabled(False);self.sync_rating();self.info.setText('Loading '+Path(p).name+' ...')
        self.load_pool.clear()
        if cache_key in self.preview_cache:
            self.preview_cache.move_to_end(cache_key);self.load_done((token,cache_key),self.preview_cache[cache_key],None);return
        job=Job((token,cache_key),lambda:decode_preview(p,mode,ev));job.signals.finished.connect(self.load_done);self.load_pool.start(job)
    def load_done(self,key,result,error):
        token,cache_key=key;p,mode,ev=cache_key
        if token!=self.load_token:return
        self.loading=False;self.star.setEnabled(True);self.sync_rating()
        if error:
            self.info.setText('読み込みエラー: '+error)
            with QSignalBlocker(self.strip):
                self.strip.setCurrentRow(next((i for i in range(self.strip.count()) if self.strip.item(i).data(Qt.ItemDataRole.UserRole)==self.path),-1))
            return
        self.preview_cache[cache_key]=result;self.preview_cache.move_to_end(cache_key)
        while len(self.preview_cache)>8:self.preview_cache.popitem(last=False)
        self.install_preview(p,result,(mode,ev))
    def demo(self):
        from sample_library import generate
        from catalog import ROOT
        from PySide6.QtWidgets import QInputDialog
        names=['All','Lighting','Color','Space','Perception','LOFE','Composition','Develop','Original sample']
        current=self.workspace.currentText()
        if current=='Compare':current='Develop'
        if current=='Quick Look':current='Perception'
        if current=='Multi-scale':current='Lighting'
        index=names.index(current) if current in names else 0
        name,ok=QInputDialog.getItem(self,'サンプル画像','研究テーマを選択',names,index,False)
        if not ok:return
        if name=='Original sample':
            p=str(Path(__file__).parent/'samples'/'light_color.png');self.open_paths([p],p);return
        try:
            groups=generate(ROOT/'research_samples'/'v1')
            paths=[p for group in groups.values() for p in group] if name=='All' else groups[name]
            self.open_paths(paths,paths[0])
            if name!='All':self.workspace.setCurrentText('Quick Look' if name=='Perception' else name)
        except Exception as e:QMessageBox.warning(self,'サンプル画像',str(e))
    def load(self,p):
        try:
            self.load_token+=1;self.load_pool.clear();self.loading=False
            p=str(Path(p).resolve());settings=(self.raw_mode.currentText(),self.raw_ev.value());return self.install_preview(p,decode_preview(p,*settings),settings)
        except Exception as e:QMessageBox.critical(self,'読み込みエラー',str(e));return False
    def install_preview(self,p,result,settings):
        try:
            preview,w,h,ms,self.decode_clip=result;self.decode_settings=settings;self.store_state();
            if p!=self.path or (self.a is not None and self.a.shape!=preview.shape):
                self.roi=None;self.roi_draft=None;self.mask_data=None;self.mask_overlay=None;self.mask_bank={};self.mask_names.clear();self.poly_points=[];self.roi_label.setText('Mask: Full image')
            self.geometry_revision+=1;self.geometry_result=None;self.geometry_key=None;self.geometry_status.setText('Not computed');self.switching=True;self.a=preview;self.path=p;self.zoom=1;self.pan=np.zeros(2);self.apply(self.session.get(p));self.history=[self.params()];self.idx=0;self.switching=False;self.analysis_key=None;self.update_metadata_ui();self.info.setText(f'{Path(p).name} | {w}×{h} | decode {ms:.0f} ms | sRGB assumed');self.refresh();return True
        except Exception as e:self.switching=False;QMessageBox.critical(self,'読み込みエラー',str(e));return False
    def store_state(self):
        if self.path:self.session.put(self.path,self.params())
    def closeEvent(self,event):
        try:self.store_state()
        except Exception as e:QMessageBox.warning(self,'設定保存',str(e));event.ignore();return
        super().closeEvent(event)
    def mask_ready(self):
        return self.a is not None and self.developed is not None and not self.loading
    def polygon_status(self):
        n=len(self.poly_points)
        self.polygon_label.setText(f'Polygon: {n} 頂点 | '+('始点クリック / Enter で確定' if n>=3 else '3頂点以上を指定'))
    def cancel_polygon(self):
        self.poly_points=[];self.polygon_label.clear();self.repaint_views()
    def current_mask(self):
        return np.zeros(self.a.shape[:2],np.uint8) if self.mask_data is None else self.mask_data
    def apply_mask(self,new):
        if not self.mask_ready():return
        self.mask_data=masks.combine(self.current_mask(),new,self.mask_combine.currentText());self.roi=None;self.mask_changed()
    def set_roi(self,box):
        if not self.mask_ready():return
        self.roi_draft=None;self.poly_points=[]
        if box is None:
            self.mask_data=None;self.roi=None;self.mask_changed()
        else:self.apply_mask(masks.rectangle(self.a.shape[:2],box))
    def paint_mask(self,start,end):
        if not self.mask_ready():return
        if self.mask_data is None:
            self.mask_data=np.ones(self.a.shape[:2],np.uint8) if self.mask_tool.currentText()=='Eraser' else np.zeros(self.a.shape[:2],np.uint8)
        self.roi=None
        masks.stroke(self.mask_data,start,end,self.brush_radius.value(),self.mask_tool.currentText()=='Eraser')
        self.update_mask_overlay()
    def finish_polygon(self):
        if not self.mask_ready():self.statusBar().showMessage('画像の読み込み完了後に確定してください',4000);return
        if len(self.poly_points)<3:
            self.polygon_status();return
        try:
            new=masks.polygon(self.a.shape[:2],self.poly_points)
            if not np.any(new):self.polygon_label.setText('有効な面積がありません');return
            self.mask_show.setChecked(True)
            self.apply_mask(new)
            self.poly_points=[];self.roi_toggle.setChecked(False);self.repaint_views()
            self.polygon_label.setText(f'確定済み | {int(self.mask_data.sum()):,} px')
        except Exception as e:
            self.polygon_label.setText('確定エラー: '+str(e));self.statusBar().showMessage(str(e),8000)
    def apply_light_range(self):
        if self.mask_ready():self.apply_mask(masks.light_range(cv2.cvtColor(self.developed,cv2.COLOR_RGB2LAB),self.mask_low.value(),self.mask_high.value()))
    def pick_color(self,pos):
        if self.mask_ready():self.apply_mask(masks.color_range(cv2.cvtColor(self.developed,cv2.COLOR_RGB2LAB),pos,self.mask_tolerance.value()))
    def invert_mask(self):
        if self.mask_ready():
            self.mask_data=1-self.current_mask() if self.mask_data is not None else np.zeros(self.a.shape[:2],np.uint8)
            self.roi=None;self.mask_changed()
    def save_mask(self):
        if not self.mask_ready() or self.mask_data is None:return
        from PySide6.QtWidgets import QInputDialog
        name,ok=QInputDialog.getText(self,'マスク保存','名前')
        name=name.strip()
        if not ok or not name:return
        if name in self.mask_bank and QMessageBox.question(self,'マスク保存','同名マスクを置換しますか？')!=QMessageBox.StandardButton.Yes:return
        self.mask_bank[name]=self.mask_data.copy()
        if self.mask_names.findText(name)<0:self.mask_names.addItem(name)
        self.mask_names.setCurrentText(name)
    def load_mask(self):
        name=self.mask_names.currentText()
        if self.mask_ready() and name in self.mask_bank:
            self.mask_data=self.mask_bank[name].copy();self.roi=None;self.mask_changed()
    def delete_mask(self):
        name=self.mask_names.currentText()
        if name in self.mask_bank:
            del self.mask_bank[name];self.mask_names.removeItem(self.mask_names.currentIndex())
    def update_mask_overlay(self):
        self.mask_overlay=None
        if self.mask_data is not None:
            h,w=self.mask_data.shape;rgba=np.zeros((h,w,4),np.uint8);rgba[:,:,:3]=(255,60,75);rgba[:,:,3]=self.mask_data*95
            self.mask_overlay=QPixmap.fromImage(QImage(rgba.data,w,h,rgba.strides[0],QImage.Format.Format_RGBA8888).copy())
        self.repaint_views()
    def mask_changed(self):
        self.update_mask_overlay();self.update_histogram();self.update_distribution()
    def region_slice(self,a):
        if self.mask_data is None:return a
        return np.ascontiguousarray(a[self.mask_data.astype(bool)].reshape(-1,1,3))
    def update_distribution(self):
        if self.developed is None or self.support is None:return
        if self.mask_data is None:
            self.distribution.set_support(self.support);self.roi_label.setText('Mask: Full image');self.region_summary.setText(f'Mean L*: {float(np.mean(self.support.light))*100:.1f}\nArea: 100%')
        else:
            selected=self.mask_data.astype(bool);n=int(selected.sum());area=n/selected.size
            self.roi_label.setText(f'Mask: {n:,} px (preview) | {area:.1%}')
            if not n:
                self.distribution.clear();self.region_summary.setText('Empty mask');return
            self.distribution.set_mask(self.support,selected)
            light=self.support.light[selected]*100
            self.region_summary.setText(f'Mean L*: {float(np.mean(light)):.1f}\nMedian L*: {float(np.median(light)):.1f}\nArea: {area:.1%}')
    def update_histogram(self,*_):
        if self.a is None or self.developed is None:return
        decoded=self.hist_stage.currentText()=='Decoded'
        a=self.region_slice(self.a if decoded else self.developed)
        if not a.size:
            self.histogram.data=None;self.histogram.update();self.clip_label.setText('Empty mask');return
        self.histogram.set_image(a)
        hi,lo,any_hi=self.decode_clip if decoded and self.mask_data is None and self.decode_clip is not None else engine.clipping(a)
        self.clip_label.setText('High RGB: '+' / '.join(f'{x:.2%}' for x in hi)+' | any '+f'{any_hi:.2%}'+'\nLow RGB: '+' / '.join(f'{x:.2%}' for x in lo)+(' (mask preview)' if self.mask_data is not None else ' (full decode)' if decoded else ' (preview)'))
    def geometry_request_key(self):
        if self.a is None:return None
        source=self.geometry_source.currentText()
        return (self.path,self.geometry_revision,source,tuple(self.params().items()) if source=='Developed' else (),self.geometry_backend.currentText(),self.geometry_device.currentText())
    def geometry_settings_changed(self,*_):
        self.geometry_result=None;self.geometry_key=None
        self.geometry_status.setText('Settings changed: run Geometry analysis')
        self.schedule()
    def run_relight_geometry(self):
        self.geometry_backend.setCurrentText('MoGe-2');self.run_geometry()
    def run_geometry(self):
        if self.loading or self.a is None or self.geometry_busy:return
        key=self.geometry_request_key()
        if key in self.geometry_cache:
            self.geometry_cache.move_to_end(key)
            self.geometry_done(key,self.geometry_cache[key],None);return
        source=self.geometry_source.currentText()
        rgb=engine.u8(engine.develop(self.a,self.params()) if source=='Developed' else self.a)
        backend=self.geometry_backend.currentText();device=self.geometry_device.currentText()
        self.geometry_busy=True;self.geometry_run.setEnabled(False);self.relight_run.setEnabled(False);self.geometry_status.setText('Running / first model download may be required...')
        def compute():
            start=time.perf_counter()
            result=geometry.infer(rgb,backend,device)
            result['seconds']=time.perf_counter()-start
            return result
        job=Job(key,compute);job.signals.finished.connect(self.geometry_done);self.geometry_pool.start(job)
    def geometry_done(self,key,result,error):
        self.geometry_busy=False;self.geometry_run.setEnabled(True);self.relight_run.setEnabled(True)
        if key!=self.geometry_request_key() or self.loading:
            self.geometry_status.setText('Discarded outdated result');return
        if error:
            self.geometry_result=None;self.geometry_key=None;self.geometry_status.setText('Geometry error: '+error);self.schedule();return
        self.geometry_cache[key]=result;self.geometry_cache.move_to_end(key)
        while len(self.geometry_cache)>4:self.geometry_cache.popitem(last=False)
        self.geometry_result=result;self.geometry_key=key
        self.geometry_status.setText(f"{result['backend']} | {result['device']} | {result.get('seconds',0):.2f} s")
        self.schedule()
    def refresh(self):
        if self.a is None or self.loading:return
        try:
            start=time.perf_counter();key=(self.path,tuple(self.params().items()));changed=key!=self.analysis_key
            if changed:
                a=engine.develop(self.a,self.params());self.developed=a;self.update_histogram();self.support=engine.VisualSupport(a);self.analysis_cache={};self.analysis_key=key
            s=self.support;self.images=[];cache=self.analysis_cache;n=int(self.layout_mode.currentText())
            if self.geometry_key is not None and self.geometry_key!=self.geometry_request_key():
                self.geometry_result=None;self.geometry_key=None;self.geometry_status.setText('Image changed: run Geometry analysis')
            clay_visible=any(combo.currentText()==geometry.MODES[2] for _,combo,_,_ in self.panels[:n])
            self.clay_hint.setText('黄色の光源をドラッグして照明を変更できます。' if clay_visible and self.geometry_result is not None and self.geometry_result.get('normal') is not None else 'MoGe-2でGeometry解析してください。' if clay_visible else '仮想照明を表示ボタンでClay画面に切り替えてください。')
            for _,combo,view,opacity in self.panels[:n]:
                m=combo.currentText();op=opacity.value()/100
                if m in geometry.MODES:
                    img=geometry.render(self.geometry_result,m,s.a.shape[:2],(self.light_az.value(),self.light_el.value(),self.light_fill.value(),self.light_key.value()))
                    if self.geometry_result is not None and not (m in geometry.MODES[1:] and self.geometry_result.get('normal') is None) and op!=1:img=np.rint(s.rgb*(1-op)+img*op).astype(np.uint8)
                    self.images.append(img);view.image(img);continue
                base_mode=m.split(' / ',1)[0]
                k=(m,self.interval.value(),self.smooth.value(),self.linewidth.value()) if base_mode=='Contours' else (m,self.threshold.value()) if base_mode=='LOFE candidates' else (m,self.flow.value(),self.arrow.value()) if base_mode=='Gradient Flow' else (m,)
                if k not in cache:
                    if len(cache)>=24:cache.pop(next(iter(cache)))
                    cache[k]=engine.u8(self.a) if m=='Before' else s.rgb if m=='Original' else engine.render_mode(s,m,self.interval.value(),self.threshold.value()/100,self.smooth.value(),self.linewidth.value(),self.flow.value(),self.arrow.value())
                img=cache[k] if m in ['Before','Original'] or op==1 else np.rint(s.rgb*(1-op)+cache[k]*op).astype(np.uint8);self.images.append(img);view.image(img)
            self.statusBar().showMessage(f'Analysis / display: {(time.perf_counter()-start)*1000:.0f} ms | cached modes: {len(cache)} | previews: {len(self.preview_cache)}');self.info_perf.setText(self.statusBar().currentMessage());self.info_detail.setText(self.info.text())
            if not changed:return
            self.update_distribution()
        except Exception as e:self.info.setText('解析エラー: '+str(e))
    def save_project(self):
        if self.loading or not self.path:return
        p,_=QFileDialog.getSaveFileName(self,'設定保存','project.json','JSON (*.json)')
        if p:
            try:
                if not p.lower().endswith('.json'):p+='.json'
                if Path(p).resolve()==Path(self.path).resolve():raise ValueError('元画像への上書きは禁止')
                Path(p).write_text(json.dumps({'source':self.path,'masks':{k:masks.encode(v) for k,v in self.mask_bank.items()},'active_mask':masks.encode(self.mask_data) if self.mask_data is not None else None,'raw_mode':self.decode_settings[0],'raw_ev':self.decode_settings[1],'params':self.params(),'modes':[x[1].currentText() for x in self.panels],'opacity':[x[3].value() for x in self.panels],'layout':self.layout_mode.currentText(),'interval':self.interval.value(),'threshold':self.threshold.value(),'smooth':self.smooth.value(),'linewidth':self.linewidth.value(),'flow':self.flow.value(),'arrow':self.arrow.value()},ensure_ascii=False,indent=2),encoding='utf-8')
            except Exception as e:QMessageBox.critical(self,'保存エラー',str(e))
    def load_project(self):
        p,_=QFileDialog.getOpenFileName(self,'設定読込','','JSON (*.json)')
        if p:
            try:
                d=json.loads(Path(p).read_text(encoding='utf-8'))
                self.raw_mode.setCurrentText(d.get('raw_mode','Neutral'));self.raw_ev.setValue(float(d.get('raw_ev',0)))
                if not self.load(d['source']):return
                self.mask_bank={k:masks.decode(v,self.a.shape[:2]) for k,v in d.get('masks',{}).items()};self.mask_names.clear();self.mask_names.addItems(list(self.mask_bank));self.mask_data=masks.decode(d['active_mask'],self.a.shape[:2]) if d.get('active_mask') else None;self.roi=None;self.mask_changed()
                self.apply(d['params']);self.record();self.layout_mode.setCurrentText(d.get('layout','5'));self.interval.setValue(d.get('interval',10));self.threshold.setValue(d.get('threshold',25));self.smooth.setValue(d.get('smooth',2));self.linewidth.setValue(d.get('linewidth',1));self.flow.setValue(d.get('flow',25));self.arrow.setValue(d.get('arrow',2))
                for panel,m,o in zip(self.panels,d.get('modes',[]),d.get('opacity',[])):select_mode(panel[1],m);panel[3].setValue(o)
            except Exception as e:QMessageBox.critical(self,'読込エラー',str(e))
    def export(self):
        if self.loading or not self.path:return
        p,f=QFileDialog.getSaveFileName(self,'現像出力','developed.tiff','16bit TIFF (*.tiff);;JPEG (*.jpg)')
        if not p:return
        try:
            if Path(p).resolve()==Path(self.path).resolve():raise ValueError('元画像への上書きは禁止')
            full=engine.load_image(self.path,*self.decode_settings);params=self.params()
            if f.startswith('JPEG'):
                if not p.lower().endswith(('.jpg','.jpeg')):p+='.jpg'
                if Path(p).resolve()==Path(self.path).resolve():raise ValueError('元画像への上書きは禁止')
                out=np.empty(full.shape,np.uint8)
                for i in range(0,len(full),256):out[i:i+256]=engine.u8(engine.develop(full[i:i+256],params))
                Image.fromarray(out).save(p,quality=95,subsampling=0)
            else:
                import tifffile
                if not p.lower().endswith(('.tif','.tiff')):p+='.tiff'
                if Path(p).resolve()==Path(self.path).resolve():raise ValueError('元画像への上書きは禁止')
                out=np.empty(full.shape,np.uint16)
                for i in range(0,len(full),256):out[i:i+256]=np.rint(engine.develop(full[i:i+256],params)*65535).astype(np.uint16)
                tifffile.imwrite(p,out,photometric='rgb')
        except Exception as e:QMessageBox.critical(self,'出力エラー',str(e))
    def compare(self):
        if self.loading or not self.images:return
        p,_=QFileDialog.getSaveFileName(self,'比較保存','comparison.png','PNG (*.png)')
        if p:
            try:
                if not p.lower().endswith('.png'):p+='.png'
                if Path(p).resolve()==Path(self.path).resolve():raise ValueError('元画像への上書きは禁止')
                Image.fromarray(np.concatenate(self.images,axis=1)).save(p)
            except Exception as e:QMessageBox.critical(self,'保存エラー',str(e))
if __name__=='__main__':
    app=QApplication(sys.argv);w=Window();w.show();sys.exit(app.exec())
