# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_data_files
from PyInstaller.utils.hooks import collect_all
from PyInstaller.utils.hooks import copy_metadata

datas = [('botsort_reid.yaml', '.'), ('yolov8s.pt', '.')]
binaries = []
hiddenimports = []
datas += collect_data_files('cv2')
datas += copy_metadata('ultralytics')
datas += copy_metadata('torch')
datas += copy_metadata('torchvision')
datas += copy_metadata('numpy')
datas += copy_metadata('opencv-python')
datas += copy_metadata('pyyaml')
datas += copy_metadata('tqdm')
datas += copy_metadata('psutil')
datas += copy_metadata('pillow')
datas += copy_metadata('matplotlib')
datas += copy_metadata('polars')
datas += copy_metadata('ultralytics-thop')
datas += copy_metadata('requests')
tmp_ret = collect_all('ultralytics')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('torch')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('torchvision')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]


a = Analysis(
    ['anotador_tracking_1.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='AnotadorTracking',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='AnotadorTracking',
)
