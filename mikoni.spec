# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['mikoni.py'],
    pathex=[],
    binaries=[],
    datas=[('C:/Users/Acer/AppData/Local/Programs/Python/Python312/Lib/site-packages/customtkinter', 'customtkinter')],
    hiddenimports=['mikoni_config', 'mikoni_audio', 'mikoni_memory', 'mikoni_services', 'mikoni_ui', 'resemblyzer', 'edge_tts', 'groq', 'win32gui'],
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
    name='mikoni',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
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
    name='mikoni',
)
