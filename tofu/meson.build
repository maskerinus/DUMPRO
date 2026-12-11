# ################################
#     Direct py modules
# ################################

py.install_sources([
    '__init__.py',
    'version.py',
    'py.typed',
    'pathfile.py',
    'utils.py',
    'defaults.py',
    '_plot.py',
    '_physics.py',
    'utils.py',
],
subdir: 'tofu',  # Folder relative to site-packages to install to
)


# ################################
# No extension modules => pure dirs
# ################################

pure_subdirs = [
  'data',
  'spectro',
  'tests',
  'benchmarks',    # needs geom
  'physics_tools',
  'omas2tofu',     # needs data
  'omas2tofu',
  'imas2tofu',
  'nist2tofu',
  'openadas2tofu',
  'tomotok2tofu',
  #'mag',
]

foreach subdir: pure_subdirs
  install_subdir(subdir, install_dir: tofu_dir)
endforeach

# dumpro: dust movie processing (pure python); development material excluded
install_subdir(
  'dumpro',
  install_dir: tofu_dir,
  exclude_directories: [
    'data',
    'test_codes',
    'image_comp/test_codes',
    'video_comp/test_codes',
    'v2/figures',
  ],
  exclude_files: [
    'Rapport de stage.docx',
    'Reliability database.xlsx',
  ],
)

# ################################
# extension modules => subdir with meson.build
# ################################

subdir('geom')
